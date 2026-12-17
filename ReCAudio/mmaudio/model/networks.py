import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmaudio.ext.rotary_embeddings import compute_rope_rotations
from mmaudio.model.embeddings import TimestepEmbedder
from mmaudio.model.low_level import MLP, ChannelLastConv1d, ConvMLP
from mmaudio.model.sequence_config import CONFIG_44K, CONFIG_44K_3S
from mmaudio.model.transformer_layers import (FinalBlock, JointBlock, MMDitSingleBlock)

log = logging.getLogger()


@dataclass
class PreprocessedConditions:
    clip_f: torch.Tensor
    sync_f: torch.Tensor
    text_f: torch.Tensor
    clip_f_c: torch.Tensor
    text_f_c: torch.Tensor
    collision_f: Optional[torch.Tensor] = None
    event_loudness_mod: Optional[torch.Tensor] = None
    height_gain_mod: Optional[torch.Tensor] = None


# Partially from https://github.com/facebookresearch/DiT
class MMAudio(nn.Module):

    def __init__(self,
                 *,
                 latent_dim: int,
                 clip_dim: int,
                 sync_dim: int,
                 text_dim: int,
                 hidden_dim: int,
                 depth: int,
                 fused_depth: int,
                 num_heads: int,
                 mlp_ratio: float = 4.0,
                 latent_seq_len: int,
                 clip_seq_len: int,
                 sync_seq_len: int,
                 text_seq_len: int = 77,
                 latent_mean: Optional[torch.Tensor] = None,
                 latent_std: Optional[torch.Tensor] = None,
                 empty_string_feat: Optional[torch.Tensor] = None,
                 v2: bool = False,
                 collision_dim: int = 0,
                 use_collision: bool = False) -> None:
        super().__init__()

        self.v2 = v2
        self.latent_dim = latent_dim
        self._latent_seq_len = latent_seq_len
        self._clip_seq_len = clip_seq_len
        self._sync_seq_len = sync_seq_len
        self._text_seq_len = text_seq_len
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        if v2:
            self.audio_input_proj = nn.Sequential(
                ChannelLastConv1d(latent_dim, hidden_dim, kernel_size=7, padding=3),
                nn.SiLU(),
                ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=7, padding=3),
            )

            self.clip_input_proj = nn.Sequential(
                nn.Linear(clip_dim, hidden_dim),
                nn.SiLU(),
                ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
            )

            self.sync_input_proj = nn.Sequential(
                ChannelLastConv1d(sync_dim, hidden_dim, kernel_size=7, padding=3),
                nn.SiLU(),
                ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
            )

            self.text_input_proj = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.SiLU(),
                MLP(hidden_dim, hidden_dim * 4),
            )
        else:
            self.audio_input_proj = nn.Sequential(
                ChannelLastConv1d(latent_dim, hidden_dim, kernel_size=7, padding=3),
                nn.SELU(),
                ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=7, padding=3),
            )

            self.clip_input_proj = nn.Sequential(
                nn.Linear(clip_dim, hidden_dim),
                ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
            )

            self.sync_input_proj = nn.Sequential(
                ChannelLastConv1d(sync_dim, hidden_dim, kernel_size=7, padding=3),
                nn.SELU(),
                ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
            )

            self.text_input_proj = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                MLP(hidden_dim, hidden_dim * 4),
            )

        self.clip_cond_proj = nn.Linear(hidden_dim, hidden_dim)
        self.text_cond_proj = nn.Linear(hidden_dim, hidden_dim)
        self.global_cond_mlp = MLP(hidden_dim, hidden_dim * 4)
        # each synchformer output segment has 8 feature frames
        self.sync_pos_emb = nn.Parameter(torch.zeros((1, 1, 8, sync_dim)))

        self.final_layer = FinalBlock(hidden_dim, latent_dim)

        if v2:
            self.t_embed = TimestepEmbedder(hidden_dim,
                                            frequency_embedding_size=hidden_dim,
                                            max_period=1)
        else:
            self.t_embed = TimestepEmbedder(hidden_dim,
                                            frequency_embedding_size=256,
                                            max_period=10000)
        self.joint_blocks = nn.ModuleList([
            JointBlock(hidden_dim,
                       num_heads,
                       mlp_ratio=mlp_ratio,
                       pre_only=(i == depth - fused_depth - 1)) for i in range(depth - fused_depth)
        ])

        self.fused_blocks = nn.ModuleList([
            MMDitSingleBlock(hidden_dim, num_heads, mlp_ratio=mlp_ratio, kernel_size=3, padding=1)
            for i in range(fused_depth)
        ])

        if latent_mean is None:
            # these values are not meant to be used
            # if you don't provide mean/std here, we should load them later from a checkpoint
            assert latent_std is None
            latent_mean = torch.ones(latent_dim).view(1, 1, -1).fill_(float('nan'))
            latent_std = torch.ones(latent_dim).view(1, 1, -1).fill_(float('nan'))
        else:
            assert latent_std is not None
            assert latent_mean.numel() == latent_dim, f'{latent_mean.numel()=} != {latent_dim=}'
        if empty_string_feat is None:
            empty_string_feat = torch.zeros((text_seq_len, text_dim))
        self.latent_mean = nn.Parameter(latent_mean.view(1, 1, -1), requires_grad=False)
        self.latent_std = nn.Parameter(latent_std.view(1, 1, -1), requires_grad=False)

        self.empty_string_feat = nn.Parameter(empty_string_feat, requires_grad=False)
        self.empty_clip_feat = nn.Parameter(torch.zeros(1, clip_dim), requires_grad=True)
        self.empty_sync_feat = nn.Parameter(torch.zeros(1, sync_dim), requires_grad=True)

        self.use_collision = use_collision
        self._collision_dim = collision_dim
        self.paper_recaudio = bool(use_collision and collision_dim == 2)
        self.use_event_loudness_mod = self.paper_recaudio
        if use_collision and collision_dim > 0:
            self.collision_input_proj = nn.Sequential(
                ChannelLastConv1d(collision_dim, hidden_dim, kernel_size=7, padding=3),
                nn.SiLU(),
                ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
            )
            self.collision_scale = nn.Parameter(torch.zeros(1))
            self.empty_collision_feat = nn.Parameter(torch.zeros(1, collision_dim), requires_grad=False)
            self.onset_head = nn.Linear(hidden_dim, 1)
            self.loudness_head = nn.Linear(hidden_dim, 1)
            self.loudness_embedder = nn.Sequential(
                nn.Linear(1, hidden_dim // 4),
                nn.SiLU(),
                nn.Linear(hidden_dim // 4, hidden_dim),
            )
            self.empty_loudness_feat = nn.Parameter(torch.zeros(1))

            if self.use_event_loudness_mod:
                self.event_loudness_modulator = nn.Sequential(
                    ChannelLastConv1d(collision_dim, hidden_dim, kernel_size=5, padding=2),
                    nn.SiLU(),
                    ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
                    ChannelLastConv1d(hidden_dim, hidden_dim * 2, kernel_size=3, padding=1),
                )
                self.event_loudness_scale = nn.Parameter(torch.tensor(0.1))
                self.height_gain_branch = nn.Sequential(
                    ChannelLastConv1d(1, hidden_dim // 4, kernel_size=3, padding=1),
                    nn.SiLU(),
                    ChannelLastConv1d(hidden_dim // 4, hidden_dim * 2, kernel_size=3, padding=1),
                )
                self.height_gain_scale = nn.Parameter(torch.tensor(0.25))
                self.height_gain_gain_only = False
                self.enable_event_loudness_mod = True
                self.enable_height_gain_mod = True
        else:
            self.use_collision = False

        self.initialize_weights()
        self.initialize_rotations()

    def initialize_rotations(self):
        base_freq = 1.0
        latent_rot = compute_rope_rotations(self._latent_seq_len,
                                            self.hidden_dim // self.num_heads,
                                            10000,
                                            freq_scaling=base_freq,
                                            device=self.device)
        clip_rot = compute_rope_rotations(self._clip_seq_len,
                                          self.hidden_dim // self.num_heads,
                                          10000,
                                          freq_scaling=base_freq * self._latent_seq_len /
                                          self._clip_seq_len,
                                          device=self.device)

        self.latent_rot = nn.Buffer(latent_rot, persistent=False)
        self.clip_rot = nn.Buffer(clip_rot, persistent=False)

    def update_seq_lengths(self, latent_seq_len: int, clip_seq_len: int, sync_seq_len: int) -> None:
        self._latent_seq_len = latent_seq_len
        self._clip_seq_len = clip_seq_len
        self._sync_seq_len = sync_seq_len
        self.initialize_rotations()

    def initialize_weights(self):

        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.joint_blocks:
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(block.clip_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.clip_block.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(block.text_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.text_block.adaLN_modulation[-1].bias, 0)
        for block in self.fused_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.conv.weight, 0)
        nn.init.constant_(self.final_layer.conv.bias, 0)

        # Paper ReCAudio: Xavier contact projection and neutral FiLM outputs.
        if self.use_collision:
            for module in self.collision_input_proj.modules():
                if isinstance(module, (nn.Linear, nn.Conv1d)):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
            if hasattr(self, 'height_gain_branch'):
                nn.init.constant_(self.event_loudness_modulator[-1].weight, 0)
                nn.init.constant_(self.event_loudness_modulator[-1].bias, 0)
                nn.init.constant_(self.height_gain_branch[-1].weight, 0)
                nn.init.constant_(self.height_gain_branch[-1].bias, 0)
                nn.init.constant_(self.event_loudness_scale, 0.1)
                nn.init.constant_(self.height_gain_scale, 0.25)
            nn.init.normal_(self.loudness_embedder[0].weight, std=0.02)
            nn.init.constant_(self.loudness_embedder[0].bias, 0)
            nn.init.normal_(self.loudness_embedder[2].weight, std=2.0)
            nn.init.constant_(self.loudness_embedder[2].bias, 0)

        # empty string feat shall be initialized by a CLIP encoder
        nn.init.constant_(self.sync_pos_emb, 0)
        nn.init.constant_(self.empty_clip_feat, 0)
        nn.init.constant_(self.empty_sync_feat, 0)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        # return (x - self.latent_mean) / self.latent_std
        return x.sub_(self.latent_mean).div_(self.latent_std)

    def unnormalize(self, x: torch.Tensor) -> torch.Tensor:
        # return x * self.latent_std + self.latent_mean
        return x.mul_(self.latent_std).add_(self.latent_mean)

    def preprocess_conditions(self, clip_f: torch.Tensor, sync_f: torch.Tensor,
                              text_f: torch.Tensor,
                              collision_f=None) -> PreprocessedConditions:
        """
        cache computations that do not depend on the latent/time step
        i.e., the features are reused over steps during inference
        """
        assert clip_f.shape[1] == self._clip_seq_len, f'{clip_f.shape=} {self._clip_seq_len=}'
        assert sync_f.shape[1] == self._sync_seq_len, f'{sync_f.shape=} {self._sync_seq_len=}'
        assert text_f.shape[1] == self._text_seq_len, f'{text_f.shape=} {self._text_seq_len=}'

        bs = clip_f.shape[0]

        # B * num_segments (24) * 8 * 768
        num_sync_segments = self._sync_seq_len // 8
        sync_f = sync_f.view(bs, num_sync_segments, 8, -1) + self.sync_pos_emb
        sync_f = sync_f.flatten(1, 2)  # (B, VN, D)

        # extend vf to match x
        clip_f = self.clip_input_proj(clip_f)  # (B, VN, D)
        sync_f = self.sync_input_proj(sync_f)  # (B, VN, D)
        text_f = self.text_input_proj(text_f)  # (B, VN, D)

        # upsample the sync features to match the audio
        sync_f = sync_f.transpose(1, 2)  # (B, D, VN)
        sync_f = F.interpolate(sync_f, size=self._latent_seq_len, mode='nearest-exact')
        sync_f = sync_f.transpose(1, 2)  # (B, N, D)

        # process collision features
        event_loudness_mod = None
        height_gain_mod = None
        if self.use_collision and collision_f is not None:
            raw_collision_f = collision_f
            if raw_collision_f.shape[1] != self._latent_seq_len:
                raw_collision_f = raw_collision_f.transpose(1, 2)
                raw_collision_f = F.interpolate(raw_collision_f, size=self._latent_seq_len,
                                                mode='nearest-exact')
                raw_collision_f = raw_collision_f.transpose(1, 2)
            if self.use_event_loudness_mod:
                event_loudness_mod = self.event_loudness_modulator(raw_collision_f)
                height_gain_mod = self.height_gain_branch(raw_collision_f[..., 1:2])

            collision_f = self.collision_input_proj(collision_f)
            if collision_f.shape[1] != self._latent_seq_len:
                collision_f = collision_f.transpose(1, 2)
                collision_f = F.interpolate(collision_f, size=self._latent_seq_len, mode='nearest-exact')
                collision_f = collision_f.transpose(1, 2)
        else:
            collision_f = None

        # get conditional features from the clip side
        clip_f_c = self.clip_cond_proj(clip_f.mean(dim=1))  # (B, D)
        text_f_c = self.text_cond_proj(text_f.mean(dim=1))  # (B, D)

        return PreprocessedConditions(clip_f=clip_f,
                                      sync_f=sync_f,
                                      text_f=text_f,
                                      clip_f_c=clip_f_c,
                                      text_f_c=text_f_c,
                                      collision_f=collision_f,
                                      event_loudness_mod=event_loudness_mod,
                                      height_gain_mod=height_gain_mod)

    def predict_flow(self, latent: torch.Tensor, t: torch.Tensor,
                     conditions: PreprocessedConditions,
                     return_aux: bool = False,
                     loudness_target: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        for non-cacheable computations
        """
        assert latent.shape[1] == self._latent_seq_len, f'{latent.shape=} {self._latent_seq_len=}'

        clip_f = conditions.clip_f
        sync_f = conditions.sync_f
        text_f = conditions.text_f
        clip_f_c = conditions.clip_f_c
        text_f_c = conditions.text_f_c

        latent = self.audio_input_proj(latent)  # (B, N, D)
        global_c = self.global_cond_mlp(clip_f_c + text_f_c)  # (B, D)

        global_c = self.t_embed(t).unsqueeze(1) + global_c.unsqueeze(1)  # (B, 1, D)

        # Explicit loudness conditioning: inject target loudness into global_c
        if self.use_collision and hasattr(self, 'loudness_embedder') and loudness_target is not None:
            lt = loudness_target.view(-1).to(dtype=latent.dtype)  # (B,) match model dtype
            loud_emb = self.loudness_embedder(lt.unsqueeze(-1))  # (B, D)
            global_c = global_c + loud_emb.unsqueeze(1)  # (B, 1, D)

        extended_c = global_c + sync_f

        if self.use_collision and conditions.collision_f is not None:
            extended_c = extended_c + torch.tanh(self.collision_scale) * conditions.collision_f

        if (self.use_event_loudness_mod
                and getattr(self, 'enable_event_loudness_mod', True)
                and conditions.event_loudness_mod is not None):
            gamma, beta = conditions.event_loudness_mod.to(dtype=latent.dtype).chunk(2, dim=-1)
            amp_scale = torch.tanh(self.event_loudness_scale).to(dtype=latent.dtype)
            latent = latent * (1.0 + amp_scale * gamma) + amp_scale * beta
            extended_c = extended_c + amp_scale * beta

        if (self.use_event_loudness_mod
                and getattr(self, 'enable_height_gain_mod', True)
                and conditions.height_gain_mod is not None):
            gain, bias = conditions.height_gain_mod.to(dtype=latent.dtype).chunk(2, dim=-1)
            height_scale = torch.tanh(self.height_gain_scale).to(dtype=latent.dtype)
            gain = torch.tanh(gain)
            if getattr(self, 'height_gain_gain_only', False):
                latent = latent * (1.0 + height_scale * gain)
            else:
                latent = latent * (1.0 + height_scale * gain) + height_scale * bias
                extended_c = extended_c + height_scale * bias

        for block in self.joint_blocks:
            latent, clip_f, text_f = block(latent, clip_f, text_f, global_c, extended_c,
                                           self.latent_rot, self.clip_rot)  # (B, N, D)

        for block in self.fused_blocks:
            latent = block(latent, extended_c, self.latent_rot)

        if return_aux and self.use_collision:
            onset_logits = self.onset_head(latent)
            loudness_pred = self.loudness_head(latent)
            flow = self.final_layer(latent, extended_c)
            return {
                "flow": flow,
                "onset_logits": onset_logits,
                "loudness": loudness_pred,
                "latent_hidden": latent,
            }

        flow = self.final_layer(latent, extended_c)  # (B, N, out_dim), remove t
        return flow

    def forward(self, latent: torch.Tensor, clip_f: torch.Tensor, sync_f: torch.Tensor,
                text_f: torch.Tensor, t: torch.Tensor,
                collision_f=None, return_aux=False,
                loudness_target: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        latent: (B, N, C)
        vf: (B, T, C_V)
        t: (B,)
        """
        conditions = self.preprocess_conditions(clip_f, sync_f, text_f, collision_f=collision_f)
        flow = self.predict_flow(latent, t, conditions, return_aux=return_aux,
                                  loudness_target=loudness_target)
        return flow

    def get_empty_string_sequence(self, bs: int) -> torch.Tensor:
        return self.empty_string_feat.unsqueeze(0).expand(bs, -1, -1)

    def get_empty_clip_sequence(self, bs: int) -> torch.Tensor:
        return self.empty_clip_feat.unsqueeze(0).expand(bs, self._clip_seq_len, -1)

    def get_empty_sync_sequence(self, bs: int) -> torch.Tensor:
        return self.empty_sync_feat.unsqueeze(0).expand(bs, self._sync_seq_len, -1)

    def get_empty_conditions(
            self,
            bs: int,
            *,
            negative_text_features: Optional[torch.Tensor] = None,
            collision_f=None,
            empty_loudness: Optional[torch.Tensor] = None) -> PreprocessedConditions:
        if negative_text_features is not None:
            empty_text = negative_text_features
        else:
            empty_text = self.get_empty_string_sequence(1)

        empty_clip = self.get_empty_clip_sequence(1)
        empty_sync = self.get_empty_sync_sequence(1)
        conditions = self.preprocess_conditions(empty_clip, empty_sync, empty_text, collision_f=collision_f)
        conditions.clip_f = conditions.clip_f.expand(bs, -1, -1)
        conditions.sync_f = conditions.sync_f.expand(bs, -1, -1)
        conditions.clip_f_c = conditions.clip_f_c.expand(bs, -1)
        if negative_text_features is None:
            conditions.text_f = conditions.text_f.expand(bs, -1, -1)
            conditions.text_f_c = conditions.text_f_c.expand(bs, -1)
        if collision_f is not None and conditions.collision_f is not None:
            conditions.collision_f = conditions.collision_f.expand(bs, -1, -1)
        if conditions.event_loudness_mod is not None:
            conditions.event_loudness_mod = conditions.event_loudness_mod.expand(bs, -1, -1)
        if conditions.height_gain_mod is not None:
            conditions.height_gain_mod = conditions.height_gain_mod.expand(bs, -1, -1)

        # Store empty loudness for CFG (used by caller via predict_flow)
        conditions._empty_loudness = empty_loudness

        return conditions

    def ode_wrapper(self, t: torch.Tensor, latent: torch.Tensor, conditions: PreprocessedConditions,
                    empty_conditions: PreprocessedConditions, cfg_strength: float,
                    loudness_target: Optional[torch.Tensor] = None,
                    empty_loudness: Optional[torch.Tensor] = None) -> torch.Tensor:
        t = t * torch.ones(len(latent), device=latent.device, dtype=latent.dtype)

        if cfg_strength < 1.0:
            return self.predict_flow(latent, t, conditions, loudness_target=loudness_target)
        else:
            return (cfg_strength * self.predict_flow(latent, t, conditions, loudness_target=loudness_target) +
                    (1 - cfg_strength) * self.predict_flow(latent, t, empty_conditions, loudness_target=empty_loudness))

    def load_weights(self, src_dict) -> None:
        if 't_embed.freqs' in src_dict:
            del src_dict['t_embed.freqs']
        if 'latent_rot' in src_dict:
            del src_dict['latent_rot']
        if 'clip_rot' in src_dict:
            del src_dict['clip_rot']

        own_state = self.state_dict()
        skipped = []
        compatible = {}
        for key, value in src_dict.items():
            if key in own_state and getattr(value, 'shape', None) != own_state[key].shape:
                skipped.append((key, tuple(value.shape), tuple(own_state[key].shape)))
                continue
            compatible[key] = value
        if skipped:
            shown = ', '.join(f'{k}: {src}->{dst}' for k, src, dst in skipped[:8])
            log.info('Skipping %d weight tensors with mismatched shapes: %s', len(skipped), shown)

        self.load_state_dict(compatible, strict=False)

    @property
    def device(self) -> torch.device:
        return self.latent_mean.device

    @property
    def latent_seq_len(self) -> int:
        return self._latent_seq_len

    @property
    def clip_seq_len(self) -> int:
        return self._clip_seq_len

    @property
    def sync_seq_len(self) -> int:
        return self._sync_seq_len


def small_16k(**kwargs) -> MMAudio:
    num_heads = 7
    return MMAudio(latent_dim=20,
                   clip_dim=1024,
                   sync_dim=768,
                   text_dim=1024,
                   hidden_dim=64 * num_heads,
                   depth=12,
                   fused_depth=8,
                   num_heads=num_heads,
                   latent_seq_len=250,
                   clip_seq_len=64,
                   sync_seq_len=192,
                   **kwargs)


def small_44k(**kwargs) -> MMAudio:
    num_heads = 7
    return MMAudio(latent_dim=40,
                   clip_dim=1024,
                   sync_dim=768,
                   text_dim=1024,
                   hidden_dim=64 * num_heads,
                   depth=12,
                   fused_depth=8,
                   num_heads=num_heads,
                   latent_seq_len=345,
                   clip_seq_len=64,
                   sync_seq_len=192,
                   **kwargs)


def medium_44k(**kwargs) -> MMAudio:
    num_heads = 14
    return MMAudio(latent_dim=40,
                   clip_dim=1024,
                   sync_dim=768,
                   text_dim=1024,
                   hidden_dim=64 * num_heads,
                   depth=12,
                   fused_depth=8,
                   num_heads=num_heads,
                   latent_seq_len=345,
                   clip_seq_len=64,
                   sync_seq_len=192,
                   **kwargs)


def large_44k(**kwargs) -> MMAudio:
    num_heads = 14
    return MMAudio(latent_dim=40,
                   clip_dim=1024,
                   sync_dim=768,
                   text_dim=1024,
                   hidden_dim=64 * num_heads,
                   depth=21,
                   fused_depth=14,
                   num_heads=num_heads,
                   latent_seq_len=345,
                   clip_seq_len=64,
                   sync_seq_len=192,
                   **kwargs)


def large_44k_v2(**kwargs) -> MMAudio:
    num_heads = 14
    return MMAudio(latent_dim=40,
                   clip_dim=1024,
                   sync_dim=768,
                   text_dim=1024,
                   hidden_dim=64 * num_heads,
                   depth=21,
                   fused_depth=14,
                   num_heads=num_heads,
                   latent_seq_len=345,
                   clip_seq_len=64,
                   sync_seq_len=192,
                   v2=True,
                   **kwargs)


def collision_large_44k_v2(**kwargs) -> MMAudio:
    return MMAudio(
        latent_dim=40, clip_dim=1024, sync_dim=768, text_dim=1024,
        hidden_dim=14*64, depth=21, fused_depth=14, num_heads=14,
        latent_seq_len=CONFIG_44K.latent_seq_len,
        clip_seq_len=CONFIG_44K.clip_seq_len,
        sync_seq_len=CONFIG_44K.sync_seq_len,
        v2=True,
        collision_dim=6, use_collision=True,
        **kwargs)


def collision_large_44k_v2_3s(**kwargs) -> MMAudio:
    return MMAudio(
        latent_dim=40, clip_dim=1024, sync_dim=768, text_dim=1024,
        hidden_dim=14*64, depth=21, fused_depth=14, num_heads=14,
        latent_seq_len=CONFIG_44K_3S.latent_seq_len,
        clip_seq_len=CONFIG_44K_3S.clip_seq_len,
        sync_seq_len=CONFIG_44K_3S.sync_seq_len,
        v2=True,
        collision_dim=6, use_collision=True,
        **kwargs)


def collision_large_44k_v2_3s_rms3(**kwargs) -> MMAudio:
    return MMAudio(
        latent_dim=40, clip_dim=1024, sync_dim=768, text_dim=1024,
        hidden_dim=14*64, depth=21, fused_depth=14, num_heads=14,
        latent_seq_len=CONFIG_44K_3S.latent_seq_len,
        clip_seq_len=CONFIG_44K_3S.clip_seq_len,
        sync_seq_len=CONFIG_44K_3S.sync_seq_len,
        v2=True,
        collision_dim=3, use_collision=True,
        **kwargs)


def collision_large_44k_v2_3s_h2(**kwargs) -> MMAudio:
    return MMAudio(
        latent_dim=40, clip_dim=1024, sync_dim=768, text_dim=1024,
        hidden_dim=14*64, depth=21, fused_depth=14, num_heads=14,
        latent_seq_len=CONFIG_44K_3S.latent_seq_len,
        clip_seq_len=CONFIG_44K_3S.clip_seq_len,
        sync_seq_len=CONFIG_44K_3S.sync_seq_len,
        v2=True,
        collision_dim=2, use_collision=True,
        **kwargs)


def get_my_mmaudio(name: str, **kwargs) -> MMAudio:
    if name == 'small_16k':
        return small_16k(**kwargs)
    if name == 'small_44k':
        return small_44k(**kwargs)
    if name == 'medium_44k':
        return medium_44k(**kwargs)
    if name == 'large_44k':
        return large_44k(**kwargs)
    if name == 'large_44k_v2':
        return large_44k_v2(**kwargs)
    if name == 'collision_large_44k_v2':
        return collision_large_44k_v2(**kwargs)
    if name == 'collision_large_44k_v2_3s':
        return collision_large_44k_v2_3s(**kwargs)
    if name == 'collision_large_44k_v2_3s_rms3':
        return collision_large_44k_v2_3s_rms3(**kwargs)
    if name == 'collision_large_44k_v2_3s_h2':
        return collision_large_44k_v2_3s_h2(**kwargs)

    raise ValueError(f'Unknown model name: {name}')


if __name__ == '__main__':
    network = get_my_mmaudio('small_16k')

    # print the number of parameters in terms of millions
    num_params = sum(p.numel() for p in network.parameters()) / 1e6
    print(f'Number of parameters: {num_params:.2f}M')
