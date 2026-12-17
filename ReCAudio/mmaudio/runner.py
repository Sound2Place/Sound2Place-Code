"""
trainer.py - wrapper and utility functions for network training
Compute loss, back-prop, update parameters, logging, etc.
"""
import os
from pathlib import Path
from typing import Optional, Union

import torch
import torch.distributed
import torch.optim as optim
try:
    import bitsandbytes as bnb
    _BNB_AVAILABLE = True
except ImportError:
    _BNB_AVAILABLE = False
try:
    from av_bench.evaluate import evaluate
    from av_bench.extract import extract
    _AV_BENCH_AVAILABLE = True
except ModuleNotFoundError:
    _AV_BENCH_AVAILABLE = False
    evaluate = extract = None
try:
    from nitrous_ema import PostHocEMA
except ImportError:
    PostHocEMA = None
from omegaconf import DictConfig
from torch.nn.parallel import DistributedDataParallel as DDP

from mmaudio.model.flow_matching import FlowMatching
from mmaudio.model.networks import get_my_mmaudio
from mmaudio.model.sequence_config import CONFIG_16K, CONFIG_44K, CONFIG_44K_3S
from mmaudio.model.utils.features_utils import FeaturesUtils
from mmaudio.model.utils.parameter_groups import get_parameter_groups
from mmaudio.model.utils.sample_utils import log_normal_sample
from mmaudio.utils.dist_utils import (info_if_rank_zero, local_rank, string_if_rank_zero)
from mmaudio.utils.log_integrator import Integrator
from mmaudio.utils.logger import TensorboardLogger
from mmaudio.utils.time_estimator import PartialTimeEstimator, TimeEstimator
from mmaudio.utils.video_joiner import VideoJoiner


class Runner:

    def __init__(self,
                 cfg: DictConfig,
                 log: TensorboardLogger,
                 run_path: Union[str, Path],
                 for_training: bool = True,
                 latent_mean: Optional[torch.Tensor] = None,
                 latent_std: Optional[torch.Tensor] = None):
        self.exp_id = cfg.exp_id
        self.use_amp = cfg.amp
        self.enable_grad_scaler = cfg.enable_grad_scaler
        self.for_training = for_training
        self.cfg = cfg

        if cfg.model.endswith('16k'):
            self.seq_cfg = CONFIG_16K
            mode = '16k'
        elif cfg.model.endswith('_3s') or '3s' in cfg.model:
            self.seq_cfg = CONFIG_44K_3S
            mode = '44k'
        elif '44k' in cfg.model:
            self.seq_cfg = CONFIG_44K
            mode = '44k'
        else:
            raise ValueError(f'Unknown model: {cfg.model}')

        self.sample_rate = self.seq_cfg.sampling_rate
        self.duration_sec = self.seq_cfg.duration

        # setting up the model
        empty_string_feat = None
        for candidate in (Path('./weights/empty_string.pth'), Path('./ext_weights/empty_string.pth')):
            if candidate.exists():
                empty_string_feat = torch.load(candidate, weights_only=True)[0]
                break
        network = get_my_mmaudio(cfg.model,
                                 latent_mean=latent_mean,
                                 latent_std=latent_std,
                                 empty_string_feat=empty_string_feat)
        self._freeze_backbone = bool(cfg.get('freeze_backbone', False))
        if hasattr(network, 'height_gain_gain_only'):
            network.height_gain_gain_only = bool(cfg.get('height_gain_gain_only', False))
        if hasattr(network, 'enable_event_loudness_mod'):
            network.enable_event_loudness_mod = bool(cfg.get('enable_event_loudness_mod', True))
        if hasattr(network, 'enable_height_gain_mod'):
            network.enable_height_gain_mod = bool(cfg.get('enable_height_gain_mod', True))
        if self._freeze_backbone:
            trainable_prefixes_cfg = cfg.get('trainable_prefixes', None)
            if trainable_prefixes_cfg is None:
                trainable_prefixes = (
                    'collision_input_proj.',
                    'collision_scale',
                    'onset_head.',
                    'loudness_head.',
                    'loudness_embedder.',
                    'event_loudness_modulator.',
                    'event_loudness_scale',
                    'height_gain_branch.',
                    'height_gain_scale',
                    'final_layer.',
                    'empty_clip_feat',
                    'empty_sync_feat',
                    'empty_loudness_feat',
                )
            else:
                trainable_prefixes = tuple(str(prefix) for prefix in trainable_prefixes_cfg)
            for name, param in network.named_parameters():
                param.requires_grad = name.startswith(trainable_prefixes)

            unfreeze_n = int(cfg.get('unfreeze_last_n_fused_blocks', 0))
            if unfreeze_n > 0:
                num_fused = len(network.fused_blocks)
                for i in range(max(0, num_fused - unfreeze_n), num_fused):
                    for p in network.fused_blocks[i].parameters():
                        p.requires_grad = True
                # Preserve the pretrained computation at initialization. The
                # final two fused blocks and output layer are trainable, but are
                # not reinitialized in the paper-facing ReCAudio path.

        self.network = DDP(network.cuda(),
                           device_ids=[local_rank],
                           broadcast_buffers=False,
                           find_unused_parameters=True)
        if cfg.compile:
            # NOTE: though train_fn and val_fn are very similar
            # (early on they are implemented as a single function)
            # keeping them separate and compiling them separately are CRUCIAL for high performance
            self.train_fn = torch.compile(self.train_fn)
            self.val_fn = torch.compile(self.val_fn)

        self.fm = FlowMatching(cfg.sampling.min_sigma,
                               inference_mode=cfg.sampling.method,
                               num_steps=cfg.sampling.num_steps)

        # ema profile
        if for_training and cfg.ema.enable and local_rank == 0:
            if PostHocEMA is None:
                raise ImportError('nitrous_ema is required when ema.enable=True')
            self.network.module.cpu()
            self.ema = PostHocEMA(self.network.module,
                                  sigma_rels=cfg.ema.sigma_rels,
                                  update_every=cfg.ema.update_every,
                                  checkpoint_every_num_steps=cfg.ema.checkpoint_every,
                                  checkpoint_folder=cfg.ema.checkpoint_folder,
                                  step_size_correction=True,
                                  allow_different_devices=True)
            self.network.module.cuda(local_rank)
            self.ema_start = cfg.ema.start
        else:
            self.ema = None

        self.rng = torch.Generator(device='cuda')
        self.rng.manual_seed(cfg['seed'] + local_rank)

        # Lazily initialize FeaturesUtils only when inference_pass is called,
        # since training reads pre-extracted latents from memmap (~3 GB VRAM saved).
        self._features_mode = mode
        self._features_cfg = cfg
        self.features = None

        if cfg.compile and self.features is not None:
            self.features.compile()

        # hyperparameters
        self.log_normal_sampling_mean = cfg.sampling.mean
        self.log_normal_sampling_scale = cfg.sampling.scale
        self.null_condition_probability = cfg.null_condition_probability
        self.null_video_probability = float(
            cfg.get('null_video_probability', self.null_condition_probability)
        )
        self.cfg_strength = cfg.cfg_strength
        self.use_vae_mel_loudness_loss = bool(cfg.get('use_vae_mel_loudness_loss', True))
        self.mel_height_rank_margin_db = float(cfg.get('mel_height_rank_margin_db', 1.5))
        self._loss_vae = None

        # collision conditioning
        self.use_collision = cfg.get('use_collision', False)
        self.use_loudness_condition = cfg.get('use_loudness_condition', True)
        self.lambda_onset = cfg.get('lambda_onset', 2.0)
        self.lambda_event = cfg.get('lambda_event', 1.0)
        self.loss_weight_onset = cfg.get('loss_weight_onset', 0.5)
        self.loss_weight_loud = cfg.get('loss_weight_loud', 0.3)
        self.loss_weight_rank = cfg.get('loss_weight_rank', 0.1)
        self.loss_weight_latent_amp = cfg.get('loss_weight_latent_amp', 0.0)
        self.loss_weight_event_amp = cfg.get('loss_weight_event_amp', 0.0)
        self.loss_weight_event_amp_db = cfg.get('loss_weight_event_amp_db', 0.0)
        self.event_amp_db_delta = cfg.get('event_amp_db_delta', 3.0)
        self.event_amp_db_floor_margin = cfg.get('event_amp_db_floor_margin', 3.0)
        self.event_amp_db_floor_weight = cfg.get('event_amp_db_floor_weight', 0.5)
        self.event_amp_db_target_offset_low = cfg.get('event_amp_db_target_offset_low', 0.0)
        self.event_amp_db_target_offset_high = cfg.get('event_amp_db_target_offset_high', 0.0)
        self.event_amp_db_target_offset_curve = cfg.get('event_amp_db_target_offset_curve', 'linear')
        self.loss_weight_height_rank = cfg.get('loss_weight_height_rank', 0.0)
        self.loss_weight_silence = cfg.get('loss_weight_silence', 0.05)
        self.ablate_collision_timing = bool(cfg.get('ablate_collision_timing', False))
        self.collision_timing_scale = float(cfg.get('collision_timing_scale', 0.0))
        self.globalize_collision_height = bool(cfg.get('globalize_collision_height', False))
        self.ablate_collision_loss_timing = bool(cfg.get('ablate_collision_loss_timing', False))
        if (for_training
                and self.use_collision
                and self.use_vae_mel_loudness_loss
                and (self.loss_weight_event_amp_db > 0.0 or self.loss_weight_height_rank > 0.0)):
            vae_candidates = []
            if mode == '44k' and cfg.get('vae_44k_ckpt', None):
                vae_candidates.append(Path(cfg.vae_44k_ckpt))
            vae_candidates.extend([Path('./weights/v1-44.pth'), Path('./ext_weights/v1-44.pth')])
            vae_ckpt_found = next((p for p in vae_candidates if p.exists()), None)
            if vae_ckpt_found is not None:
                from mmaudio.ext.autoencoder import AutoEncoderModule
                self._loss_vae = AutoEncoderModule(
                    vae_ckpt_path=str(vae_ckpt_found),
                    vocoder_ckpt_path=None,
                    mode=mode,
                    need_vae_encoder=False,
                ).cuda().eval()
                for p in self._loss_vae.parameters():
                    p.requires_grad_(False)
                info_if_rank_zero(
                    log,
                    f'Loaded frozen VAE decoder from {vae_ckpt_found} for acoustic mel-dB calibration & ranking losses.',
                )

        # setting up logging
        self.log = log
        self.run_path = Path(run_path)
        if self._freeze_backbone:
            trainable = sum(p.nelement() for p in self.network.parameters() if p.requires_grad)
            total = sum(p.nelement() for p in self.network.parameters())
            info_if_rank_zero(self.log,
                              f'freeze_backbone=True: training {trainable}/{total} parameters.')
        vgg_cfg = cfg.data.get('VGGSound', cfg.data.get('VGGSound_val', None))
        video_root = vgg_cfg.root if vgg_cfg is not None else './data/raw'
        if for_training:
            self.val_video_joiner = VideoJoiner(video_root, self.run_path / 'val-sampled-videos',
                                                self.sample_rate, self.duration_sec)
        else:
            self.test_video_joiner = VideoJoiner(video_root,
                                                 self.run_path / 'test-sampled-videos',
                                                 self.sample_rate, self.duration_sec)

        string_if_rank_zero(self.log, 'model_size',
                            f'{sum([param.nelement() for param in self.network.parameters()])}')
        string_if_rank_zero(
            self.log, 'number_of_parameters_that_require_gradient: ',
            str(
                sum([
                    param.nelement()
                    for param in filter(lambda p: p.requires_grad, self.network.parameters())
                ])))
        info_if_rank_zero(self.log, 'torch version: ' + torch.__version__)
        self.train_integrator = Integrator(self.log, distributed=True)
        self.val_integrator = Integrator(self.log, distributed=True)

        # setting up optimizer and loss
        if for_training:
            self.enter_train()
            parameter_groups = get_parameter_groups(self.network, cfg, print_log=(local_rank == 0))
            if bool(cfg.get('require_8bit_adamw', False)) and not _BNB_AVAILABLE:
                raise RuntimeError(
                    'This configuration requires bitsandbytes AdamW8bit. '
                    'Install bitsandbytes or set require_8bit_adamw=false.'
                )
            # Prefer 8-bit AdamW when bitsandbytes is available to reduce optimizer memory.
            if _BNB_AVAILABLE:
                self.optimizer = bnb.optim.AdamW8bit(parameter_groups,
                                                     lr=cfg['learning_rate'],
                                                     weight_decay=cfg['weight_decay'],
                                                     betas=[0.9, 0.95],
                                                     eps=1e-6 if self.use_amp else 1e-8)
            else:
                self.optimizer = optim.AdamW(parameter_groups,
                                             lr=cfg['learning_rate'],
                                             weight_decay=cfg['weight_decay'],
                                             betas=[0.9, 0.95],
                                             eps=1e-6 if self.use_amp else 1e-8,
                                             fused=True)
            if self.enable_grad_scaler:
                self.scaler = torch.amp.GradScaler(init_scale=2048)
            self.clip_grad_norm = cfg['clip_grad_norm']

            # linearly warmup learning rate
            linear_warmup_steps = cfg['linear_warmup_steps']

            def warmup(currrent_step: int):
                return (currrent_step + 1) / (linear_warmup_steps + 1)

            warmup_scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=warmup)

            # setting up learning rate scheduler
            if cfg['lr_schedule'] == 'constant':
                next_scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda _: 1)
            elif cfg['lr_schedule'] == 'poly':
                total_num_iter = cfg.get('iterations', cfg['num_iterations'])
                next_scheduler = optim.lr_scheduler.LambdaLR(self.optimizer,
                                                             lr_lambda=lambda x:
                                                             max(0.0, 1 - (x / total_num_iter))**0.9)
            elif cfg['lr_schedule'] == 'step':
                next_scheduler = optim.lr_scheduler.MultiStepLR(self.optimizer,
                                                                cfg['lr_schedule_steps'],
                                                                cfg['lr_schedule_gamma'])
            else:
                raise NotImplementedError

            self.scheduler = optim.lr_scheduler.SequentialLR(self.optimizer,
                                                             [warmup_scheduler, next_scheduler],
                                                             [linear_warmup_steps])

            # Logging info
            self.log_text_interval = cfg['log_text_interval']
            self.log_extra_interval = cfg['log_extra_interval']
            self.save_weights_interval = cfg['save_weights_interval']
            self.save_checkpoint_interval = cfg['save_checkpoint_interval']
            self.save_copy_iterations = cfg['save_copy_iterations']
            self.num_iterations = cfg['num_iterations']
            if cfg['debug']:
                self.log_text_interval = self.log_extra_interval = 1

            # update() is called when we log metrics, within the logger
            self.log.batch_timer = TimeEstimator(self.num_iterations, self.log_text_interval)
            # update() is called every iteration, in this script
            self.log.data_timer = PartialTimeEstimator(self.num_iterations, 1, ema_alpha=0.9)
        else:
            self.enter_val()

    def _apply_collision_timing_override(
        self,
        collision_f: Optional[torch.Tensor],
        event_onset: Optional[torch.Tensor],
        event_mask: Optional[torch.Tensor],
        target_loud_db_norm: Optional[torch.Tensor],
        primary_event_mask: Optional[torch.Tensor],
        primary_target_loud_db_norm: Optional[torch.Tensor],
    ) -> tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        if not self.ablate_collision_timing:
            return (
                collision_f,
                event_onset,
                event_mask,
                target_loud_db_norm,
                primary_event_mask,
                primary_target_loud_db_norm,
            )

        if collision_f is not None:
            collision_f = collision_f.clone()
            if collision_f.shape[-1] > 0:
                collision_f[..., 0] *= self.collision_timing_scale
            if self.globalize_collision_height and collision_f.shape[-1] > 1:
                height = collision_f[..., 1].amax(dim=1, keepdim=True)
                collision_f[..., 1] = height.expand_as(collision_f[..., 1])

        if self.ablate_collision_loss_timing:
            if event_onset is not None:
                event_onset = torch.zeros_like(event_onset)
            if event_mask is not None:
                event_mask = torch.zeros_like(event_mask)
            if target_loud_db_norm is not None:
                target_loud_db_norm = torch.zeros_like(target_loud_db_norm)
            if primary_event_mask is not None:
                primary_event_mask = torch.zeros_like(primary_event_mask)
            if primary_target_loud_db_norm is not None:
                primary_target_loud_db_norm = torch.zeros_like(primary_target_loud_db_norm)

        return (
            collision_f,
            event_onset,
            event_mask,
            target_loud_db_norm,
            primary_event_mask,
            primary_target_loud_db_norm,
        )

    def _compute_collision_loss(
        self,
        pred_v: torch.Tensor,
        x0: torch.Tensor,
        x1: torch.Tensor,
        xt: torch.Tensor,
        t: torch.Tensor,
        onset_logits: torch.Tensor,
        loudness_pred: torch.Tensor,
        event_onset: torch.Tensor,
        event_mask: torch.Tensor,
        target_loud_db_norm: torch.Tensor,
        impact_score: torch.Tensor,
        primary_event_mask: torch.Tensor,
        primary_target_loud_db_norm: torch.Tensor,
        primary_impact_score: torch.Tensor,
        collision_f: torch.Tensor | None = None,
        latent_hidden: torch.Tensor | None = None,
        loudness_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        # Event-weighted flow-matching loss keeps the base objective active
        # while emphasizing impact regions.
        fm_token = self.fm.token_loss(pred_v, x0, x1)  # [B, N]
        w = (1.0
             + self.lambda_onset * event_onset.squeeze(-1)
             + self.lambda_event * event_mask.squeeze(-1))
        loss_fm = (fm_token * w).sum() / w.sum().clamp_min(1.0)

        from mmaudio.model.losses_collision import (
            focal_bce_onset, huber_loudness,
            pairwise_rank_loudness, latent_amplitude_loss, silence_penalty,
            event_latent_amplitude_loss, event_latent_amplitude_db_calibration_loss,
            height_rank_latent_amplitude_loss)
        loss_onset = focal_bce_onset(onset_logits, event_onset)
        loss_loud = huber_loudness(
            loudness_pred,
            primary_target_loud_db_norm,
            primary_event_mask,
        )
        loss_rank = pairwise_rank_loudness(
            loudness_pred,
            primary_impact_score,
            primary_event_mask,
        )
        if latent_hidden is not None and loudness_target is not None:
            loss_latent_amp = latent_amplitude_loss(
                latent_hidden,
                loudness_target,
                primary_event_mask,
            )
        else:
            loss_latent_amp = loss_fm.detach() * 0.0
        if (self.loss_weight_event_amp > 0.0
                or self.loss_weight_event_amp_db > 0.0
                or self.loss_weight_height_rank > 0.0):
            t_view = t[:, None, None].to(dtype=pred_v.dtype)
            clean_coef = 1.0 - (1.0 - self.fm.min_sigma) * t_view
            x1_pred = (1.0 - self.fm.min_sigma) * xt + clean_coef * pred_v
            pred_latent = self.network.module.unnormalize(x1_pred.clone()).float()
            target_latent = self.network.module.unnormalize(x1.clone()).float().detach()
            amp_mask = primary_event_mask
            loss_event_amp = event_latent_amplitude_loss(
                pred_latent,
                target_latent,
                amp_mask,
            )
            if collision_f is not None and collision_f.shape[-1] > 1:
                height_score = collision_f[:, :, 1].amax(dim=1)
            else:
                height_score = primary_impact_score.view(-1)
            if self._loss_vae is not None:
                from mmaudio.model.losses_collision import (
                    event_mel_db_calibration_loss,
                    height_rank_mel_db_loss,
                )
                vae_dtype = next(self._loss_vae.parameters()).dtype
                with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=torch.bfloat16):
                    pred_mel = self._loss_vae.vae.decode(
                        pred_latent.transpose(1, 2).to(dtype=vae_dtype)
                    )
                    with torch.no_grad():
                        target_mel = self._loss_vae.vae.decode(
                            target_latent.transpose(1, 2).to(dtype=vae_dtype)
                        )
                snr_w = t.view(-1).float().clamp(0.0, 1.0)
                loss_event_amp_db = event_mel_db_calibration_loss(
                    pred_mel,
                    target_mel,
                    amp_mask,
                    sample_weight=snr_w,
                    delta_db=self.event_amp_db_delta,
                    floor_margin_db=self.event_amp_db_floor_margin,
                    floor_weight=self.event_amp_db_floor_weight,
                )
                loss_height_rank = height_rank_mel_db_loss(
                    pred_mel,
                    amp_mask,
                    height_score,
                    sample_weight=snr_w,
                    margin_db=self.mel_height_rank_margin_db,
                )
            else:
                loss_event_amp_db = event_latent_amplitude_db_calibration_loss(
                    pred_latent,
                    target_latent,
                    amp_mask,
                    height_score=height_score,
                    delta_db=self.event_amp_db_delta,
                    floor_margin_db=self.event_amp_db_floor_margin,
                    floor_weight=self.event_amp_db_floor_weight,
                    target_offset_low_db=self.event_amp_db_target_offset_low,
                    target_offset_high_db=self.event_amp_db_target_offset_high,
                    target_offset_curve=self.event_amp_db_target_offset_curve,
                )
                loss_height_rank = height_rank_latent_amplitude_loss(
                    pred_latent,
                    amp_mask,
                    height_score,
                )
        else:
            loss_event_amp = loss_fm.detach() * 0.0
            loss_event_amp_db = loss_fm.detach() * 0.0
            loss_height_rank = loss_fm.detach() * 0.0
        loss_sil = silence_penalty(onset_logits, event_mask)

        mean_loss = (loss_fm
                     + self.loss_weight_onset * loss_onset
                     + self.loss_weight_loud * loss_loud
                     + self.loss_weight_rank * loss_rank
                     + self.loss_weight_latent_amp * loss_latent_amp
                     + self.loss_weight_event_amp * loss_event_amp
                     + self.loss_weight_event_amp_db * loss_event_amp_db
                     + self.loss_weight_height_rank * loss_height_rank
                     + self.loss_weight_silence * loss_sil)
        loss_terms = {
            'loss_fm': loss_fm.detach(),
            'loss_onset': loss_onset.detach(),
            'loss_loud': loss_loud.detach(),
            'loss_rank': loss_rank.detach(),
            'loss_latent_amp': loss_latent_amp.detach(),
            'loss_event_amp': loss_event_amp.detach(),
            'loss_event_amp_db': loss_event_amp_db.detach(),
            'loss_height_rank': loss_height_rank.detach(),
            'loss_sil': loss_sil.detach(),
        }
        return fm_token, mean_loss, loss_terms

    def train_fn(
        self,
        clip_f: torch.Tensor,
        sync_f: torch.Tensor,
        text_f: torch.Tensor,
        a_mean: torch.Tensor,
        a_std: torch.Tensor,
        collision_f=None,
        event_onset=None,
        event_mask=None,
        event_env=None,
        target_loud_db_norm=None,
        impact_score=None,
        primary_event_mask=None,
        primary_target_loud_db_norm=None,
        primary_impact_score=None,
        loudness_target=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        a_randn = torch.empty_like(a_mean).normal_(generator=self.rng)
        x1 = a_mean + a_std * a_randn
        bs = x1.shape[0]  # batch_size * seq_len * num_channels

        # normalize the latents
        x1 = self.network.module.normalize(x1)

        t = log_normal_sample(x1,
                              generator=self.rng,
                              m=self.log_normal_sampling_mean,
                              s=self.log_normal_sampling_scale)
        x0, x1, xt, (clip_f, sync_f, text_f) = self.fm.get_x0_xt_c(x1,
                                                                   t,
                                                                   Cs=[clip_f, sync_f, text_f],
                                                                   generator=self.rng)

        # classifier-free training
        samples = torch.rand(bs, device=x1.device, generator=self.rng)
        null_video = (samples < self.null_video_probability)
        clip_f[null_video] = self.network.module.empty_clip_feat
        sync_f[null_video] = self.network.module.empty_sync_feat

        samples = torch.rand(bs, device=x1.device, generator=self.rng)
        null_text = (samples < self.null_condition_probability)
        text_f[null_text] = self.network.module.empty_string_feat

        use_collision = (self.use_collision and collision_f is not None)
        if use_collision and loudness_target is not None:
            samples = torch.rand(bs, device=x1.device, generator=self.rng)
            null_loudness = (samples < self.null_condition_probability)
            loudness_target = loudness_target.clone()
            loudness_target[null_loudness] = self.network.module.empty_loudness_feat

        if use_collision:
            output = self.network(xt, clip_f, sync_f, text_f, t,
                                  collision_f=collision_f, return_aux=True,
                                  loudness_target=loudness_target)
            pred_v = output['flow']
            onset_logits = output['onset_logits']
            loudness_pred = output['loudness']
            latent_hidden = output.get('latent_hidden')
            loss, mean_loss, loss_terms = self._compute_collision_loss(
                pred_v, x0, x1, xt, t, onset_logits, loudness_pred, event_onset,
                event_mask, target_loud_db_norm, impact_score,
                primary_event_mask, primary_target_loud_db_norm,
                primary_impact_score,
                collision_f=collision_f,
                latent_hidden=latent_hidden,
                loudness_target=loudness_target)
        else:
            loss_terms = {}
            pred_v = self.network(xt, clip_f, sync_f, text_f, t)
            loss = self.fm.loss(pred_v, x0, x1)
            mean_loss = loss.mean()
        return x1, loss, mean_loss, t, loss_terms

    def val_fn(
        self,
        clip_f: torch.Tensor,
        sync_f: torch.Tensor,
        text_f: torch.Tensor,
        x1: torch.Tensor,
        collision_f=None,
        event_onset=None,
        event_mask=None,
        target_loud_db_norm=None,
        impact_score=None,
        primary_event_mask=None,
        primary_target_loud_db_norm=None,
        primary_impact_score=None,
        loudness_target=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        # normalize the latents
        x1 = self.network.module.normalize(x1)
        bs = x1.shape[0]
        t = log_normal_sample(x1,
                              generator=self.rng,
                              m=self.log_normal_sampling_mean,
                              s=self.log_normal_sampling_scale)
        x0, x1, xt, (clip_f, sync_f, text_f) = self.fm.get_x0_xt_c(x1,
                                                                   t,
                                                                   Cs=[clip_f, sync_f, text_f],
                                                                   generator=self.rng)

        # classifier-free training
        samples = torch.rand(bs, device=x1.device, generator=self.rng)
        # null mask is for when a video is provided but we decided to ignore it
        null_video = (samples < self.null_condition_probability)
        # complete mask is for when a video is not provided or we decided to ignore it
        clip_f[null_video] = self.network.module.empty_clip_feat
        sync_f[null_video] = self.network.module.empty_sync_feat

        samples = torch.rand(bs, device=x1.device, generator=self.rng)
        null_text = (samples < self.null_condition_probability)
        text_f[null_text] = self.network.module.empty_string_feat

        use_collision = (self.use_collision and collision_f is not None)
        if use_collision and loudness_target is not None:
            samples = torch.rand(bs, device=x1.device, generator=self.rng)
            null_loudness = (samples < self.null_condition_probability)
            loudness_target = loudness_target.clone()
            loudness_target[null_loudness] = self.network.module.empty_loudness_feat

        if use_collision:
            output = self.network(xt, clip_f, sync_f, text_f, t,
                                  collision_f=collision_f, return_aux=True,
                                  loudness_target=loudness_target)
            pred_v = output['flow']
            loss, mean_loss, loss_terms = self._compute_collision_loss(
                pred_v, x0, x1, xt, t, output['onset_logits'], output['loudness'],
                event_onset, event_mask, target_loud_db_norm, impact_score,
                primary_event_mask, primary_target_loud_db_norm,
                primary_impact_score,
                collision_f=collision_f,
                latent_hidden=output.get('latent_hidden'),
                loudness_target=loudness_target)
        else:
            loss_terms = {}
            pred_v = self.network(xt, clip_f, sync_f, text_f, t)
            loss = self.fm.loss(pred_v, x0, x1)
            mean_loss = loss.mean()
        return loss, mean_loss, t, loss_terms

    def train_pass(self, data, it: int = 0):

        if not self.for_training:
            raise ValueError('train_pass() should not be called when not training.')

        self.enter_train()
        with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=torch.bfloat16):
            clip_f = data['clip_features'].cuda(non_blocking=True)
            sync_f = data['sync_features'].cuda(non_blocking=True)
            text_f = data['text_features'].cuda(non_blocking=True)
            video_exist = data['video_exist'].cuda(non_blocking=True)
            text_exist = data['text_exist'].cuda(non_blocking=True)
            a_mean = data['a_mean'].cuda(non_blocking=True)
            a_std = data['a_std'].cuda(non_blocking=True)

            # these masks are for non-existent data; masking for CFG training is in train_fn
            clip_f[~video_exist] = self.network.module.empty_clip_feat
            sync_f[~video_exist] = self.network.module.empty_sync_feat
            text_f[~text_exist] = self.network.module.empty_string_feat

            self.log.data_timer.end()
            do_extra_log = (self.log_extra_interval > 0 and it != 0
                            and it % self.log_extra_interval == 0)
            if do_extra_log:
                unmasked_clip_f = clip_f.clone()
                unmasked_sync_f = sync_f.clone()
                unmasked_text_f = text_f.clone()

            # collision conditioning
            collision_f = event_onset = event_mask = event_env = None
            target_loud_db_norm = impact_score = None
            primary_event_mask = primary_target_loud_db_norm = primary_impact_score = None
            loudness_target = None
            if self.use_collision and 'collision_f' in data:
                collision_f = data['collision_f'].cuda(non_blocking=True)
                event_onset = data['event_onset'].cuda(non_blocking=True)
                event_mask = data['event_mask'].cuda(non_blocking=True)
                event_env = data['event_env'].cuda(non_blocking=True)
                target_loud_db_norm = data['target_loud_db_norm'].cuda(non_blocking=True)
                impact_score = data['impact_score'].cuda(non_blocking=True)
                primary_event_mask = data['primary_event_mask'].cuda(non_blocking=True)
                primary_target_loud_db_norm = data['primary_target_loud_db_norm'].cuda(non_blocking=True)
                primary_impact_score = data['primary_impact_score'].cuda(non_blocking=True)
                if self.use_loudness_condition:
                    loudness_target = data['loudness_target_scalar'].cuda(non_blocking=True)
            else:
                loudness_target = None

            (collision_f, event_onset, event_mask, target_loud_db_norm,
             primary_event_mask, primary_target_loud_db_norm) = self._apply_collision_timing_override(
                collision_f,
                event_onset,
                event_mask,
                target_loud_db_norm,
                primary_event_mask,
                primary_target_loud_db_norm,
            )

            x1, loss, mean_loss, t, loss_terms = self.train_fn(clip_f, sync_f, text_f, a_mean, a_std,
                                                    collision_f=collision_f,
                                                    event_onset=event_onset,
                                                    event_mask=event_mask,
                                                    event_env=event_env,
                                                    target_loud_db_norm=target_loud_db_norm,
                                                    impact_score=impact_score,
                                                    primary_event_mask=primary_event_mask,
                                                    primary_target_loud_db_norm=primary_target_loud_db_norm,
                                                    primary_impact_score=primary_impact_score,
                                                    loudness_target=loudness_target)

            log_dict = {'loss': mean_loss}
            log_dict.update(loss_terms)
            self.train_integrator.add_dict(log_dict)

        if it % self.log_text_interval == 0 and it != 0:
            self.train_integrator.add_scalar('lr', self.scheduler.get_last_lr()[0])
            self.train_integrator.add_binned_tensor('binned_loss', loss, t)
            self.train_integrator.finalize('train', it)
            self.train_integrator.reset_except_hooks()

        # Backward pass
        self.optimizer.zero_grad(set_to_none=True)
        if self.enable_grad_scaler:
            self.scaler.scale(mean_loss).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(),
                                                       self.clip_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            mean_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(),
                                                       self.clip_grad_norm)
            self.optimizer.step()

        if self.ema is not None and it >= self.ema_start:
            # EMA weights live on CPU; allow_different_devices enables GPU->CPU updates.
            self.ema.update()
        self.scheduler.step()
        self.integrator.add_scalar('grad_norm', grad_norm)

        self.enter_val()
        with torch.amp.autocast('cuda', enabled=self.use_amp,
                                dtype=torch.bfloat16), torch.inference_mode():
            try:
                if do_extra_log:
                    # save GT audio
                    self._ensure_features_loaded()
                    # unnormalize the latents
                    x1 = self.network.module.unnormalize(x1[0:1])
                    mel = self.features.decode(x1)
                    audio = self.features.vocode(mel).cpu()[0]  # 1 * num_samples
                    self.log.log_spectrogram('train', f'spec-gt-r{local_rank}', mel.cpu()[0], it)
                    self.log.log_audio('train',
                                       f'audio-gt-r{local_rank}',
                                       audio,
                                       it,
                                       sample_rate=self.sample_rate)

                    # save audio from sampling
                    x0 = torch.empty_like(x1[0:1]).normal_(generator=self.rng)
                    clip_f = unmasked_clip_f[0:1]
                    sync_f = unmasked_sync_f[0:1]
                    text_f = unmasked_text_f[0:1]
                    sample_collision_f = collision_f[0:1] if collision_f is not None else None
                    sample_loudness = loudness_target[0:1] if loudness_target is not None else None
                    empty_loudness = self.network.module.empty_loudness_feat.expand(1) if loudness_target is not None else None
                    conditions = self.network.module.preprocess_conditions(
                        clip_f, sync_f, text_f, collision_f=sample_collision_f)
                    empty_conditions = self.network.module.get_empty_conditions(
                        x0.shape[0], collision_f=sample_collision_f)
                    cfg_ode_wrapper = lambda t, x: self.network.module.ode_wrapper(
                        t, x, conditions, empty_conditions, self.cfg_strength,
                        loudness_target=sample_loudness, empty_loudness=empty_loudness)
                    x1_hat = self.fm.to_data(cfg_ode_wrapper, x0)
                    x1_hat = self.network.module.unnormalize(x1_hat)
                    mel = self.features.decode(x1_hat)
                    audio = self.features.vocode(mel).cpu()[0]
                    self.log.log_spectrogram('train', f'spec-r{local_rank}', mel.cpu()[0], it)
                    self.log.log_audio('train',
                                       f'audio-r{local_rank}',
                                       audio,
                                       it,
                                       sample_rate=self.sample_rate)
            except Exception as e:
                self.log.warning(f'Error in extra logging: {e}')
                if self.cfg.debug:
                    raise

        # Save network weights and checkpoint if needed
        save_copy = it in self.save_copy_iterations

        if (it % self.save_weights_interval == 0 and it != 0) or save_copy:
            self.save_weights(it, save_copy=save_copy)

        if it % self.save_checkpoint_interval == 0 and it != 0:
            self.save_checkpoint(it, save_copy=save_copy)

        self.log.data_timer.start()

    @torch.inference_mode()
    def validation_pass(self, data, it: int = 0):
        self.enter_val()
        with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=torch.bfloat16):
            clip_f = data['clip_features'].cuda(non_blocking=True)
            sync_f = data['sync_features'].cuda(non_blocking=True)
            text_f = data['text_features'].cuda(non_blocking=True)
            video_exist = data['video_exist'].cuda(non_blocking=True)
            text_exist = data['text_exist'].cuda(non_blocking=True)
            a_mean = data['a_mean'].cuda(non_blocking=True)
            a_std = data['a_std'].cuda(non_blocking=True)

            clip_f[~video_exist] = self.network.module.empty_clip_feat
            sync_f[~video_exist] = self.network.module.empty_sync_feat
            text_f[~text_exist] = self.network.module.empty_string_feat
            a_randn = torch.empty_like(a_mean).normal_(generator=self.rng)
            x1 = a_mean + a_std * a_randn

            collision_f = event_onset = event_mask = None
            target_loud_db_norm = impact_score = None
            primary_event_mask = primary_target_loud_db_norm = primary_impact_score = None
            loudness_target = None
            if self.use_collision and 'collision_f' in data:
                collision_f = data['collision_f'].cuda(non_blocking=True)
                event_onset = data['event_onset'].cuda(non_blocking=True)
                event_mask = data['event_mask'].cuda(non_blocking=True)
                target_loud_db_norm = data['target_loud_db_norm'].cuda(non_blocking=True)
                impact_score = data['impact_score'].cuda(non_blocking=True)
                primary_event_mask = data['primary_event_mask'].cuda(non_blocking=True)
                primary_target_loud_db_norm = data['primary_target_loud_db_norm'].cuda(non_blocking=True)
                primary_impact_score = data['primary_impact_score'].cuda(non_blocking=True)
                if self.use_loudness_condition:
                    loudness_target = data['loudness_target_scalar'].cuda(non_blocking=True)
            else:
                loudness_target = None

            (collision_f, event_onset, event_mask, target_loud_db_norm,
             primary_event_mask, primary_target_loud_db_norm) = self._apply_collision_timing_override(
                collision_f,
                event_onset,
                event_mask,
                target_loud_db_norm,
                primary_event_mask,
                primary_target_loud_db_norm,
            )

            self.log.data_timer.end()
            loss, mean_loss, t, loss_terms = self.val_fn(clip_f.clone(), sync_f.clone(), text_f.clone(), x1,
                                             collision_f=collision_f,
                                             event_onset=event_onset,
                                             event_mask=event_mask,
                                             target_loud_db_norm=target_loud_db_norm,
                                             impact_score=impact_score,
                                             primary_event_mask=primary_event_mask,
                                             primary_target_loud_db_norm=primary_target_loud_db_norm,
                                             primary_impact_score=primary_impact_score,
                                             loudness_target=loudness_target)

            self.val_integrator.add_binned_tensor('binned_loss', loss, t)
            log_dict = {'loss': mean_loss}
            log_dict.update(loss_terms)
            self.val_integrator.add_dict(log_dict)

        self.log.data_timer.start()

    @staticmethod
    def _resolve_ext_weight(configured_path: str) -> str:
        p = Path(configured_path)
        if p.exists():
            return str(p)
        name = p.name
        for fallback_dir in (Path('./weights'), Path('./ext_weights')):
            cand = fallback_dir / name
            if cand.exists():
                return str(cand)
        return configured_path

    @torch.inference_mode()
    def _ensure_features_loaded(self):
        """Lazily load FeaturesUtils only when inference_pass is called."""
        if self.features is not None:
            return
        cfg = self._features_cfg
        mode = self._features_mode
        if mode != '44k':
            raise ValueError(f'Only 44k mode is supported in ReCAudio (got mode={mode!r})')
        self.features = FeaturesUtils(
            tod_vae_ckpt=self._resolve_ext_weight(cfg['vae_44k_ckpt']),
            synchformer_ckpt=self._resolve_ext_weight(cfg['synchformer_ckpt']),
            enable_conditions=True,
            mode=mode,
            need_vae_encoder=False,
        )
        self.features = self.features.cuda().eval()

    def inference_pass(self,
                       data,
                       it: int,
                       data_cfg: DictConfig,
                       *,
                       save_eval: bool = True) -> Path:
        self._ensure_features_loaded()
        self.enter_val()
        with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=torch.bfloat16):
            clip_f = data['clip_features'].cuda(non_blocking=True)
            sync_f = data['sync_features'].cuda(non_blocking=True)
            text_f = data['text_features'].cuda(non_blocking=True)
            video_exist = data['video_exist'].cuda(non_blocking=True)
            text_exist = data['text_exist'].cuda(non_blocking=True)
            a_mean = data['a_mean'].cuda(non_blocking=True)  # for the shape only

            clip_f[~video_exist] = self.network.module.empty_clip_feat
            sync_f[~video_exist] = self.network.module.empty_sync_feat
            text_f[~text_exist] = self.network.module.empty_string_feat

            # sample
            x0 = torch.empty_like(a_mean).normal_(generator=self.rng)
            collision_f = None
            loudness_target = None
            empty_loudness = None
            if self.use_collision and 'collision_f' in data:
                collision_f = data['collision_f'].cuda(non_blocking=True)
                if self.use_loudness_condition and 'loudness_target_scalar' in data:
                    loudness_target = data['loudness_target_scalar'].cuda(non_blocking=True)
                    empty_loudness = self.network.module.empty_loudness_feat.expand(loudness_target.shape[0])
            conditions = self.network.module.preprocess_conditions(clip_f, sync_f, text_f,
                                                                   collision_f=collision_f)
            empty_conditions = self.network.module.get_empty_conditions(x0.shape[0],
                                                                        collision_f=collision_f)
            cfg_ode_wrapper = lambda t, x: self.network.module.ode_wrapper(
                t, x, conditions, empty_conditions, self.cfg_strength,
                loudness_target=loudness_target, empty_loudness=empty_loudness)
            x1_hat = self.fm.to_data(cfg_ode_wrapper, x0)
            x1_hat = self.network.module.unnormalize(x1_hat)
            mel = self.features.decode(x1_hat)
            audio = self.features.vocode(mel).cpu()
            for i in range(audio.shape[0]):
                video_id = data['id'][i]
                if (not self.for_training) and i == 0:
                    # save very few videos
                    self.test_video_joiner.join(video_id, f'{video_id}', audio[i].transpose(0, 1))

                if data_cfg.output_subdir is not None:
                    # validation
                    if save_eval:
                        iter_naming = f'{it:09d}'
                    else:
                        iter_naming = 'val-cache'
                    audio_dir = self.log.log_audio(iter_naming,
                                                   f'{video_id}',
                                                   audio[i],
                                                   it=None,
                                                   sample_rate=self.sample_rate,
                                                   subdir=Path(data_cfg.output_subdir))
                    if save_eval and i == 0:
                        self.val_video_joiner.join(video_id, f'{iter_naming}-{video_id}',
                                                   audio[i].transpose(0, 1))
                else:
                    # full test set, usually
                    audio_dir = self.log.log_audio(f'{data_cfg.tag}-sampled',
                                                   f'{video_id}',
                                                   audio[i],
                                                   it=None,
                                                   sample_rate=self.sample_rate)

        return Path(audio_dir)

    @torch.inference_mode()
    def eval(self, audio_dir: Path, it: int, data_cfg: DictConfig) -> dict[str, float]:
        with torch.amp.autocast('cuda', enabled=False):
            if local_rank == 0:
                if not _AV_BENCH_AVAILABLE:
                    self.log.warning('av_bench not available, skipping evaluation metrics')
                    return {}
                extract(audio_path=audio_dir,
                        output_path=audio_dir / 'cache',
                        device='cuda',
                        batch_size=32,
                        audio_length=8)
                output_metrics = evaluate(gt_audio_cache=Path(data_cfg.gt_cache),
                                          pred_audio_cache=audio_dir / 'cache')
                for k, v in output_metrics.items():
                    # pad k to 10 characters
                    # pad v to 10 decimal places
                    self.log.log_scalar(f'{data_cfg.tag}/{k}', v, it)
                    self.log.info(f'{data_cfg.tag}/{k:<10}: {v:.10f}')
            else:
                output_metrics = None

        return output_metrics

    def save_weights(self, it, save_copy=False):
        if local_rank != 0:
            return

        os.makedirs(self.run_path, exist_ok=True)
        if save_copy:
            model_path = self.run_path / f'{self.exp_id}_{it}.pth'
            self._atomic_torch_save(self.network.module.state_dict(), model_path,
                                    f'Network weights saved to {model_path}.')

        model_path = self.run_path / f'{self.exp_id}_last.pth'
        shadow_path = model_path.with_name(model_path.name.replace('last', 'shadow'))
        self._atomic_torch_save(self.network.module.state_dict(),
                                model_path,
                                f'Network weights saved to {model_path}.',
                                shadow_path=shadow_path,
                                shadow_log=f'Network weights shadowed to {shadow_path}.')

    def save_checkpoint(self, it, save_copy=False):
        if local_rank != 0:
            return

        checkpoint = {
            'it': it,
            'weights': self.network.module.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'ema': self.ema.state_dict() if self.ema is not None else None,
        }

        os.makedirs(self.run_path, exist_ok=True)
        if save_copy:
            model_path = self.run_path / f'{self.exp_id}_ckpt_{it}.pth'
            self._atomic_torch_save(checkpoint, model_path, f'Checkpoint saved to {model_path}.')

        model_path = self.run_path / f'{self.exp_id}_ckpt_last.pth'
        shadow_path = model_path.with_name(model_path.name.replace('last', 'shadow'))
        self._atomic_torch_save(checkpoint,
                                model_path,
                                f'Checkpoint saved to {model_path}.',
                                shadow_path=shadow_path,
                                shadow_log=f'Checkpoint shadowed to {shadow_path}.')

    def _atomic_torch_save(self, obj, path, success_log, shadow_path=None, shadow_log=None):
        tmp_path = path.with_name(f'.{path.name}.tmp')
        try:
            torch.save(obj, tmp_path)
            if shadow_path is not None and path.exists():
                path.replace(shadow_path)
                if shadow_log is not None:
                    self.log.info(shadow_log)
            tmp_path.replace(path)
            self.log.info(success_log)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def _get_latest_valid_path(self, latest_path):
        candidates = [latest_path]
        shadow_path = latest_path.with_name(latest_path.name.replace('last', 'shadow'))
        if shadow_path != latest_path:
            candidates.append(shadow_path)

        for path in candidates:
            if not path.exists():
                continue
            try:
                torch.load(path, map_location='cpu', weights_only=True)
                if path != latest_path:
                    self.log.warning(f'Using fallback file {path} because {latest_path} is unavailable.')
                return path
            except Exception as e:
                self.log.warning(f'Skipping unreadable file {path}: {e}')

        return None

    def get_latest_checkpoint_path(self):
        ckpt_path = self.run_path / f'{self.exp_id}_ckpt_last.pth'
        latest_valid = self._get_latest_valid_path(ckpt_path)
        if latest_valid is None:
            info_if_rank_zero(self.log, f'No valid checkpoint found for {ckpt_path}.')
            return None
        return latest_valid

    def get_latest_weight_path(self):
        weight_path = self.run_path / f'{self.exp_id}_last.pth'
        latest_valid = self._get_latest_valid_path(weight_path)
        if latest_valid is None:
            self.log.info(f'No valid weight found for {weight_path}.')
            return None
        return latest_valid

    def get_final_ema_weight_path(self):
        weight_path = self.run_path / f'{self.exp_id}_ema_final.pth'
        if not weight_path.exists():
            self.log.info(f'No weight found at {weight_path}.')
            return None
        return weight_path

    def load_checkpoint(self, path):
        # This method loads everything and should be used to resume training
        map_location = 'cuda:%d' % local_rank
        checkpoint = torch.load(path, map_location={'cuda:0': map_location}, weights_only=True)

        it = checkpoint['it']
        weights = checkpoint['weights']
        optimizer = checkpoint['optimizer']
        scheduler = checkpoint['scheduler']
        if self.ema is not None:
            self.ema.load_state_dict(checkpoint['ema'])
            self.log.info(f'EMA states loaded from step {self.ema.step}')

        map_location = 'cuda:%d' % local_rank
        self.network.module.load_state_dict(weights)
        self.optimizer.load_state_dict(optimizer)
        self.scheduler.load_state_dict(scheduler)

        self.log.info(f'Global iteration {it} loaded.')
        self.log.info('Network weights, optimizer states, and scheduler states loaded.')

        return it

    def load_weights_in_memory(self, src_dict):
        self.network.module.load_weights(src_dict)
        self.log.info('Network weights loaded from memory.')

    def load_weights(self, path):
        # This method loads only the network weights and should be used to load a pretrained model
        map_location = 'cuda:%d' % local_rank
        src_dict = torch.load(path, map_location={'cuda:0': map_location}, weights_only=True)

        self.log.info(f'Importing network weights from {path}...')
        self.load_weights_in_memory(src_dict)

    def weights(self):
        return self.network.module.state_dict()

    def enter_train(self):
        self.integrator = self.train_integrator
        self.network.train()
        return self

    def enter_val(self):
        self.network.eval()
        return self
