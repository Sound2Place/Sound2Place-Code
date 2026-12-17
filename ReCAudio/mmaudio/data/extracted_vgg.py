import logging
from pathlib import Path
from typing import Optional, Union

import pandas as pd
import torch
from tensordict import TensorDict
from torch.utils.data.dataset import Dataset

from mmaudio.utils.dist_utils import local_rank

log = logging.getLogger()

# Maximum number of collision events stored per sample in memmap
MAX_COLLISION_EVENTS = 16
# Per-event fields: [start_t, end_t, peak_force, impulse, contact_vel, rms_peak, rms_norm]
COLLISION_EVENT_DIM = 7


class ExtractedVGG(Dataset):

    def __init__(
        self,
        tsv_path: Union[str, Path],
        *,
        premade_mmap_dir: Union[str, Path],
        data_dim: dict[str, int],
        use_collision: bool = False,
        collision_dim: int = 6,
    ):
        super().__init__()

        self.data_dim = data_dim
        self.use_collision = use_collision
        self.collision_dim = collision_dim
        self.df_list = pd.read_csv(tsv_path, sep='\t').to_dict('records')
        self.ids = [d['id'] for d in self.df_list]

        log.info(f'Loading precomputed mmap from {premade_mmap_dir}')
        # load precomputed memory mapped tensors
        premade_mmap_dir = Path(premade_mmap_dir)
        td = TensorDict.load_memmap(premade_mmap_dir)
        log.info(f'Loaded precomputed mmap from {premade_mmap_dir}')
        self.mean = td['mean']
        self.std = td['std']
        self.clip_features = td['clip_features']
        self.sync_features = td['sync_features']
        self.text_features = td['text_features']

        # Load optional collision parameters
        # Legacy format: collision_params [N, 7] (single-event)
        # Multi-event format: collision_events [N, MAX_EVENTS, 5]
        #   + collision_global [N, 3] = [drop_height_mm, effective_mass, num_events]
        self.collision_params: Optional[torch.Tensor] = None
        self.collision_events_mmap: Optional[torch.Tensor] = None
        self.collision_global: Optional[torch.Tensor] = None

        if use_collision:
            # Prefer multi-event format
            if 'collision_events' in td.keys() and 'collision_global' in td.keys():
                self.collision_events_mmap = td['collision_events']
                self.collision_global = td['collision_global']
                if local_rank == 0:
                    log.info(f'Loaded multi-event collision data: '
                             f'events={self.collision_events_mmap.shape}, '
                             f'global={self.collision_global.shape}.')
            elif 'collision_params' in td.keys():
                # Fallback to single-event
                self.collision_params = td['collision_params']
                if local_rank == 0:
                    log.info(f'Loaded single-event collision_params: '
                             f'{self.collision_params.shape}.')
            else:
                if local_rank == 0:
                    log.warning(
                        'use_collision=True but no collision data found in mmap. '
                        'Collision tensors will be zeros.')

        if local_rank == 0:
            log.info(f'Loaded {len(self)} samples.')
            log.info(f'Loaded mean: {self.mean.shape}.')
            log.info(f'Loaded std: {self.std.shape}.')
            log.info(f'Loaded clip_features: {self.clip_features.shape}.')
            log.info(f'Loaded sync_features: {self.sync_features.shape}.')
            log.info(f'Loaded text_features: {self.text_features.shape}.')

        assert self.mean.shape[1] == self.data_dim['latent_seq_len'], \
            f'{self.mean.shape[1]} != {self.data_dim["latent_seq_len"]}'
        assert self.std.shape[1] == self.data_dim['latent_seq_len'], \
            f'{self.std.shape[1]} != {self.data_dim["latent_seq_len"]}'

        assert self.clip_features.shape[1] == self.data_dim['clip_seq_len'], \
            f'{self.clip_features.shape[1]} != {self.data_dim["clip_seq_len"]}'
        assert self.sync_features.shape[1] == self.data_dim['sync_seq_len'], \
            f'{self.sync_features.shape[1]} != {self.data_dim["sync_seq_len"]}'
        assert self.text_features.shape[1] == self.data_dim['text_seq_len'], \
            f'{self.text_features.shape[1]} != {self.data_dim["text_seq_len"]}'

        assert self.clip_features.shape[-1] == self.data_dim['clip_dim'], \
            f'{self.clip_features.shape[-1]} != {self.data_dim["clip_dim"]}'
        assert self.sync_features.shape[-1] == self.data_dim['sync_dim'], \
            f'{self.sync_features.shape[-1]} != {self.data_dim["sync_dim"]}'
        assert self.text_features.shape[-1] == self.data_dim['text_dim'], \
            f'{self.text_features.shape[-1]} != {self.data_dim["text_dim"]}'

        # Detect no-video mode: if clip_features are all zeros, mark video as absent
        # so runner.py replaces with empty embeddings (same as audio-only fine-tuning)
        clip_all_zero = (self.clip_features.abs().sum() == 0)
        self.video_exist = torch.tensor(0 if clip_all_zero else 1, dtype=torch.bool)
        self.text_exist = torch.tensor(1, dtype=torch.bool)

        # Cache latent_seq_len for collision tensor construction
        self._latent_seq_len = self.data_dim['latent_seq_len']

    def compute_latent_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        latents = self.mean
        return latents.mean(dim=(0, 1)), latents.std(dim=(0, 1))

    def get_memory_mapped_tensor(self) -> TensorDict:
        td = TensorDict({
            'mean': self.mean,
            'std': self.std,
            'clip_features': self.clip_features,
            'sync_features': self.sync_features,
            'text_features': self.text_features,
        })
        return td

    def _build_collision_tensors_single(self, params: torch.Tensor) -> dict[str, torch.Tensor]:
        """Build collision conditioning tensors from single-event compact parameters.

        Args:
            params: [7] tensor with
                [contact_t, abs_vel, drop_height_mm, settle_t,
                 normal_impulse, peak_normal_force, effective_mass]

        Returns:
            dict with collision_f, event_onset, event_mask, event_env,
            target_loud_db_norm, impact_score, primary_event_mask,
            primary_target_loud_db_norm, primary_impact_score
        """
        from mmaudio.data.collision_control import build_collision_controls

        contact_t = params[0].item()
        abs_vel = params[1].item()
        drop_height_mm = params[2].item()
        settle_t = params[3].item()
        normal_impulse = params[4].item()
        peak_normal_force = params[5].item()
        effective_mass = params[6].item()

        # Duration of the audio
        duration_sec = self._latent_seq_len * (3.0 / 130 if self._latent_seq_len == 130 else 8.0 / 345)

        # Estimate release_t (not stored in memmap)
        import math
        g = 9.81
        h_m = drop_height_mm / 1000.0
        fall_time = math.sqrt(2 * max(h_m, 0.001) / g)
        release_t_est = max(0.0, contact_t - fall_time)

        collision_dict = {
            "contact_t": contact_t,
            "abs_vel": abs_vel,
            "drop_height_mm": drop_height_mm,
            "settle_t": settle_t,
            "release_t": release_t_est,
            "normal_impulse": normal_impulse,
            "peak_normal_force": peak_normal_force,
            "effective_mass": effective_mass,
        }

        result = build_collision_controls(
            collision_params=collision_dict,
            latent_seq_len=self._latent_seq_len,
            duration_sec=duration_sec,
            collision_dim=self.collision_dim,
        )
        return result

    def _build_collision_tensors_multi(
        self,
        events_tensor: torch.Tensor,
        global_tensor: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Build collision conditioning tensors from multi-event memmap data.

        Args:
            events_tensor: [MAX_EVENTS, 5] tensor.
                Per-event: [start_t, end_t, peak_force, impulse, contact_vel]
                Unused slots are all-zero.
            global_tensor: [3] tensor.
                [drop_height_mm, effective_mass, num_events]

        Returns:
            dict with collision_f, event_onset, event_mask, event_env,
            target_loud_db_norm, impact_score, primary_event_mask,
            primary_target_loud_db_norm, primary_impact_score
        """
        from mmaudio.data.collision_control import build_collision_controls_multi

        drop_height_mm = global_tensor[0].item()
        effective_mass = global_tensor[1].item()
        num_events = int(global_tensor[2].item())

        # Duration of the audio — compute from latent_seq_len
        # 345 tokens → 8.0s, 130 tokens → 3.0s
        duration_sec = self._latent_seq_len * (3.0 / 130 if self._latent_seq_len == 130 else 8.0 / 345)

        # Build event list from memmap tensor
        collision_events = []
        for i in range(min(num_events, MAX_COLLISION_EVENTS)):
            ev = events_tensor[i]
            if ev[0].item() == 0.0 and ev[1].item() == 0.0:
                continue  # Skip empty slots
            event_dict = {
                "event_id": i + 1,
                "start_t": ev[0].item(),
                "end_t": ev[1].item(),
                "peak_force": ev[2].item(),
                "impulse": ev[3].item(),
                "contact_vel": ev[4].item(),
            }
            # Support extended 7-dim format with rms_peak and rms_norm
            if events_tensor.shape[-1] >= 7:
                event_dict["rms_peak"] = ev[5].item()
                event_dict["rms_norm"] = ev[6].item()
            collision_events.append(event_dict)

        result = build_collision_controls_multi(
            collision_events=collision_events,
            drop_height_mm_global=drop_height_mm,
            effective_mass=effective_mass,
            latent_seq_len=self._latent_seq_len,
            duration_sec=duration_sec,
            collision_dim=self.collision_dim,
        )
        return result

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        data = {
            'id': self.df_list[idx]['id'],
            'a_mean': self.mean[idx],
            'a_std': self.std[idx],
            'clip_features': self.clip_features[idx],
            'sync_features': self.sync_features[idx],
            'text_features': self.text_features[idx],
            'caption': self.df_list[idx]['label'],
            'video_exist': self.video_exist,
            'text_exist': self.text_exist,
        }

        if self.use_collision:
            if self.collision_events_mmap is not None:
                # Multi-event path
                collision_tensors = self._build_collision_tensors_multi(
                    self.collision_events_mmap[idx],
                    self.collision_global[idx],
                )
                data['collision_f'] = collision_tensors['collision_f']
                data['event_onset'] = collision_tensors['event_onset']
                data['event_mask'] = collision_tensors['event_mask']
                data['event_env'] = collision_tensors['event_env']
                data['target_loud_db_norm'] = collision_tensors['target_loud_db_norm']
                data['impact_score'] = collision_tensors['impact_score']
                data['primary_event_mask'] = collision_tensors['primary_event_mask']
                data['primary_target_loud_db_norm'] = collision_tensors['primary_target_loud_db_norm']
                data['primary_impact_score'] = collision_tensors['primary_impact_score']
                data['loudness_target_scalar'] = collision_tensors['loudness_target_scalar']
            elif self.collision_params is not None:
                # Single-event legacy path
                collision_tensors = self._build_collision_tensors_single(
                    self.collision_params[idx])
                data['collision_f'] = collision_tensors['collision_f']
                data['event_onset'] = collision_tensors['event_onset']
                data['event_mask'] = collision_tensors['event_mask']
                data['event_env'] = collision_tensors['event_env']
                data['target_loud_db_norm'] = collision_tensors['target_loud_db_norm']
                data['impact_score'] = collision_tensors['impact_score']
                data['primary_event_mask'] = collision_tensors['primary_event_mask']
                data['primary_target_loud_db_norm'] = collision_tensors['primary_target_loud_db_norm']
                data['primary_impact_score'] = collision_tensors['primary_impact_score']
                data['loudness_target_scalar'] = collision_tensors['loudness_target_scalar']
            else:
                # No collision data available — return zeros
                N = self._latent_seq_len
                data['collision_f'] = torch.zeros(N, self.collision_dim)
                data['event_onset'] = torch.zeros(N, 1)
                data['event_mask'] = torch.zeros(N, 1)
                data['event_env'] = torch.zeros(N, 1)
                data['target_loud_db_norm'] = torch.zeros(N, 1)
                data['impact_score'] = torch.zeros(1)
                data['primary_event_mask'] = torch.zeros(N, 1)
                data['primary_target_loud_db_norm'] = torch.zeros(N, 1)
                data['primary_impact_score'] = torch.zeros(1)
                data['loudness_target_scalar'] = torch.zeros(1)

        return data

    def __len__(self):
        return len(self.ids)
