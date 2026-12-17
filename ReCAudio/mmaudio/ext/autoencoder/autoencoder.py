import os
from pathlib import Path
from typing import Literal, Optional

import torch
import torch.nn as nn

from mmaudio.ext.autoencoder.vae import VAE, get_my_vae
from mmaudio.ext.bigvgan_v2.bigvgan import BigVGAN as BigVGANv2
from mmaudio.model.utils.distributions import DiagonalGaussianDistribution


class AutoEncoderModule(nn.Module):
    @staticmethod
    def _resolve_bigvgan_v2_path(vocoder_ckpt_path: Optional[str]) -> str:
        """Prefer an explicit/local BigVGAN-v2 snapshot for 44k inference."""
        candidates: list[Path] = []

        if vocoder_ckpt_path:
            path = Path(vocoder_ckpt_path).expanduser()
            if path.is_dir():
                candidates.append(path)

        env_path = os.environ.get('MMAUDIO_BIGVGAN_V2_DIR')
        if env_path:
            candidates.append(Path(env_path).expanduser())

        cache_root = (Path.home() / '.cache' / 'huggingface' / 'hub' /
                      'models--nvidia--bigvgan_v2_44khz_128band_512x')
        ref_path = cache_root / 'refs' / 'main'
        if ref_path.exists():
            revision = ref_path.read_text(encoding='utf-8').strip()
            if revision:
                candidates.append(cache_root / 'snapshots' / revision)

        for candidate in candidates:
            if ((candidate / 'config.json').exists() and
                    (candidate / 'bigvgan_generator.pt').exists()):
                return str(candidate)

        return 'nvidia/bigvgan_v2_44khz_128band_512x'

    def __init__(self,
                 *,
                 vae_ckpt_path,
                 vocoder_ckpt_path: Optional[str] = None,
                 mode: Literal['16k', '44k'],
                 need_vae_encoder: bool = True):
        super().__init__()
        self.vae: VAE = get_my_vae(mode).eval()
        vae_state_dict = torch.load(vae_ckpt_path, weights_only=True, map_location='cpu')
        self.vae.load_state_dict(vae_state_dict)
        self.vae.remove_weight_norm()

        if mode == '44k':
            bigvgan_v2_path = self._resolve_bigvgan_v2_path(vocoder_ckpt_path)
            self.vocoder = BigVGANv2.from_pretrained(bigvgan_v2_path, use_cuda_kernel=False)
            self.vocoder.remove_weight_norm()
        else:
            raise ValueError(f'Only 44k mode is supported in ReCAudio (got mode={mode!r})')

        for param in self.parameters():
            param.requires_grad = False

        if not need_vae_encoder:
            del self.vae.encoder

    @torch.inference_mode()
    def encode(self, x: torch.Tensor) -> DiagonalGaussianDistribution:
        return self.vae.encode(x)

    @torch.inference_mode()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(z)

    @torch.inference_mode()
    def vocode(self, spec: torch.Tensor) -> torch.Tensor:
        return self.vocoder(spec)
