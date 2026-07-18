from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch

from .assets import AssetManifestError

IRODORI_WATERMARK_PAYLOAD = (73, 82, 68, 84, 83)  # "IRDTS"


def _as_single_channel_vector(audio: torch.Tensor) -> torch.Tensor | None:
    squeezed = audio.detach().float().squeeze()
    if squeezed.ndim == 0 or squeezed.numel() == 0:
        return None
    if squeezed.ndim == 1:
        return squeezed
    return squeezed.reshape(-1)


def _match_original_rank(audio: torch.Tensor, *, reference: torch.Tensor) -> torch.Tensor:
    if reference.ndim == 2:
        return audio.reshape(1, -1)
    return audio.reshape(-1)


class SilentCipherWatermarker:
    def __init__(
        self,
        *,
        device: str,
        watermark_path: Path,
        model_type: str = "44.1k",
    ) -> None:
        self.model = self._load_backend(
            device=device,
            model_type=model_type,
            watermark_path=watermark_path,
        )

    @staticmethod
    def _load_backend(*, device: str, model_type: str, watermark_path: Path):
        checkpoint_path = watermark_path
        config_path = watermark_path / "hparams.yaml"
        try:
            required_files = (
                watermark_path / "enc_c.ckpt",
                watermark_path / "dec_c.ckpt",
                watermark_path / "dec_m_0.ckpt",
                watermark_path / "opt.ckpt",
                config_path,
            )
            for required_file in required_files:
                if not required_file.is_file():
                    raise FileNotFoundError(required_file)
            import silentcipher

            model = silentcipher.get_model(
                model_type=model_type,
                device=device,
                ckpt_path=str(checkpoint_path),
                config_path=str(config_path),
            )
            if model is None:
                raise RuntimeError("SilentCipher returned no model")
            return model
        except Exception as exc:
            raise AssetManifestError(
                "WATERMARK_ASSET_INVALID", str(exc), asset="watermark"
            ) from exc

    @property
    def ready(self) -> bool:
        return True

    def encode_one(
        self,
        audio: torch.Tensor,
        *,
        sample_rate: int,
        payload: Iterable[int] = IRODORI_WATERMARK_PAYLOAD,
    ) -> torch.Tensor:
        vector = _as_single_channel_vector(audio)
        if vector is None:
            return audio

        encoded, _ = self.model.encode_wav(
            vector.to(self.model.device),
            int(sample_rate),
            list(payload),
            calc_sdr=False,
        )
        encoded_audio = torch.as_tensor(encoded, dtype=torch.float32, device="cpu")
        return _match_original_rank(encoded_audio, reference=audio)

    def encode_batch(self, audios: list[torch.Tensor], *, sample_rate: int) -> list[torch.Tensor]:
        return [self.encode_one(audio, sample_rate=sample_rate) for audio in audios]
