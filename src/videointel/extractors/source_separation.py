"""Extractor #1: Source separation via Demucs HTDemucs.

Separates vocals from background music/noise to improve downstream
transcription and speech emotion recognition.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    SourceSeparationData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class SourceSeparationExtractor(BaseExtractor):
    name = "source_separation"
    version = "0.1.0"
    vram_gb = 0.5

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._separator = None
        self._model_name = config.params.get("model", "htdemucs")

    def load_model(self) -> None:
        import torch
        from demucs.pretrained import get_model

        logger.info("Loading Demucs model: %s on %s", self._model_name, self.device)
        self._model = get_model(self._model_name)
        if self.device.startswith("cuda"):
            self._model.to(torch.device(self.device))
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        if not self._loaded:
            self.load_model()

        import torch
        import torchaudio
        from demucs.apply import apply_model

        # Load full audio (44.1kHz stereo for Demucs)
        from videointel.preprocess import extract_audio_full

        work_dir = Path(context.audio_path).parent
        full_audio_path = str(work_dir / "audio_full.wav")
        extract_audio_full(context.video_path, full_audio_path)

        wav, sr = torchaudio.load(full_audio_path)
        if sr != self._model.samplerate:
            wav = torchaudio.functional.resample(wav, sr, self._model.samplerate)

        wav = wav.unsqueeze(0).to(self.device)

        logger.info("Running source separation...")
        with torch.no_grad():
            sources = apply_model(self._model, wav, device=self.device)

        # sources shape: (1, num_sources, channels, samples)
        # Source order for htdemucs: drums, bass, other, vocals
        source_names = self._model.sources
        vocals_idx = source_names.index("vocals")

        vocals = sources[0, vocals_idx]
        vocals_path = str(work_dir / "vocals.wav")
        torchaudio.save(vocals_path, vocals.cpu(), self._model.samplerate)

        # Save accompaniment (everything minus vocals)
        accompaniment = sources[0].sum(dim=0) - vocals
        accompaniment_path = str(work_dir / "accompaniment.wav")
        torchaudio.save(accompaniment_path, accompaniment.cpu(), self._model.samplerate)

        # Update context so downstream extractors use the clean vocals
        context.vocals_path = vocals_path

        # Calculate approximate SNR
        vocals_power = (vocals ** 2).mean().item()
        noise_power = (accompaniment ** 2).mean().item()
        snr_db = 10 * (torch.tensor(vocals_power / max(noise_power, 1e-10))).log10().item()

        return [
            TimelineEvent(
                start_s=0.0,
                end_s=context.duration_s,
                type=EventType.SOURCE_SEPARATION,
                source=self.name,
                confidence=1.0,
                data=SourceSeparationData(
                    vocals_path=vocals_path,
                    accompaniment_path=accompaniment_path,
                    snr_db=round(snr_db, 1),
                ),
            )
        ]
