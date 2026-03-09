"""Extractor #5: Prosody features via openSMILE eGeMAPS.

Extracts pitch, energy, speaking rate, and other prosodic features.
Runs on CPU – no GPU needed.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    ProsodyData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class ProsodyExtractor(BaseExtractor):
    name = "prosody"
    version = "0.1.0"
    vram_gb = 0.0

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._feature_set = config.params.get("feature_set", "eGeMAPSv02")

    def load_model(self) -> None:
        import opensmile

        logger.info("Loading openSMILE feature extractor: %s", self._feature_set)
        self._model = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        if not self._loaded:
            self.load_model()

        audio_path = context.vocals_path or context.audio_path

        # Process per speaker segment or per transcript segment
        segments = context.speaker_events or context.transcript_events
        if not segments:
            segments = _make_fixed_segments(context.duration_s)

        events: list[TimelineEvent] = []
        for seg in segments:
            try:
                features = self._model.process_file(
                    audio_path,
                    start=seg.start_s,
                    end=seg.end_s,
                )

                if features is not None and len(features) > 0:
                    row = features.iloc[0]
                    feature_dict = {k: float(v) for k, v in row.items() if not np.isnan(v)}

                    events.append(
                        TimelineEvent(
                            start_s=seg.start_s,
                            end_s=seg.end_s,
                            type=EventType.PROSODY,
                            source=self.name,
                            confidence=1.0,
                            speaker_id=seg.speaker_id,
                            data=ProsodyData(
                                pitch_mean=feature_dict.get("F0semitoneFrom27.5Hz_sma3nz_amean", 0.0),
                                pitch_std=feature_dict.get("F0semitoneFrom27.5Hz_sma3nz_stddevNorm", 0.0),
                                energy_mean=feature_dict.get("loudness_sma3_amean", 0.0),
                                energy_std=feature_dict.get("loudness_sma3_stddevNorm", 0.0),
                                speaking_rate=feature_dict.get("speechRate_sma3_amean", 0.0) if "speechRate_sma3_amean" in feature_dict else 0.0,
                                features=feature_dict,
                            ),
                        )
                    )
            except Exception as e:
                logger.warning("Prosody failed for segment %.1f-%.1f: %s", seg.start_s, seg.end_s, e)

        logger.info("Prosody: %d segments processed", len(events))
        return events


def _make_fixed_segments(duration: float, segment_len: float = 5.0):
    from videointel.schemas.timeline_event import TimelineEvent, EventType, SpeakerData

    segments = []
    t = 0.0
    while t < duration:
        end = min(t + segment_len, duration)
        segments.append(
            TimelineEvent(
                start_s=t, end_s=end,
                type=EventType.SPEAKER, source="synthetic",
                data=SpeakerData(label="UNKNOWN"),
            )
        )
        t = end
    return segments
