"""Extractor #4: Speech emotion recognition via emotion2vec+ large.

Classifies emotion from speech segments. Uses FunASR's emotion2vec model.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    SpeechEmotionData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)

EMOTION_LABELS = [
    "angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unknown"
]


class SpeechEmotionExtractor(BaseExtractor):
    name = "speech_emotion"
    version = "0.1.0"
    vram_gb = 1.2

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._model_name = config.params.get("model", "iic/emotion2vec_plus_large")

    def load_model(self) -> None:
        from funasr import AutoModel

        logger.info("Loading emotion2vec+ on %s", self.device)
        self._model = AutoModel(model=self._model_name, device=self.device)
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        if not self._loaded:
            self.load_model()

        audio_path = context.vocals_path or context.audio_path

        # Process in segments aligned with speaker turns or transcript
        segments = context.speaker_events or context.transcript_events
        if not segments:
            # Fall back to fixed-length segments
            segments = _make_segments(context.duration_s, segment_len=3.0)

        events: list[TimelineEvent] = []
        for seg in segments:
            try:
                result = self._model.generate(
                    audio_path,
                    granularity="utterance",
                    extract_embedding=False,
                )

                if result and len(result) > 0:
                    scores_raw = result[0].get("scores", [])
                    labels = result[0].get("labels", EMOTION_LABELS)

                    if scores_raw:
                        scores = {l: float(s) for l, s in zip(labels, scores_raw)}
                        dominant = max(scores, key=scores.get)
                    else:
                        scores = {"neutral": 1.0}
                        dominant = "neutral"

                    events.append(
                        TimelineEvent(
                            start_s=seg.start_s,
                            end_s=seg.end_s,
                            type=EventType.SPEECH_EMOTION,
                            source=self.name,
                            confidence=scores.get(dominant, 0.5),
                            speaker_id=seg.speaker_id,
                            data=SpeechEmotionData(
                                emotion=dominant,
                                scores=scores,
                            ),
                        )
                    )
            except Exception as e:
                logger.warning("Speech emotion failed for segment %.1f-%.1f: %s", seg.start_s, seg.end_s, e)

        logger.info("Speech emotion: %d segments processed", len(events))
        return events


def _make_segments(duration: float, segment_len: float = 3.0):
    """Create dummy segments for processing."""
    from videointel.schemas.timeline_event import TimelineEvent, EventType, SpeakerData

    segments = []
    t = 0.0
    while t < duration:
        end = min(t + segment_len, duration)
        segments.append(
            TimelineEvent(
                start_s=t,
                end_s=end,
                type=EventType.SPEAKER,
                source="synthetic",
                data=SpeakerData(label="UNKNOWN"),
            )
        )
        t = end
    return segments
