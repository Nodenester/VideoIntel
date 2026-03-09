"""Extractor #7: Speaking pace. Derived from word-level timestamps."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    SpeakingPaceData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class SpeakingPaceExtractor(BaseExtractor):
    name = "speaking_pace"
    version = "0.1.0"
    vram_gb = 0.0

    def load_model(self) -> None:
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        transcript_events = context.transcript_events
        if not transcript_events:
            logger.info("Speaking pace: no transcript events, skipping")
            return []

        events: list[TimelineEvent] = []
        for seg in transcript_events:
            duration = seg.end_s - seg.start_s
            if duration <= 0:
                continue

            text = seg.data.text if hasattr(seg.data, "text") else ""
            word_count = len(text.split())
            wpm = (word_count / duration) * 60.0

            events.append(
                TimelineEvent(
                    start_s=seg.start_s,
                    end_s=seg.end_s,
                    type=EventType.SPEAKING_PACE,
                    source=self.name,
                    confidence=1.0,
                    speaker_id=seg.speaker_id,
                    data=SpeakingPaceData(
                        words_per_minute=round(wpm, 1),
                    ),
                )
            )

        logger.info("Speaking pace: %d segments measured", len(events))
        return events
