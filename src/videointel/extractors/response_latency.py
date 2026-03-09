"""Extractor #8: Response latency. Derived from diarization."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    ResponseLatencyData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class ResponseLatencyExtractor(BaseExtractor):
    name = "response_latency"
    version = "0.1.0"
    vram_gb = 0.0

    def load_model(self) -> None:
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        speaker_events = context.speaker_events
        if not speaker_events:
            return []

        sorted_events = sorted(speaker_events, key=lambda e: e.start_s)

        events: list[TimelineEvent] = []
        for i in range(1, len(sorted_events)):
            prev = sorted_events[i - 1]
            curr = sorted_events[i]

            if prev.speaker_id != curr.speaker_id:
                latency = curr.start_s - prev.end_s  # negative = overlap
                events.append(
                    TimelineEvent(
                        start_s=prev.end_s,
                        end_s=curr.start_s,
                        type=EventType.RESPONSE_LATENCY,
                        source=self.name,
                        confidence=1.0,
                        data=ResponseLatencyData(
                            from_speaker=prev.speaker_id or "UNKNOWN",
                            to_speaker=curr.speaker_id or "UNKNOWN",
                            latency_s=round(latency, 3),
                        ),
                    )
                )

        logger.info("Response latency: %d measurements", len(events))
        return events
