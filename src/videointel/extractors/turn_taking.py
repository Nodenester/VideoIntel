"""Extractor #6: Turn-taking analysis. Derived from diarization output."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    TurnTakingData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class TurnTakingExtractor(BaseExtractor):
    name = "turn_taking"
    version = "0.1.0"
    vram_gb = 0.0

    def load_model(self) -> None:
        self._loaded = True  # No model needed

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        speaker_events = context.speaker_events
        if not speaker_events:
            logger.info("Turn-taking: no speaker events, skipping")
            return []

        # Sort by time
        sorted_events = sorted(speaker_events, key=lambda e: e.start_s)

        events: list[TimelineEvent] = []
        for i in range(1, len(sorted_events)):
            prev = sorted_events[i - 1]
            curr = sorted_events[i]

            if prev.speaker_id != curr.speaker_id:
                overlap = max(0.0, prev.end_s - curr.start_s)
                events.append(
                    TimelineEvent(
                        start_s=curr.start_s,
                        end_s=curr.start_s,  # point event
                        type=EventType.TURN_TAKING,
                        source=self.name,
                        confidence=1.0,
                        data=TurnTakingData(
                            from_speaker=prev.speaker_id or "UNKNOWN",
                            to_speaker=curr.speaker_id or "UNKNOWN",
                            overlap_s=round(overlap, 3),
                        ),
                    )
                )

        logger.info("Turn-taking: %d transitions", len(events))
        return events
