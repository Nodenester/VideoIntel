"""Extractor #12: Face Action Units via OpenFace 3.0 sidecar."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import httpx

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    FaceAUData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class FaceAUExtractor(BaseExtractor):
    name = "face_au"
    version = "0.1.0"
    vram_gb = 0.0

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._openface_url = config.params.get("openface_url", "http://openface:5001")

    def load_model(self) -> None:
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        # Call OpenFace sidecar to analyze video
        try:
            resp = httpx.post(
                f"{self._openface_url}/analyze_video",
                json={"video_path": context.video_path},
                timeout=300,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            logger.error("OpenFace AU analysis failed: %s", e)
            return []

        events: list[TimelineEvent] = []
        for frame in data.get("frames", []):
            if not frame.get("success"):
                continue

            timestamp = frame.get("timestamp", 0.0)
            events.append(
                TimelineEvent(
                    start_s=timestamp,
                    end_s=timestamp + (1.0 / max(context.fps, 1.0)),
                    type=EventType.FACE_AU,
                    source=self.name,
                    confidence=frame.get("confidence", 0.0),
                    data=FaceAUData(
                        action_units=frame.get("action_units", {}),
                    ),
                )
            )

        logger.info("Face AU: %d frames analyzed", len(events))
        return events
