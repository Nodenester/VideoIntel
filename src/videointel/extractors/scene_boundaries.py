"""Extractor #16: Scene boundary detection via PySceneDetect."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    SceneBoundaryData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class SceneBoundaryExtractor(BaseExtractor):
    name = "scene_boundaries"
    version = "0.1.0"
    vram_gb = 0.0

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._threshold = config.params.get("threshold", 27.0)
        self._min_scene_len = config.params.get("min_scene_len", 15)

    def load_model(self) -> None:
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        from scenedetect import open_video, SceneManager
        from scenedetect.detectors import ContentDetector

        logger.info("Detecting scene boundaries in %s", context.video_path)

        video = open_video(context.video_path)
        scene_manager = SceneManager()
        scene_manager.add_detector(
            ContentDetector(
                threshold=self._threshold,
                min_scene_len=self._min_scene_len,
            )
        )

        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()

        events: list[TimelineEvent] = []
        for i, (start, end) in enumerate(scene_list):
            start_s = start.get_seconds()
            end_s = end.get_seconds()
            events.append(
                TimelineEvent(
                    start_s=start_s,
                    end_s=end_s,
                    type=EventType.SCENE_BOUNDARY,
                    source=self.name,
                    confidence=1.0,
                    data=SceneBoundaryData(
                        transition="cut",
                    ),
                )
            )

        logger.info("Scene boundaries: %d scenes detected", len(events))
        return events
