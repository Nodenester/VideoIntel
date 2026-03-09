"""Extractor #15: Body pose estimation via YOLO-Pose."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cv2

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    BodyPoseData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class BodyPoseExtractor(BaseExtractor):
    name = "body_pose"
    version = "0.1.0"
    vram_gb = 0.8

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._model_name = config.params.get("model", "yolo11x-pose")

    def load_model(self) -> None:
        from ultralytics import YOLO

        logger.info("Loading YOLO pose model: %s on %s", self._model_name, self.device)
        self._model = YOLO(f"{self._model_name}.pt")
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        if not self._loaded:
            self.load_model()

        frames_dir = Path(context.frames_dir)
        frame_files = sorted(frames_dir.glob("frame_*.jpg"))
        if not frame_files:
            return []

        fps_sample = len(frame_files) / context.duration_s if context.duration_s > 0 else 2.0

        events: list[TimelineEvent] = []
        for i, frame_path in enumerate(frame_files):
            t = i / fps_sample

            results = self._model(
                str(frame_path),
                device=self.device,
                verbose=False,
            )

            for result in results:
                if result.keypoints is None:
                    continue

                for person_kps in result.keypoints.data:
                    keypoints = person_kps.cpu().numpy().tolist()
                    events.append(
                        TimelineEvent(
                            start_s=t,
                            end_s=t + (1.0 / fps_sample),
                            type=EventType.BODY_POSE,
                            source=self.name,
                            confidence=1.0,
                            data=BodyPoseData(
                                keypoints=keypoints,
                            ),
                        )
                    )

        logger.info("Body pose: %d person-frames detected", len(events))
        return events
