"""Extractor #9: Face detection via InsightFace SCRFD-10G."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    FaceDetectionData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class FaceDetectionExtractor(BaseExtractor):
    name = "face_detection"
    version = "0.1.0"
    vram_gb = 0.2

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._det_size = tuple(config.params.get("det_size", [640, 640]))

    def load_model(self) -> None:
        from insightface.app import FaceAnalysis

        logger.info("Loading InsightFace on %s", self.device)
        ctx_id = int(self.device.split(":")[1]) if "cuda" in self.device else -1
        self._model = FaceAnalysis(
            name="buffalo_l",
            providers=["CUDAExecutionProvider"] if ctx_id >= 0 else ["CPUExecutionProvider"],
        )
        self._model.prepare(ctx_id=ctx_id, det_size=self._det_size)
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        if not self._loaded:
            self.load_model()

        frames_dir = Path(context.frames_dir)
        frame_files = sorted(frames_dir.glob("frame_*.jpg"))
        if not frame_files:
            logger.warning("No frames found in %s", frames_dir)
            return []

        fps_sample = context.fps if context.fps > 0 else 2.0
        # Estimate sample fps from frame count and duration
        if context.duration_s > 0 and len(frame_files) > 1:
            fps_sample = len(frame_files) / context.duration_s

        events: list[TimelineEvent] = []
        for i, frame_path in enumerate(frame_files):
            t = i / fps_sample
            img = cv2.imread(str(frame_path))
            if img is None:
                continue

            h, w = img.shape[:2]
            faces = self._model.get(img)

            for face in faces:
                bbox = face.bbox.tolist()
                # Normalize to 0-1
                norm_bbox = [
                    bbox[0] / w, bbox[1] / h,
                    bbox[2] / w, bbox[3] / h,
                ]

                events.append(
                    TimelineEvent(
                        start_s=t,
                        end_s=t + (1.0 / fps_sample),
                        type=EventType.FACE_DETECTION,
                        source=self.name,
                        confidence=float(face.det_score),
                        data=FaceDetectionData(
                            bbox=norm_bbox,
                            detection_score=float(face.det_score),
                        ),
                    )
                )

        logger.info("Face detection: %d detections across %d frames", len(events), len(frame_files))
        return events
