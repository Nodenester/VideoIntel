"""Extractor #10: Face tracking via BoxMOT + BoostTrack."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    FaceTrackData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class FaceTrackingExtractor(BaseExtractor):
    name = "face_tracking"
    version = "0.1.0"
    vram_gb = 0.2

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._tracker_type = config.params.get("tracker", "boosttrack")

    def load_model(self) -> None:
        from boxmot import BoostTrack

        logger.info("Loading BoostTrack tracker")
        self._model = BoostTrack()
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
            img = cv2.imread(str(frame_path))
            if img is None:
                continue

            h, w = img.shape[:2]

            # Get face detections for this frame from context
            frame_dets = [
                e for e in context.face_events
                if abs(e.start_s - t) < (1.0 / fps_sample) and e.type == "face_detection"
            ]

            if not frame_dets:
                continue

            # Format detections for tracker: [[x1,y1,x2,y2,conf,cls], ...]
            dets = []
            for det in frame_dets:
                bbox = det.data.bbox
                dets.append([
                    bbox[0] * w, bbox[1] * h,
                    bbox[2] * w, bbox[3] * h,
                    det.confidence, 0,
                ])

            if not dets:
                continue

            dets_array = np.array(dets)
            tracked = self._model.update(dets_array, img)

            for track in tracked:
                x1, y1, x2, y2, track_id = track[:5]
                events.append(
                    TimelineEvent(
                        start_s=t,
                        end_s=t + (1.0 / fps_sample),
                        type=EventType.FACE_TRACK,
                        source=self.name,
                        confidence=1.0,
                        face_track_id=int(track_id),
                        data=FaceTrackData(
                            bbox=[x1 / w, y1 / h, x2 / w, y2 / h],
                            track_id=int(track_id),
                        ),
                    )
                )

        logger.info("Face tracking: %d tracked detections", len(events))
        return events
