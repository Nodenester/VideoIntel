"""Extractor #13: Face emotion (40 categories) via LAION Empathic-Insight-Face-Large."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    FaceEmotionData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class FaceEmotionExtractor(BaseExtractor):
    name = "face_emotion"
    version = "0.1.0"
    vram_gb = 1.8

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._model_name = config.params.get("model", "LAION-AI/Empathic-Insight-Face-Large")

    def load_model(self) -> None:
        import torch
        from transformers import AutoModelForImageClassification, AutoImageProcessor

        logger.info("Loading face emotion model: %s on %s", self._model_name, self.device)
        self._processor = AutoImageProcessor.from_pretrained(self._model_name)
        self._model = AutoModelForImageClassification.from_pretrained(self._model_name)
        if self.device.startswith("cuda"):
            self._model.to(torch.device(self.device))
        self._model.eval()
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        if not self._loaded:
            self.load_model()

        import torch
        from PIL import Image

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

            # Get face detections for this frame
            frame_dets = [
                e for e in context.face_events
                if abs(e.start_s - t) < (1.0 / fps_sample)
                and e.type == "face_detection"
            ]

            for det in frame_dets:
                bbox = det.data.bbox
                x1 = int(bbox[0] * w)
                y1 = int(bbox[1] * h)
                x2 = int(bbox[2] * w)
                y2 = int(bbox[3] * h)

                # Crop face with padding
                pad = int(0.2 * max(x2 - x1, y2 - y1))
                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(w, x2 + pad)
                y2 = min(h, y2 + pad)

                face_crop = img[y1:y2, x1:x2]
                if face_crop.size == 0:
                    continue

                face_pil = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
                inputs = self._processor(images=face_pil, return_tensors="pt")
                if self.device.startswith("cuda"):
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = self._model(**inputs)

                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
                labels = self._model.config.id2label

                emotions = {}
                for idx, prob in enumerate(probs):
                    label = labels.get(idx, f"emotion_{idx}")
                    emotions[label] = round(float(prob), 4)

                dominant = max(emotions, key=emotions.get)
                events.append(
                    TimelineEvent(
                        start_s=t,
                        end_s=t + (1.0 / fps_sample),
                        type=EventType.FACE_EMOTION,
                        source=self.name,
                        confidence=float(emotions[dominant]),
                        face_track_id=det.face_track_id,
                        data=FaceEmotionData(
                            emotions=emotions,
                            dominant=dominant,
                        ),
                    )
                )

        logger.info("Face emotion: %d face-frames analyzed", len(events))
        return events
