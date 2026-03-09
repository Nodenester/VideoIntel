"""Extractor #17: OCR via PaddleOCR (language-aware)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    OCRData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class OCRExtractor(BaseExtractor):
    name = "ocr"
    version = "0.1.0"
    vram_gb = 0.6

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._lang = config.params.get("lang", "auto")

    def load_model(self) -> None:
        from paddleocr import PaddleOCR

        use_gpu = self.device.startswith("cuda")
        lang = self._lang if self._lang != "auto" else "en"

        logger.info("Loading PaddleOCR (lang=%s, gpu=%s)", lang, use_gpu)
        self._model = PaddleOCR(
            use_angle_cls=True,
            lang=lang,
            use_gpu=use_gpu,
            show_log=False,
        )
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        if not self._loaded:
            # Route language
            if self._lang == "auto" and context.language:
                from videointel.language import get_route
                route = get_route(context.language)
                self._lang = route.paddleocr_lang
            self.load_model()

        frames_dir = Path(context.frames_dir)
        frame_files = sorted(frames_dir.glob("frame_*.jpg"))
        if not frame_files:
            return []

        fps_sample = len(frame_files) / context.duration_s if context.duration_s > 0 else 2.0

        events: list[TimelineEvent] = []
        prev_texts: set[str] = set()

        for i, frame_path in enumerate(frame_files):
            t = i / fps_sample
            result = self._model.ocr(str(frame_path), cls=True)

            if not result or not result[0]:
                continue

            for line in result[0]:
                bbox_points, (text, conf) = line
                if conf < 0.5 or not text.strip():
                    continue

                # Deduplicate consecutive identical text
                if text.strip() in prev_texts:
                    continue

                # Flatten bbox to [x1,y1,x2,y2] normalized
                xs = [p[0] for p in bbox_points]
                ys = [p[1] for p in bbox_points]
                # Read image dimensions from context
                w, h = context.width or 1920, context.height or 1080
                norm_bbox = [
                    min(xs) / w, min(ys) / h,
                    max(xs) / w, max(ys) / h,
                ]

                events.append(
                    TimelineEvent(
                        start_s=t,
                        end_s=t + (1.0 / fps_sample),
                        type=EventType.OCR,
                        source=self.name,
                        confidence=float(conf),
                        data=OCRData(
                            text=text.strip(),
                            bbox=norm_bbox,
                            language=context.language,
                        ),
                    )
                )

            prev_texts = {
                line[1][0].strip()
                for line in result[0]
                if line[1][1] >= 0.5
            }

        logger.info("OCR: %d text detections", len(events))
        return events
