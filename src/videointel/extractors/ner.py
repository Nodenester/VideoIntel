"""Extractor #18: Named Entity Recognition via GLiNER multilingual."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    NERData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class NERExtractor(BaseExtractor):
    name = "ner"
    version = "0.1.0"
    vram_gb = 0.0

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._model_name = config.params.get("model", "urchade/gliner_multi-v2.1")
        self._labels = config.params.get("labels", ["person", "organization", "location", "product", "event"])

    def load_model(self) -> None:
        from gliner import GLiNER

        logger.info("Loading GLiNER: %s", self._model_name)
        self._model = GLiNER.from_pretrained(self._model_name)
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        if not self._loaded:
            self.load_model()

        transcript_events = context.transcript_events
        if not transcript_events:
            return []

        events: list[TimelineEvent] = []
        seen_entities: set[tuple[str, str]] = set()

        for seg in transcript_events:
            text = seg.data.text if hasattr(seg.data, "text") else ""
            if not text or len(text) < 5:
                continue

            try:
                entities = self._model.predict_entities(text, self._labels)
            except Exception as e:
                logger.warning("NER failed for segment: %s", e)
                continue

            for ent in entities:
                entity_text = ent.get("text", "")
                label = ent.get("label", "")
                score = ent.get("score", 0.0)

                if score < 0.3:
                    continue

                key = (entity_text.lower(), label)
                if key in seen_entities:
                    continue
                seen_entities.add(key)

                events.append(
                    TimelineEvent(
                        start_s=seg.start_s,
                        end_s=seg.end_s,
                        type=EventType.NER,
                        source=self.name,
                        confidence=float(score),
                        speaker_id=seg.speaker_id,
                        data=NERData(
                            entity=entity_text,
                            label=label.upper(),
                            source_text=text,
                        ),
                    )
                )

        logger.info("NER: %d entities found", len(events))
        return events
