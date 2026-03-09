"""Extractor #19: Topics + Sentiment + Questions via BERTopic + LLM API."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    TopicData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class TopicExtractor(BaseExtractor):
    name = "topics"
    version = "0.1.0"
    vram_gb = 0.0

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._min_topic_size = config.params.get("min_topic_size", 3)

    def load_model(self) -> None:
        from bertopic import BERTopic
        from sklearn.feature_extraction.text import CountVectorizer

        logger.info("Loading BERTopic")
        self._model = BERTopic(
            min_topic_size=self._min_topic_size,
            vectorizer_model=CountVectorizer(stop_words="english"),
            verbose=False,
        )
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        if not self._loaded:
            self.load_model()

        transcript_events = context.transcript_events
        if not transcript_events or len(transcript_events) < self._min_topic_size:
            return []

        texts = [
            seg.data.text if hasattr(seg.data, "text") else ""
            for seg in transcript_events
        ]
        texts = [t for t in texts if t.strip()]

        if len(texts) < self._min_topic_size:
            return []

        try:
            topics, probs = self._model.fit_transform(texts)
        except Exception as e:
            logger.warning("BERTopic failed: %s", e)
            return []

        topic_info = self._model.get_topic_info()

        events: list[TimelineEvent] = []
        for i, (seg, topic_id) in enumerate(zip(transcript_events, topics)):
            if topic_id == -1:  # Outlier
                continue

            # Get topic keywords
            topic_words = self._model.get_topic(topic_id)
            keywords = [w for w, _ in topic_words[:5]] if topic_words else []

            # Get topic name from topic_info
            topic_row = topic_info[topic_info["Topic"] == topic_id]
            topic_name = topic_row["Name"].iloc[0] if len(topic_row) > 0 else f"topic_{topic_id}"

            # Simple question detection
            text = seg.data.text if hasattr(seg.data, "text") else ""
            is_question = text.strip().endswith("?")

            events.append(
                TimelineEvent(
                    start_s=seg.start_s,
                    end_s=seg.end_s,
                    type=EventType.TOPIC,
                    source=self.name,
                    confidence=float(probs[i]) if probs is not None and i < len(probs) else 0.5,
                    speaker_id=seg.speaker_id,
                    data=TopicData(
                        topic=topic_name,
                        keywords=keywords,
                        is_question=is_question,
                    ),
                )
            )

        # Add sentiment via LLM if provider available
        if self.global_config and self.global_config.providers.roles.get("text"):
            self._add_sentiment(events, context)

        logger.info("Topics: %d segments classified", len(events))
        return events

    def _add_sentiment(self, events: list[TimelineEvent], context: ExtractionContext) -> None:
        """Use LLM API to add sentiment scores."""
        try:
            from videointel.providers.base import get_provider
            provider = get_provider("text", self.global_config.providers)

            # Batch segments for efficiency
            texts = []
            for e in events[:50]:  # Cap at 50 for API cost
                text = ""
                for seg in context.transcript_events:
                    if seg.start_s == e.start_s:
                        text = seg.data.text if hasattr(seg.data, "text") else ""
                        break
                texts.append(text)

            if not texts:
                return

            prompt = (
                "Rate the sentiment of each line from -1 (very negative) to 1 (very positive). "
                "Return ONLY a JSON array of numbers, one per line.\n\n"
                + "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))
            )

            response = provider.complete(prompt)

            import json
            scores = json.loads(response)
            for i, score in enumerate(scores):
                if i < len(events):
                    events[i].data.sentiment = float(score)

        except Exception as e:
            logger.debug("Sentiment analysis via LLM failed: %s", e)
