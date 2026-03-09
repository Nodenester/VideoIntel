"""Extractor #3: Speaker diarization via pyannote.audio.

Assigns speaker labels to time segments. Results are cross-referenced
with transcription to produce speaker-labeled transcript.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    SpeakerData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class DiarizationExtractor(BaseExtractor):
    name = "diarization"
    version = "0.1.0"
    vram_gb = 1.5

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._pipeline = None
        self._min_speakers = config.params.get("min_speakers")
        self._max_speakers = config.params.get("max_speakers")
        self._hf_token = config.params.get("hf_token") or os.environ.get("HF_TOKEN", "")

    def load_model(self) -> None:
        from pyannote.audio import Pipeline

        logger.info("Loading pyannote diarization pipeline on %s", self.device)

        self._pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=self._hf_token,
        )

        import torch
        if self.device.startswith("cuda"):
            self._pipeline.to(torch.device(self.device))

        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        if not self._loaded:
            self.load_model()

        audio_path = context.vocals_path or context.audio_path
        logger.info("Diarizing: %s", audio_path)

        # Run diarization
        kwargs = {}
        if self._min_speakers is not None:
            kwargs["min_speakers"] = self._min_speakers
        if self._max_speakers is not None:
            kwargs["max_speakers"] = self._max_speakers

        result = self._pipeline(audio_path, **kwargs)

        # pyannote 4.0 returns DiarizeOutput; extract the Annotation
        annotation = getattr(result, "speaker_diarization", result)

        # Convert to timeline events
        events: list[TimelineEvent] = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            events.append(
                TimelineEvent(
                    start_s=turn.start,
                    end_s=turn.end,
                    type=EventType.SPEAKER,
                    source=self.name,
                    confidence=1.0,
                    speaker_id=speaker,
                    data=SpeakerData(label=speaker),
                )
            )

        logger.info("Diarization found %d speaker turns", len(events))
        return events

    def unload_model(self) -> None:
        if self._pipeline is not None:
            del self._pipeline
            self._pipeline = None
        super().unload_model()


def assign_speakers_to_transcript(
    transcript_events: list[TimelineEvent],
    speaker_events: list[TimelineEvent],
) -> list[TimelineEvent]:
    """Cross-reference transcript segments with speaker diarization.

    For each transcript event, find the speaker with the most temporal
    overlap and assign that speaker_id.
    """
    if not speaker_events:
        return transcript_events

    updated = []
    for t_event in transcript_events:
        best_speaker = None
        best_overlap = 0.0

        for s_event in speaker_events:
            overlap_start = max(t_event.start_s, s_event.start_s)
            overlap_end = min(t_event.end_s, s_event.end_s)
            overlap = max(0.0, overlap_end - overlap_start)

            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = s_event.speaker_id

        if best_speaker:
            t_event = t_event.model_copy(update={"speaker_id": best_speaker})

        updated.append(t_event)

    return updated
