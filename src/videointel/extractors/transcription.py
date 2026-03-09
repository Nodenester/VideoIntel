"""Extractor #2: Speech-to-text via WhisperX.

Routes to KB-Whisper for Swedish, Whisper-v3 for everything else.
Produces word-level timestamps and speaker-aligned transcript segments.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.language import detect_language, get_route
from videointel.schemas.timeline_event import (
    EventType,
    TimelineEvent,
    TranscriptData,
    WordTiming,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class TranscriptionExtractor(BaseExtractor):
    name = "transcription"
    version = "0.1.0"
    vram_gb = 3.2

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._whisper_model = None
        self._align_model = None
        self._align_metadata = None
        self._language = None
        self._compute_type = config.params.get("compute_type", "float16")
        self._batch_size = config.params.get("batch_size", 16)

    def load_model(self) -> None:
        import whisperx

        # Detect language first if not already set
        audio_path = self.config.params.get("_audio_path", "")
        if audio_path and not self._language:
            self._language = detect_language(audio_path, device=self.device)
        elif not self._language:
            self._language = self.config.params.get("language", "en")

        route = get_route(self._language)
        logger.info("Loading whisper model: %s (%s)", route.whisper_model, route.description)

        # whisperx/ctranslate2 needs device="cuda" + device_index=N separately
        device = self.device
        device_index = 0
        if ":" in device:
            device, device_index = device.rsplit(":", 1)
            device_index = int(device_index)

        self._whisper_model = whisperx.load_model(
            route.whisper_model,
            device=device,
            device_index=device_index,
            compute_type=self._compute_type,
            language=self._language,
        )
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        import whisperx

        if not self._loaded:
            self._language = context.language or None
            self.config.params["_audio_path"] = context.audio_path
            self.load_model()

        audio_path = context.vocals_path or context.audio_path
        logger.info("Transcribing: %s (lang=%s)", audio_path, self._language)

        # Transcribe
        result = self._whisper_model.transcribe(
            audio_path,
            batch_size=self._batch_size,
            language=self._language,
        )

        detected_lang = result.get("language", self._language or "en")
        context.language = detected_lang

        # Align for word-level timestamps
        try:
            # Parse device for whisperx compatibility
            align_device = self.device
            if ":" in align_device:
                align_device = align_device.rsplit(":", 1)[0]

            align_model, align_meta = whisperx.load_align_model(
                language_code=detected_lang,
                device=align_device,
            )
            result = whisperx.align(
                result["segments"],
                align_model,
                align_meta,
                audio_path,
                align_device,
                return_char_alignments=False,
            )
            del align_model
        except Exception as e:
            logger.warning("Alignment failed, using segment-level timestamps: %s", e)

        # Convert to timeline events
        events: list[TimelineEvent] = []
        for segment in result.get("segments", []):
            words = []
            for w in segment.get("words", []):
                if "start" in w and "end" in w:
                    words.append(
                        WordTiming(
                            word=w["word"],
                            start_s=w["start"],
                            end_s=w["end"],
                            confidence=w.get("score", 1.0),
                        )
                    )

            events.append(
                TimelineEvent(
                    start_s=segment.get("start", 0.0),
                    end_s=segment.get("end", 0.0),
                    type=EventType.TRANSCRIPT,
                    source=self.name,
                    confidence=segment.get("score", 1.0) if "score" in segment else 0.9,
                    speaker_id=segment.get("speaker"),
                    data=TranscriptData(
                        text=segment.get("text", "").strip(),
                        language=detected_lang,
                        words=words,
                    ),
                )
            )

        logger.info("Transcription produced %d segments", len(events))
        return events

    def unload_model(self) -> None:
        if self._whisper_model is not None:
            del self._whisper_model
            self._whisper_model = None
        super().unload_model()
