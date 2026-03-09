"""Language detection and model routing.

Auto-detects language from the first 30s of audio, then routes to the
best available model for that language.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Languages with specialized models
LANGUAGE_ROUTES: dict[str, dict] = {
    "sv": {
        "whisper_model": "KBLab/kb-whisper-large",
        "description": "Swedish – KB-Whisper (47% lower WER)",
        "paddleocr_lang": "sv",
        "gliner_model": "urchade/gliner_multi-v2.1",
    },
    "ja": {
        "whisper_model": "large-v3",
        "description": "Japanese – Whisper v3 + specialized OCR",
        "paddleocr_lang": "japan",
        "gliner_model": "urchade/gliner_multi-v2.1",
    },
}

# Default for all other languages
DEFAULT_ROUTE = {
    "whisper_model": "large-v3",
    "description": "Default – Whisper v3",
    "paddleocr_lang": "en",
    "gliner_model": "urchade/gliner_multi-v2.1",
}


@dataclass
class LanguageRoute:
    language: str
    whisper_model: str
    paddleocr_lang: str
    gliner_model: str
    description: str


def detect_language(audio_path: str, device: str = "cpu") -> str:
    """Detect language from the first 30s of audio using Whisper.

    Returns ISO 639-1 code (e.g. 'en', 'sv', 'ja').
    """
    try:
        import whisperx

        model = whisperx.load_model(
            "tiny",
            device=device,
            compute_type="float32" if device == "cpu" else "float16",
            language=None,  # auto-detect
        )
        result = model.transcribe(audio_path, batch_size=1)
        lang = result.get("language", "en")
        logger.info("Detected language: %s", lang)
        del model
        return lang
    except Exception as e:
        logger.warning("Language detection failed, defaulting to 'en': %s", e)
        return "en"


def get_route(language: str) -> LanguageRoute:
    """Get the model routing for a detected language."""
    route = LANGUAGE_ROUTES.get(language, DEFAULT_ROUTE)
    return LanguageRoute(
        language=language,
        whisper_model=route["whisper_model"],
        paddleocr_lang=route["paddleocr_lang"],
        gliner_model=route["gliner_model"],
        description=route["description"],
    )
