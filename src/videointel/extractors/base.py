"""Base class that all 20 extractors implement."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig
    from videointel.schemas.timeline_event import TimelineEvent

logger = logging.getLogger(__name__)


class BaseExtractor(ABC):
    """Abstract interface for all VideoIntel extractors.

    Lifecycle:
        1. __init__(config) – store config, do NOT load models yet
        2. load_model() – load model onto assigned device
        3. extract(context) – produce timeline events
        4. unload_model() – free GPU memory
    """

    name: str = "base"
    version: str = "0.1.0"
    device: str = "cpu"
    vram_gb: float = 0.0  # estimated VRAM usage

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        self.config = config
        self.global_config = global_config
        self.device = config.device
        self._model = None
        self._loaded = False

    @abstractmethod
    def load_model(self) -> None:
        """Load model weights onto self.device. Called by the GPU scheduler."""

    @abstractmethod
    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        """Run extraction and return timeline events."""

    def unload_model(self) -> None:
        """Release model from GPU. Override if special cleanup needed."""
        if self._model is not None:
            del self._model
            self._model = None
            self._loaded = False
            try:
                import torch
                if self.device.startswith("cuda"):
                    idx = int(self.device.split(":")[1]) if ":" in self.device else 0
                    with torch.cuda.device(idx):
                        torch.cuda.empty_cache()
            except ImportError:
                pass

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name} device={self.device}>"


class ExtractionContext:
    """Shared state passed to each extractor during pipeline execution.

    Holds paths to preprocessed files and results from upstream extractors
    so that downstream extractors can build on earlier work.
    """

    def __init__(
        self,
        video_path: str,
        audio_path: str = "",
        vocals_path: str = "",
        frames_dir: str = "",
        fps: float = 0.0,
        duration_s: float = 0.0,
        width: int = 0,
        height: int = 0,
        language: str = "",
        sample_rate: int = 16000,
    ):
        self.video_path = video_path
        self.audio_path = audio_path
        self.vocals_path = vocals_path
        self.frames_dir = frames_dir
        self.fps = fps
        self.duration_s = duration_s
        self.width = width
        self.height = height
        self.language = language
        self.sample_rate = sample_rate

        # Upstream results that downstream extractors can read
        self.transcript_events: list[TimelineEvent] = []
        self.speaker_events: list[TimelineEvent] = []
        self.face_events: list[TimelineEvent] = []
        self.scene_boundaries: list[TimelineEvent] = []
        self.all_events: list[TimelineEvent] = []

    def add_results(self, extractor_name: str, events: list[TimelineEvent]) -> None:
        """Register results from an extractor so downstream can use them."""
        self.all_events.extend(events)
        match extractor_name:
            case "transcription":
                self.transcript_events = events
            case "diarization":
                self.speaker_events = events
            case "face_detection" | "face_tracking":
                self.face_events.extend(events)
            case "scene_boundaries":
                self.scene_boundaries = events
