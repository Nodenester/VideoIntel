"""Extractor #20: Scene understanding via VLM API + SigLIP2 embeddings."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    SceneDescriptionData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)

SCENE_PROMPT = """Analyze this video frame. Provide a structured JSON response:
{
  "description": "One-sentence description of the scene",
  "objects": ["list", "of", "visible", "objects"],
  "setting": "indoor/outdoor/studio/etc",
  "people_count": 0,
  "activity": "What is happening in the scene"
}
Only return the JSON, no other text."""


class SceneUnderstandingExtractor(BaseExtractor):
    name = "scene_understanding"
    version = "0.1.0"
    vram_gb = 1.6

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._siglip_model = config.params.get("siglip_model", "google/siglip2-so400m-patch14-384")
        self._embedding_model = None
        self._embedding_processor = None

    def load_model(self) -> None:
        # Load SigLIP2 for embeddings
        import torch
        from transformers import AutoModel, AutoProcessor

        logger.info("Loading SigLIP2 for scene embeddings on %s", self.device)
        self._embedding_processor = AutoProcessor.from_pretrained(self._siglip_model)
        self._embedding_model = AutoModel.from_pretrained(self._siglip_model)
        if self.device.startswith("cuda"):
            self._embedding_model.to(torch.device(self.device))
        self._embedding_model.eval()
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        if not self._loaded:
            self.load_model()

        frames_dir = Path(context.frames_dir)
        frame_files = sorted(frames_dir.glob("frame_*.jpg"))
        if not frame_files:
            return []

        # Use scene boundaries to pick representative frames
        scene_frames = self._pick_scene_frames(frame_files, context)
        fps_sample = len(frame_files) / context.duration_s if context.duration_s > 0 else 2.0

        events: list[TimelineEvent] = []
        for frame_idx, frame_path in scene_frames:
            t = frame_idx / fps_sample

            # Get embedding
            embedding = self._get_embedding(str(frame_path))

            # Get VLM description
            description = ""
            objects = []
            setting = ""

            if self.global_config and self.global_config.providers.roles.get("vision"):
                try:
                    from videointel.providers.base import get_provider
                    import json

                    provider = get_provider("vision", self.global_config.providers)
                    response = provider.vision(SCENE_PROMPT, [str(frame_path)])

                    data = json.loads(response)
                    description = data.get("description", "")
                    objects = data.get("objects", [])
                    setting = data.get("setting", "")
                except Exception as e:
                    logger.warning("VLM scene analysis failed for frame %d: %s", frame_idx, e)

            events.append(
                TimelineEvent(
                    start_s=t,
                    end_s=t + (1.0 / fps_sample),
                    type=EventType.SCENE_DESCRIPTION,
                    source=self.name,
                    confidence=1.0,
                    data=SceneDescriptionData(
                        description=description,
                        objects=objects,
                        setting=setting,
                        embedding=embedding,
                    ),
                )
            )

        logger.info("Scene understanding: %d scenes analyzed", len(events))
        return events

    def _pick_scene_frames(
        self,
        frame_files: list[Path],
        context: ExtractionContext,
    ) -> list[tuple[int, Path]]:
        """Pick representative frames – one per scene or evenly spaced."""
        if context.scene_boundaries:
            fps_sample = len(frame_files) / context.duration_s if context.duration_s > 0 else 2.0
            picks = []
            for scene in context.scene_boundaries:
                mid_time = (scene.start_s + scene.end_s) / 2
                frame_idx = int(mid_time * fps_sample)
                if 0 <= frame_idx < len(frame_files):
                    picks.append((frame_idx, frame_files[frame_idx]))
            return picks if picks else [(0, frame_files[0])]

        # Evenly spaced: ~1 per 10 seconds
        step = max(1, len(frame_files) // max(1, int(context.duration_s / 10)))
        return [(i, frame_files[i]) for i in range(0, len(frame_files), step)]

    def _get_embedding(self, image_path: str) -> list[float]:
        """Get SigLIP2 embedding for an image."""
        import torch
        from PIL import Image

        try:
            image = Image.open(image_path).convert("RGB")
            inputs = self._embedding_processor(images=image, return_tensors="pt")
            if self.device.startswith("cuda"):
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._embedding_model.get_image_features(**inputs)

            embedding = outputs[0].cpu().numpy().tolist()
            return embedding
        except Exception as e:
            logger.warning("SigLIP2 embedding failed: %s", e)
            return []

    def unload_model(self) -> None:
        if self._embedding_model is not None:
            del self._embedding_model
            self._embedding_model = None
        if self._embedding_processor is not None:
            del self._embedding_processor
            self._embedding_processor = None
        super().unload_model()
