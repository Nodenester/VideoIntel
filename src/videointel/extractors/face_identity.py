"""Extractor #11: Face identity clustering via ArcFace (buffalo_l)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.schemas.timeline_event import (
    EventType,
    FaceIdentityData,
    TimelineEvent,
)

if TYPE_CHECKING:
    from videointel.schemas.config import ExtractorConfig, VideoIntelConfig

logger = logging.getLogger(__name__)


class FaceIdentityExtractor(BaseExtractor):
    name = "face_identity"
    version = "0.1.0"
    vram_gb = 0.3

    def __init__(self, config: ExtractorConfig, global_config: VideoIntelConfig | None = None):
        super().__init__(config, global_config)
        self._similarity_threshold = config.params.get("similarity_threshold", 0.5)

    def load_model(self) -> None:
        from insightface.app import FaceAnalysis

        ctx_id = int(self.device.split(":")[1]) if "cuda" in self.device else -1
        logger.info("Loading ArcFace for identity on %s", self.device)
        self._model = FaceAnalysis(
            name="buffalo_l",
            providers=["CUDAExecutionProvider"] if ctx_id >= 0 else ["CPUExecutionProvider"],
        )
        self._model.prepare(ctx_id=ctx_id, det_size=(640, 640))
        self._loaded = True

    def extract(self, context: ExtractionContext) -> list[TimelineEvent]:
        if not self._loaded:
            self.load_model()

        frames_dir = Path(context.frames_dir)
        frame_files = sorted(frames_dir.glob("frame_*.jpg"))
        if not frame_files:
            return []

        fps_sample = len(frame_files) / context.duration_s if context.duration_s > 0 else 2.0

        # Collect embeddings across frames
        all_embeddings: list[tuple[float, np.ndarray, int]] = []  # (time, embedding, face_idx)

        for i, frame_path in enumerate(frame_files):
            t = i / fps_sample
            img = cv2.imread(str(frame_path))
            if img is None:
                continue

            faces = self._model.get(img)
            for j, face in enumerate(faces):
                if face.embedding is not None:
                    all_embeddings.append((t, face.embedding, j))

        if not all_embeddings:
            return []

        # Simple clustering: assign IDs based on cosine similarity
        clusters: list[list[int]] = []
        cluster_centroids: list[np.ndarray] = []

        for idx, (t, emb, face_idx) in enumerate(all_embeddings):
            emb_norm = emb / (np.linalg.norm(emb) + 1e-8)
            assigned = False

            for c_idx, centroid in enumerate(cluster_centroids):
                sim = float(np.dot(emb_norm, centroid))
                if sim > self._similarity_threshold:
                    clusters[c_idx].append(idx)
                    # Update centroid (running average)
                    n = len(clusters[c_idx])
                    cluster_centroids[c_idx] = (centroid * (n - 1) + emb_norm) / n
                    assigned = True
                    break

            if not assigned:
                clusters.append([idx])
                cluster_centroids.append(emb_norm)

        # Generate events
        events: list[TimelineEvent] = []
        for cluster_id, member_indices in enumerate(clusters):
            for idx in member_indices:
                t, emb, face_idx = all_embeddings[idx]
                events.append(
                    TimelineEvent(
                        start_s=t,
                        end_s=t + (1.0 / fps_sample),
                        type=EventType.FACE_IDENTITY,
                        source=self.name,
                        confidence=1.0,
                        data=FaceIdentityData(
                            cluster_id=cluster_id,
                            embedding_norm=float(np.linalg.norm(emb)),
                        ),
                    )
                )

        logger.info("Face identity: %d faces in %d clusters", len(events), len(clusters))
        return events
