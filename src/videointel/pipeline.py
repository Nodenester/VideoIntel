"""Pipeline orchestrator – runs extractors in dependency-aware phases.

Execution phases (from the architecture doc):
  A: Preprocessing (ffmpeg extract audio + frames, scene detection)
  B: Audio transcription + visual extraction in parallel
  C: Speech emotion + prosody (needs audio)
  D: Face emotion + embeddings (after unloading Whisper to free VRAM)
  E: Derived metrics (turn-taking, pace, latency – CPU only)
  F: NLP (NER, topics, sentiment – CPU + API)
  G: Scene understanding via VLM API
  H: Merge + output
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from videointel.extractors.base import BaseExtractor, ExtractionContext
from videointel.gpu.scheduler import GPUScheduler
from videointel.preprocess import extract_audio, extract_frames, get_video_info
from videointel.schemas.config import VideoIntelConfig
from videointel.schemas.timeline_event import Timeline
from videointel.timeline import build_timeline, save_timeline

logger = logging.getLogger(__name__)


@dataclass
class Phase:
    name: str
    extractors: list[str]
    parallel: bool = True
    description: str = ""


# Default phase ordering
DEFAULT_PHASES = [
    Phase("A", [], description="Preprocessing"),
    Phase("B", ["transcription", "diarization"], parallel=True, description="Audio pipeline"),
    Phase("C", ["source_separation", "speech_emotion", "prosody"], parallel=True, description="Full audio"),
    Phase("D", ["face_detection", "face_tracking", "face_identity", "face_emotion", "body_pose", "ocr", "scene_boundaries"], parallel=True, description="Visual pipeline"),
    Phase("E", ["face_au", "gaze"], parallel=True, description="OpenFace sidecar"),
    Phase("F", ["turn_taking", "speaking_pace", "response_latency"], parallel=True, description="Derived metrics"),
    Phase("G", ["ner", "topics"], parallel=True, description="NLP"),
    Phase("H", ["scene_understanding"], description="VLM scene understanding"),
]


class Pipeline:
    """DAG-based extraction pipeline with GPU-aware scheduling."""

    def __init__(self, config: VideoIntelConfig):
        self.config = config
        self.scheduler = GPUScheduler(
            [g.model_dump() for g in config.gpus] if config.gpus else None
        )
        self.extractors: dict[str, BaseExtractor] = {}
        self.phases = DEFAULT_PHASES

    def register(self, extractor: BaseExtractor) -> None:
        """Register an extractor with the pipeline."""
        self.extractors[extractor.name] = extractor
        self.scheduler.register(extractor)

    def run(
        self,
        video_path: str,
        output_dir: str | None = None,
        phases: list[str] | None = None,
    ) -> Timeline:
        """Execute the full extraction pipeline.

        Args:
            video_path: Path to input video file.
            output_dir: Directory for outputs. Defaults to config value.
            phases: Optional list of phase names to run. None = all.

        Returns:
            Complete Timeline with all extracted events.
        """
        t0 = time.time()
        out = Path(output_dir or self.config.pipeline.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        work_dir = out / "work"
        work_dir.mkdir(exist_ok=True)

        # --- Phase A: Preprocessing ---
        logger.info("Phase A: Preprocessing")
        duration_s, fps, width, height = get_video_info(video_path)
        logger.info(
            "Video: %.1fs, %.1f fps, %dx%d", duration_s, fps, width, height
        )

        audio_path = str(work_dir / "audio.wav")
        extract_audio(video_path, audio_path, sample_rate=self.config.pipeline.audio_sample_rate)

        frames_dir = str(work_dir / "frames")
        extract_frames(
            video_path,
            frames_dir,
            fps=self.config.pipeline.fps_sample,
            max_frames=self.config.pipeline.max_frames,
        )

        context = ExtractionContext(
            video_path=video_path,
            audio_path=audio_path,
            frames_dir=frames_dir,
            fps=fps,
            duration_s=duration_s,
            width=width,
            height=height,
            sample_rate=self.config.pipeline.audio_sample_rate,
        )

        # --- Run phases ---
        all_event_lists: list[list] = []
        active_phases = self.phases if phases is None else [p for p in self.phases if p.name in phases]

        for phase in active_phases:
            if phase.name == "A":
                continue  # Already done above

            # Filter to registered + enabled extractors
            phase_extractors = [
                self.extractors[name]
                for name in phase.extractors
                if name in self.extractors
                and self.config.extractors.get(name, type("X", (), {"enabled": True})()).enabled
            ]

            if not phase_extractors:
                logger.debug("Phase %s: no extractors to run", phase.name)
                continue

            logger.info(
                "Phase %s: %s (%s)",
                phase.name,
                phase.description,
                ", ".join(e.name for e in phase_extractors),
            )

            if phase.parallel and len(phase_extractors) > 1:
                results = self._run_parallel(phase_extractors, context)
            else:
                results = self._run_sequential(phase_extractors, context)

            all_event_lists.extend(results)

        # --- Phase H: Merge + output ---
        logger.info("Phase H: Merging timeline")

        # Cross-reference speakers with transcript
        from videointel.extractors.diarization import assign_speakers_to_transcript
        transcript_lists = [
            el for el in all_event_lists
            if el and el[0].type == "transcript"
        ]
        speaker_lists = [
            el for el in all_event_lists
            if el and el[0].type == "speaker"
        ]
        if transcript_lists and speaker_lists:
            for i, tl in enumerate(transcript_lists):
                for sl in speaker_lists:
                    all_event_lists[all_event_lists.index(tl)] = assign_speakers_to_transcript(tl, sl)

        timeline = build_timeline(
            video_path=video_path,
            duration_s=duration_s,
            fps=fps,
            width=width,
            height=height,
            language=context.language,
            event_lists=all_event_lists,
            metadata={
                "extractors_run": [e.name for e in self.extractors.values()],
                "processing_time_s": round(time.time() - t0, 2),
            },
        )

        # Save
        json_path = out / "timeline.json"
        save_timeline(timeline, json_path)

        # Export subtitles
        from videointel.timeline import export_srt, export_vtt
        export_srt(timeline, out / "subtitles.srt")
        export_vtt(timeline, out / "subtitles.vtt")

        self.scheduler.unload_all()
        elapsed = time.time() - t0
        logger.info("Pipeline complete in %.1fs (%d events)", elapsed, len(timeline.events))
        return timeline

    def _run_parallel(
        self,
        extractors: list[BaseExtractor],
        context: ExtractionContext,
    ) -> list[list]:
        """Run extractors in parallel using threads."""
        results = []
        with ThreadPoolExecutor(max_workers=len(extractors)) as pool:
            futures = {}
            for ext in extractors:
                self.scheduler.load(ext)
                futures[pool.submit(self._run_one, ext, context)] = ext.name

            for future in as_completed(futures):
                name = futures[future]
                try:
                    events = future.result()
                    context.add_results(name, events)
                    results.append(events)
                except Exception as e:
                    logger.error("Extractor %s failed: %s", name, e, exc_info=True)
                    results.append([])

        return results

    def _run_sequential(
        self,
        extractors: list[BaseExtractor],
        context: ExtractionContext,
    ) -> list[list]:
        """Run extractors sequentially."""
        results = []
        for ext in extractors:
            try:
                self.scheduler.load(ext)
                events = self._run_one(ext, context)
                context.add_results(ext.name, events)
                results.append(events)
            except Exception as e:
                logger.error("Extractor %s failed: %s", ext.name, e, exc_info=True)
                results.append([])
        return results

    def _run_one(
        self,
        extractor: BaseExtractor,
        context: ExtractionContext,
    ) -> list:
        """Run a single extractor with timing."""
        t0 = time.time()
        events = extractor.extract(context)
        elapsed = time.time() - t0
        logger.info(
            "  %s: %d events in %.1fs",
            extractor.name,
            len(events),
            elapsed,
        )
        return events
