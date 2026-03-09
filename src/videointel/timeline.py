"""Timeline merger – combines events from all extractors into a unified timeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from videointel.schemas.timeline_event import Timeline, TimelineEvent

logger = logging.getLogger(__name__)


def merge_events(event_lists: list[list[TimelineEvent]]) -> list[TimelineEvent]:
    """Merge multiple event lists, deduplicate, and sort by time."""
    all_events: list[TimelineEvent] = []
    for events in event_lists:
        all_events.extend(events)
    all_events.sort(key=lambda e: (e.start_s, e.end_s, e.type))
    return all_events


def build_timeline(
    video_path: str,
    duration_s: float,
    fps: float,
    width: int,
    height: int,
    language: str,
    event_lists: list[list[TimelineEvent]],
    metadata: dict | None = None,
) -> Timeline:
    """Assemble a complete Timeline from extraction results."""
    events = merge_events(event_lists)
    return Timeline(
        video_path=video_path,
        duration_s=duration_s,
        fps=fps,
        width=width,
        height=height,
        language=language,
        events=events,
        metadata=metadata or {},
    )


def save_timeline(timeline: Timeline, output_path: str | Path) -> Path:
    """Write timeline to JSON file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = timeline.model_dump(mode="json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info("Saved timeline: %s (%d events)", out, len(timeline.events))
    return out


def load_timeline(path: str | Path) -> Timeline:
    """Load timeline from JSON file."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return Timeline.model_validate(data)


def export_srt(timeline: Timeline, output_path: str | Path) -> Path:
    """Export transcript events as SRT subtitle file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    transcript_events = timeline.events_by_type("transcript")
    lines = []
    for i, event in enumerate(transcript_events, 1):
        start = _format_srt_time(event.start_s)
        end = _format_srt_time(event.end_s)
        text = event.data.text if hasattr(event.data, "text") else ""
        speaker_prefix = f"[{event.speaker_id}] " if event.speaker_id else ""
        lines.append(f"{i}\n{start} --> {end}\n{speaker_prefix}{text}\n")

    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info("Exported SRT: %s (%d subtitles)", out, len(transcript_events))
    return out


def export_vtt(timeline: Timeline, output_path: str | Path) -> Path:
    """Export transcript events as WebVTT subtitle file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    transcript_events = timeline.events_by_type("transcript")
    lines = ["WEBVTT", ""]
    for i, event in enumerate(transcript_events, 1):
        start = _format_vtt_time(event.start_s)
        end = _format_vtt_time(event.end_s)
        text = event.data.text if hasattr(event.data, "text") else ""
        speaker_prefix = f"<v {event.speaker_id}>" if event.speaker_id else ""
        lines.append(f"{i}\n{start} --> {end}\n{speaker_prefix}{text}\n")

    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info("Exported VTT: %s (%d cues)", out, len(transcript_events))
    return out


def _format_srt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_vtt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
