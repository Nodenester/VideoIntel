"""Tests for timeline merger and export."""

import json
import tempfile
from pathlib import Path

from videointel.schemas.timeline_event import (
    EventType,
    Timeline,
    TimelineEvent,
    TranscriptData,
    SpeakerData,
)
from videointel.timeline import (
    merge_events,
    build_timeline,
    save_timeline,
    load_timeline,
    export_srt,
    export_vtt,
)


def test_merge_events():
    list1 = [
        TimelineEvent(start_s=5, end_s=10, type=EventType.TRANSCRIPT, source="t", data=TranscriptData(text="B", language="en")),
    ]
    list2 = [
        TimelineEvent(start_s=0, end_s=5, type=EventType.TRANSCRIPT, source="t", data=TranscriptData(text="A", language="en")),
    ]

    merged = merge_events([list1, list2])
    assert len(merged) == 2
    assert merged[0].start_s == 0  # Sorted


def test_save_and_load():
    timeline = Timeline(
        video_path="test.mp4",
        duration_s=10.0,
        language="en",
        events=[
            TimelineEvent(start_s=0, end_s=5, type=EventType.TRANSCRIPT, source="t", data=TranscriptData(text="Hello", language="en")),
        ],
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "timeline.json"
        save_timeline(timeline, path)

        loaded = load_timeline(path)
        assert loaded.video_path == "test.mp4"
        assert len(loaded.events) == 1
        assert loaded.events[0].data.text == "Hello"


def test_export_srt():
    timeline = Timeline(
        video_path="test.mp4",
        duration_s=10.0,
        events=[
            TimelineEvent(start_s=1.5, end_s=4.2, type=EventType.TRANSCRIPT, source="t", speaker_id="SPEAKER_00", data=TranscriptData(text="Hello world", language="en")),
        ],
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "out.srt"
        export_srt(timeline, path)
        content = path.read_text()
        assert "Hello world" in content
        assert "00:00:01,500" in content
        assert "SPEAKER_00" in content


def test_export_vtt():
    timeline = Timeline(
        video_path="test.mp4",
        duration_s=10.0,
        events=[
            TimelineEvent(start_s=0, end_s=3, type=EventType.TRANSCRIPT, source="t", data=TranscriptData(text="Test subtitle", language="en")),
        ],
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "out.vtt"
        export_vtt(timeline, path)
        content = path.read_text()
        assert content.startswith("WEBVTT")
        assert "Test subtitle" in content
