"""Tests for timeline event schemas."""

from videointel.schemas.timeline_event import (
    EventType,
    Timeline,
    TimelineEvent,
    TranscriptData,
    SpeakerData,
    SpeechEmotionData,
    WordTiming,
)


def test_transcript_event():
    event = TimelineEvent(
        start_s=1.0,
        end_s=3.5,
        type=EventType.TRANSCRIPT,
        source="transcription",
        confidence=0.95,
        speaker_id="SPEAKER_00",
        data=TranscriptData(
            text="Hello world",
            language="en",
            words=[
                WordTiming(word="Hello", start_s=1.0, end_s=1.5, confidence=0.99),
                WordTiming(word="world", start_s=1.6, end_s=2.0, confidence=0.97),
            ],
        ),
    )
    assert event.type == "transcript"
    assert event.data.text == "Hello world"
    assert len(event.data.words) == 2


def test_speaker_event():
    event = TimelineEvent(
        start_s=0.0,
        end_s=5.0,
        type=EventType.SPEAKER,
        source="diarization",
        speaker_id="SPEAKER_01",
        data=SpeakerData(label="SPEAKER_01"),
    )
    assert event.speaker_id == "SPEAKER_01"


def test_timeline_events_by_type():
    timeline = Timeline(
        video_path="test.mp4",
        duration_s=10.0,
        events=[
            TimelineEvent(
                start_s=0, end_s=5,
                type=EventType.TRANSCRIPT,
                source="transcription",
                data=TranscriptData(text="Hello", language="en"),
            ),
            TimelineEvent(
                start_s=0, end_s=5,
                type=EventType.SPEAKER,
                source="diarization",
                data=SpeakerData(label="SPEAKER_00"),
            ),
            TimelineEvent(
                start_s=5, end_s=10,
                type=EventType.TRANSCRIPT,
                source="transcription",
                data=TranscriptData(text="World", language="en"),
            ),
        ],
    )
    assert len(timeline.events_by_type("transcript")) == 2
    assert len(timeline.events_by_type("speaker")) == 1
    assert len(timeline.events_in_range(4.0, 6.0)) == 3


def test_timeline_sort():
    timeline = Timeline(
        video_path="test.mp4",
        duration_s=10.0,
        events=[
            TimelineEvent(
                start_s=5, end_s=10,
                type=EventType.TRANSCRIPT,
                source="t",
                data=TranscriptData(text="B", language="en"),
            ),
            TimelineEvent(
                start_s=0, end_s=5,
                type=EventType.TRANSCRIPT,
                source="t",
                data=TranscriptData(text="A", language="en"),
            ),
        ],
    )
    timeline.sort()
    assert timeline.events[0].data.text == "A"
    assert timeline.events[1].data.text == "B"


def test_serialization_roundtrip():
    event = TimelineEvent(
        start_s=1.0,
        end_s=3.5,
        type=EventType.SPEECH_EMOTION,
        source="speech_emotion",
        confidence=0.85,
        data=SpeechEmotionData(
            emotion="happy",
            scores={"happy": 0.85, "neutral": 0.15},
        ),
    )
    json_data = event.model_dump(mode="json")
    restored = TimelineEvent.model_validate(json_data)
    assert restored.data.emotion == "happy"
    assert restored.data.scores["happy"] == 0.85
