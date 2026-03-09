"""Pydantic models for the unified timeline event format.

Every extractor produces TimelineEvent instances. The `data` field holds
extractor-specific payload validated by a discriminated union on `type`.
"""

from __future__ import annotations

import enum
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field


class EventType(str, enum.Enum):
    TRANSCRIPT = "transcript"
    SPEAKER = "speaker"
    SPEECH_EMOTION = "speech_emotion"
    PROSODY = "prosody"
    TURN_TAKING = "turn_taking"
    SPEAKING_PACE = "speaking_pace"
    RESPONSE_LATENCY = "response_latency"
    FACE_DETECTION = "face_detection"
    FACE_TRACK = "face_track"
    FACE_IDENTITY = "face_identity"
    FACE_AU = "face_au"
    FACE_EMOTION = "face_emotion"
    GAZE = "gaze"
    BODY_POSE = "body_pose"
    SCENE_BOUNDARY = "scene_boundary"
    OCR = "ocr"
    NER = "ner"
    TOPIC = "topic"
    SCENE_DESCRIPTION = "scene_description"
    SOURCE_SEPARATION = "source_separation"


# --- Extractor-specific data payloads ---


class TranscriptData(BaseModel):
    type: Literal["transcript"] = "transcript"
    text: str
    language: str
    words: list[WordTiming] = Field(default_factory=list)


class WordTiming(BaseModel):
    word: str
    start_s: float
    end_s: float
    confidence: float = 1.0


class SpeakerData(BaseModel):
    type: Literal["speaker"] = "speaker"
    label: str  # e.g. "SPEAKER_00"


class SpeechEmotionData(BaseModel):
    type: Literal["speech_emotion"] = "speech_emotion"
    emotion: str
    scores: dict[str, float] = Field(default_factory=dict)


class ProsodyData(BaseModel):
    type: Literal["prosody"] = "prosody"
    pitch_mean: float = 0.0
    pitch_std: float = 0.0
    energy_mean: float = 0.0
    energy_std: float = 0.0
    speaking_rate: float = 0.0
    features: dict[str, float] = Field(default_factory=dict)


class TurnTakingData(BaseModel):
    type: Literal["turn_taking"] = "turn_taking"
    from_speaker: str
    to_speaker: str
    overlap_s: float = 0.0


class SpeakingPaceData(BaseModel):
    type: Literal["speaking_pace"] = "speaking_pace"
    words_per_minute: float
    syllables_per_second: float = 0.0


class ResponseLatencyData(BaseModel):
    type: Literal["response_latency"] = "response_latency"
    from_speaker: str
    to_speaker: str
    latency_s: float


class FaceDetectionData(BaseModel):
    type: Literal["face_detection"] = "face_detection"
    bbox: list[float]  # [x1, y1, x2, y2] normalized 0-1
    detection_score: float


class FaceTrackData(BaseModel):
    type: Literal["face_track"] = "face_track"
    bbox: list[float]
    track_id: int


class FaceIdentityData(BaseModel):
    type: Literal["face_identity"] = "face_identity"
    cluster_id: int
    embedding_norm: float = 0.0


class FaceAUData(BaseModel):
    type: Literal["face_au"] = "face_au"
    action_units: dict[str, float]  # AU01_r -> intensity


class FaceEmotionData(BaseModel):
    type: Literal["face_emotion"] = "face_emotion"
    emotions: dict[str, float]  # up to 40 categories
    dominant: str


class GazeData(BaseModel):
    type: Literal["gaze"] = "gaze"
    gaze_angle_x: float  # radians
    gaze_angle_y: float
    eye_contact: bool = False


class BodyPoseData(BaseModel):
    type: Literal["body_pose"] = "body_pose"
    keypoints: list[list[float]]  # [[x, y, conf], ...]
    gesture: str = ""


class SceneBoundaryData(BaseModel):
    type: Literal["scene_boundary"] = "scene_boundary"
    transition: str = "cut"  # cut, dissolve, fade


class OCRData(BaseModel):
    type: Literal["ocr"] = "ocr"
    text: str
    bbox: list[float] = Field(default_factory=list)
    language: str = ""


class NERData(BaseModel):
    type: Literal["ner"] = "ner"
    entity: str
    label: str  # PERSON, ORG, LOC, etc.
    source_text: str = ""


class TopicData(BaseModel):
    type: Literal["topic"] = "topic"
    topic: str
    keywords: list[str] = Field(default_factory=list)
    sentiment: float = 0.0  # -1 to 1
    is_question: bool = False


class SceneDescriptionData(BaseModel):
    type: Literal["scene_description"] = "scene_description"
    description: str
    objects: list[str] = Field(default_factory=list)
    setting: str = ""
    embedding: list[float] = Field(default_factory=list)


class SourceSeparationData(BaseModel):
    type: Literal["source_separation"] = "source_separation"
    vocals_path: str
    accompaniment_path: str
    snr_db: float = 0.0


# Discriminated union of all data payloads
EventData = Annotated[
    Union[
        TranscriptData,
        SpeakerData,
        SpeechEmotionData,
        ProsodyData,
        TurnTakingData,
        SpeakingPaceData,
        ResponseLatencyData,
        FaceDetectionData,
        FaceTrackData,
        FaceIdentityData,
        FaceAUData,
        FaceEmotionData,
        GazeData,
        BodyPoseData,
        SceneBoundaryData,
        OCRData,
        NERData,
        TopicData,
        SceneDescriptionData,
        SourceSeparationData,
    ],
    Field(discriminator="type"),
]


class TimelineEvent(BaseModel):
    """A single event on the unified timeline."""

    start_s: float
    end_s: float
    type: EventType
    source: str  # extractor name that produced this
    confidence: float = 1.0
    speaker_id: str | None = None
    face_track_id: int | None = None
    data: EventData

    model_config = {"use_enum_values": True}


class Timeline(BaseModel):
    """Complete extraction output."""

    video_path: str
    duration_s: float
    fps: float = 0.0
    width: int = 0
    height: int = 0
    language: str = ""
    events: list[TimelineEvent] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def events_by_type(self, event_type: EventType | str) -> list[TimelineEvent]:
        t = event_type if isinstance(event_type, str) else event_type.value
        return [e for e in self.events if e.type == t]

    def events_in_range(self, start: float, end: float) -> list[TimelineEvent]:
        return [e for e in self.events if e.end_s > start and e.start_s < end]

    def sort(self) -> None:
        self.events.sort(key=lambda e: (e.start_s, e.end_s))


# Fix forward reference
TranscriptData.model_rebuild()
