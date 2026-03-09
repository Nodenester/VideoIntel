"""Tests for configuration system."""

import tempfile
from pathlib import Path

import yaml

from videointel.schemas.config import VideoIntelConfig, ExtractorConfig


def test_default_config():
    cfg = VideoIntelConfig()
    assert cfg.pipeline.audio_sample_rate == 16000
    assert cfg.pipeline.fps_sample == 2.0


def test_from_yaml():
    data = {
        "pipeline": {"fps_sample": 1.0, "batch_size": 4},
        "extractors": {
            "transcription": {"enabled": True, "device": "cuda:0", "vram_gb": 3.2},
            "diarization": {"enabled": False},
        },
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        f.flush()
        cfg = VideoIntelConfig.from_yaml(f.name)

    assert cfg.pipeline.fps_sample == 1.0
    assert cfg.pipeline.batch_size == 4
    assert cfg.extractors["transcription"].device == "cuda:0"
    assert cfg.extractors["diarization"].enabled is False

    Path(f.name).unlink()


def test_extractor_config_defaults():
    cfg = ExtractorConfig()
    assert cfg.enabled is True
    assert cfg.device == "cpu"
    assert cfg.vram_gb == 0.0
