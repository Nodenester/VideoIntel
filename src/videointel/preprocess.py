"""Preprocessing: extract audio, sample frames via ffmpeg."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def probe_video(video_path: str) -> dict:
    """Get video metadata via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def get_video_info(video_path: str) -> tuple[float, float, int, int]:
    """Return (duration_s, fps, width, height) for a video file."""
    probe = probe_video(video_path)
    duration = float(probe.get("format", {}).get("duration", 0))
    fps = 0.0
    width = 0
    height = 0
    for stream in probe.get("streams", []):
        if stream.get("codec_type") == "video":
            width = int(stream.get("width", 0))
            height = int(stream.get("height", 0))
            r_frame_rate = stream.get("r_frame_rate", "0/1")
            num, den = r_frame_rate.split("/")
            if int(den) > 0:
                fps = int(num) / int(den)
            break
    return duration, fps, width, height


def extract_audio(
    video_path: str,
    output_path: str,
    sample_rate: int = 16000,
    mono: bool = True,
) -> str:
    """Extract audio from video to WAV."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
    ]
    if mono:
        cmd += ["-ac", "1"]
    cmd.append(output_path)
    logger.info("Extracting audio: %s → %s", video_path, output_path)
    subprocess.run(cmd, capture_output=True, check=True)
    return output_path


def extract_frames(
    video_path: str,
    output_dir: str,
    fps: float = 2.0,
    max_frames: int = 0,
) -> str:
    """Extract frames at a given FPS."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vf", f"fps={fps}",
    ]
    if max_frames > 0:
        cmd += ["-vframes", str(max_frames)]
    cmd.append(str(out / "frame_%06d.jpg"))
    logger.info("Extracting frames at %.1f fps → %s", fps, output_dir)
    subprocess.run(cmd, capture_output=True, check=True)
    return output_dir


def extract_audio_full(
    video_path: str,
    output_path: str,
) -> str:
    """Extract full-quality stereo audio for source separation."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        "-ac", "2",
        output_path,
    ]
    logger.info("Extracting full audio: %s → %s", video_path, output_path)
    subprocess.run(cmd, capture_output=True, check=True)
    return output_path
