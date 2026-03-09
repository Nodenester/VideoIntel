"""Video downloading – YouTube, Twitch, Twitter/X, and 1000+ other sites via yt-dlp.

Handles:
  - YouTube videos, shorts, playlists
  - Twitch VODs and clips
  - Twitter/X videos
  - Any site yt-dlp supports (1000+)
  - Direct URLs to video files
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


def is_url(s: str) -> bool:
    """Check if a string looks like a URL."""
    try:
        result = urlparse(s)
        return result.scheme in ("http", "https") and bool(result.netloc)
    except Exception:
        return False


def is_direct_video_url(url: str) -> bool:
    """Check if URL points directly to a video file."""
    path = urlparse(url).path.lower()
    return any(path.endswith(ext) for ext in (".mp4", ".mkv", ".webm", ".avi", ".mov", ".flv"))


def sanitize_filename(title: str) -> str:
    """Make a string safe for use as a filename."""
    clean = re.sub(r'[<>:"/\\|?*]', '', title)
    clean = re.sub(r'\s+', '_', clean.strip())
    return clean[:120]  # cap length


def get_video_title(url: str) -> str:
    """Get video title from URL without downloading."""
    try:
        result = subprocess.run(
            ["yt-dlp", "--get-title", "--no-warnings", url],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    # Fallback: use URL hostname + path
    parsed = urlparse(url)
    return sanitize_filename(parsed.netloc + parsed.path.split("/")[-1])


def download_video(
    url: str,
    output_dir: str | Path,
    filename: str | None = None,
    max_height: int = 1080,
    audio_only: bool = False,
) -> Path:
    """Download a video from URL using yt-dlp.

    Args:
        url: Video URL (YouTube, Twitch, Twitter, etc.)
        output_dir: Directory to save the downloaded video
        filename: Optional output filename (without extension). Auto-detected if None.
        max_height: Max video height (default 1080p)
        audio_only: If True, download audio stream only

    Returns:
        Path to the downloaded file
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if filename:
        template = str(out / f"{sanitize_filename(filename)}.%(ext)s")
    else:
        template = str(out / "%(title)s.%(ext)s")

    cmd = [
        "yt-dlp",
        "--no-warnings",
        "--no-playlist",  # single video only (use download_playlist for lists)
        "-o", template,
        "--print", "after_move:filepath",  # print final path
    ]

    if audio_only:
        cmd += ["-x", "--audio-format", "wav"]
    else:
        # Best video up to max_height + best audio, merge to mp4
        cmd += [
            "-f", f"bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]",
            "--merge-output-format", "mp4",
        ]

    cmd.append(url)

    logger.info("Downloading: %s", url)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

    if result.returncode != 0:
        error = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"yt-dlp failed: {error}")

    # Parse the output path from --print
    downloaded_path = result.stdout.strip().split("\n")[-1]
    path = Path(downloaded_path)

    if not path.exists():
        # Fallback: find the file in output_dir
        files = sorted(out.glob("*.*"), key=lambda f: f.stat().st_mtime, reverse=True)
        video_exts = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".wav", ".mp3"}
        for f in files:
            if f.suffix.lower() in video_exts:
                path = f
                break
        else:
            raise RuntimeError(f"Download succeeded but can't find file in {out}")

    logger.info("Downloaded: %s (%.1f MB)", path.name, path.stat().st_size / (1024 * 1024))
    return path


def download_playlist(
    url: str,
    output_dir: str | Path,
    max_videos: int = 0,
    max_height: int = 1080,
) -> list[Path]:
    """Download all videos from a playlist.

    Args:
        url: Playlist URL
        output_dir: Directory to save downloaded videos
        max_videos: Max number of videos to download (0 = all)
        max_height: Max video height

    Returns:
        List of paths to downloaded files
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    template = str(out / "%(playlist_index)03d_%(title)s.%(ext)s")

    cmd = [
        "yt-dlp",
        "--no-warnings",
        "--yes-playlist",
        "-o", template,
        "-f", f"bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]",
        "--merge-output-format", "mp4",
        "--print", "after_move:filepath",
    ]

    if max_videos > 0:
        cmd += ["--max-downloads", str(max_videos)]

    cmd.append(url)

    logger.info("Downloading playlist: %s (max %s videos)", url, max_videos or "all")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)

    # Collect all downloaded file paths
    paths = []
    for line in result.stdout.strip().split("\n"):
        line = line.strip()
        if line and Path(line).exists():
            paths.append(Path(line))

    if not paths:
        # Fallback
        video_exts = {".mp4", ".mkv", ".webm"}
        paths = sorted(
            [f for f in out.iterdir() if f.suffix.lower() in video_exts],
            key=lambda f: f.name,
        )

    logger.info("Playlist: downloaded %d videos", len(paths))
    return paths


def check_ytdlp_installed() -> bool:
    """Check if yt-dlp is available."""
    try:
        result = subprocess.run(
            ["yt-dlp", "--version"],
            capture_output=True, text=True, timeout=10,
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False
