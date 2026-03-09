"""CLI entrypoint for VideoIntel.

Usage:
    videointel extract video.mp4
    videointel extract --url "https://youtube.com/watch?v=..."
    videointel extract --url "https://youtube.com/watch?v=..." --config configs/presets/quick.yaml
    videointel batch urls.txt
    videointel batch ./videos/
    videointel watch ./incoming/ --output ./results/
    videointel info video.mp4
    videointel dashboard output/timeline.json
    videointel setup
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import click
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table

console = Console()


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False, show_time=False)],
    )


@click.group()
@click.version_option(package_name="videointel")
def main():
    """VideoIntel – Full video intelligence extraction."""


# ─── EXTRACT ─── #

@main.command()
@click.argument("video", type=click.Path(), required=False)
@click.option("--url", "-u", type=str, default=None, help="Download from URL (YouTube, Twitch, Twitter, etc.)")
@click.option("--config", "-c", type=click.Path(), default=None, help="Override config YAML")
@click.option("--output", "-o", type=click.Path(), default=None, help="Output directory")
@click.option("--phases", "-p", type=str, default=None, help="Comma-separated phase names (A,B,C...)")
@click.option("--keep-video/--no-keep-video", default=True, help="Keep downloaded video after extraction")
@click.option("--verbose", "-v", is_flag=True, help="Debug logging")
def extract(
    video: str | None,
    url: str | None,
    config: str | None,
    output: str | None,
    phases: str | None,
    keep_video: bool,
    verbose: bool,
):
    """Extract intelligence from a video file or URL.

    Examples:

        videointel extract video.mp4

        videointel extract --url "https://youtube.com/watch?v=abc123"

        videointel extract --url "https://youtu.be/abc" --config configs/presets/quick.yaml
    """
    setup_logging(verbose)
    logger = logging.getLogger("videointel")

    if not video and not url:
        console.print("[red]Error:[/red] Provide a VIDEO path or --url")
        raise SystemExit(1)

    # Download if URL
    video_path = _resolve_video(video, url, output, logger)

    # Run extraction
    timeline = _run_extraction(video_path, config, output, phases, logger)

    # Summary
    _print_summary(timeline, output or str(_output_dir_for(video_path)))

    # Cleanup
    if url and not keep_video:
        Path(video_path).unlink(missing_ok=True)
        logger.info("Cleaned up downloaded video")


# ─── BATCH ─── #

@main.command()
@click.argument("source", type=click.Path())
@click.option("--config", "-c", type=click.Path(), default=None, help="Override config YAML")
@click.option("--output", "-o", type=click.Path(), default=None, help="Base output directory")
@click.option("--max-videos", type=int, default=0, help="Max videos to process (0 = all)")
@click.option("--verbose", "-v", is_flag=True, help="Debug logging")
def batch(source: str, config: str | None, output: str | None, max_videos: int, verbose: bool):
    """Process multiple videos from a file, directory, or playlist URL.

    SOURCE can be:

        urls.txt        - Text file with one URL/path per line

        ./videos/       - Directory of video files

        playlist URL    - YouTube/Twitch playlist
    """
    setup_logging(verbose)
    logger = logging.getLogger("videointel")

    # Resolve source to a list of video paths/URLs
    items = _resolve_batch_source(source, output, max_videos, logger)

    if not items:
        console.print("[yellow]No videos found to process.[/yellow]")
        return

    console.print(f"\n[bold]VideoIntel Batch[/bold] — {len(items)} videos\n")

    results = Table(title="Batch Results")
    results.add_column("#", style="dim", width=4)
    results.add_column("Video", style="cyan")
    results.add_column("Events", justify="right", style="green")
    results.add_column("Time", justify="right", style="yellow")
    results.add_column("Status", style="bold")

    for i, item in enumerate(items, 1):
        t0 = time.time()
        try:
            video_path = _resolve_video(
                item if not _is_url(item) else None,
                item if _is_url(item) else None,
                output, logger,
            )
            video_name = Path(video_path).stem
            out_dir = str(Path(output or "output") / video_name)
            timeline = _run_extraction(video_path, config, out_dir, None, logger)
            elapsed = time.time() - t0
            results.add_row(
                str(i), video_name,
                str(len(timeline.events)),
                f"{elapsed:.0f}s",
                "[green]OK[/green]",
            )
        except Exception as e:
            elapsed = time.time() - t0
            results.add_row(str(i), str(item)[:40], "—", f"{elapsed:.0f}s", f"[red]FAIL: {e}[/red]")
            logger.error("Failed: %s — %s", item, e)

    console.print(results)


# ─── WATCH ─── #

@main.command()
@click.argument("directory", type=click.Path(exists=True))
@click.option("--config", "-c", type=click.Path(), default=None, help="Override config YAML")
@click.option("--output", "-o", type=click.Path(), default=None, help="Base output directory")
@click.option("--interval", type=int, default=5, help="Poll interval in seconds")
@click.option("--verbose", "-v", is_flag=True, help="Debug logging")
def watch(directory: str, config: str | None, output: str | None, interval: int, verbose: bool):
    """Watch a folder for new video files and auto-process them.

    Drop any video into DIRECTORY and it gets extracted automatically.
    Results go into OUTPUT/video_name/.

    Press Ctrl+C to stop.
    """
    setup_logging(verbose)
    logger = logging.getLogger("videointel")

    watch_dir = Path(directory)
    out_base = Path(output) if output else _find_project_root() / "output"
    processed_file = out_base / ".processed"
    processed_file.parent.mkdir(parents=True, exist_ok=True)

    # Load already-processed list
    processed: set[str] = set()
    if processed_file.exists():
        processed = set(processed_file.read_text().strip().splitlines())

    VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".flv", ".wmv", ".m4v"}

    console.print(Panel(
        f"Watching: [bold]{watch_dir}[/bold]\n"
        f"Output:   [bold]{out_base}[/bold]\n"
        f"Polling every {interval}s — drop videos into the folder\n"
        f"Press [bold]Ctrl+C[/bold] to stop",
        title="VideoIntel Watch Mode",
        border_style="cyan",
    ))

    try:
        while True:
            # Scan for new videos
            for f in sorted(watch_dir.iterdir()):
                if not f.is_file():
                    continue
                if f.suffix.lower() not in VIDEO_EXTENSIONS:
                    continue
                if str(f) in processed:
                    continue

                console.print(f"\n[bold cyan]New video detected:[/bold cyan] {f.name}")

                try:
                    video_out = str(out_base / f.stem)
                    _run_extraction(str(f), config, video_out, None, logger)
                    processed.add(str(f))
                    # Persist
                    with open(processed_file, "a") as pf:
                        pf.write(str(f) + "\n")
                    console.print(f"[green]Done:[/green] {f.name}")
                except Exception as e:
                    logger.error("Failed to process %s: %s", f.name, e)
                    console.print(f"[red]Failed:[/red] {f.name} — {e}")

            time.sleep(interval)

    except KeyboardInterrupt:
        console.print("\n[yellow]Watch mode stopped.[/yellow]")


# ─── INFO ─── #

@main.command()
@click.argument("video", type=click.Path(exists=True))
def info(video: str):
    """Show video file information."""
    setup_logging()
    from videointel.preprocess import get_video_info

    duration, fps, w, h = get_video_info(video)
    console.print(f"Duration: {duration:.1f}s ({duration/60:.1f}m)")
    console.print(f"Resolution: {w}x{h}")
    console.print(f"FPS: {fps:.1f}")
    console.print(f"Size: {Path(video).stat().st_size / (1024*1024):.1f} MB")


# ─── DASHBOARD ─── #

@main.command()
@click.argument("timeline_json", type=click.Path(exists=True))
@click.option("--port", "-p", type=int, default=8080, help="Server port")
def dashboard(timeline_json: str, port: int):
    """Open the interactive dashboard for a timeline JSON."""
    setup_logging()
    import http.server
    import shutil
    import threading
    import webbrowser

    project_root = _find_project_root()
    dash_dir = project_root / "dashboard"

    out = dash_dir / "data" / "timeline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(timeline_json, out)

    console.print(f"Dashboard: [bold]http://localhost:{port}[/bold]")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(dash_dir), **kwargs)
        def log_message(self, *args):
            pass  # Quiet

    server = http.server.HTTPServer(("", port), Handler)
    threading.Thread(
        target=lambda: webbrowser.open(f"http://localhost:{port}"),
        daemon=True,
    ).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


# ─── SETUP ─── #

@main.command()
@click.option("--check-only", is_flag=True, help="Only check, don't install anything")
def setup(check_only: bool):
    """Check dependencies and help configure API keys.

    Verifies: yt-dlp, ffmpeg, GPU access, HuggingFace token.
    """
    setup_logging()

    console.print("\n[bold]VideoIntel Setup Check[/bold]\n")

    checks = Table(show_header=False, box=None, padding=(0, 2))
    checks.add_column("Status", width=4)
    checks.add_column("Component")
    checks.add_column("Details", style="dim")

    # ffmpeg
    ok = _check_cmd("ffmpeg", "-version")
    checks.add_row(_status(ok), "ffmpeg", "Required for audio/video extraction")

    # yt-dlp
    ok = _check_cmd("yt-dlp", "--version")
    checks.add_row(_status(ok), "yt-dlp", "Required for URL downloads" + ("" if ok else " — pip install yt-dlp"))

    # GPU
    gpu_ok = False
    try:
        import torch
        gpu_ok = torch.cuda.is_available()
        gpu_info = f"{torch.cuda.device_count()} GPU(s)" if gpu_ok else "No CUDA GPUs"
    except ImportError:
        gpu_info = "PyTorch not installed"
    checks.add_row(_status(gpu_ok), "CUDA GPUs", gpu_info)

    # HF_TOKEN
    hf = bool(os.environ.get("HF_TOKEN"))
    checks.add_row(
        _status(hf), "HF_TOKEN",
        "Set" if hf else "Not set — needed for diarization. Set in .env or export HF_TOKEN=...",
    )

    # API keys (optional)
    or_key = bool(os.environ.get("OPENROUTER_API_KEY"))
    checks.add_row(
        "[yellow]~[/yellow]" if not or_key else _status(True),
        "OPENROUTER_API_KEY",
        "Set" if or_key else "Optional — for VLM scene understanding",
    )

    gemini_key = bool(os.environ.get("GEMINI_API_KEY"))
    checks.add_row(
        "[yellow]~[/yellow]" if not gemini_key else _status(True),
        "GEMINI_API_KEY",
        "Set" if gemini_key else "Optional — alternative to OpenRouter (free tier)",
    )

    console.print(checks)

    # .env file hint
    env_file = _find_project_root() / ".env"
    if not env_file.exists():
        console.print(f"\n[yellow]Tip:[/yellow] Create [bold]{env_file}[/bold] with your keys:")
        console.print(f"  cp .env.example .env && edit .env\n")

    if not check_only:
        if not _check_cmd("yt-dlp", "--version"):
            console.print("\nInstalling yt-dlp...")
            os.system("pip install yt-dlp")


# ─── INTERNAL HELPERS ─── #

def _resolve_video(
    video: str | None,
    url: str | None,
    output: str | None,
    logger: logging.Logger,
) -> str:
    """Resolve a video argument + url option into a local file path."""
    if video and Path(video).exists():
        return str(Path(video).resolve())

    if url:
        from videointel.download import is_url, download_video, check_ytdlp_installed

        if not check_ytdlp_installed():
            console.print("[red]yt-dlp not found.[/red] Install it: [bold]pip install yt-dlp[/bold]")
            raise SystemExit(1)

        if not is_url(url):
            console.print(f"[red]Invalid URL:[/red] {url}")
            raise SystemExit(1)

        # Download to output/downloads/ or a temp dir
        dl_dir = Path(output or "output") / "downloads"
        path = download_video(url, dl_dir)
        return str(path)

    if video:
        # Maybe it's a URL passed as positional arg
        from videointel.download import is_url

        if is_url(video):
            return _resolve_video(None, video, output, logger)
        console.print(f"[red]File not found:[/red] {video}")
        raise SystemExit(1)

    console.print("[red]No video source provided.[/red]")
    raise SystemExit(1)


def _resolve_batch_source(
    source: str,
    output: str | None,
    max_videos: int,
    logger: logging.Logger,
) -> list[str]:
    """Resolve a batch source into a list of video paths/URLs."""
    source_path = Path(source)

    # Case 1: Text file with URLs/paths
    if source_path.is_file() and source_path.suffix in (".txt", ".lst", ".csv"):
        lines = source_path.read_text().strip().splitlines()
        items = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
        if max_videos > 0:
            items = items[:max_videos]
        logger.info("Batch file: %d items from %s", len(items), source)
        return items

    # Case 2: Directory of video files
    if source_path.is_dir():
        VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".flv", ".wmv", ".m4v"}
        items = sorted(
            str(f) for f in source_path.iterdir()
            if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
        )
        if max_videos > 0:
            items = items[:max_videos]
        logger.info("Batch dir: %d videos in %s", len(items), source)
        return items

    # Case 3: Playlist URL
    if _is_url(source):
        from videointel.download import download_playlist, check_ytdlp_installed

        if not check_ytdlp_installed():
            console.print("[red]yt-dlp not found.[/red] Install: [bold]pip install yt-dlp[/bold]")
            raise SystemExit(1)

        dl_dir = Path(output or "output") / "downloads"
        paths = download_playlist(source, dl_dir, max_videos=max_videos)
        return [str(p) for p in paths]

    console.print(f"[red]Unknown source:[/red] {source}")
    console.print("Expected: text file (.txt), directory, or playlist URL")
    raise SystemExit(1)


def _run_extraction(
    video_path: str,
    config: str | None,
    output: str | None,
    phases: str | None,
    logger: logging.Logger,
):
    """Core extraction logic shared by extract/batch/watch."""
    from videointel.schemas.config import VideoIntelConfig

    # Load .env if it exists
    _load_env()

    project_root = _find_project_root()
    cfg_dir = project_root / "configs"

    if config:
        cfg = VideoIntelConfig.from_yaml(config)
    elif (cfg_dir / "default.yaml").exists():
        cfg = VideoIntelConfig.from_files(
            default_config=cfg_dir / "default.yaml",
            providers_config=cfg_dir / "providers.yaml" if (cfg_dir / "providers.yaml").exists() else None,
            models_config=cfg_dir / "models.yaml" if (cfg_dir / "models.yaml").exists() else None,
        )
    else:
        cfg = VideoIntelConfig()

    if output:
        out_dir = output
    else:
        out_dir = str(_output_dir_for(video_path))

    from videointel.pipeline import Pipeline

    pipeline = Pipeline(cfg)
    _register_extractors(pipeline, cfg)

    phase_list = phases.split(",") if phases else None

    console.print(f"\n[bold]VideoIntel[/bold] extracting: {Path(video_path).name}")
    console.print(f"Output: {out_dir}\n")

    return pipeline.run(video_path, output_dir=out_dir, phases=phase_list)


def _print_summary(timeline, out_dir: str):
    """Print extraction results table."""
    table = Table(title="Extraction Summary")
    table.add_column("Event Type", style="cyan")
    table.add_column("Count", justify="right", style="green")

    from videointel.schemas.timeline_event import EventType
    for et in EventType:
        events = timeline.events_by_type(et)
        if events:
            table.add_row(et.value, str(len(events)))

    console.print(table)
    console.print(f"\nTimeline:  [bold]{out_dir}/timeline.json[/bold]")
    console.print(f"Subtitles: [bold]{out_dir}/subtitles.srt[/bold]")


def _output_dir_for(video_path: str) -> Path:
    """Default output directory for a video."""
    return _find_project_root() / "output" / Path(video_path).stem


def _load_env():
    """Load .env file if it exists (simple key=value parser, no dependency)."""
    for env_path in [Path.cwd() / ".env", _find_project_root() / ".env"]:
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and value and key not in os.environ:
                    os.environ[key] = value
            break


def _is_url(s: str) -> bool:
    from urllib.parse import urlparse
    try:
        result = urlparse(s)
        return result.scheme in ("http", "https") and bool(result.netloc)
    except Exception:
        return False


def _check_cmd(cmd: str, *args: str) -> bool:
    import subprocess
    try:
        subprocess.run([cmd, *args], capture_output=True, timeout=10)
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _status(ok: bool) -> str:
    return "[green]OK[/green]" if ok else "[red]X[/red]"


def _find_project_root() -> Path:
    candidates = [
        Path.cwd(),
        Path(__file__).resolve().parent.parent.parent,
    ]
    for path in candidates:
        if (path / "pyproject.toml").exists():
            return path
    return Path.cwd()


def _register_extractors(pipeline, cfg):
    """Instantiate and register all available extractors."""
    from videointel.schemas.config import ExtractorConfig

    registry = {}
    extractor_imports = {
        "transcription": ("videointel.extractors.transcription", "TranscriptionExtractor"),
        "diarization": ("videointel.extractors.diarization", "DiarizationExtractor"),
        "source_separation": ("videointel.extractors.source_separation", "SourceSeparationExtractor"),
        "speech_emotion": ("videointel.extractors.speech_emotion", "SpeechEmotionExtractor"),
        "prosody": ("videointel.extractors.prosody", "ProsodyExtractor"),
        "turn_taking": ("videointel.extractors.turn_taking", "TurnTakingExtractor"),
        "speaking_pace": ("videointel.extractors.speaking_pace", "SpeakingPaceExtractor"),
        "response_latency": ("videointel.extractors.response_latency", "ResponseLatencyExtractor"),
        "face_detection": ("videointel.extractors.face_detection", "FaceDetectionExtractor"),
        "face_tracking": ("videointel.extractors.face_tracking", "FaceTrackingExtractor"),
        "face_identity": ("videointel.extractors.face_identity", "FaceIdentityExtractor"),
        "face_au": ("videointel.extractors.face_au", "FaceAUExtractor"),
        "face_emotion": ("videointel.extractors.face_emotion", "FaceEmotionExtractor"),
        "gaze": ("videointel.extractors.gaze", "GazeExtractor"),
        "body_pose": ("videointel.extractors.body_pose", "BodyPoseExtractor"),
        "scene_boundaries": ("videointel.extractors.scene_boundaries", "SceneBoundaryExtractor"),
        "ocr": ("videointel.extractors.ocr", "OCRExtractor"),
        "ner": ("videointel.extractors.ner", "NERExtractor"),
        "topics": ("videointel.extractors.topics", "TopicExtractor"),
        "scene_understanding": ("videointel.extractors.scene_understanding", "SceneUnderstandingExtractor"),
    }

    for name, (module_path, class_name) in extractor_imports.items():
        try:
            import importlib
            mod = importlib.import_module(module_path)
            registry[name] = getattr(mod, class_name)
        except ImportError:
            pass

    for name, cls in registry.items():
        ext_cfg = cfg.extractors.get(name, ExtractorConfig())
        if ext_cfg.enabled:
            extractor = cls(ext_cfg, global_config=cfg)
            pipeline.register(extractor)


if __name__ == "__main__":
    main()
