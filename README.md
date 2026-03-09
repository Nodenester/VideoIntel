# VideoIntel

> **February 2026** | Full video intelligence extraction system

---

**Built: February 2026** -- This project is archived and is no longer actively maintained.

---

VideoIntel is a GPU-accelerated pipeline that extracts structured intelligence from any video file or URL. Given a video, it produces a unified timeline of speech transcripts, speaker diarization, facial identities, emotions, body poses, scene boundaries, OCR text, named entities, topics, and VLM-powered scene descriptions.

## What it does

Drop in a video (local file or YouTube/Twitter URL) and get back:

- **Speech**: Whisper transcription, speaker diarization (pyannote), source separation (Demucs), speech emotion (emotion2vec), prosody analysis (openSMILE), speaking pace, turn-taking dynamics, response latency
- **Faces**: Detection + recognition (InsightFace), multi-object tracking (BoostTrack), facial emotion (Empathic Insight), Action Units + gaze via OpenFace sidecar
- **Vision**: Body pose estimation (YOLOv11-pose), scene boundary detection (PySceneDetect), OCR (PaddleOCR)
- **NLP**: Named entity recognition (GLiNER), topic modeling (BERTopic)
- **Multimodal**: VLM scene understanding via SigLIP2 + optional Qwen3-VL / Gemini API

All results merge into a single `timeline.json` with SRT/VTT subtitle export and an interactive HTML dashboard.

## Architecture

20 extractors organized into 8 dependency-aware phases (A-H), orchestrated by a pipeline that schedules GPU VRAM across multiple devices. Extractors run in parallel within each phase where possible.

```
Phase A: Preprocessing (ffmpeg audio/frame extraction)
Phase B: Transcription + diarization (parallel)
Phase C: Source separation + speech emotion + prosody
Phase D: Face detection/tracking/identity/emotion + body pose + OCR + scenes
Phase E: OpenFace sidecar (Action Units + gaze)
Phase F: Derived metrics (turn-taking, pace, latency)
Phase G: NLP (NER, topics)
Phase H: VLM scene understanding
```

## Tech stack

- **Language**: Python 3.12
- **Audio**: WhisperX, pyannote.audio, Demucs, FunASR (emotion2vec), openSMILE
- **Video**: OpenCV, InsightFace, Ultralytics YOLOv11, PaddleOCR, PySceneDetect, BoxMOT
- **NLP**: GLiNER, BERTopic
- **Vision**: SigLIP2, optional Qwen3-VL / Gemini API
- **Infra**: Docker Compose, multi-GPU VRAM scheduler, yt-dlp for downloads
- **CLI**: Click + Rich

## Quick start

```bash
# 1. Copy environment file and add your HuggingFace token
cp .env.example .env

# 2. Build Docker images (first time, ~10-15 min)
vi build        # or: .\vi.ps1 build

# 3. Start background services
vi up

# 4. Extract from a URL
vi extract --url "https://youtube.com/watch?v=..."

# 5. Extract from a local file
vi extract video.mp4

# 6. Batch process
vi batch urls.txt

# 7. Open interactive dashboard
vi dashboard output/VideoName/timeline.json
```

## Configuration

- `configs/default.yaml` -- extractor settings, devices, VRAM budgets
- `configs/providers.yaml` -- LLM provider routing (OpenRouter / Gemini / local vLLM)
- `configs/presets/` -- quick, full-local, transcript-only presets

## License

MIT

## Status

**Archived.** This project was built in February 2026 and is provided as-is.
