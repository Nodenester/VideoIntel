#!/usr/bin/env python3
"""Download all required models for VideoIntel.

Run this once before first use to pre-download everything.
"""

import subprocess
import sys


def main():
    print("VideoIntel Model Downloader")
    print("=" * 40)

    models = [
        ("WhisperX (large-v3)", "pip install whisperx && python -c \"import whisperx; whisperx.load_model('large-v3', 'cpu')\""),
        ("KB-Whisper (Swedish)", "pip install whisperx && python -c \"import whisperx; whisperx.load_model('KBLab/kb-whisper-large', 'cpu', language='sv')\""),
        ("InsightFace buffalo_l", "python -c \"from insightface.app import FaceAnalysis; app = FaceAnalysis(name='buffalo_l'); app.prepare(ctx_id=-1)\""),
        ("YOLO Pose", "python -c \"from ultralytics import YOLO; YOLO('yolo11x-pose.pt')\""),
        ("GLiNER multilingual", "python -c \"from gliner import GLiNER; GLiNER.from_pretrained('urchade/gliner_multi-v2.1')\""),
        ("SigLIP2", "python -c \"from transformers import AutoModel; AutoModel.from_pretrained('google/siglip2-so400m-patch14-384')\""),
        ("Emotion2Vec+", "python -c \"from funasr import AutoModel; AutoModel(model='iic/emotion2vec_plus_large')\""),
        ("Demucs HTDemucs", "python -c \"from demucs.pretrained import get_model; get_model('htdemucs')\""),
    ]

    for name, cmd in models:
        print(f"\nDownloading: {name}")
        try:
            subprocess.run(cmd, shell=True, check=True)
            print(f"  OK: {name}")
        except subprocess.CalledProcessError:
            print(f"  SKIP: {name} (install dependencies first)")

    print("\nDone! All available models downloaded.")


if __name__ == "__main__":
    main()
