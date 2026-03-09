"""Simple HTTP API wrapper around OpenFace CLI tools.

Called by the core container for:
  - Face Action Unit detection (AU01-AU45 intensities)
  - Gaze direction estimation
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)
OPENFACE_DIR = Path("/opt/OpenFace/build/bin")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/analyze_frame", methods=["POST"])
def analyze_frame():
    """Analyze a single frame for AUs and gaze.

    Expects multipart form with 'image' file.
    Returns JSON with action_units and gaze data.
    """
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = os.path.join(tmpdir, "frame.jpg")
        output_dir = os.path.join(tmpdir, "output")
        os.makedirs(output_dir, exist_ok=True)

        file.save(input_path)

        # Run FeatureExtraction
        cmd = [
            str(OPENFACE_DIR / "FeatureExtraction"),
            "-f", input_path,
            "-out_dir", output_dir,
            "-aus",
            "-gaze",
            "-pose",
            "-quiet",
        ]

        try:
            subprocess.run(cmd, capture_output=True, timeout=30, check=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            return jsonify({"error": f"OpenFace failed: {e}"}), 500

        # Parse CSV output
        csv_files = list(Path(output_dir).glob("*.csv"))
        if not csv_files:
            return jsonify({"error": "No output from OpenFace"}), 500

        result = _parse_openface_csv(csv_files[0])
        return jsonify(result)


@app.route("/analyze_video", methods=["POST"])
def analyze_video():
    """Analyze a video segment for AUs and gaze over time.

    Expects JSON with 'video_path' (accessible in shared volume).
    Returns per-frame AU and gaze data.
    """
    data = request.get_json()
    if not data or "video_path" not in data:
        return jsonify({"error": "video_path required"}), 400

    video_path = data["video_path"]
    if not os.path.exists(video_path):
        return jsonify({"error": f"File not found: {video_path}"}), 404

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = os.path.join(tmpdir, "output")
        os.makedirs(output_dir, exist_ok=True)

        cmd = [
            str(OPENFACE_DIR / "FeatureExtraction"),
            "-f", video_path,
            "-out_dir", output_dir,
            "-aus",
            "-gaze",
            "-pose",
            "-quiet",
        ]

        try:
            subprocess.run(cmd, capture_output=True, timeout=300, check=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            return jsonify({"error": f"OpenFace failed: {e}"}), 500

        csv_files = list(Path(output_dir).glob("*.csv"))
        if not csv_files:
            return jsonify({"error": "No output"}), 500

        frames = _parse_openface_csv_multi(csv_files[0])
        return jsonify({"frames": frames})


def _parse_openface_csv(csv_path: Path) -> dict:
    """Parse a single-frame OpenFace CSV output."""
    import csv

    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            row = {k.strip(): v.strip() for k, v in row.items()}

            action_units = {}
            gaze = {}

            for k, v in row.items():
                if k.startswith("AU") and k.endswith("_r"):
                    action_units[k] = float(v)
                elif k.startswith("AU") and k.endswith("_c"):
                    action_units[k] = float(v)

            gaze["gaze_angle_x"] = float(row.get("gaze_angle_x", 0))
            gaze["gaze_angle_y"] = float(row.get("gaze_angle_y", 0))
            gaze["eye_contact"] = abs(gaze["gaze_angle_x"]) < 0.15 and abs(gaze["gaze_angle_y"]) < 0.15

            return {
                "action_units": action_units,
                "gaze": gaze,
                "confidence": float(row.get("confidence", 0)),
                "success": row.get("success", "0") == "1",
            }

    return {"error": "Empty CSV"}


def _parse_openface_csv_multi(csv_path: Path) -> list[dict]:
    """Parse multi-frame OpenFace CSV output."""
    import csv

    frames = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            row = {k.strip(): v.strip() for k, v in row.items()}

            action_units = {}
            for k, v in row.items():
                if k.startswith("AU") and "_r" in k:
                    action_units[k] = float(v)

            gaze_x = float(row.get("gaze_angle_x", 0))
            gaze_y = float(row.get("gaze_angle_y", 0))

            frames.append({
                "frame": int(float(row.get("frame", 0))),
                "timestamp": float(row.get("timestamp", 0)),
                "confidence": float(row.get("confidence", 0)),
                "success": row.get("success", "0") == "1",
                "action_units": action_units,
                "gaze_angle_x": gaze_x,
                "gaze_angle_y": gaze_y,
                "eye_contact": abs(gaze_x) < 0.15 and abs(gaze_y) < 0.15,
            })

    return frames


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
