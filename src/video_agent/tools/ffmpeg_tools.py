from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from video_agent.tools.file_tools import ensure_dir
from video_agent.utils.time_utils import format_seconds


def extract_frames_with_ffmpeg(
    video_path: str | Path,
    frames_dir: str | Path,
    interval_sec: int = 5,
    width: int = 768,
) -> list[dict[str, Any]]:
    """Extract one frame every interval_sec seconds with ffmpeg."""
    if interval_sec <= 0:
        raise ValueError("interval_sec must be greater than 0")
    if width <= 0:
        raise ValueError("width must be greater than 0")

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg was not found on PATH. Install ffmpeg first.")

    video = Path(video_path)
    if not video.exists():
        raise FileNotFoundError(f"Video file does not exist: {video}")

    frame_dir = ensure_dir(frames_dir)
    for old_frame in frame_dir.glob("frame_*.jpg"):
        old_frame.unlink()

    pattern = frame_dir / "frame_%06d.jpg"
    vf = f"fps=1/{interval_sec},scale={width}:-1"
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video),
        "-vf",
        vf,
        "-q:v",
        "2",
        str(pattern),
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"ffmpeg failed with exit code {completed.returncode}:\n{detail}")

    frames = sorted(frame_dir.glob("frame_*.jpg"))
    if not frames:
        raise RuntimeError("ffmpeg completed but no frames were generated.")

    results: list[dict[str, Any]] = []
    for index, frame_path in enumerate(frames):
        seconds = index * interval_sec
        results.append(
            {
                "frame_index": index,
                "timestamp_seconds": seconds,
                "timestamp": format_seconds(seconds),
                "image_path": str(frame_path),
            }
        )
    return results

