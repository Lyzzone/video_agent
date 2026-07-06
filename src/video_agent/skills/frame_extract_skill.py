from __future__ import annotations

from pathlib import Path
from typing import Any

from video_agent.tools.ffmpeg_tools import extract_frames_with_ffmpeg


def extract_video_frames(
    video_path: str | Path,
    frames_dir: str | Path,
    *,
    interval_sec: int = 5,
    width: int = 768,
) -> list[dict[str, Any]]:
    return extract_frames_with_ffmpeg(
        video_path=video_path,
        frames_dir=frames_dir,
        interval_sec=interval_sec,
        width=width,
    )

