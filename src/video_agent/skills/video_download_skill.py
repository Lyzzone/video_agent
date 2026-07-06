from __future__ import annotations

from pathlib import Path

from video_agent.tools.file_tools import ensure_dir


def download_video(url: str, output_dir: str | Path) -> Path:
    """Download a video URL with yt-dlp when the optional dependency is installed."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "URL download requires yt-dlp. Install it with `pip install yt-dlp`, "
            "or pass a local --video path instead."
        ) from exc

    target_dir = ensure_dir(output_dir)
    options = {
        "outtmpl": str(target_dir / "%(title).120s.%(ext)s"),
        "format": "bv*+ba/best",
        "merge_output_format": "mp4",
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(options) as downloader:
        info = downloader.extract_info(url, download=True)
        downloaded = downloader.prepare_filename(info)

    path = Path(downloaded)
    if path.suffix.lower() != ".mp4":
        mp4_path = path.with_suffix(".mp4")
        if mp4_path.exists():
            return mp4_path
    return path

