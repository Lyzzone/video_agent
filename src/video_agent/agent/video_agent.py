from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from video_agent.backends import build_text_model, build_vlm_model
from video_agent.skills import (
    analyze_frames,
    download_video,
    extract_frame_contents_with_vlm,
    extract_video_frames,
    read_subtitle_text,
    score_frames_with_vlm,
    select_informative_frames,
    select_top_scored_frames,
    summarize_video,
    write_markdown_report,
)
from video_agent.tools.file_tools import ensure_dir, safe_stem, write_json, write_jsonl


@dataclass
class VideoAgentConfig:
    project_home: Path
    interval_sec: int = 5
    width: int = 768
    max_frames: int | None = None
    chunk_size: int = 20
    question: str = "请完整分析视频内容，按时间线总结主要事件。"
    smart_select: bool = False
    ocr_threshold: int = 20
    hash_threshold: int = 10
    text_threshold: float = 0.7
    skip_content_clustering: bool = True
    ocr_backend: str = "auto"
    tesseract_lang: str = "chi_sim+eng"
    vision_score: bool = False
    final_frame_count: int | None = None
    extract_frame_content: bool = False
    vision_workers: int = 1
    subtitle_file: Path | None = None

    @property
    def videos_dir(self) -> Path:
        return self.project_home / "data" / "videos"

    @property
    def frames_root(self) -> Path:
        return self.project_home / "data" / "frames"

    @property
    def output_root(self) -> Path:
        return self.project_home / "outputs" / "video_results"


class VideoAgent:
    def __init__(self, config: VideoAgentConfig):
        self.config = config
        ensure_dir(config.videos_dir)
        ensure_dir(config.frames_root)
        ensure_dir(config.output_root)

    def run(self, *, video_path: str | Path | None = None, url: str | None = None) -> dict[str, Any]:
        if not video_path and not url:
            raise ValueError("Either video_path or url is required")
        if video_path and url:
            raise ValueError("Pass only one of video_path or url")

        if url:
            video = download_video(url, self.config.videos_dir)
        else:
            video = Path(video_path).expanduser().resolve()

        if not video.exists():
            raise FileNotFoundError(f"Video file does not exist: {video}")

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_stem = safe_stem(video.name)
        frame_root = self.config.frames_root / f"{video_stem}_{run_id}"
        raw_frame_dir = frame_root / "raw"
        selected_frame_dir = frame_root / "selected"
        final_frame_dir = frame_root / "final"
        output_dir = self.config.output_root / f"{video_stem}_{run_id}"
        ensure_dir(raw_frame_dir)
        ensure_dir(output_dir)

        frames = extract_video_frames(
            video,
            raw_frame_dir,
            interval_sec=self.config.interval_sec,
            width=self.config.width,
        )
        candidate_frames = frames

        if self.config.smart_select:
            candidate_frames = select_informative_frames(
                frames,
                output_dir=selected_frame_dir,
                ocr_threshold=self.config.ocr_threshold,
                hash_threshold=self.config.hash_threshold,
                text_threshold=self.config.text_threshold,
                skip_content_clustering=self.config.skip_content_clustering,
                ocr_backend=self.config.ocr_backend,
                tesseract_lang=self.config.tesseract_lang,
            )
            write_jsonl(output_dir / "selected_frames.jsonl", candidate_frames)

        vlm = build_vlm_model()
        if self.config.vision_score:
            candidate_frames = score_frames_with_vlm(
                vlm,
                candidate_frames,
                workers=self.config.vision_workers,
            )
            write_jsonl(output_dir / "vision_scores.jsonl", candidate_frames)
            if self.config.final_frame_count:
                candidate_frames = select_top_scored_frames(
                    candidate_frames,
                    count=self.config.final_frame_count,
                    output_dir=final_frame_dir,
                )
                write_jsonl(output_dir / "final_frames.jsonl", candidate_frames)

        if self.config.extract_frame_content:
            candidate_frames = extract_frame_contents_with_vlm(
                vlm,
                candidate_frames,
                workers=self.config.vision_workers,
            )
            write_jsonl(output_dir / "frame_content_extract.jsonl", candidate_frames)

        frame_results = analyze_frames(
            vlm,
            candidate_frames,
            question=self.config.question,
            max_frames=self.config.max_frames,
            workers=self.config.vision_workers,
        )
        frame_analysis_path = write_jsonl(output_dir / "frame_analysis.jsonl", frame_results)

        text_model = build_text_model()
        subtitle_text = read_subtitle_text(self.config.subtitle_file)
        report_body, chunk_summaries, allowed_timestamps = summarize_video(
            text_model,
            frame_results,
            question=self.config.question,
            chunk_size=self.config.chunk_size,
            subtitle_text=subtitle_text,
        )
        report_path = write_markdown_report(
            output_dir,
            video_path=video,
            question=self.config.question,
            interval_sec=self.config.interval_sec,
            width=self.config.width,
            analyzed_frames=len(frame_results),
            allowed_timestamps=allowed_timestamps,
            report_body=report_body,
        )

        if chunk_summaries:
            (output_dir / "chunk_summaries.md").write_text(
                "\n\n".join(chunk_summaries) + "\n",
                encoding="utf-8",
            )

        metadata = {
            "video_path": str(video),
            "question": self.config.question,
            "interval_sec": self.config.interval_sec,
            "width": self.config.width,
            "max_frames": self.config.max_frames,
            "chunk_size": self.config.chunk_size,
            "smart_select": self.config.smart_select,
            "ocr_threshold": self.config.ocr_threshold,
            "hash_threshold": self.config.hash_threshold,
            "text_threshold": self.config.text_threshold,
            "skip_content_clustering": self.config.skip_content_clustering,
            "ocr_backend": self.config.ocr_backend,
            "tesseract_lang": self.config.tesseract_lang,
            "vision_score": self.config.vision_score,
            "final_frame_count": self.config.final_frame_count,
            "extract_frame_content": self.config.extract_frame_content,
            "vision_workers": self.config.vision_workers,
            "subtitle_file": str(self.config.subtitle_file) if self.config.subtitle_file else None,
            "extracted_frames": len(frames),
            "candidate_frames": len(candidate_frames),
            "analyzed_frames": len(frame_results),
            "frame_root": str(frame_root),
            "raw_frame_dir": str(raw_frame_dir),
            "selected_frame_dir": str(selected_frame_dir) if self.config.smart_select else None,
            "final_frame_dir": str(final_frame_dir) if self.config.final_frame_count else None,
            "output_dir": str(output_dir),
            "frame_analysis_path": str(frame_analysis_path),
            "report_path": str(report_path),
        }
        metadata_path = write_json(output_dir / "metadata.json", metadata)

        return {
            **metadata,
            "metadata_path": str(metadata_path),
        }
