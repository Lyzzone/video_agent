#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from video_agent.agent import VideoAgent, VideoAgentConfig


def _load_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(env_path)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if not value:
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if not value:
        return default
    return float(value)


def _resolve_bool(value: bool | None, default: bool) -> bool:
    return default if value is None else value


def build_parser() -> argparse.ArgumentParser:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--env", type=Path, default=PROJECT_ROOT / ".env")
    known, _ = bootstrap.parse_known_args()
    _load_env(known.env)

    parser = argparse.ArgumentParser(
        description="Video reading Agent: extract frames, analyze them with Qwen3-VL, then generate a Markdown report.",
        parents=[bootstrap],
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Local video file path.")
    source.add_argument("--url", type=str, help="Video URL. Requires optional dependency yt-dlp.")
    parser.add_argument(
        "--profile",
        choices=["general", "lecture"],
        default=os.getenv("VIDEO_AGENT_PROFILE", "general"),
        help="general keeps the original workflow; lecture enables full-coverage + OCR/pHash + VLM scoring/extraction defaults.",
    )
    parser.add_argument(
        "--project-home",
        type=Path,
        default=Path(os.getenv("PROJECT_HOME", str(PROJECT_ROOT))),
        help="Project root containing data/, outputs/, and scripts/.",
    )
    parser.add_argument(
        "--interval-sec",
        type=int,
        default=_env_int("FRAME_INTERVAL_SEC", 5),
        help="Extract one frame every N seconds. Omit --max-frames for full video sampling.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=_env_int("FRAME_WIDTH", 768),
        help="Extracted frame width in pixels. Height keeps aspect ratio.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Analyze at most this many extracted frames. Leave unset to analyze all extracted frames.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=_env_int("SUMMARY_CHUNK_SIZE", 20),
        help="Number of frame analyses per intermediate summary chunk.",
    )
    parser.add_argument(
        "--smart-select",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable OCR + perceptual-hash frame reduction. Enabled by --profile lecture.",
    )
    parser.add_argument(
        "--ocr-threshold",
        type=int,
        default=_env_int("OCR_THRESHOLD", 20),
        help="Minimum OCR character count for smart frame selection.",
    )
    parser.add_argument(
        "--hash-threshold",
        type=int,
        default=_env_int("HASH_THRESHOLD", 10),
        help="pHash distance below this value is treated as visually similar.",
    )
    parser.add_argument(
        "--text-threshold",
        type=float,
        default=_env_float("TEXT_THRESHOLD", 0.7),
        help="OCR text similarity threshold for grouping related frames.",
    )
    parser.add_argument(
        "--skip-content-clustering",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep all OCR/pHash deduped frames for VLM scoring, matching the source skill recommendation.",
    )
    parser.add_argument(
        "--ocr-backend",
        choices=["auto", "rapidocr", "tesseract", "none"],
        default=os.getenv("OCR_BACKEND", "auto"),
        help="OCR backend for smart selection. auto tries RapidOCR, then Tesseract, then no OCR.",
    )
    parser.add_argument(
        "--tesseract-lang",
        type=str,
        default=os.getenv("TESSERACT_LANG", "chi_sim+eng"),
        help="Tesseract language pack list, for example chi_sim+eng or eng.",
    )
    parser.add_argument(
        "--vision-score",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use local VLM to score candidate frames before final analysis. Enabled by --profile lecture.",
    )
    parser.add_argument(
        "--final-frame-count",
        type=int,
        default=None,
        help="After VLM scoring, keep the top N frames. --profile lecture defaults to 12.",
    )
    parser.add_argument(
        "--extract-frame-content",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use local VLM to extract text/formulas/tables/concepts from selected frames.",
    )
    parser.add_argument(
        "--vision-workers",
        type=int,
        default=_env_int("VISION_WORKERS", 1),
        help="Concurrent local VLM requests. Keep 1 unless your llama-server can handle concurrency.",
    )
    parser.add_argument(
        "--subtitle-file",
        type=Path,
        default=None,
        help="Optional subtitle/transcript file to fuse into the final summary.",
    )
    parser.add_argument(
        "--question",
        type=str,
        default=os.getenv("DEFAULT_QUESTION", "请完整分析视频内容，按时间线总结主要事件。"),
        help="Question/instruction for video analysis.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    lecture_profile = args.profile == "lecture"
    interval_sec = args.interval_sec
    if lecture_profile and "--interval-sec" not in sys.argv and "FRAME_INTERVAL_SEC" not in os.environ:
        interval_sec = 10

    final_frame_count = args.final_frame_count
    if lecture_profile and final_frame_count is None:
        final_frame_count = 12

    config = VideoAgentConfig(
        project_home=args.project_home.expanduser().resolve(),
        interval_sec=interval_sec,
        width=args.width,
        max_frames=args.max_frames,
        chunk_size=args.chunk_size,
        question=args.question,
        smart_select=_resolve_bool(args.smart_select, lecture_profile),
        ocr_threshold=args.ocr_threshold,
        hash_threshold=args.hash_threshold,
        text_threshold=args.text_threshold,
        skip_content_clustering=args.skip_content_clustering,
        ocr_backend=args.ocr_backend,
        tesseract_lang=args.tesseract_lang,
        vision_score=_resolve_bool(args.vision_score, lecture_profile),
        final_frame_count=final_frame_count,
        extract_frame_content=_resolve_bool(args.extract_frame_content, lecture_profile),
        vision_workers=args.vision_workers,
        subtitle_file=args.subtitle_file.expanduser().resolve() if args.subtitle_file else None,
    )
    result = VideoAgent(config).run(video_path=args.video, url=args.url)
    print("Video Agent finished.")
    print(f"Report: {result['report_path']}")
    print(f"Frame analysis: {result['frame_analysis_path']}")
    print(f"Metadata: {result['metadata_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
