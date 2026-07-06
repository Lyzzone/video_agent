from __future__ import annotations

from pathlib import Path
from typing import Any

from video_agent.tools.file_tools import ensure_dir


def write_markdown_report(
    output_dir: str | Path,
    *,
    video_path: str | Path,
    question: str,
    interval_sec: int,
    width: int,
    analyzed_frames: int,
    allowed_timestamps: set[str],
    report_body: str,
) -> Path:
    target_dir = ensure_dir(output_dir)
    header = f"""# 视频内容识别报告

- 视频文件：`{video_path}`
- 用户问题：{question}
- 抽帧间隔：{interval_sec} 秒
- 抽帧宽度：{width}px
- 实际分析帧数：{analyzed_frames}
- 允许报告使用的时间戳：{", ".join(sorted(allowed_timestamps))}

---

"""
    output = target_dir / "video_report.md"
    output.write_text(header + report_body.strip() + "\n", encoding="utf-8")
    return output

