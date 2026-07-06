from __future__ import annotations

from typing import Any

from video_agent.utils.time_utils import parse_timestamps


SUMMARY_PROMPT = """你是一个视频内容总结 Agent。

任务：
- 根据逐帧识别结果，总结视频内容；
- 如果提供字幕，也要融合字幕内容，但不能照搬字幕；
- 必须按时间线组织；
- 只能使用给定时间戳，不得编造未分析过的时间点；
- 如果无法确认，请明确写“不确定”。

用户问题：
{question}

本次实际分析过的时间戳只有：
{allowed_timestamps}

逐帧/片段信息：
{frame_text}

可选字幕/转写文本：
{subtitle_text}

请输出 Markdown，包含：
## 总体摘要
## 时间线
## 关键画面与事件
## 不确定信息
## 可继续追问的问题
"""


REWRITE_PROMPT = """下面是一份视频报告，但它包含未被实际分析的时间戳。

允许出现的时间戳只有：
{allowed_timestamps}

非法时间戳：
{invalid_timestamps}

请重写报告，保留原意，但删除或改写非法时间戳。只能使用允许列表里的时间戳。

原报告：
{report}
"""


def _content_to_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    return str(content).strip()


def _frame_lines(frame_results: list[dict[str, Any]]) -> list[str]:
    lines = []
    for row in frame_results:
        details = [f"analysis: {row['analysis']}"]
        if row.get("vision_score_value") is not None:
            details.append(
                f"score: {row.get('vision_score_value')} theme: {row.get('vision_theme', '')}"
            )
        content_extract = row.get("content_extract", {})
        parsed = content_extract.get("parsed", {}) if isinstance(content_extract, dict) else {}
        if parsed:
            extracted_bits = []
            for key in ("text", "formulas", "tables", "concepts"):
                value = parsed.get(key)
                if value:
                    extracted_bits.append(f"{key}: {value}")
            if extracted_bits:
                details.append("image_content: " + "; ".join(extracted_bits))
        if row.get("ocr_text"):
            details.append(f"ocr_text: {row['ocr_text']}")
        lines.append(f"- {row['timestamp']} | frame {row['frame_index']}: " + " | ".join(details))
    return lines


def _invoke_text(text_model: Any, prompt: str) -> str:
    from langchain_core.messages import HumanMessage

    response = text_model.invoke([HumanMessage(content=prompt)])
    return _content_to_text(response)


def summarize_video(
    text_model: Any,
    frame_results: list[dict[str, Any]],
    *,
    question: str,
    chunk_size: int = 20,
    subtitle_text: str = "",
) -> tuple[str, list[str], set[str]]:
    if not frame_results:
        raise ValueError("frame_results cannot be empty")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    allowed = {row["timestamp"] for row in frame_results}
    allowed_text = ", ".join(sorted(allowed))
    lines = _frame_lines(frame_results)

    chunk_summaries: list[str] = []
    if len(lines) > chunk_size:
        for start in range(0, len(lines), chunk_size):
            chunk = lines[start : start + chunk_size]
            prompt = SUMMARY_PROMPT.format(
                question=question,
                allowed_timestamps=allowed_text,
                frame_text="\n".join(chunk),
                subtitle_text=subtitle_text or "无",
            )
            chunk_summaries.append(_invoke_text(text_model, prompt))
        frame_text = "\n\n".join(
            f"### 片段 {idx + 1}\n{summary}"
            for idx, summary in enumerate(chunk_summaries)
        )
    else:
        frame_text = "\n".join(lines)

    final_prompt = SUMMARY_PROMPT.format(
        question=question,
        allowed_timestamps=allowed_text,
        frame_text=frame_text,
        subtitle_text=subtitle_text or "无",
    )
    report = _invoke_text(text_model, final_prompt)
    invalid = parse_timestamps(report) - allowed
    if invalid:
        rewrite_prompt = REWRITE_PROMPT.format(
            allowed_timestamps=allowed_text,
            invalid_timestamps=", ".join(sorted(invalid)),
            report=report,
        )
        report = _invoke_text(text_model, rewrite_prompt)
        invalid = parse_timestamps(report) - allowed
        if invalid:
            warning = (
                "\n\n## 自动检查警告\n"
                "报告中仍包含未出现在抽帧结果中的时间戳："
                + ", ".join(sorted(invalid))
            )
            report = report.rstrip() + warning

    return report, chunk_summaries, allowed
