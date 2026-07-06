from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from video_agent.tools.file_tools import ensure_dir
from video_agent.utils.image_utils import image_to_data_url


SCORE_PROMPT = """This is a screenshot from an educational or explanatory video.
Answer strictly as JSON, with no Markdown:
{
  "theme": "A short title for this frame",
  "keywords": ["keyword1", "keyword2", "keyword3"],
  "score": 8,
  "complete": true
}

score is content completeness from 1 to 10.
Prefer frames with readable concepts, formulas, tables, diagrams, code, or important on-screen text.
complete means the screenshot is fully visible and not blocked or cut off.
"""


EXTRACT_PROMPT = """This is a screenshot from an educational or explanatory video.
Extract all readable useful content from the image.
Answer strictly as JSON, with no Markdown:
{
  "theme": "A short title for this frame",
  "score": 8,
  "complete": true,
  "text": "All readable text in the image, transcribed faithfully.",
  "formulas": ["formula1"],
  "tables": [
    {
      "caption": "table caption if any",
      "headers": ["col1", "col2"],
      "rows": [["a", "b"]]
    }
  ],
  "concepts": [
    "Concept name: definition or explanation from the image"
  ]
}

Use empty arrays for formulas, tables, or concepts when absent.
"""


def _content_to_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    return str(content).strip()


def parse_json_response(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    if cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def _invoke_frame_json(vlm: Any, frame: dict[str, Any], prompt: str, max_retries: int) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage

    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_to_data_url(frame["image_path"])}},
        ]
    )
    last_error = ""
    for attempt in range(1, max_retries + 1):
        try:
            response = vlm.invoke([message])
            raw = _content_to_text(response)
            parsed = parse_json_response(raw)
            return {
                "raw": raw,
                "parsed": parsed,
                "error": None,
                "attempts": attempt,
                "timestamp": datetime.now().isoformat(),
            }
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(2 ** attempt)
    return {
        "raw": "",
        "parsed": {},
        "error": last_error,
        "attempts": max_retries,
        "timestamp": datetime.now().isoformat(),
    }


def _run_frame_jobs(
    vlm: Any,
    frames: list[dict[str, Any]],
    *,
    prompt: str,
    result_key: str,
    workers: int = 1,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    if workers <= 1:
        return [
            {**frame, result_key: _invoke_frame_json(vlm, frame, prompt, max_retries)}
            for frame in frames
        ]

    results: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_index = {
            executor.submit(_invoke_frame_json, vlm, frame, prompt, max_retries): idx
            for idx, frame in enumerate(frames)
        }
        for future in as_completed(future_to_index):
            idx = future_to_index[future]
            results[idx] = future.result()

    return [
        {**frame, result_key: results[idx]}
        for idx, frame in enumerate(frames)
    ]


def score_frames_with_vlm(
    vlm: Any,
    frames: list[dict[str, Any]],
    *,
    workers: int = 1,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    scored = _run_frame_jobs(
        vlm,
        frames,
        prompt=SCORE_PROMPT,
        result_key="vision_score",
        workers=workers,
        max_retries=max_retries,
    )
    normalized: list[dict[str, Any]] = []
    for frame in scored:
        parsed = frame["vision_score"].get("parsed", {})
        normalized.append(
            {
                **frame,
                "vision_theme": str(parsed.get("theme", "")),
                "vision_keywords": parsed.get("keywords", []),
                "vision_score_value": int(parsed.get("score", 0) or 0),
                "vision_complete": bool(parsed.get("complete", True)),
            }
        )
    return normalized


def extract_frame_contents_with_vlm(
    vlm: Any,
    frames: list[dict[str, Any]],
    *,
    workers: int = 1,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    return _run_frame_jobs(
        vlm,
        frames,
        prompt=EXTRACT_PROMPT,
        result_key="content_extract",
        workers=workers,
        max_retries=max_retries,
    )


def select_top_scored_frames(
    frames: list[dict[str, Any]],
    *,
    count: int,
    output_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    if count <= 0 or count >= len(frames):
        selected = frames
    else:
        ranked = sorted(
            frames,
            key=lambda row: (
                bool(row.get("vision_complete", True)),
                int(row.get("vision_score_value", 0)),
                int(row.get("ocr_char_count", 0)),
            ),
            reverse=True,
        )
        selected = ranked[:count]

    selected = sorted(selected, key=lambda row: row["frame_index"])
    selected = [{**row, "selected_by": row.get("selected_by", "vision_score")} for row in selected]

    if output_dir is not None:
        target = ensure_dir(output_dir)
        for old in target.glob("*.jpg"):
            old.unlink()
        for frame in selected:
            src = Path(frame["image_path"])
            shutil.copy2(src, target / src.name)

    return selected
