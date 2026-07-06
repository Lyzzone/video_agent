from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_subtitle_text(path: str | Path | None, *, max_chars: int = 60000) -> str:
    if path is None:
        return ""
    subtitle_path = Path(path)
    if not subtitle_path.exists():
        raise FileNotFoundError(f"Subtitle file does not exist: {subtitle_path}")

    if subtitle_path.suffix.lower() == ".json":
        data: Any = json.loads(subtitle_path.read_text(encoding="utf-8"))
        body = data.get("body", data) if isinstance(data, dict) else data
        if isinstance(body, list):
            lines = []
            for item in body:
                if isinstance(item, dict):
                    timestamp = item.get("from", item.get("start", ""))
                    content = item.get("content", item.get("text", ""))
                    lines.append(f"[{timestamp}] {content}")
            text = "\n".join(lines)
        else:
            text = str(data)
    else:
        text = subtitle_path.read_text(encoding="utf-8", errors="replace")

    if len(text) > max_chars:
        return text[:max_chars] + "\n...[subtitle truncated]..."
    return text

