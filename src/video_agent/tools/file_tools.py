from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Mapping, Any


def ensure_dir(path: str | Path) -> Path:
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def safe_stem(name: str) -> str:
    stem = Path(name).stem or "video"
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._")
    return stem or "video"


def write_json(path: str | Path, data: Mapping[str, Any]) -> Path:
    output = Path(path)
    ensure_dir(output.parent)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> Path:
    output = Path(path)
    ensure_dir(output.parent)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output

