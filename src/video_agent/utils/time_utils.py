from __future__ import annotations

import re

TIMESTAMP_RE = re.compile(r"\b\d{2}:\d{2}:\d{2}\b")


def format_seconds(seconds: int | float) -> str:
    total = max(0, int(round(seconds)))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_timestamps(text: str) -> set[str]:
    return set(TIMESTAMP_RE.findall(text or ""))

