from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from video_agent.utils.image_utils import image_to_data_url


FRAME_PROMPT_TEMPLATE = """你是一个严谨的视频帧分析助手。

当前帧时间戳：{timestamp}
用户问题：{question}

请只基于当前图片回答，不要编造没看到的内容。输出包括：
1. 画面中可见的主体、场景和文字；
2. 可能发生的动作或事件；
3. 与用户问题相关的关键信息；
4. 不确定之处。
"""


def _content_to_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    return str(content).strip()


def analyze_frame(
    vlm: Any,
    frame: dict[str, Any],
    *,
    question: str,
) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage

    image_path = Path(frame["image_path"])
    prompt = FRAME_PROMPT_TEMPLATE.format(
        timestamp=frame["timestamp"],
        question=question,
    )
    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
        ]
    )
    response = vlm.invoke([message])
    return {
        **frame,
        "analysis": _content_to_text(response),
    }


def analyze_frames(
    vlm: Any,
    frames: list[dict[str, Any]],
    *,
    question: str,
    max_frames: int | None = None,
    workers: int = 1,
) -> list[dict[str, Any]]:
    selected = frames if max_frames is None else frames[:max_frames]
    if workers > 1:
        results: dict[int, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_index = {
                executor.submit(analyze_frame, vlm, frame, question=question): idx
                for idx, frame in enumerate(selected)
            }
            iterator = as_completed(future_to_index)
            try:
                from tqdm import tqdm
            except ImportError:
                pass
            else:
                iterator = tqdm(iterator, total=len(selected), desc="Analyzing frames")

            for future in iterator:
                results[future_to_index[future]] = future.result()

        return [results[idx] for idx in range(len(selected))]

    try:
        from tqdm import tqdm
    except ImportError:
        iterator = selected
    else:
        iterator = tqdm(selected, desc="Analyzing frames")

    return [analyze_frame(vlm, frame, question=question) for frame in iterator]
