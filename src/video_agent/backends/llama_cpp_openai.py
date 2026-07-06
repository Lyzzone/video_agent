from __future__ import annotations

import os
from typing import Any


def _import_chat_openai():
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency langchain-openai. Install dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc
    return ChatOpenAI


def build_base_url(host_key: str, port_key: str, default_port: str) -> str:
    host = os.getenv(host_key, "127.0.0.1")
    port = os.getenv(port_key, default_port)
    return f"http://{host}:{port}/v1"


def build_text_model(
    *,
    temperature: float = 0.2,
    max_tokens: int = 4096,
    timeout: int = 600,
    **kwargs: Any,
):
    ChatOpenAI = _import_chat_openai()
    return ChatOpenAI(
        model=os.getenv("TEXT_MODEL_NAME", "qwen3-32b"),
        api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
        base_url=build_base_url("TEXT_SERVER_HOST", "TEXT_SERVER_PORT", "18080"),
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        **kwargs,
    )


def build_vlm_model(
    *,
    temperature: float = 0.1,
    max_tokens: int = 2048,
    timeout: int = 600,
    **kwargs: Any,
):
    ChatOpenAI = _import_chat_openai()
    return ChatOpenAI(
        model=os.getenv("VLM_MODEL_NAME", "qwen3vl-32b"),
        api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
        base_url=build_base_url("VLM_SERVER_HOST", "VLM_SERVER_PORT", "18081"),
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        **kwargs,
    )

