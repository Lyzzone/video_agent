#!/usr/bin/env python3
from __future__ import annotations

import os
import shutil
import socket
import sys
import importlib.util
from pathlib import Path


def _check_port(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    env_path = project_root / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv
        except ImportError:
            print("python-dotenv is not installed; skipping .env loading.")
        else:
            load_dotenv(env_path)

    print(f"Project root: {project_root}")
    print(f"ffmpeg: {shutil.which('ffmpeg') or 'NOT FOUND'}")
    print(f"imagehash: {'OK' if importlib.util.find_spec('imagehash') else 'NOT INSTALLED'}")
    print(f"rapidocr_onnxruntime: {'OK' if importlib.util.find_spec('rapidocr_onnxruntime') else 'NOT INSTALLED'}")
    print(f"pytesseract: {'OK' if importlib.util.find_spec('pytesseract') else 'NOT INSTALLED'}")
    print(f"tesseract binary: {shutil.which('tesseract') or 'NOT FOUND'}")

    text_host = os.getenv("TEXT_SERVER_HOST", "127.0.0.1")
    text_port = int(os.getenv("TEXT_SERVER_PORT", "18080"))
    vlm_host = os.getenv("VLM_SERVER_HOST", "127.0.0.1")
    vlm_port = int(os.getenv("VLM_SERVER_PORT", "18081"))
    print(f"Text model server: {text_host}:{text_port} {'OK' if _check_port(text_host, text_port) else 'NOT REACHABLE'}")
    print(f"VLM model server:  {vlm_host}:{vlm_port} {'OK' if _check_port(vlm_host, vlm_port) else 'NOT REACHABLE'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
