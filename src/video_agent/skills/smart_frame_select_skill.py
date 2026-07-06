from __future__ import annotations

import shutil
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from video_agent.tools.file_tools import ensure_dir


def _load_frame_selection_dependencies():
    try:
        import imagehash
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Smart frame selection requires imagehash and Pillow. "
            "Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        RapidOCR = None

    return imagehash, Image, RapidOCR


def _build_ocr_engine(preferred_backend: str) -> tuple[str, Any]:
    backend = preferred_backend.lower()
    if backend not in {"auto", "rapidocr", "tesseract", "none"}:
        raise ValueError("ocr_backend must be one of: auto, rapidocr, tesseract, none")
    if backend == "none":
        return "none", None

    if backend in {"auto", "rapidocr"}:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            if backend == "rapidocr":
                raise RuntimeError(
                    "OCR backend rapidocr was requested, but rapidocr-onnxruntime is not installed. "
                    "Use Python 3.10-3.12 or choose --ocr-backend tesseract."
                )
        else:
            return "rapidocr", RapidOCR()

    if backend in {"auto", "tesseract"}:
        try:
            import pytesseract

            pytesseract.get_tesseract_version()
        except Exception as exc:
            if backend == "tesseract":
                raise RuntimeError(
                    "OCR backend tesseract was requested, but pytesseract or the system "
                    "`tesseract` binary is unavailable. Install tesseract-ocr and pytesseract."
                ) from exc
        else:
            return "tesseract", pytesseract

    return "none", None


def _ocr_text(image_path: Path, backend: str, ocr_engine: Any, image_module: Any, tesseract_lang: str) -> str:
    if backend == "rapidocr":
        try:
            result = ocr_engine(str(image_path))
        except Exception:
            return ""

        if not result:
            return ""
        items = result[0] if isinstance(result, (list, tuple)) else result
        if not items:
            return ""

        texts: list[str] = []
        for item in items:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                texts.append(str(item[1]))
        return " ".join(texts).strip()

    if backend == "tesseract":
        try:
            image = image_module.open(image_path)
            return ocr_engine.image_to_string(image, lang=tesseract_lang, config="--psm 6").strip()
        except Exception:
            return ""

    return ""


def _text_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


def _copy_selected_frames(frames: list[dict[str, Any]], output_dir: str | Path | None) -> None:
    if output_dir is None:
        return
    target = ensure_dir(output_dir)
    for old in target.glob("*.jpg"):
        old.unlink()
    for frame in frames:
        src = Path(frame["image_path"])
        shutil.copy2(src, target / src.name)


def select_informative_frames(
    frames: list[dict[str, Any]],
    *,
    output_dir: str | Path | None = None,
    ocr_threshold: int = 20,
    hash_threshold: int = 10,
    text_threshold: float = 0.7,
    skip_content_clustering: bool = True,
    ocr_backend: str = "auto",
    tesseract_lang: str = "chi_sim+eng",
) -> list[dict[str, Any]]:
    """Reduce lecture/video frames with OCR filtering and perceptual hash deduping.

    This follows the bilibili-video-notes pattern when OCR is available:
    OCR prefilter -> pHash dedupe -> OCR text split -> optional content clustering.
    On Python 3.13, rapidocr-onnxruntime is usually unavailable, so auto mode
    tries Tesseract before degrading to pHash-only dedupe.
    Returned frames keep the original timestamp metadata.
    """
    if not frames:
        return []
    if ocr_threshold < 0:
        raise ValueError("ocr_threshold must be non-negative")
    if hash_threshold < 0:
        raise ValueError("hash_threshold must be non-negative")

    imagehash, Image, RapidOCR = _load_frame_selection_dependencies()
    resolved_ocr_backend, ocr = _build_ocr_engine(ocr_backend)
    ocr_available = resolved_ocr_backend != "none"

    enriched: list[dict[str, Any]] = []
    for frame in frames:
        image_path = Path(frame["image_path"])
        text = (
            _ocr_text(image_path, resolved_ocr_backend, ocr, Image, tesseract_lang)
            if ocr_available
            else ""
        )
        enriched.append(
            {
                **frame,
                "ocr_text": text,
                "ocr_char_count": len(text),
                "ocr_available": ocr_available,
                "ocr_backend": resolved_ocr_backend,
            }
        )

    if ocr_available:
        text_frames = [row for row in enriched if row["ocr_char_count"] >= ocr_threshold]
        if not text_frames and ocr_threshold > 0:
            relaxed = max(1, ocr_threshold // 2)
            text_frames = [row for row in enriched if row["ocr_char_count"] >= relaxed]
        if not text_frames:
            text_frames = enriched
    else:
        text_frames = enriched

    hashes: dict[int, Any] = {}
    for idx, frame in enumerate(text_frames):
        try:
            hashes[idx] = imagehash.phash(Image.open(frame["image_path"]))
        except Exception:
            continue

    if not hashes:
        selected = [{**row, "selected_by": "no_hash_fallback"} for row in text_frames]
        _copy_selected_frames(selected, output_dir)
        return selected

    groups: list[list[int]] = []
    used: set[int] = set()
    indices = list(hashes.keys())
    for idx in indices:
        if idx in used:
            continue
        group = [idx]
        used.add(idx)
        for other_idx in indices:
            if other_idx in used:
                continue
            if hashes[idx] - hashes[other_idx] < hash_threshold:
                group.append(other_idx)
                used.add(other_idx)
        groups.append(group)

    if ocr_available:
        refined_groups: list[list[int]] = []
        for group in groups:
            if len(group) == 1:
                refined_groups.append(group)
                continue
            subgroups = [[group[0]]]
            for idx in group[1:]:
                placed = False
                for subgroup in subgroups:
                    representative = text_frames[subgroup[0]]
                    current = text_frames[idx]
                    if _text_similarity(representative["ocr_text"], current["ocr_text"]) >= text_threshold:
                        subgroup.append(idx)
                        placed = True
                        break
                if not placed:
                    subgroups.append([idx])
            refined_groups.extend(subgroups)
    else:
        refined_groups = groups

    if not ocr_available:
        selected = [text_frames[group[0]] for group in refined_groups]
    elif skip_content_clustering:
        selected = [
            max((text_frames[idx] for idx in group), key=lambda row: row["ocr_char_count"])
            for group in refined_groups
        ]
    else:
        selected = []
        used_keys: set[int] = set()
        representatives = sorted(
            [max(group, key=lambda idx: text_frames[idx]["ocr_char_count"]) for group in refined_groups],
            key=lambda idx: -text_frames[idx]["ocr_char_count"],
        )
        for idx in representatives:
            if idx in used_keys:
                continue
            selected.append(text_frames[idx])
            used_keys.add(idx)
            for other_idx in representatives:
                if other_idx in used_keys:
                    continue
                if _text_similarity(text_frames[idx]["ocr_text"], text_frames[other_idx]["ocr_text"]) >= text_threshold:
                    used_keys.add(other_idx)

    selected.sort(key=lambda row: row["frame_index"])
    selected_by = "ocr_phash" if ocr_available else "phash_no_ocr"
    selected = [{**row, "selected_by": selected_by} for row in selected]
    _copy_selected_frames(selected, output_dir)
    return selected
