import json
import os
import threading

import numpy as np
import torch
from PIL import Image

BASE_DIR = r"E:\IdeaForge\projects\manga-narrator"
MAGI_LOCAL_DIR = os.path.join(BASE_DIR, "assets", "models", "magiv2")

_LOCK = threading.Lock()
_MAGI_MODEL = None


def get_magiv2_model():
    global _MAGI_MODEL
    if _MAGI_MODEL is not None:
        return _MAGI_MODEL
    with _LOCK:
        if _MAGI_MODEL is not None:
            return _MAGI_MODEL
        from transformers import AutoConfig, AutoModel

        src = (
            MAGI_LOCAL_DIR
            if os.path.exists(os.path.join(MAGI_LOCAL_DIR, "pytorch_model.bin"))
            else "ragavsachdeva/magiv2"
        )
        cfg = AutoConfig.from_pretrained(src, trust_remote_code=True)
        cfg.disable_ocr = True
        model = AutoModel.from_pretrained(
            src,
            config=cfg,
            trust_remote_code=True,
        )
        model = model.to("cpu").eval()
        _MAGI_MODEL = model
    return _MAGI_MODEL


def _read_manga_rgb(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        img = Image.open(f).convert("L").convert("RGB")
        return np.array(img)


def _to_py_list(val):
    if hasattr(val, "tolist"):
        return val.tolist()
    if isinstance(val, (list, tuple)):
        return [_to_py_list(v) for v in val]
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    return val


def track_chapter_speakers(
    image_paths: list[str],
    character_bank: dict | None = None,
    cache_path: str | None = None,
) -> dict:
    """
    Runs MAGIv2 chapter-wide character detection, clustering, and speech-bubble-to-character
    association across ordered manga pages.
    Returns {page_basename: {characters, texts, text_character_associations, character_names, character_cluster_labels}}.
    """
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if isinstance(cached, dict) and cached:
                return cached
        except Exception:
            pass

    valid_paths = [os.path.abspath(p) for p in image_paths if os.path.exists(p)]
    if not valid_paths:
        return {}

    pages_rgb = [_read_manga_rgb(p) for p in valid_paths]
    bank = character_bank or {"images": [], "names": []}
    if bank.get("images") and isinstance(bank["images"][0], str):
        bank = {
            "images": [_read_manga_rgb(p) for p in bank["images"]],
            "names": list(bank.get("names", [])),
        }

    model = get_magiv2_model()
    with torch.no_grad():
        per_page = model.do_chapter_wide_prediction(
            pages_rgb,
            bank,
            batch_size=2,
            use_tqdm=False,
            do_ocr=False,
        )

    out: dict = {}
    for p, res in zip(valid_paths, per_page):
        pname = os.path.basename(p)
        out[pname] = {
            "characters": _to_py_list(res.get("characters", [])),
            "texts": _to_py_list(res.get("texts", [])),
            "text_character_associations": _to_py_list(res.get("text_character_associations", [])),
            "character_names": _to_py_list(res.get("character_names", [])),
            "character_cluster_labels": _to_py_list(res.get("character_cluster_labels", [])),
        }

    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

    return out


def format_speaker_hints_for_page(speaker_map: dict, page_name: str) -> str:
    """
    Formats MAGIv2 cluster/character associations for a page as a concise hint
    for Gemini Vision so character voices stay consistent across the chapter.
    """
    if not isinstance(speaker_map, dict):
        return ""
    entry = speaker_map.get(page_name)
    if not entry:
        return ""

    texts = entry.get("texts") or []
    assocs = entry.get("text_character_associations") or []
    names = entry.get("character_names") or []
    clusters = entry.get("character_cluster_labels") or []

    hints = []
    for t_idx, c_idx in assocs:
        if 0 <= t_idx < len(texts):
            box = [int(round(v)) for v in texts[t_idx][:4]]
            label = None
            if 0 <= c_idx < len(names):
                cand = str(names[c_idx]).strip()
                if cand and cand.lower() != "other":
                    label = cand
            if label is None and 0 <= c_idx < len(clusters):
                label = f"CHAR_{int(clusters[c_idx]):02d}"
            if label:
                hints.append(f"- Texto {box} -> {label}")

    if not hints:
        return ""
    return (
        "\nPISTAS DE CONSISTÊNCIA DE FALANTES (MAGIv2 — use para manter o mesmo personagem entre páginas):\n"
        + "\n".join(hints[:25])
        + "\n"
    )
