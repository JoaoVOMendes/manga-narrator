import os
import glob
import cv2
import numpy as np
from core.panel_detector import detect_panels_yolo_with_text

def build_character_glyph_mask(roi_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    rh, rw = roi_bgr.shape[:2]
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    pad_y, pad_x = max(2, int(rh * 0.08)), max(2, int(rw * 0.08))
    inner = gray[pad_y:rh - pad_y, pad_x:rw - pad_x]
    if inner.size == 0:
        return np.zeros((rh, rw), dtype=np.uint8), True

    is_flat_white = float(np.mean(inner > 225)) > 0.62
    mask = np.zeros((rh, rw), dtype=np.uint8)
    if is_flat_white:
        _, glyph_bin = cv2.threshold(inner, 165, 255, cv2.THRESH_BINARY_INV)
    else:
        glyph_bin = cv2.adaptiveThreshold(inner, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(glyph_bin, connectivity=8)
    filtered = np.zeros_like(glyph_bin)
    max_area = (inner.shape[0] * inner.shape[1]) * 0.35
    for lbl in range(1, num_labels):
        if 4 <= stats[lbl, cv2.CC_STAT_AREA] <= max_area:
            filtered[labels == lbl] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask[pad_y:rh - pad_y, pad_x:rw - pad_x] = cv2.dilate(filtered, kernel, iterations=2)
    return mask, is_flat_white

def _clean_single_page_opencv(image_path: str, output_path: str) -> bool:
    img = cv2.imread(image_path)
    if img is None:
        return False
    h, w = img.shape[:2]
    _, text_boxes = detect_panels_yolo_with_text(image_path)
    cleaned = img.copy()
    for box in text_boxes:
        y1, x1, y2, x2 = [int(v) for v in box[:4]]
        y1, y2 = max(0, y1), min(h, y2)
        x1, x2 = max(0, x1), min(w, x2)
        if (y2 - y1) < 8 or (x2 - x1) < 8:
            continue
        roi = cleaned[y1:y2, x1:x2]
        glyph_mask, is_flat_white = build_character_glyph_mask(roi)
        if is_flat_white:
            bg_color = np.median(roi[roi > 220]) if np.any(roi > 220) else 255
            roi_c = roi.copy()
            roi_c[glyph_mask > 0] = int(bg_color)
            cleaned[y1:y2, x1:x2] = roi_c
        else:
            cleaned[y1:y2, x1:x2] = cv2.inpaint(roi, glyph_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, cleaned)
    return True


def clean_single_page(image_path: str, output_path: str, engine: str | None = None) -> bool:
    """
    Cleans speech/text regions from a manga page using Koharu LaMa neural inpainting
    by default, with automatic fallback to OpenCV glyph thresholding/inpainting.
    """
    chosen = (engine or os.environ.get("MANGA_CLEANER_ENGINE", "koharu")).lower()
    if chosen == "koharu":
        try:
            from core.koharu_client import clean_page_koharu
            if clean_page_koharu(image_path, output_path):
                return True
        except Exception as e:
            print(f"[balloon_cleaner] Koharu LaMa unavailable ({e}); falling back to OpenCV.")
    return _clean_single_page_opencv(image_path, output_path)


def clean_chapter_balloons(slug: str, cap: str, base_dir: str = r"E:\IdeaForge\projects\manga-narrator", engine: str | None = None) -> dict:
    cap_dir = os.path.join(base_dir, "mangas", slug, cap)
    raw_dir = os.path.join(cap_dir, "01_raw_pages")
    cleaned_dir = os.path.join(cap_dir, "01b_cleaned_pages")
    os.makedirs(cleaned_dir, exist_ok=True)
    pages = sorted(glob.glob(os.path.join(raw_dir, "*.[jp][pn][g]*")))
    count = 0
    for p in pages:
        if clean_single_page(p, os.path.join(cleaned_dir, os.path.basename(p)), engine=engine):
            count += 1
    return {"status": "ok", "cleaned_pages": count, "output_dir": cleaned_dir}
