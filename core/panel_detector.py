import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

try:
    import cv2
except ImportError:
    cv2 = None
try:
    import numpy as np
except ImportError:
    np = None
try:
    import onnxruntime as ort
except ImportError:
    ort = None

MODEL_PATH = r"E:\IdeaForge\projects\manga-narrator\assets\models\manga_panel_detector_fp32_1024.onnx"
DEFAULT_DETECTOR_ENGINE = os.environ.get("MANGA_DETECTOR_ENGINE", "koharu").lower()
_YOLO_SESSION = None


def get_yolo_session():
    global _YOLO_SESSION
    if ort is None:
        raise RuntimeError("onnxruntime is required for YOLO panel detection")
    if _YOLO_SESSION is None and os.path.exists(MODEL_PATH):
        if "DmlExecutionProvider" in ort.get_available_providers():
            try:
                _YOLO_SESSION = ort.InferenceSession(
                    MODEL_PATH,
                    providers=["DmlExecutionProvider", "CPUExecutionProvider"],
                )
            except Exception:
                _YOLO_SESSION = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
        else:
            _YOLO_SESSION = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    return _YOLO_SESSION


def compute_iou_and_containment(boxA, boxB):
    """box format: [y1, x1, y2, x2]"""
    yA = max(boxA[0], boxB[0])
    xA = max(boxA[1], boxB[1])
    yB = min(boxA[2], boxB[2])
    xB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    areaA = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    iou = interArea / float(areaA + areaB - interArea)
    containA = interArea / float(areaA)
    containB = interArea / float(areaB)
    return iou, max(containA, containB)


def is_text_only_caption_box(img, box):
    """
    Detects if a narrow box is just a caption/title banner (mostly white background with text,
    like 'SUPLEX ALEMÃO') or a very thin strip (< 14% of page width) that belongs to the adjacent main action panel.
    """
    h_page, w_page = img.shape[:2]
    y1, x1, y2, x2 = box
    bw = x2 - x1
    bh = y2 - y1

    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return True
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    white_ratio = np.mean(gray > 235)

    if (white_ratio > 0.78 and bw < w_page * 0.22) or (bw < w_page * 0.14 and bh < h_page * 0.65):
        return True
    return False


def sort_manga_reading_order(boxes, page_h=None):
    """
    Sorts panels on a page in strict Japanese Manga reading order using Recursive XY-Cut:
    1. Horizontal cuts (Top-to-Bottom) whenever an upper group and lower group have minimal vertical overlap.
    2. Vertical cuts (Right-to-Left) whenever a right group and left group have minimal horizontal overlap.
    """
    if len(boxes) <= 1:
        return list(boxes)

    # Try 1: Horizontal Cut (Top-to-Bottom)
    by_y = sorted(boxes, key=lambda b: (b[0] + b[2]) / 2.0)
    for i in range(1, len(by_y)):
        upper = by_y[:i]
        lower = by_y[i:]
        can_split_y = True
        for u in upper:
            uh = max(1, u[2] - u[0])
            for l in lower:
                lh = max(1, l[2] - l[0])
                ov_y = min(u[2], l[2]) - max(u[0], l[0])
                if ov_y > min(uh, lh) * 0.28:
                    can_split_y = False
                    break
            if not can_split_y:
                break
        if can_split_y:
            return sort_manga_reading_order(upper, page_h) + sort_manga_reading_order(lower, page_h)

    # Try 2: Vertical Cut (Right-to-Left)
    by_x_rtl = sorted(boxes, key=lambda b: -((b[1] + b[3]) / 2.0))
    for i in range(1, len(by_x_rtl)):
        right_grp = by_x_rtl[:i]
        left_grp = by_x_rtl[i:]
        can_split_x = True
        for r in right_grp:
            rw = max(1, r[3] - r[1])
            for l in left_grp:
                lw = max(1, l[3] - l[1])
                ov_x = min(r[3], l[3]) - max(r[1], l[1])
                if ov_x > min(rw, lw) * 0.38:
                    can_split_x = False
                    break
            if not can_split_x:
                break
        if can_split_x:
            return sort_manga_reading_order(right_grp, page_h) + sort_manga_reading_order(left_grp, page_h)

    avg_h = max(40.0, sum(b[2] - b[0] for b in boxes) / len(boxes))
    return sorted(boxes, key=lambda b: (int(((b[0] + b[2]) / 2.0) / (avg_h * 0.5)), -((b[1] + b[3]) / 2.0)))


def sort_bubbles_inside_panel_rtl(boxes):
    """
    Sorts speech bubbles INSIDE a single panel in strict Japanese Manga reading order:
    1. Vertical Cut (Right-to-Left) FIRST: columns of speech bubbles inside a panel are read from Right to Left.
    2. Horizontal Cut (Top-to-Bottom) SECOND: bubbles stacked within the same vertical column are read Top to Bottom.
    """
    if len(boxes) <= 1:
        return list(boxes)

    # Try 1: Vertical Cut (Right-to-Left)
    by_x_rtl = sorted(boxes, key=lambda b: -((b[1] + b[3]) / 2.0))
    for i in range(1, len(by_x_rtl)):
        right_grp = by_x_rtl[:i]
        left_grp = by_x_rtl[i:]
        can_split_x = True
        for r in right_grp:
            rw = max(1.0, float(r[3] - r[1]))
            for l in left_grp:
                lw = max(1.0, float(l[3] - l[1]))
                ov_x = min(r[3], l[3]) - max(r[1], l[1])
                # A right bubble entirely below a left bubble is read AFTER it (top-to-bottom wins)
                if ov_x > min(rw, lw) * 0.30 or r[0] > l[2]:
                    can_split_x = False
                    break
            if not can_split_x:
                break
        if can_split_x:
            return sort_bubbles_inside_panel_rtl(right_grp) + sort_bubbles_inside_panel_rtl(left_grp)

    # Try 2: Horizontal Cut (Top-to-Bottom within the same column)
    by_y = sorted(boxes, key=lambda b: (b[0] + b[2]) / 2.0)
    for i in range(1, len(by_y)):
        upper = by_y[:i]
        lower = by_y[i:]
        can_split_y = True
        for u in upper:
            uh = max(1.0, float(u[2] - u[0]))
            for l in lower:
                lh = max(1.0, float(l[2] - l[0]))
                ov_y = min(u[2], l[2]) - max(u[0], l[0])
                if ov_y > min(uh, lh) * 0.35:
                    can_split_y = False
                    break
            if not can_split_y:
                break
        if can_split_y:
            return sort_bubbles_inside_panel_rtl(upper) + sort_bubbles_inside_panel_rtl(lower)

    return sorted(boxes, key=lambda b: (-round(((b[1] + b[3]) / 2.0) / 8.0), (b[0] + b[2]) / 2.0))


def _merge_overlapping_panels(panels):
    merged = True
    while merged:
        merged = False
        new_panels = []
        used = [False] * len(panels)
        for i in range(len(panels)):
            if used[i]:
                continue
            curr = list(panels[i])
            for j in range(i + 1, len(panels)):
                if used[j]:
                    continue
                iou, contain = compute_iou_and_containment(curr, panels[j])
                if iou > 0.25 or contain > 0.55:
                    curr = [
                        min(curr[0], panels[j][0]),
                        min(curr[1], panels[j][1]),
                        max(curr[2], panels[j][2]),
                        max(curr[3], panels[j][3])
                    ]
                    used[j] = True
                    merged = True
            new_panels.append(curr)
            used[i] = True
        panels = new_panels
    return panels


def detect_layout_full(image_path, conf_thresh=0.35, engine=None):
    """
    High-level layout detection returning {'engine', 'panels', 'balloons', 'text_boxes', 'sfx_boxes'}.
    Defaults to Koharu (RF-DETR Seg 2XL) for maximum quality, with automatic fallback to YOLO26n.
    """
    chosen = (engine or os.environ.get("MANGA_DETECTOR_ENGINE", DEFAULT_DETECTOR_ENGINE)).lower()
    if chosen == "koharu":
        try:
            from core.koharu_client import detect_layout_koharu
            res = detect_layout_koharu(image_path, use_cache=True)
            panels = res.get("panels") or []
            if not panels:
                img = cv2.imread(image_path)
                if img is not None:
                    h, w = img.shape[:2]
                    panels = [[0, 0, h, w]]
            return {
                "engine": "koharu",
                "panels": panels,
                "balloons": res.get("balloons") or [],
                "text_boxes": res.get("text_boxes") or [],
                "sfx_boxes": res.get("sfx_boxes") or [],
            }
        except Exception as e:
            print(f"[panel_detector] Koharu unavailable ({e}); falling back to YOLO26n.")

    panels, text_boxes = _detect_panels_yolo_onnx(image_path, conf_thresh=conf_thresh)
    return {
        "engine": "yolo",
        "panels": panels,
        "balloons": [],
        "text_boxes": text_boxes,
        "sfx_boxes": [],
    }


def detect_panels_yolo_with_text(image_path, conf_thresh=0.35, engine=None):
    """
    Detects manga panels and text blocks in strict Japanese reading order.
    Uses Koharu (RF-DETR Seg 2XL) by default with automatic fallback to YOLO26n ONNX.
    Returns (ordered_panels, text_boxes) where boxes are in [ymin, xmin, ymax, xmax] format.
    """
    res = detect_layout_full(image_path, conf_thresh=conf_thresh, engine=engine)
    return res["panels"], res["text_boxes"]


def _detect_panels_yolo_onnx(image_path, conf_thresh=0.35):
    """
    Legacy/fallback detector using YOLO26n-Manga109 ONNX model + Bleed Panel Recovery + Caption Fusion + Recursive XY-Cut Reading Order.
    Returns (ordered_panels, text_boxes) where boxes are in [ymin, xmin, ymax, xmax] format.
    """
    if cv2 is None or np is None:
        raise RuntimeError("opencv-python and numpy are required for YOLO panel detection")
    img = cv2.imread(image_path)
    if img is None:
        return [], []
    h, w = img.shape[:2]

    sess = get_yolo_session()
    if sess is None:
        return [[0, 0, h, w]], []

    scale = min(1024.0 / h, 1024.0 / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    dw, dh = (1024 - nw) / 2.0, (1024 - nh) / 2.0

    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

    blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

    preds = sess.run(None, {"images": blob})[0][0]

    raw_panels = []
    caption_panels = []
    low_conf_panels = []
    text_boxes = []
    for det in preds:
        x1, y1, x2, y2, score, cls_id = det
        rx1 = int(max(0, min(w, (x1 - left) / scale)))
        ry1 = int(max(0, min(h, (y1 - top) / scale)))
        rx2 = int(max(0, min(w, (x2 - left) / scale)))
        ry2 = int(max(0, min(h, (y2 - top) / scale)))

        if int(cls_id) == 0:
            if (rx2 - rx1) > w * 0.08 and (ry2 - ry1) > h * 0.08:
                cand_box = [ry1, rx1, ry2, rx2]
                if score >= conf_thresh:
                    if is_text_only_caption_box(img, cand_box):
                        caption_panels.append(cand_box)
                    else:
                        raw_panels.append(cand_box)
                elif score >= 0.12:
                    if not is_text_only_caption_box(img, cand_box):
                        low_conf_panels.append((float(score), cand_box))
        else:
            if score >= 0.22:
                text_boxes.append([ry1, rx1, ry2, rx2])

    if not raw_panels and low_conf_panels:
        low_conf_panels.sort(key=lambda x: -x[0])
        raw_panels.append(low_conf_panels[0][1])

    if not raw_panels and caption_panels:
        raw_panels = list(caption_panels)
        caption_panels = []

    if not raw_panels:
        return [[0, 0, h, w]], text_boxes

    # 1. Merge overlapping high-confidence art panels
    raw_panels = _merge_overlapping_panels(raw_panels)

    # 2. Recover borderless/bleed panels from low-confidence detections (0.12 <= score < 0.35)
    low_conf_panels.sort(key=lambda x: -x[0])
    page_area = float(h * w)
    for score, cand in low_conf_panels:
        cand_area = (cand[2] - cand[0]) * (cand[3] - cand[1])
        if cand_area < page_area * 0.08:
            continue
        overlaps = False
        for p in raw_panels:
            iou, contain = compute_iou_and_containment(cand, p)
            if iou > 0.18 or contain > 0.35:
                overlaps = True
                break
        if not overlaps:
            raw_panels.append(cand)
            raw_panels = _merge_overlapping_panels(raw_panels)

    # 3. Synthesize full-width bleed panels if top or bottom >= 28% of the page is still completely uncovered
    min_y = min(p[0] for p in raw_panels)
    max_y = max(p[2] for p in raw_panels)
    if min_y > h * 0.28:
        raw_panels.append([0, 0, max(int(h * 0.25), min_y - 6), w])
    if max_y < h * 0.72:
        raw_panels.append([min(int(h * 0.75), max_y + 6), 0, h, w])

    # Recover center spread gap if panels only exist on far left and far right (e.g. double-page castle spread 17.png)
    left_side_panels = [p for p in raw_panels if p[3] < w * 0.35]
    right_side_panels = [p for p in raw_panels if p[1] > w * 0.65]
    middle_panels = [p for p in raw_panels if not (p[3] < w * 0.35 or p[1] > w * 0.65)]
    if left_side_panels and right_side_panels and not middle_panels:
        gap_x1 = max(p[3] for p in left_side_panels) + 6
        gap_x2 = min(p[1] for p in right_side_panels) - 6
        if (gap_x2 - gap_x1) > w * 0.35:
            raw_panels.append([0, gap_x1, h, gap_x2])

    # Check if a row of panels leaves a large horizontal side uncovered that contains speech bubbles (text_boxes)
    extra_half_panels = []
    for p in raw_panels:
        py1, px1, py2, px2 = p
        ph = py2 - py1
        if ph > h * 0.22:
            row_mates = [p]
            for other in raw_panels:
                if other is p:
                    continue
                ov_y = min(py2, other[2]) - max(py1, other[0])
                if ov_y > min(ph, other[2] - other[0]) * 0.45:
                    row_mates.append(other)
            row_y1 = min(m[0] for m in row_mates)
            row_y2 = max(m[2] for m in row_mates)
            row_min_x = min(m[1] for m in row_mates)
            row_max_x = max(m[3] for m in row_mates)

            if row_min_x > w * 0.28:
                cand_left = [row_y1, 0, row_y2, row_min_x - 6]
                has_tb = any(
                    (cand_left[0] <= (tb[0] + tb[2]) / 2.0 <= cand_left[2]) and (cand_left[1] <= (tb[1] + tb[3]) / 2.0 <= cand_left[3])
                    for tb in text_boxes
                )
                if has_tb and not any(compute_iou_and_containment(cand_left, ex)[1] > 0.35 for ex in (raw_panels + extra_half_panels)):
                    extra_half_panels.append(cand_left)

            if row_max_x < w * 0.72:
                cand_right = [row_y1, row_max_x + 6, row_y2, w]
                has_tb = any(
                    (cand_right[0] <= (tb[0] + tb[2]) / 2.0 <= cand_right[2]) and (cand_right[1] <= (tb[1] + tb[3]) / 2.0 <= cand_right[3])
                    for tb in text_boxes
                )
                if not any(compute_iou_and_containment(cand_right, ex)[1] > 0.35 for ex in (raw_panels + extra_half_panels)):
                    if has_tb:
                        extra_half_panels.append(cand_right)
                    else:
                        # Extend tall right-column splash panel downward if it sits directly above cand_right (e.g. 14.png)
                        for up_p in raw_panels:
                            ov_x = min(up_p[3], cand_right[3]) - max(up_p[1], cand_right[1])
                            if ov_x > (cand_right[3] - cand_right[1]) * 0.65 and abs(up_p[2] - row_y1) < h * 0.15:
                                up_p[2] = max(up_p[2], row_y2)

    raw_panels.extend(extra_half_panels)

    # 4. Fuse caption/title banners into their immediately adjacent art panel
    for cap in caption_panels:
        best_idx = -1
        best_dist = 1e9
        for idx, ap in enumerate(raw_panels):
            overlap_y = min(cap[2], ap[2]) - max(cap[0], ap[0])
            if overlap_y > 0:
                dist_x = max(0, cap[1] - ap[3], ap[1] - cap[3])
                if dist_x < best_dist:
                    best_dist = dist_x
                    best_idx = idx
        if best_idx != -1 and best_dist < w * 0.15:
            ap = raw_panels[best_idx]
            raw_panels[best_idx] = [
                min(ap[0], cap[0]),
                min(ap[1], cap[1]),
                max(ap[2], cap[2]),
                max(ap[3], cap[3])
            ]
        elif best_idx == -1:
            raw_panels.append(cap)

    raw_panels = _merge_overlapping_panels(raw_panels)

    # 5. Expand only the single closest panel if a text box on its edge protrudes
    for tbox in text_boxes:
        ty1, tx1, ty2, tx2 = tbox
        tcx, tcy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
        # Skip expansion when the text center already sits inside a panel (prevents bleeding into neighbours)
        if any(p[0] <= tcy <= p[2] and p[1] <= tcx <= p[3] for p in raw_panels):
            continue
        best_p = None
        best_d = 1e9
        for p in raw_panels:
            if (p[0] - 25 <= tcy <= p[2] + 25) and (p[1] - 35 <= tcx <= p[3] + 35):
                pcx, pcy = (p[1] + p[3]) / 2.0, (p[0] + p[2]) / 2.0
                d = abs(tcx - pcx) + abs(tcy - pcy)
                if d < best_d:
                    best_d = d
                    best_p = p
        if best_p is not None:
            best_p[0] = min(best_p[0], ty1)
            best_p[1] = min(best_p[1], tx1)
            best_p[2] = max(best_p[2], ty2)
            best_p[3] = max(best_p[3], tx2)

    # 6. Apply universal tier unification and breathing margins (removes micro-slicing and edge clipping)
    raw_panels = unify_manga_tiers(raw_panels, w, h)

    ordered = sort_manga_reading_order(raw_panels, h)
    ordered_tboxes = sort_bubbles_inside_panel_rtl(text_boxes)
    return ordered, ordered_tboxes


def unify_manga_tiers(raw_panels, img_w, img_h):
    """
    Applies the universal manga tier unification standard:
    1. Clusters panels into horizontal tiers by substantial vertical overlap.
    2. Merges tier-mates into a single full-width panel if tier has 1 panel (bleed) or >= 3 sub-panels (strip/montage).
    3. Keeps distinct 2-panel rows divided while extending outer edges to page margins.
    4. Adds a safety breathing padding (12px) around each panel box so borders and bubbles are never clipped.
    """
    if not raw_panels:
        return [[0, 0, img_h, img_w]]

    sorted_p = sorted(raw_panels, key=lambda b: (b[0] + b[2]) / 2.0)
    tiers = []
    for p in sorted_p:
        py1, px1, py2, px2 = p
        ph = py2 - py1
        placed = False
        for tier in tiers:
            ty1 = min(m[0] for m in tier)
            ty2 = max(m[2] for m in tier)
            th = ty2 - ty1
            ov_y = min(py2, ty2) - max(py1, ty1)
            if ov_y > min(ph, th) * 0.55:
                tier.append(p)
                placed = True
                break
        if not placed:
            tiers.append([p])

    final_panels = []
    for tier in tiers:
        ty1 = min(m[0] for m in tier)
        ty2 = max(m[2] for m in tier)

        if len(tier) == 1:
            final_panels.append([ty1, 0, ty2, img_w])
            continue

        if len(tier) >= 3:
            final_panels.append([ty1, 0, ty2, img_w])
            continue

        sorted_tier = sorted(tier, key=lambda b: -((b[1] + b[3]) / 2.0))
        p_right, p_left = sorted_tier[0], sorted_tier[1]

        if p_right[1] >= p_left[1] + (p_left[3] - p_left[1]) * 0.35:
            p_right_clean = [min(p_right[0], ty1), max(0, p_right[1] - 10), max(p_right[2], ty2), img_w]
            p_left_clean = [min(p_left[0], ty1), 0, max(p_left[2], ty2), min(img_w, p_left[3] + 10)]
            final_panels.append(p_right_clean)
            final_panels.append(p_left_clean)
        else:
            final_panels.append([ty1, 0, ty2, img_w])

    pad = 12
    padded = []
    for p in final_panels:
        padded.append([
            max(0, p[0] - pad),
            max(0, p[1] - pad),
            min(img_h, p[2] + pad),
            min(img_w, p[3] + pad)
        ])
    return padded


def detect_panels_yolo(image_path, conf_thresh=0.35):
    ordered, _ = detect_panels_yolo_with_text(image_path, conf_thresh=conf_thresh)
    return ordered


def detect_panels_autonomous(image_path):
    """Legacy wrapper returning dict format [{'x1', 'y1', 'x2', 'y2', 'w', 'h'}]."""
    boxes = detect_panels_yolo(image_path)
    res = []
    for y1, x1, y2, x2 in boxes:
        res.append({
            'x1': int(x1),
            'y1': int(y1),
            'x2': int(x2),
            'y2': int(y2),
            'w': int(x2 - x1),
            'h': int(y2 - y1)
        })
    return res


def _normalize_box_4(raw_box: Any) -> list[int]:
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) < 4:
        raise ValueError(f"Expected 4-element bounding box, got {raw_box!r}")
    return [int(round(float(v))) for v in raw_box[:4]]


def parse_mokuro_document(source: str | Path | Mapping[str, Any], *, sort_rtl: bool = True) -> dict[str, Any]:
    """Parse .mokuro JSON (pages -> blocks -> lines/bbox) into normalized dicts."""
    if isinstance(source, (str, Path)):
        payload = json.loads(Path(source).read_text(encoding="utf-8"))
    elif isinstance(source, Mapping):
        payload = dict(source)
    else:
        raise TypeError("source must be a file path or mapping")

    raw_pages = payload.get("pages")
    if not isinstance(raw_pages, list):
        raise ValueError("Invalid .mokuro schema: 'pages' must be a list")

    pages: list[dict[str, Any]] = []
    for page in raw_pages:
        if not isinstance(page, Mapping):
            raise ValueError("Invalid .mokuro schema: each page must be a mapping")
        blocks: list[dict[str, Any]] = []
        for blk in page.get("blocks") or []:
            xyxy = _normalize_box_4(blk.get("box") if blk.get("box") is not None else blk.get("bbox"))
            lines = [str(line) for line in (blk.get("lines") or [])]
            blocks.append({
                "box": [xyxy[1], xyxy[0], xyxy[3], xyxy[2]],
                "xyxy": xyxy,
                "lines": lines,
                "text": " ".join(ln.strip() for ln in lines if ln.strip()),
                "vertical": bool(blk.get("vertical", True)),
                "font_size": float(blk.get("font_size", 0.0) or 0.0),
                "lines_coords": [list(poly) for poly in (blk.get("lines_coords") or [])],
            })
        if sort_rtl and len(blocks) > 1:
            queues: dict[tuple[int, int, int, int], list[dict[str, Any]]] = defaultdict(list)
            for blk in blocks:
                queues[tuple(blk["box"])].append(blk)
            blocks = [queues[tuple(b)].pop(0) for b in sort_bubbles_inside_panel_rtl([b["box"] for b in blocks])]
        pages.append({
            "version": str(page.get("version") or payload.get("version") or "0.2.0"),
            "img_path": str(page.get("img_path") or ""),
            "img_width": int(page.get("img_width") or 0),
            "img_height": int(page.get("img_height") or 0),
            "blocks": blocks,
        })
    return {
        "version": str(payload.get("version") or "0.2.0"),
        "title": str(payload.get("title") or ""),
        "title_uuid": str(payload.get("title_uuid") or ""),
        "volume": str(payload.get("volume") or ""),
        "volume_uuid": str(payload.get("volume_uuid") or ""),
        "pages": pages,
    }


def export_mokuro_document(
    pages: list[Mapping[str, Any]],
    output_path: str | Path | None = None,
    *,
    title: str = "",
    volume: str = "",
    version: str = "0.2.0",
    coord_format: str = "xyxy",
) -> dict[str, Any]:
    """Build (and optionally write) a .mokuro JSON document with pages -> blocks -> lines/bbox."""
    if coord_format not in {"xyxy", "yxyx"}:
        raise ValueError("coord_format must be 'xyxy' or 'yxyx'")
    serialized_pages: list[dict[str, Any]] = []
    for page in pages:
        serialized_blocks: list[dict[str, Any]] = []
        for blk in page.get("blocks") or []:
            if blk.get("xyxy") is not None:
                xyxy = _normalize_box_4(blk["xyxy"])
            else:
                raw_box = _normalize_box_4(blk.get("box") if blk.get("box") is not None else blk.get("bbox"))
                xyxy = [raw_box[1], raw_box[0], raw_box[3], raw_box[2]] if coord_format == "yxyx" else raw_box
            raw_lines = blk.get("lines")
            if raw_lines is None:
                text_val = str(blk.get("text") or "").strip()
                lines = [ln for ln in text_val.splitlines() if ln.strip()] if text_val else []
            else:
                lines = [str(ln) for ln in raw_lines]
            serialized_blocks.append({
                "box": xyxy,
                "vertical": bool(blk.get("vertical", True)),
                "font_size": float(blk.get("font_size", 16.0) or 16.0),
                "lines_coords": [list(poly) for poly in (blk.get("lines_coords") or [])],
                "lines": lines,
            })
        serialized_pages.append({
            "version": str(page.get("version") or version),
            "img_width": int(page.get("img_width") or 0),
            "img_height": int(page.get("img_height") or 0),
            "img_path": str(page.get("img_path") or ""),
            "blocks": serialized_blocks,
        })
    doc = {"version": version, "title": title, "title_uuid": "", "volume": volume, "volume_uuid": "", "pages": serialized_pages}
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return doc


def filter_empty_mokuro_blocks(
    doc: Mapping[str, Any],
    *,
    drop_empty_pages: bool = False,
) -> dict[str, Any]:
    """Remove empty or whitespace-only .mokuro text blocks before TTS synthesis."""
    raw_pages = doc.get("pages")
    if not isinstance(raw_pages, list):
        raise ValueError("Invalid .mokuro schema: 'pages' must be a list")

    filtered_pages: list[dict[str, Any]] = []
    for page in raw_pages:
        if not isinstance(page, Mapping):
            raise ValueError("Invalid .mokuro schema: each page must be a mapping")
        kept_blocks: list[dict[str, Any]] = []
        for blk in page.get("blocks") or []:
            lines = [str(ln) for ln in (blk.get("lines") or []) if str(ln).strip()]
            text = str(blk.get("text") or "").strip() or " ".join(ln.strip() for ln in lines)
            if not text:
                continue
            kept = dict(blk)
            kept["lines"] = lines if lines else [text]
            if "text" in kept or blk.get("text") is not None:
                kept["text"] = text
            kept_blocks.append(kept)
        if drop_empty_pages and not kept_blocks:
            continue
        filtered_pages.append({**page, "blocks": kept_blocks})
    return {**doc, "pages": filtered_pages}


def _mokuro_page_sort_key(page: Mapping[str, Any]) -> tuple[Any, ...]:
    if page.get("page_index") is not None:
        return (0, int(page["page_index"]), str(page.get("img_path") or ""))
    img_path = str(page.get("img_path") or "").strip()
    parts = [(0, int(p)) if p.isdigit() else (1, p.lower()) for p in re.split(r"(\d+)", img_path) if p]
    return (1, tuple(parts))


def validate_mokuro_page_order(
    doc: Mapping[str, Any],
    *,
    sort_if_unordered: bool = False,
) -> dict[str, Any]:
    """Validate (or naturally reorder) .mokuro pages and reject duplicate img_path entries."""
    raw_pages = doc.get("pages")
    if not isinstance(raw_pages, list):
        raise ValueError("Invalid .mokuro schema: 'pages' must be a list")

    seen_paths: set[str] = set()
    pages: list[dict[str, Any]] = []
    for page in raw_pages:
        if not isinstance(page, Mapping):
            raise ValueError("Invalid .mokuro schema: each page must be a mapping")
        img_path = str(page.get("img_path") or "").strip()
        if img_path:
            if img_path in seen_paths:
                raise ValueError(f"Duplicate .mokuro page img_path: {img_path!r}")
            seen_paths.add(img_path)
        pages.append(dict(page))

    ordered = sorted(pages, key=_mokuro_page_sort_key)
    if [id(p) for p in ordered] != [id(p) for p in pages]:
        if not sort_if_unordered:
            raise ValueError("Invalid .mokuro page order: pages are not sorted in natural order")
        pages = ordered
    return {**doc, "pages": pages}
