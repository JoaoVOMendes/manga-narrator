from collections import OrderedDict
from dataclasses import dataclass
import math
import os
import subprocess
import threading

import cv2
import numpy as np
import onnxruntime as ort

BASE_DIR = r"E:\IdeaForge\projects\manga-narrator"
DEPTH_MODEL_PATH = os.path.join(
    BASE_DIR, "assets", "models", "depth_anything_v2_small_int8.onnx"
)
DEPTH_MODEL_FP16_PATH = os.path.join(
    BASE_DIR, "assets", "models", "depth_anything_v2_small_fp16.onnx"
)

_LOCK = threading.Lock()
_GRID_LOCK = threading.Lock()
_DEPTH_SESSION = None
_INPUT_NAME = "pixel_values"
_INPUT_IS_FP16 = False
_ACTIVE_PROVIDER = "CPUExecutionProvider"
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
_GRID_CACHE: OrderedDict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = OrderedDict()
_GRID_CACHE_MAX = 8


@dataclass
class ParallaxContext:
    """Precomputed per-panel buffers and geometry for zero-allocation 2.5D parallax."""

    panel_bgr: np.ndarray
    pw: int
    ph: int
    cx: float
    cy: float
    dx_grid: np.ndarray
    dy_grid: np.ndarray
    depth_zoom_term: np.ndarray
    disp_x_weight: np.ndarray
    disp_y_weight: np.ndarray
    map_x: np.ndarray
    map_y: np.ndarray
    inv_z_buf: np.ndarray
    overscan: float


def get_depth_session():
    global _DEPTH_SESSION, _INPUT_NAME, _INPUT_IS_FP16, _ACTIVE_PROVIDER
    if _DEPTH_SESSION is not None:
        return _DEPTH_SESSION
    with _LOCK:
        if _DEPTH_SESSION is not None:
            return _DEPTH_SESSION
        sess = None
        if "DmlExecutionProvider" in ort.get_available_providers() and os.path.exists(DEPTH_MODEL_FP16_PATH):
            try:
                sess = ort.InferenceSession(
                    DEPTH_MODEL_FP16_PATH,
                    providers=["DmlExecutionProvider", "CPUExecutionProvider"],
                )
            except Exception as e:
                print(f"[motion_25d] DirectML unavailable ({e}); falling back to CPU INT8.")
                sess = None

        if sess is None:
            fallback_path = DEPTH_MODEL_PATH if os.path.exists(DEPTH_MODEL_PATH) else DEPTH_MODEL_FP16_PATH
            if not os.path.exists(fallback_path):
                raise FileNotFoundError(f"Depth Anything V2 model not found: {fallback_path}")
            sess = ort.InferenceSession(fallback_path, providers=["CPUExecutionProvider"])

        inp = sess.get_inputs()[0]
        _INPUT_NAME = inp.name
        _INPUT_IS_FP16 = "float16" in str(inp.type).lower()
        _ACTIVE_PROVIDER = sess.get_providers()[0]
        _DEPTH_SESSION = sess
    return _DEPTH_SESSION


def _get_cached_grid(ph: int, pw: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Returns cached (dx_grid, dy_grid, edge_feather, cx, cy) for a panel shape."""
    key = (ph, pw)
    with _GRID_LOCK:
        cached = _GRID_CACHE.get(key)
        if cached is not None:
            _GRID_CACHE.move_to_end(key)
            return cached

    cx = (pw - 1) * 0.5
    cy = (ph - 1) * 0.5
    xs = np.arange(pw, dtype=np.float32)[np.newaxis, :]
    ys = np.arange(ph, dtype=np.float32)[:, np.newaxis]
    dx_grid = np.broadcast_to(xs - cx, (ph, pw)).copy()
    dy_grid = np.broadcast_to(ys - cy, (ph, pw)).copy()

    # Softly taper parallax near the outer 4% border so manga panel frames stay straight.
    if pw >= 16 and ph >= 16:
        edge_x = np.minimum(xs, (pw - 1) - xs) / max(1.0, pw * 0.04)
        edge_y = np.minimum(ys, (ph - 1) - ys) / max(1.0, ph * 0.04)
        edge_feather = np.clip(np.minimum(edge_x, edge_y), 0.0, 1.0).astype(np.float32)
    else:
        edge_feather = np.ones((ph, pw), dtype=np.float32)

    entry = (dx_grid, dy_grid, edge_feather, cx, cy)
    with _GRID_LOCK:
        _GRID_CACHE[key] = entry
        _GRID_CACHE.move_to_end(key)
        while len(_GRID_CACHE) > _GRID_CACHE_MAX:
            _GRID_CACHE.popitem(last=False)
    return entry


def estimate_depth_map(panel_bgr: np.ndarray, input_size: int = 518) -> np.ndarray:
    """
    Runs Depth Anything V2 Small (int8 ONNX) on a manga panel and returns a
    disocclusion-softened [0.0, 1.0] float32 depth map matching (ph, pw) where 1.0 = foreground.
    """
    if panel_bgr is None or panel_bgr.size == 0:
        return np.zeros((1, 1), dtype=np.float32)

    ph, pw = panel_bgr.shape[:2]
    sess = get_depth_session()

    rgb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_CUBIC)
    norm = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    blob = np.transpose(norm, (2, 0, 1))[np.newaxis, ...].astype(
        np.float16 if _INPUT_IS_FP16 else np.float32
    )

    depth_raw = sess.run(None, {_INPUT_NAME: blob})[0]
    depth = np.nan_to_num(np.squeeze(depth_raw).astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    d_min, d_max = float(np.min(depth)), float(np.max(depth))
    if d_max - d_min > 1e-6:
        depth = (depth - d_min) / (d_max - d_min)
    else:
        depth = np.zeros_like(depth, dtype=np.float32)

    # Disocclusion-safe softening: slight foreground dilation + adaptive blur prevents
    # harsh depth cliffs from tearing/smearing background line-art along character edges.
    dilate_k = max(3, min(11, (min(depth.shape[0], depth.shape[1]) // 90) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
    depth_dilated = cv2.dilate(depth, kernel)
    depth_blended = (0.65 * depth + 0.35 * depth_dilated).astype(np.float32)

    depth_full = cv2.resize(depth_blended, (pw, ph), interpolation=cv2.INTER_LINEAR)
    blur_k = max(15, min(41, (min(ph, pw) // 22) | 1))
    depth_smooth = cv2.GaussianBlur(depth_full, (blur_k, blur_k), 0)
    return np.clip(depth_smooth, 0.0, 1.0).astype(np.float32)


def _compute_camera_motion(progress: float, cam_mode: str, intensity: float) -> tuple[float, float, float]:
    """Returns smooth (dx, dy, zoom) for normalized progress in [0, 1]."""
    t = max(0.0, min(1.0, float(progress)))
    ease = 0.5 - 0.5 * math.cos(math.pi * t)
    mode = (cam_mode or "ken_burns_default").lower()

    if mode == "zoom_in_fast":
        u = min(1.0, t / 0.55)
        fast_ease = 1.0 - (1.0 - u) ** 3
        dx = math.sin(t * math.pi) * intensity * 0.40
        dy = -0.22 * intensity * fast_ease
        zoom = 1.0 + 0.085 * (0.75 * fast_ease + 0.25 * ease)
    elif mode == "pan_up":
        dx = math.sin(t * math.pi * 2.0) * intensity * 0.22
        dy = (0.5 - ease) * intensity * 1.30
        zoom = 1.0 + 0.04 * ease
    elif mode == "shake_impact":
        # Smooth attack over first 5% prevents an abrupt step at frame 0
        attack = min(1.0, t / 0.05)
        decay = math.exp(-t * 5.2) * attack
        dx = math.sin(t * 34.0) * intensity * 0.85 * decay
        dy = math.cos(t * 27.0) * intensity * 0.65 * decay
        zoom = 1.0 + 0.055 * (1.0 - math.exp(-t * 4.0))
    else:
        dx = (ease - 0.5) * intensity * 1.20
        dy = math.sin(t * math.pi) * intensity * 0.30
        zoom = 1.0 + 0.045 * ease

    return dx, dy, zoom


def _safe_overscan(intensity: float) -> float:
    """Computes minimum overscan zoom guaranteed to keep all remapped coordinates inside bounds."""
    return max(1.08, 1.0 / max(0.75, 1.0 - 2.2 * abs(intensity)) + 0.025)


def prepare_25d_context(
    panel_bgr: np.ndarray,
    depth_map: np.ndarray,
    intensity: float = 0.032,
    target_size: tuple[int, int] | None = None,
) -> ParallaxContext:
    """
    Precomputes per-panel meshgrids, edge feathering, and reusable remap buffers once
    per panel. When target_size=(tw, th) is smaller than the raw panel (e.g., 2x MangaJaNai),
    pre-scales the working panel to ~1.12x target resolution for faster, sharper remaps.
    """
    work_panel = panel_bgr
    work_depth = depth_map.astype(np.float32, copy=False)
    ph, pw = work_panel.shape[:2]

    if target_size is not None:
        tw, th = target_size
        work_max_w = max(2, int(round(tw * 1.15)))
        work_max_h = max(2, int(round(th * 1.15)))
        if pw > work_max_w and ph > work_max_h:
            scale = max(work_max_w / max(1, pw), work_max_h / max(1, ph))
            if scale < 0.92:
                nw = max(2, int(round(pw * scale)))
                nh = max(2, int(round(ph * scale)))
                work_panel = cv2.resize(work_panel, (nw, nh), interpolation=cv2.INTER_AREA)
                work_depth = cv2.resize(work_depth, (nw, nh), interpolation=cv2.INTER_LINEAR)
                ph, pw = nh, nw

    if work_depth.shape[:2] != (ph, pw):
        work_depth = cv2.resize(work_depth, (pw, ph), interpolation=cv2.INTER_LINEAR)

    dx_grid, dy_grid, edge_feather, cx, cy = _get_cached_grid(ph, pw)
    depth_zoom_term = ((work_depth - 0.35) * 0.055 * edge_feather).astype(np.float32)
    disp_base = (0.35 + 0.65 * work_depth) * edge_feather
    disp_x_weight = (disp_base * pw).astype(np.float32)
    disp_y_weight = (disp_base * ph).astype(np.float32)

    return ParallaxContext(
        panel_bgr=np.ascontiguousarray(work_panel),
        pw=pw,
        ph=ph,
        cx=cx,
        cy=cy,
        dx_grid=dx_grid,
        dy_grid=dy_grid,
        depth_zoom_term=depth_zoom_term,
        disp_x_weight=disp_x_weight,
        disp_y_weight=disp_y_weight,
        map_x=np.empty((ph, pw), dtype=np.float32),
        map_y=np.empty((ph, pw), dtype=np.float32),
        inv_z_buf=np.empty((ph, pw), dtype=np.float32),
        overscan=_safe_overscan(intensity),
    )


def render_25d_parallax_frame(
    panel_bgr: np.ndarray,
    depth_map: np.ndarray,
    progress: float,
    cam_mode: str = "ken_burns_default",
    intensity: float = 0.032,
    ctx: ParallaxContext | None = None,
) -> np.ndarray:
    """
    Applies vectorized 2.5D depth-parallax camera motion using precomputed grids,
    disocclusion-safe depth softening, and edge-safe overscan + coordinate clamping
    so zero border reflection or black edge artifacts appear.
    """
    if panel_bgr is None or panel_bgr.size == 0:
        return panel_bgr

    dx, dy, zoom = _compute_camera_motion(progress, cam_mode, intensity)

    if ctx is not None:
        eff_zoom = zoom * ctx.overscan
        np.add(eff_zoom, ctx.depth_zoom_term, out=ctx.inv_z_buf)
        np.reciprocal(ctx.inv_z_buf, out=ctx.inv_z_buf)

        np.multiply(ctx.dx_grid, ctx.inv_z_buf, out=ctx.map_x)
        ctx.map_x += ctx.cx
        if dx != 0.0:
            ctx.map_x -= dx * ctx.disp_x_weight
        np.clip(ctx.map_x, 0.0, float(ctx.pw - 1), out=ctx.map_x)

        np.multiply(ctx.dy_grid, ctx.inv_z_buf, out=ctx.map_y)
        ctx.map_y += ctx.cy
        if dy != 0.0:
            ctx.map_y -= dy * ctx.disp_y_weight
        np.clip(ctx.map_y, 0.0, float(ctx.ph - 1), out=ctx.map_y)

        return cv2.remap(
            ctx.panel_bgr,
            ctx.map_x,
            ctx.map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    ph, pw = panel_bgr.shape[:2]
    dmap = depth_map.astype(np.float32, copy=False)
    if dmap.shape[:2] != (ph, pw):
        dmap = cv2.resize(dmap, (pw, ph), interpolation=cv2.INTER_LINEAR)

    dx_grid, dy_grid, edge_feather, cx, cy = _get_cached_grid(ph, pw)
    eff_zoom = zoom * _safe_overscan(intensity)
    inv_z = 1.0 / (eff_zoom + (dmap - 0.35) * 0.055 * edge_feather)
    disp_base = (0.35 + 0.65 * dmap) * edge_feather

    map_x = np.clip(cx + dx_grid * inv_z - (dx * pw * disp_base), 0.0, float(pw - 1)).astype(np.float32)
    map_y = np.clip(cy + dy_grid * inv_z - (dy * ph * disp_base), 0.0, float(ph - 1)).astype(np.float32)

    return cv2.remap(
        panel_bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def render_25d_clip(
    panel_bgr: np.ndarray,
    out_mp4: str,
    duration_s: float = 4.0,
    fps: int = 24,
    cam_mode: str = "zoom_in_fast",
    out_size: tuple[int, int] = (1920, 1080),
) -> bool:
    """
    Renders a standalone 2.5D parallax MP4 clip (compatible with 03b_hero_clips/)
    using Depth Anything V2 Small + precomputed vectorized remap + FFmpeg libx264.
    """
    if panel_bgr is None or panel_bgr.size == 0:
        return False

    from core.video_composer import FFMPEG, create_blurred_backdrop

    out_w, out_h = out_size
    ph, pw = panel_bgr.shape[:2]
    depth = estimate_depth_map(panel_bgr)
    backdrop = create_blurred_backdrop(panel_bgr, out_w, out_h)

    scale = min((out_h - 48) / max(1, ph), (out_w - 48) / max(1, pw))
    cur_w = max(2, int(round(pw * scale)))
    cur_h = max(2, int(round(ph * scale)))
    cx = (out_w - cur_w) // 2
    cy = (out_h - cur_h) // 2

    ctx = prepare_25d_context(panel_bgr, depth, target_size=(cur_w, cur_h))

    total_frames = max(1, int(round(duration_s * fps)))
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)

    cmd = [
        FFMPEG, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "19",
        "-pix_fmt", "yuv420p",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for f in range(total_frames):
            progress = f / max(1, total_frames - 1)
            warped = render_25d_parallax_frame(panel_bgr, depth, progress, cam_mode=cam_mode, ctx=ctx)
            scaled = cv2.resize(warped, (cur_w, cur_h), interpolation=cv2.INTER_LINEAR)
            canvas = backdrop.copy()
            canvas[cy : cy + cur_h, cx : cx + cur_w] = scaled
            cv2.rectangle(canvas, (cx, cy), (cx + cur_w, cy + cur_h), (255, 255, 255), 2)
            proc.stdin.write(canvas.tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait()

    return proc.returncode == 0 and os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 10240
