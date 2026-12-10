import glob
import os
import sys
import threading
import time

import cv2
import numpy as np
import torch

BASE_DIR = r"E:\IdeaForge\projects\manga-narrator"
MANGAJANAI_MODEL = os.path.join(
    BASE_DIR, "assets", "models", "mangajanai", "2x_MangaJaNai_1600p_V1_ESRGAN_90k.pth"
)
MANGAJANAI_ONNX = os.path.join(
    BASE_DIR, "assets", "models", "mangajanai", "2x_MangaJaNai_1600p_V1.onnx"
)
COLORIZATION_TOOLS_DIR = os.path.join(BASE_DIR, "assets", "tools", "manga_colorization_v2")
COLORIZATION_GEN_PATH = os.path.join(
    BASE_DIR, "assets", "models", "manga_colorization_v2", "generator.zip"
)
COLORIZATION_WEIGHTS_DIR = os.path.join(
    BASE_DIR, "assets", "models", "manga_colorization_v2"
)

_LOCK = threading.Lock()
_UPSCALE_MODEL = None
_UPSCALE_ONNX_SESSION = None
_UPSCALE_ONNX_TRIED = False
_COLORIZER = None
_DENOISER = None
_RESIZE_PAD_FN = None


def _get_upscale_model():
    global _UPSCALE_MODEL
    if _UPSCALE_MODEL is not None:
        return _UPSCALE_MODEL
    with _LOCK:
        if _UPSCALE_MODEL is not None:
            return _UPSCALE_MODEL
        if not os.path.exists(MANGAJANAI_MODEL):
            raise FileNotFoundError(f"MangaJaNai model not found: {MANGAJANAI_MODEL}")
        import spandrel

        model = spandrel.ModelLoader(device="cpu").load_from_file(MANGAJANAI_MODEL)
        model.eval()
        _UPSCALE_MODEL = model
    return _UPSCALE_MODEL


def _get_upscale_onnx_session():
    global _UPSCALE_ONNX_SESSION, _UPSCALE_ONNX_TRIED
    if _UPSCALE_ONNX_TRIED:
        return _UPSCALE_ONNX_SESSION
    with _LOCK:
        if _UPSCALE_ONNX_TRIED:
            return _UPSCALE_ONNX_SESSION
        _UPSCALE_ONNX_TRIED = True
        if not os.path.exists(MANGAJANAI_ONNX):
            return None
        try:
            import onnxruntime as ort
            if "DmlExecutionProvider" not in ort.get_available_providers():
                return None
            _UPSCALE_ONNX_SESSION = ort.InferenceSession(
                MANGAJANAI_ONNX,
                providers=["DmlExecutionProvider", "CPUExecutionProvider"],
            )
        except Exception as e:
            print(f"[image_enhancer] MangaJaNai DirectML ONNX unavailable ({e}); using CPU PyTorch.")
            _UPSCALE_ONNX_SESSION = None
    return _UPSCALE_ONNX_SESSION


def _run_tiled_upscale(
    img_rgb: np.ndarray,
    infer_tile_fn,
    scale: int = 2,
    tile_size: int = 512,
    tile_pad: int = 16,
    tile_yield_s: float = 0.0,
) -> np.ndarray:
    h, w, c = img_rgb.shape
    out_h, out_w = h * scale, w * scale
    output = np.zeros((out_h, out_w, c), dtype=np.uint8)

    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            x_end = min(x + tile_size, w)
            y_end = min(y + tile_size, h)

            in_x1 = max(x - tile_pad, 0)
            in_y1 = max(y - tile_pad, 0)
            in_x2 = min(x_end + tile_pad, w)
            in_y2 = min(y_end + tile_pad, h)

            tile = img_rgb[in_y1:in_y2, in_x1:in_x2]
            pred_np = infer_tile_fn(tile)

            crop_x1 = (x - in_x1) * scale
            crop_y1 = (y - in_y1) * scale
            crop_x2 = crop_x1 + (x_end - x) * scale
            crop_y2 = crop_y1 + (y_end - y) * scale

            output[y * scale : y_end * scale, x * scale : x_end * scale] = pred_np[
                crop_y1:crop_y2, crop_x1:crop_x2
            ]
            if tile_yield_s > 0.0:
                time.sleep(tile_yield_s)
    return output


def _tiled_upscale_rgb(
    img_rgb: np.ndarray,
    model,
    scale: int = 2,
    tile_size: int = 512,
    tile_pad: int = 16,
) -> np.ndarray:
    def _infer_torch(tile: np.ndarray) -> np.ndarray:
        tensor = (
            torch.from_numpy(tile.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        pred = model(tensor).squeeze(0).clamp(0.0, 1.0)
        return (pred.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

    with torch.no_grad():
        return _run_tiled_upscale(img_rgb, _infer_torch, scale=scale, tile_size=tile_size, tile_pad=tile_pad)


def _tiled_upscale_rgb_onnx(
    img_rgb: np.ndarray,
    sess,
    scale: int = 2,
    tile_size: int = 320,
    tile_pad: int = 16,
    tile_yield_s: float = 0.05,
) -> np.ndarray:
    inp_name = sess.get_inputs()[0].name
    safe_tile = min(int(tile_size), 320)

    def _infer_onnx(tile: np.ndarray) -> np.ndarray:
        blob = np.transpose(tile.astype(np.float32) / 255.0, (2, 0, 1))[np.newaxis, ...]
        pred = sess.run(None, {inp_name: blob})[0][0]
        pred = np.clip(np.transpose(pred, (1, 2, 0)), 0.0, 1.0)
        return (pred * 255.0).round().astype(np.uint8)

    return _run_tiled_upscale(
        img_rgb,
        _infer_onnx,
        scale=scale,
        tile_size=safe_tile,
        tile_pad=tile_pad,
        tile_yield_s=tile_yield_s,
    )


def upscale_manga_image(
    image_path: str,
    output_path: str,
    tile_size: int = 512,
    tile_pad: int = 16,
) -> bool:
    """
    2x HD restoration using MangaJaNai 1600p (ESRGAN).
    Uses ONNX DirectML (AMD GPU) by default with automatic fallback to spandrel PyTorch CPU.
    Skips recomputation when output_path is newer than image_path.
    """
    if not os.path.exists(image_path):
        return False
    if os.path.exists(output_path):
        try:
            if os.path.getmtime(output_path) >= os.path.getmtime(image_path) and os.path.getsize(output_path) > 1024:
                return True
        except Exception:
            pass

    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return False
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    out_rgb = None
    use_dml = os.environ.get("MANGA_UPSCALE_ENGINE", "").lower() != "cpu"
    if use_dml:
        sess = _get_upscale_onnx_session()
        if sess is not None:
            try:
                out_rgb = _tiled_upscale_rgb_onnx(
                    img_rgb, sess, scale=2, tile_size=tile_size, tile_pad=tile_pad
                )
            except Exception as e:
                print(f"[image_enhancer] DirectML upscale failed ({e}); falling back to CPU PyTorch.")
                out_rgb = None

    if out_rgb is None:
        model = _get_upscale_model()
        scale = int(getattr(model, "scale", 2) or 2)
        out_rgb = _tiled_upscale_rgb(img_rgb, model, scale=scale, tile_size=tile_size, tile_pad=tile_pad)

    out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp_out = output_path + ".tmp.png"
    if cv2.imwrite(tmp_out, out_bgr):
        os.replace(tmp_out, output_path)
    return os.path.exists(output_path) and os.path.getsize(output_path) > 1024


def _get_colorizer():
    global _COLORIZER, _DENOISER, _RESIZE_PAD_FN
    if _COLORIZER is not None:
        return _COLORIZER, _DENOISER, _RESIZE_PAD_FN
    with _LOCK:
        if _COLORIZER is not None:
            return _COLORIZER, _DENOISER, _RESIZE_PAD_FN
        if not os.path.exists(COLORIZATION_GEN_PATH):
            raise FileNotFoundError(f"Colorization generator not found: {COLORIZATION_GEN_PATH}")
        if COLORIZATION_TOOLS_DIR not in sys.path:
            sys.path.insert(0, COLORIZATION_TOOLS_DIR)

        from networks.models import Colorizer
        from utils.utils import resize_pad

        colorizer = Colorizer().to("cpu")
        state = torch.load(COLORIZATION_GEN_PATH, map_location="cpu", weights_only=False)
        colorizer.generator.load_state_dict(state)
        colorizer.eval()

        denoiser = None
        net_rgb = os.path.join(COLORIZATION_WEIGHTS_DIR, "net_rgb.pth")
        if os.path.exists(net_rgb):
            try:
                from denoising.denoiser import FFDNetDenoiser
                denoiser = FFDNetDenoiser("cpu", _weights_dir=COLORIZATION_WEIGHTS_DIR + os.sep)
            except Exception:
                denoiser = None

        _COLORIZER = colorizer
        _DENOISER = denoiser
        _RESIZE_PAD_FN = resize_pad
    return _COLORIZER, _DENOISER, _RESIZE_PAD_FN


def colorize_hero_panel(panel_bgr: np.ndarray, size: int = 576) -> np.ndarray:
    """
    Selectively colorizes a hero manga panel using manga-colorization-v2 on CPU,
    then transfers Cr/Cb chrominance onto original Y luminance to preserve sharp ink lines.
    Returns original panel_bgr on any error.
    """
    if panel_bgr is None or panel_bgr.size == 0:
        return panel_bgr
    try:
        from torchvision.transforms import ToTensor

        colorizer, denoiser, resize_pad = _get_colorizer()
        ph, pw = panel_bgr.shape[:2]
        img_rgb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB)
        if denoiser is not None:
            img_rgb = denoiser.get_denoised_image(img_rgb, sigma=25)

        padded_gray, pad = resize_pad(img_rgb, size)
        tensor_img = ToTensor()(padded_gray).unsqueeze(0)
        hint = torch.zeros(1, 4, tensor_img.shape[2], tensor_img.shape[3], dtype=torch.float32)

        with torch.no_grad():
            fake_color, _ = colorizer(torch.cat([tensor_img, hint], dim=1))
        result = fake_color[0].detach().cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5
        if pad[0] != 0:
            result = result[: -pad[0]]
        if pad[1] != 0:
            result = result[:, : -pad[1]]

        color_rgb = np.clip(result * 255.0, 0, 255).astype(np.uint8)
        color_bgr = cv2.cvtColor(color_rgb, cv2.COLOR_RGB2BGR)
        color_resized = cv2.resize(color_bgr, (pw, ph), interpolation=cv2.INTER_CUBIC)

        orig_ycrcb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2YCrCb)
        col_ycrcb = cv2.cvtColor(color_resized, cv2.COLOR_BGR2YCrCb)
        merged_ycrcb = orig_ycrcb.copy()
        merged_ycrcb[:, :, 1:] = col_ycrcb[:, :, 1:]
        return cv2.cvtColor(merged_ycrcb, cv2.COLOR_YCrCb2BGR)
    except Exception as e:
        print(f"[image_enhancer] colorize_hero_panel skipped ({e})")
        return panel_bgr


def enhance_chapter_pages(
    slug: str,
    cap: str,
    base_dir: str = BASE_DIR,
    use_cleaned: bool = False,
) -> dict:
    cap_dir = os.path.join(base_dir, "mangas", slug, cap)
    cleaned_dir = os.path.join(cap_dir, "01b_cleaned_pages")
    raw_dir = os.path.join(cap_dir, "01_raw_pages")
    src_dir = cleaned_dir if (use_cleaned and os.path.isdir(cleaned_dir) and glob.glob(os.path.join(cleaned_dir, "*.*"))) else raw_dir
    out_dir = os.path.join(cap_dir, "01c_enhanced_pages")
    os.makedirs(out_dir, exist_ok=True)

    pages = sorted(glob.glob(os.path.join(src_dir, "*.[jp][pn][g]*")))
    count = 0
    for p in pages:
        stem = os.path.splitext(os.path.basename(p))[0]
        if upscale_manga_image(p, os.path.join(out_dir, f"{stem}.png")):
            count += 1
    return {"status": "ok", "enhanced_pages": count, "output_dir": out_dir}
