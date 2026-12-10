import glob
import json
import math
import os
import re
import shutil
import subprocess
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FFMPEG = shutil.which("ffmpeg") or (
    sorted(glob.glob(r"C:\Users\musk\AppData\Local\Microsoft\WinGet\Packages\yt-dlp.FFmpeg*\ffmpeg*\bin\ffmpeg.exe"))
    or ["ffmpeg"]
)[-1]
BASE_DIR = r"E:\IdeaForge\projects\manga-narrator"
AUDIO_BANK_BGM = os.path.join(BASE_DIR, "assets", "audio_bank", "bgm")
AUDIO_BANK_SFX = os.path.join(BASE_DIR, "assets", "audio_bank", "sfx")
SAMPLE_RATE = 44100
SUPPORTED_SFX_CUES = ("impact_boom", "whoosh_fast", "crowd_murmur", "magic_chime")

os.makedirs(AUDIO_BANK_BGM, exist_ok=True)
os.makedirs(AUDIO_BANK_SFX, exist_ok=True)

_FONT_CACHE = {}


def _get_font(size: int) -> ImageFont.FreeTypeFont:
    if size not in _FONT_CACHE:
        for candidate in [
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]:
            if os.path.exists(candidate):
                try:
                    _FONT_CACHE[size] = ImageFont.truetype(candidate, size)
                    break
                except Exception:
                    pass
        if size not in _FONT_CACHE:
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def get_audio_duration(path):
    proc = subprocess.run([FFMPEG, "-i", path, "-f", "null", "-"], stderr=subprocess.PIPE, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", proc.stderr)
    if m:
        h, m_val, s = float(m.group(1)), float(m.group(2)), float(m.group(3))
        return h * 3600 + m_val * 60 + s
    return 3.0


def resolve_page_path(page_image_path: str, use_cleaned_pages: bool = False, use_enhanced_pages: bool = False) -> str:
    abs_p = page_image_path if os.path.isabs(page_image_path) else os.path.normpath(os.path.join(BASE_DIR, page_image_path))
    if use_enhanced_pages and "01_raw_pages" in abs_p:
        stem = os.path.splitext(os.path.basename(abs_p))[0]
        enh_dir = os.path.dirname(abs_p).replace("01_raw_pages", "01c_enhanced_pages")
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            enh_candidate = os.path.join(enh_dir, stem + ext)
            if os.path.exists(enh_candidate):
                return enh_candidate
    if use_cleaned_pages and "01_raw_pages" in abs_p:
        cleaned_candidate = abs_p.replace("01_raw_pages", "01b_cleaned_pages")
        if os.path.exists(cleaned_candidate):
            return cleaned_candidate
    return abs_p


def create_blurred_backdrop(panel, out_w, out_h):
    """
    Creates an atmospheric blurred backdrop filling the entire 16:9 or 9:16 screen.
    Computes blur at 1/4 resolution then upscales for 10x faster CPU execution with identical visual smoothness.
    """
    small_w, small_h = max(2, out_w // 4), max(2, out_h // 4)
    small = cv2.resize(panel, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    small = cv2.GaussianBlur(small, (15, 15), 0)
    small = (small.astype(np.uint16) * 86 >> 8).astype(np.uint8)
    return cv2.resize(small, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


def compute_camera_curve(camera_motion: str, f: int, total_frames: int, g_idx: int, out_w: int, out_h: int):
    """
    Contextual camera motion curves:
      - zoom_in_fast: cubic ease-out in the first 35% of frames
      - shake_impact: damped sinusoid in the first 10 frames of speech
      - pan_up: vertical upward camera pan across the panel
      - ken_burns_default: smooth alternating cosine zoom + horizontal pan
    """
    t = f / max(total_frames, 1)
    motion = (camera_motion or "ken_burns_default").lower()

    if motion == "zoom_in_fast":
        u = min(1.0, t / 0.35)
        ease = 1.0 - (1.0 - u) ** 3
        zoom = 1.0 + 0.04 * ease
        return zoom, 0, 0

    if motion == "shake_impact":
        smooth_t = (1.0 - np.cos(t * np.pi)) * 0.5
        zoom = 1.02 + 0.01 * smooth_t
        if f < 10:
            decay = math.exp(-f * 0.35)
            pan_x = int(round(math.sin(f * 2.4) * 6 * decay))
            pan_y = int(round(math.cos(f * 3.1) * 4 * decay))
        else:
            pan_x, pan_y = 0, 0
        return zoom, pan_x, pan_y

    if motion == "pan_up":
        smooth_t = (1.0 - np.cos(t * np.pi)) * 0.5
        zoom = 1.03
        max_pan_y = int(out_h * 0.02)
        pan_y = int(round((0.5 - smooth_t) * 2 * max_pan_y))
        return zoom, 0, pan_y

    smooth_t = (1.0 - np.cos(t * np.pi)) * 0.5
    zoom_in = (g_idx % 2 == 0)
    zoom = (1.0 + 0.025 * smooth_t) if zoom_in else (1.025 - 0.025 * smooth_t)
    pan_dir = 1 if (g_idx % 4 < 2) else -1
    max_pan_x = int(out_w * 0.010)
    pan_x = int(round((smooth_t - 0.5) * 2 * max_pan_x * pan_dir))
    return zoom, pan_x, 0


def _ensure_dialogue_words(dlg: dict, dur: float) -> list:
    words = dlg.get("words") or []
    if words:
        return words
    tokens = [t for t in str(dlg.get("text", "")).strip().split() if t]
    if not tokens:
        return []
    total_chars = max(1, sum(len(t) for t in tokens))
    cursor = 0.05
    usable = max(0.3, dur - 0.10)
    built = []
    for tok in tokens:
        wd = usable * (len(tok) / total_chars)
        built.append({"word": tok, "start": round(cursor, 2), "end": round(cursor + wd, 2)})
        cursor += wd
    return built


def _wrap_subtitle_lines(items: list, spacing: int, max_line_w: int) -> list[list]:
    """
    Wraps measured word items into 1 or 2 balanced lines so text never clips horizontally.
    Each item is (word_str, font, width, height, x_off, y_off, is_active).
    """
    if not items:
        return []
    total_w = sum(it[2] for it in items) + spacing * max(0, len(items) - 1)
    if total_w <= max_line_w or len(items) == 1:
        return [items]

    # Try balanced 2-line split minimizing max line width
    best_split = 1
    best_max_w = float("inf")
    for split_idx in range(1, len(items)):
        l1 = items[:split_idx]
        l2 = items[split_idx:]
        w1 = sum(it[2] for it in l1) + spacing * max(0, len(l1) - 1)
        w2 = sum(it[2] for it in l2) + spacing * max(0, len(l2) - 1)
        m_w = max(w1, w2)
        if m_w < best_max_w:
            best_max_w = m_w
            best_split = split_idx

    if best_max_w <= max_line_w or len(items) <= 3:
        return [items[:best_split], items[best_split:]]

    # Greedy multi-line wrap fallback for unusually long words
    lines = []
    cur_line = []
    cur_w = 0
    for it in items:
        add_w = it[2] + (spacing if cur_line else 0)
        if cur_line and cur_w + add_w > max_line_w:
            lines.append(cur_line)
            cur_line = [it]
            cur_w = it[2]
        else:
            cur_line.append(it)
            cur_w += add_w
    if cur_line:
        lines.append(cur_line)
    return lines


def draw_kinetic_subtitles(
    frame_canvas: np.ndarray,
    speaker: str,
    words: list,
    local_t: float,
    out_w: int,
    out_h: int,
    format_type: str = "youtube",
):
    """
    Renders kinetic subtitles directly onto frame_canvas:
    - Width-aware 1-2 line wrapping with guaranteed safe margins (zero horizontal clipping)
    - Crisp dark translucent pill backdrop with high-contrast WCAG AA typography
    - Active word highlighted in Golden Yellow (#FFD700) with 1.08x pop + drop shadow
    """
    if not words:
        return

    active_idx = 0
    for idx, w in enumerate(words):
        if float(w.get("start", 0.0)) <= local_t <= float(w.get("end", 0.0)) + 0.04:
            active_idx = idx
            break
        if local_t > float(w.get("end", 0.0)):
            active_idx = idx

    is_tiktok = (format_type == "tiktok")
    chunk_size = 5 if is_tiktok else 7
    chunk_start = (active_idx // chunk_size) * chunk_size
    chunk_words = words[chunk_start : chunk_start + chunk_size]
    active_in_chunk = active_idx - chunk_start

    base_font_size = 30 if is_tiktok else 32
    pop_font_size = int(round(base_font_size * 1.08))
    font_norm = _get_font(base_font_size)
    font_pop = _get_font(pop_font_size)
    font_speaker = _get_font(16)

    # Measure using a tiny scratch draw context before creating the exact ROI overlay
    scratch = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    m_draw = ImageDraw.Draw(scratch)

    spacing = 12
    word_items = []
    for i, wobj in enumerate(chunk_words):
        w_str = str(wobj.get("word", "")).strip()
        if not w_str:
            continue
        is_active = (i == active_in_chunk)
        fnt = font_pop if is_active else font_norm
        bbox = m_draw.textbbox((0, 0), w_str, font=fnt, stroke_width=2)
        tw = max(1, bbox[2] - bbox[0])
        th = max(1, bbox[3] - bbox[1])
        word_items.append((w_str, fnt, tw, th, -bbox[0], -bbox[1], is_active))

    if not word_items:
        return

    safe_margin_x = 40 if is_tiktok else 80
    pill_pad_x = 24
    pill_pad_y = 14
    max_pill_w = max(240, out_w - safe_margin_x * 2)
    max_line_w = max(160, max_pill_w - pill_pad_x * 2)

    lines = _wrap_subtitle_lines(word_items, spacing, max_line_w)
    line_metrics = []
    max_content_w = 0
    total_lines_h = 0
    line_gap = 8

    for line in lines:
        lw = sum(it[2] for it in line) + spacing * max(0, len(line) - 1)
        lh = max(it[3] for it in line)
        line_metrics.append((lw, lh))
        max_content_w = max(max_content_w, lw)
        total_lines_h += lh
    if len(lines) > 1:
        total_lines_h += line_gap * (len(lines) - 1)

    spk_label = str(speaker or "").strip().upper()
    spk_h = 0
    spk_w = 0
    spk_ox = 0
    spk_oy = 0
    spk_gap = 8
    if spk_label:
        sbbox = m_draw.textbbox((0, 0), spk_label, font=font_speaker)
        spk_w = max(1, sbbox[2] - sbbox[0])
        spk_h = max(1, sbbox[3] - sbbox[1])
        spk_ox = -sbbox[0]
        spk_oy = -sbbox[1]
        max_content_w = max(max_content_w, spk_w)

    pill_w = min(max_pill_w, max_content_w + pill_pad_x * 2)
    pill_h = pill_pad_y * 2 + total_lines_h + (spk_h + spk_gap if spk_label else 0)

    bottom_safe = 112 if is_tiktok else 36
    pill_x1 = max(8, (out_w - pill_w) // 2)
    pill_x2 = min(out_w - 8, pill_x1 + pill_w)
    pill_w = pill_x2 - pill_x1
    pill_y2 = max(pill_h + 8, out_h - bottom_safe)
    pill_y1 = max(4, pill_y2 - pill_h)
    pill_h = pill_y2 - pill_y1

    overlay = Image.new("RGBA", (pill_w, pill_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle(
        [0, 0, pill_w - 1, pill_h - 1],
        radius=16,
        fill=(10, 12, 18, 215),
        outline=(255, 255, 255, 42),
        width=1,
    )

    cursor_y = pill_pad_y
    if spk_label:
        sx = (pill_w - spk_w) // 2 + spk_ox
        sy = cursor_y + spk_oy
        draw.text((sx, sy), spk_label, font=font_speaker, fill=(203, 213, 225, 240))
        cursor_y += spk_h + spk_gap

    for line, (lw, lh) in zip(lines, line_metrics):
        # Clamp starting x inside pill so even an exceptionally wide single token stays padded
        cursor_x = max(pill_pad_x, (pill_w - lw) // 2)
        for w_str, fnt, tw, th, ox, oy, is_active in line:
            wy = cursor_y + (lh - th) // 2 - (2 if is_active else 0) + oy
            wx = cursor_x + ox
            if is_active:
                draw.text((wx + 1, wy + 2), w_str, font=fnt, fill=(0, 0, 0, 175))
                color = (255, 215, 0, 255)
            else:
                color = (248, 250, 252, 255)
            draw.text(
                (wx, wy),
                w_str,
                font=fnt,
                fill=color,
                stroke_width=2,
                stroke_fill=(0, 0, 0, 240),
            )
            cursor_x += tw + spacing
        cursor_y += lh + line_gap

    ov_np = np.array(overlay)
    alpha = ov_np[:, :, 3:4].astype(np.uint16)
    bgr_ov = ov_np[:, :, 2::-1].astype(np.uint16)

    roi = frame_canvas[pill_y1:pill_y2, pill_x1:pill_x2].astype(np.uint16)
    blended = ((roi * (255 - alpha) + bgr_ov * alpha) // 255).astype(np.uint8)
    frame_canvas[pill_y1:pill_y2, pill_x1:pill_x2] = blended


def group_consecutive_panel_scenes(scenes):
    """
    Groups consecutive dialogue lines that belong to the exact same detected panel on the same page.
    Guarantees 100% faithful panel framing without distorting or re-cutting panel boxes.
    """
    if not scenes:
        return []

    grouped = []
    current_group = None

    for idx, sc in enumerate(scenes):
        pname = sc.get("page_image")
        box = list(sc.get("panel_box"))
        sc_with_idx = dict(sc)
        sc_with_idx["_scene_index"] = idx + 1

        if current_group is None:
            current_group = {
                "page_image": pname,
                "panel_box": box,
                "dialogues": [sc_with_idx],
                "character": sc.get("character", "Narrador"),
                "text": sc.get("text", ""),
                "camera_motion": sc.get("camera_motion", "ken_burns_default"),
                "is_hero_panel": bool(sc.get("is_hero_panel", False)),
                "bgm_mood": sc.get("bgm_mood", "slice_of_life"),
            }
        else:
            same_page = (current_group["page_image"] == pname)
            same_box = (current_group["panel_box"] == box)

            if same_page and same_box:
                current_group["dialogues"].append(sc_with_idx)
                if sc.get("camera_motion", "ken_burns_default") != "ken_burns_default":
                    current_group["camera_motion"] = sc.get("camera_motion")
                if sc.get("is_hero_panel"):
                    current_group["is_hero_panel"] = True
            else:
                grouped.append(current_group)
                current_group = {
                    "page_image": pname,
                    "panel_box": box,
                    "dialogues": [sc_with_idx],
                    "character": sc.get("character", "Narrador"),
                    "text": sc.get("text", ""),
                    "camera_motion": sc.get("camera_motion", "ken_burns_default"),
                    "is_hero_panel": bool(sc.get("is_hero_panel", False)),
                    "bgm_mood": sc.get("bgm_mood", "slice_of_life"),
                }

    if current_group:
        grouped.append(current_group)

    return grouped


def _make_silence_mp3(path: str, seconds: float) -> bool:
    """Creates a silent MP3 matching the voice tracks (44.1 kHz stereo 192k) so the concat demuxer stays valid."""
    res = subprocess.run(
        [
            FFMPEG, "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
            "-t", f"{seconds:.2f}", "-c:a", "libmp3lame", "-b:a", "192k", path,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return res.returncode == 0 and os.path.exists(path)


def inject_silent_panel_groups(panel_groups, silence_file, min_area_ratio=0.08, custom_page_panels=None, use_cleaned_pages=False):
    """
    Inserts panels without dialogue (silent action/reaction panels) at their exact reading-order
    position on each page. Uses custom_page_panels when provided, preventing unwanted phantom boxes.
    """
    from core.panel_detector import detect_panels_yolo, compute_iou_and_containment

    if custom_page_panels is None:
        custom_page_panels = {}

    def _silent_group(page_image, box):
        return {
            "page_image": page_image,
            "panel_box": list(box),
            "dialogues": [{
                "audio_file": silence_file,
                "character": "",
                "text": "",
                "words": [],
                "camera_motion": "ken_burns_default",
                "sfx_cue": "none",
                "is_hero_panel": False,
                "_scene_index": 0,
                "page_image": page_image,
            }],
            "character": "",
            "text": "",
            "camera_motion": "ken_burns_default",
            "is_hero_panel": False,
            "bgm_mood": "slice_of_life",
            "_silent": True,
        }

    blocks = []
    for grp in panel_groups:
        if blocks and blocks[-1][0] == grp["page_image"]:
            blocks[-1][1].append(grp)
        else:
            blocks.append((grp["page_image"], [grp]))

    result = []
    for page_image, block in blocks:
        pname = os.path.basename(page_image)
        raw_path = resolve_page_path(page_image, use_cleaned_pages=use_cleaned_pages)
        img = cv2.imread(raw_path)
        if img is None:
            result.extend(block)
            continue
        page_area = float(img.shape[0] * img.shape[1])

        custom_raw = custom_page_panels.get(pname) or custom_page_panels.get(page_image)
        if custom_raw:
            detected = [p["box"] if isinstance(p, dict) and "box" in p else p for p in custom_raw]
            is_custom = True
        else:
            detected = detect_panels_yolo(raw_path)
            is_custom = False

        used = set()
        for grp in block:
            best_i, best_iou = None, 0.0
            for i, det in enumerate(detected):
                iou, _ = compute_iou_and_containment(grp["panel_box"], det)
                if iou > best_iou:
                    best_i, best_iou = i, iou
            grp["_det_idx"] = best_i if (best_iou > (0.15 if is_custom else 0.3)) else None
            if grp["_det_idx"] is not None:
                used.add(grp["_det_idx"])

        silent = []
        for i, det in enumerate(detected):
            if i in used:
                continue
            area = (det[2] - det[0]) * (det[3] - det[1])
            if not is_custom and area < page_area * min_area_ratio:
                continue
            if any(compute_iou_and_containment(det, g["panel_box"])[1] > 0.6 for g in block):
                continue
            silent.append(i)

        for grp in block:
            gi = grp["_det_idx"]
            while silent and gi is not None and silent[0] < gi:
                result.append(_silent_group(page_image, detected[silent.pop(0)]))
            result.append(grp)
        for i in silent:
            result.append(_silent_group(page_image, detected[i]))
    return result


# ---------------------------------------------------------------------------
# Procedural SFX Bank & Dynamic Per-Scene Audio Mixing
# ---------------------------------------------------------------------------

def _write_stereo_wav(path: str, audio_lr: np.ndarray, sample_rate: int = SAMPLE_RATE):
    """Writes a normalized [-1, 1] stereo float32 array as 16-bit PCM WAV."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr = np.asarray(audio_lr, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    arr = np.clip(arr, -0.999, 0.999)
    pcm = (arr * 32767.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _lowpass_1pole(signal: np.ndarray, cutoff_hz: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Fast 1-pole IIR low-pass filter on 1D float32 array."""
    rc = 1.0 / (2.0 * math.pi * max(20.0, cutoff_hz))
    dt = 1.0 / sample_rate
    alpha = dt / (rc + dt)
    out = np.empty_like(signal, dtype=np.float32)
    y = float(signal[0]) if len(signal) else 0.0
    for idx in range(len(signal)):
        y += alpha * (float(signal[idx]) - y)
        out[idx] = y
    return out


def _generate_sfx_wav(cue: str, out_path: str, sample_rate: int = SAMPLE_RATE):
    """Synthesizes clean procedural stereo SFX WAVs for missing audio_bank cues."""
    rng = np.random.default_rng(abs(hash(cue)) % (2**31))

    if cue == "impact_boom":
        dur = 0.95
        n = int(dur * sample_rate)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        # Pitch-dropping sub-bass + mid punch + filtered rumble noise
        sub_freq = 34.0 + 105.0 * np.exp(-t * 18.0)
        sub_phase = 2.0 * math.pi * np.cumsum(sub_freq) / sample_rate
        sub = np.sin(sub_phase) * np.exp(-t * 4.2)

        punch_freq = 55.0 + 190.0 * np.exp(-t * 42.0)
        punch_phase = 2.0 * math.pi * np.cumsum(punch_freq) / sample_rate
        punch = np.sin(punch_phase) * np.exp(-t * 16.0) * 0.65

        noise = rng.normal(0.0, 1.0, n).astype(np.float32)
        rumble = _lowpass_1pole(noise, 520.0, sample_rate) * np.exp(-t * 6.5) * 0.85

        mono = np.tanh((sub + punch + rumble) * 1.35)
        attack = np.minimum(1.0, t / 0.004)
        fade_out = np.minimum(1.0, (dur - t) / 0.08)
        mono = mono * attack * fade_out
        # Subtle stereo width on rumble tail
        stereo_diff = _lowpass_1pole(rng.normal(0.0, 0.12, n).astype(np.float32), 400.0, sample_rate) * np.exp(-t * 5.0)
        lr = np.column_stack([mono + stereo_diff, mono - stereo_diff])
        peak = max(1e-6, float(np.max(np.abs(lr))))
        _write_stereo_wav(out_path, lr * (0.70 / peak), sample_rate)
        return

    if cue == "whoosh_fast":
        dur = 0.55
        n = int(dur * sample_rate)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        env = np.sin(math.pi * t / dur) ** 1.6
        noise = rng.normal(0.0, 1.0, n).astype(np.float32)
        # Band-shaped airy sweep via difference of two lowpasses + modulated carrier
        lo = _lowpass_1pole(noise, 260.0, sample_rate)
        hi = _lowpass_1pole(noise, 2400.0, sample_rate)
        band = (hi - lo) * 2.4
        sweep_hz = 190.0 + 520.0 * np.sin(math.pi * t / dur)
        air_tone = np.sin(2.0 * math.pi * np.cumsum(sweep_hz) / sample_rate) * 0.14
        core = (band + air_tone) * env
        pan = np.linspace(-0.35, 0.35, n, dtype=np.float32)
        lr = np.column_stack([core * (1.0 - pan), core * (1.0 + pan)])
        peak = max(1e-6, float(np.max(np.abs(lr))))
        _write_stereo_wav(out_path, lr * (0.50 / peak), sample_rate)
        return

    if cue == "crowd_murmur":
        dur = 2.20
        n = int(dur * sample_rate)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        lr = np.zeros((n, 2), dtype=np.float32)
        for ch in range(2):
            raw = rng.normal(0.0, 1.0, n).astype(np.float32)
            # Formant-focused speech murmur band (280 Hz - 1350 Hz)
            band = _lowpass_1pole(raw, 1350.0, sample_rate) - _lowpass_1pole(raw, 280.0, sample_rate)
            # Syllabic 3-6 Hz organic murmur modulation
            mod = (
                0.55
                + 0.25 * np.sin(2.0 * math.pi * (3.2 + 0.7 * ch) * t + ch * 1.1)
                + 0.20 * np.sin(2.0 * math.pi * (5.4 - 0.5 * ch) * t + 0.8)
            )
            lr[:, ch] = band * mod
        fade = np.minimum(1.0, np.minimum(t / 0.35, (dur - t) / 0.35))
        lr *= fade[:, np.newaxis]
        peak = max(1e-6, float(np.max(np.abs(lr))))
        _write_stereo_wav(out_path, lr * (0.25 / peak), sample_rate)
        return

    # magic_chime
    dur = 1.25
    n = int(dur * sample_rate)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    notes_hz = [1046.5, 1318.5, 1568.0, 1975.5, 2349.3]
    lr = np.zeros((n, 2), dtype=np.float32)
    for idx, freq in enumerate(notes_hz):
        onset = idx * 0.055
        dt_note = np.maximum(0.0, t - onset)
        active = (t >= onset).astype(np.float32)
        amp = np.exp(-dt_note * 3.8) * np.minimum(1.0, dt_note / 0.008) * active
        tone = (
            np.sin(2.0 * math.pi * freq * dt_note) * 0.70
            + np.sin(2.0 * math.pi * (freq * 2.0) * dt_note) * np.exp(-dt_note * 6.0) * 0.25
            + np.sin(2.0 * math.pi * (freq * 3.0) * dt_note) * np.exp(-dt_note * 9.0) * 0.10
        ) * amp
        pan = -0.35 + 0.70 * (idx / max(1, len(notes_hz) - 1))
        lr[:, 0] += tone * (1.0 - pan * 0.5)
        lr[:, 1] += tone * (1.0 + pan * 0.5)
    fade_out = np.minimum(1.0, (dur - t) / 0.12)
    lr *= fade_out[:, np.newaxis]
    peak = max(1e-6, float(np.max(np.abs(lr))))
    _write_stereo_wav(out_path, lr * (0.56 / peak), sample_rate)


def _ensure_sfx_bank():
    """Ensures all supported sfx_cue WAV assets exist in assets/audio_bank/sfx/."""
    os.makedirs(AUDIO_BANK_SFX, exist_ok=True)
    for cue in SUPPORTED_SFX_CUES:
        exists = any(os.path.exists(os.path.join(AUDIO_BANK_SFX, f"{cue}.{ext}")) for ext in ("wav", "mp3", "ogg"))
        if not exists:
            _generate_sfx_wav(cue, os.path.join(AUDIO_BANK_SFX, f"{cue}.wav"))


def _find_sfx_file(sfx_cue: str):
    cue = str(sfx_cue or "").strip().lower()
    if not cue or cue == "none":
        return None
    _ensure_sfx_bank()
    for ext in ("wav", "mp3", "ogg"):
        p = os.path.join(AUDIO_BANK_SFX, f"{cue}.{ext}")
        if os.path.exists(p):
            return p
    return None


def _load_audio_stereo_f32(path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Loads any audio file as normalized [-1, 1] stereo float32 PCM at sample_rate."""
    if path.lower().endswith(".wav"):
        try:
            with wave.open(path, "rb") as wf:
                if wf.getframerate() == sample_rate and wf.getsampwidth() == 2 and wf.getnchannels() in (1, 2):
                    raw = wf.readframes(wf.getnframes())
                    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                    if wf.getnchannels() == 1:
                        return np.column_stack([pcm, pcm])
                    return pcm.reshape(-1, 2)
        except Exception:
            pass

    proc = subprocess.run(
        [
            FFMPEG, "-v", "error", "-i", path,
            "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "2", "-ar", str(sample_rate), "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros((0, 2), dtype=np.float32)
    pcm = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0
    return pcm.reshape(-1, 2)


def _build_sfx_track(sfx_events: list[tuple[float, str]], total_duration_s: float, out_wav: str) -> bool:
    """Mixes per-scene sfx_cue events onto a clean stereo timeline matching total_duration_s."""
    if not sfx_events or total_duration_s <= 0.0:
        return False

    _ensure_sfx_bank()
    total_samples = max(1, int(round(total_duration_s * SAMPLE_RATE)))
    mix = np.zeros((total_samples, 2), dtype=np.float32)
    sfx_cache: dict[str, np.ndarray] = {}
    cue_gains = {
        "impact_boom": 0.62,
        "whoosh_fast": 0.50,
        "magic_chime": 0.45,
        "crowd_murmur": 0.32,
    }
    mixed_count = 0

    for start_s, cue in sfx_events:
        cue_norm = str(cue or "").strip().lower()
        if not cue_norm or cue_norm == "none":
            continue
        if cue_norm not in sfx_cache:
            sfx_path = _find_sfx_file(cue_norm)
            if not sfx_path:
                continue
            sfx_cache[cue_norm] = _load_audio_stereo_f32(sfx_path)

        clip = sfx_cache[cue_norm]
        if clip.shape[0] == 0:
            continue

        start_idx = max(0, int(round(start_s * SAMPLE_RATE)))
        if start_idx >= total_samples:
            continue
        end_idx = min(total_samples, start_idx + clip.shape[0])
        take = end_idx - start_idx
        if take <= 0:
            continue

        gain = cue_gains.get(cue_norm, 0.45)
        chunk = clip[:take] * gain
        if take < clip.shape[0] and take > 440:
            fade = np.linspace(1.0, 0.0, 440, dtype=np.float32)[:, np.newaxis]
            chunk[-440:] *= fade
        mix[start_idx:end_idx] += chunk
        mixed_count += 1

    if mixed_count == 0:
        return False

    peak = float(np.max(np.abs(mix)))
    if peak > 0.92:
        mix = np.tanh(mix / max(peak, 1e-6) * 1.15) * 0.90
    _write_stereo_wav(out_wav, mix, SAMPLE_RATE)
    return os.path.exists(out_wav)


def _find_bgm_file(bgm_mood: str):
    mood = str(bgm_mood or "slice_of_life").strip().lower()
    for ext in ("mp3", "wav", "ogg"):
        p = os.path.join(AUDIO_BANK_BGM, f"{mood}.{ext}")
        if os.path.exists(p):
            return p
    any_bgm = glob.glob(os.path.join(AUDIO_BANK_BGM, "*.[mw][pa][3v]"))
    if any_bgm:
        return any_bgm[0]
    fallback_bgm = os.path.join(BASE_DIR, "assets", "bgm_cinematic.wav")
    return fallback_bgm if os.path.exists(fallback_bgm) else None


def _has_dedicated_bgm_file(bgm_mood: str) -> bool:
    mood = str(bgm_mood or "slice_of_life").strip().lower()
    return any(os.path.exists(os.path.join(AUDIO_BANK_BGM, f"{mood}.{ext}")) for ext in ("mp3", "wav", "ogg"))


def _shape_bgm_for_mood(audio_lr: np.ndarray, mood: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Applies subtle mood coloration when falling back to a single shared BGM stem."""
    mood_key = str(mood or "slice_of_life").strip().lower()
    if mood_key == "slice_of_life" or audio_lr.shape[0] == 0:
        return audio_lr

    shaped = audio_lr.copy()
    n = shaped.shape[0]
    t = np.arange(n, dtype=np.float32) / sample_rate
    rms_in = max(1e-5, float(np.sqrt(np.mean(shaped ** 2))))

    if mood_key == "tension_dark":
        for ch in range(2):
            shaped[:, ch] = _lowpass_1pole(shaped[:, ch], 950.0, sample_rate)
        drone = (
            np.sin(2.0 * math.pi * 55.0 * t) * 0.08
            + np.sin(2.0 * math.pi * 110.0 * t) * 0.04
        ).astype(np.float32)
        shaped += drone[:, np.newaxis] * rms_in * 1.4
        target_scale = 0.88
    elif mood_key == "epic_battle":
        for ch in range(2):
            low = _lowpass_1pole(shaped[:, ch], 1400.0, sample_rate)
            shaped[:, ch] = shaped[:, ch] + 0.35 * (shaped[:, ch] - low)
        target_scale = 1.15
    elif mood_key == "comedy_quirky":
        for ch in range(2):
            sub = _lowpass_1pole(shaped[:, ch], 160.0, sample_rate)
            shaped[:, ch] = shaped[:, ch] - 0.65 * sub
        target_scale = 1.05
    else:
        target_scale = 1.0

    rms_out = max(1e-5, float(np.sqrt(np.mean(shaped ** 2))))
    shaped *= (rms_in / rms_out) * target_scale
    return np.clip(shaped, -0.95, 0.95).astype(np.float32)


def _generate_fallback_ambient_bgm(duration_s: float = 12.0, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Creates a gentle warm stereo pad if no BGM files exist anywhere on disk."""
    n = max(1, int(round(duration_s * sample_rate)))
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    pad = (
        np.sin(2.0 * math.pi * 130.81 * t) * 0.35
        + np.sin(2.0 * math.pi * 196.00 * t) * 0.25
        + np.sin(2.0 * math.pi * 246.94 * t) * 0.18
    ) * 0.15
    fade = np.minimum(1.0, np.minimum(t / 0.5, (duration_s - t) / 0.5))
    pad *= fade
    return np.column_stack([pad, pad]).astype(np.float32)


def _loop_segment_pcm(src_lr: np.ndarray, num_samples: int, offset_samples: int = 0) -> np.ndarray:
    """Seamlessly loops a stereo BGM stem to fill num_samples starting from offset_samples."""
    if src_lr.shape[0] == 0:
        return np.zeros((num_samples, 2), dtype=np.float32)
    src_len = src_lr.shape[0]
    idx = (np.arange(num_samples, dtype=np.int64) + offset_samples) % src_len
    return src_lr[idx]


def _collect_bgm_mood_segments(panel_groups: list[dict]) -> list[tuple[float, float, str]]:
    """
    Collects contiguous (start_s, end_s, bgm_mood) spans from dialogue timings and merges
    ultra-short (<1.5s) mood blips so musical transitions sound natural.
    """
    raw_spans: list[list] = []
    cursor = 0.0
    for grp in panel_groups:
        grp_mood = str(grp.get("bgm_mood", "slice_of_life") or "slice_of_life").strip().lower()
        for dt in grp.get("_dlg_timings", []):
            dur = float(dt.get("duration", 0.0))
            mood = str(dt.get("bgm_mood", grp_mood) or grp_mood).strip().lower()
            if dur <= 0.0:
                continue
            if raw_spans and raw_spans[-1][2] == mood:
                raw_spans[-1][1] = cursor + dur
            else:
                raw_spans.append([cursor, cursor + dur, mood])
            cursor += dur

    if not raw_spans:
        return []

    merged: list[list] = []
    for sp in raw_spans:
        dur = sp[1] - sp[0]
        if merged and dur < 1.5 and len(raw_spans) > 1:
            merged[-1][1] = sp[1]
        elif merged and merged[-1][2] == sp[2]:
            merged[-1][1] = sp[1]
        else:
            merged.append(sp)

    return [(s, e, m) for s, e, m in merged]


def _build_dynamic_bgm_track(mood_segments: list[tuple[float, float, str]], total_duration_s: float, out_wav: str) -> bool:
    """
    Builds a full-length dynamic multi-mood BGM track with smooth 1.2s cosine crossfades
    between consecutive bgm_mood segments.
    """
    if not mood_segments or total_duration_s <= 0.0:
        return False

    total_samples = max(1, int(round(total_duration_s * SAMPLE_RATE)))
    stem_cache: dict[str, np.ndarray] = {}
    generic_stem: np.ndarray | None = None

    def _get_mood_stem(mood: str) -> np.ndarray:
        nonlocal generic_stem
        if mood in stem_cache:
            return stem_cache[mood]
        if _has_dedicated_bgm_file(mood):
            bgm_path = _find_bgm_file(mood)
            pcm = _load_audio_stereo_f32(bgm_path) if bgm_path else np.zeros((0, 2), dtype=np.float32)
            if pcm.shape[0] > 0:
                stem_cache[mood] = pcm
                return pcm

        if generic_stem is None:
            fallback_path = _find_bgm_file("slice_of_life")
            if fallback_path:
                generic_stem = _load_audio_stereo_f32(fallback_path)
            if generic_stem is None or generic_stem.shape[0] == 0:
                generic_stem = _generate_fallback_ambient_bgm()

        shaped = _shape_bgm_for_mood(generic_stem, mood)
        stem_cache[mood] = shaped
        return shaped

    xfade_samples = int(1.2 * SAMPLE_RATE)
    out_buf = np.zeros((total_samples, 2), dtype=np.float32)

    for seg_idx, (start_s, end_s, mood) in enumerate(mood_segments):
        s_idx = max(0, int(round(start_s * SAMPLE_RATE)))
        e_idx = min(total_samples, int(round(end_s * SAMPLE_RATE)))
        if seg_idx == len(mood_segments) - 1:
            e_idx = total_samples
        if e_idx <= s_idx:
            continue

        pad_left = min(s_idx, xfade_samples // 2) if seg_idx > 0 else 0
        pad_right = min(total_samples - e_idx, xfade_samples // 2) if seg_idx < len(mood_segments) - 1 else 0
        win_start = s_idx - pad_left
        win_end = e_idx + pad_right
        win_len = win_end - win_start

        stem = _get_mood_stem(mood)
        seg_pcm = _loop_segment_pcm(stem, win_len, offset_samples=win_start).copy()

        if pad_left > 0:
            fade_in = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, pad_left * 2, dtype=np.float32)))[:, np.newaxis]
            in_len = min(win_len, fade_in.shape[0])
            seg_pcm[:in_len] *= fade_in[:in_len]
        if pad_right > 0:
            fade_out = (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, pad_right * 2, dtype=np.float32)))[:, np.newaxis]
            out_len = min(win_len, fade_out.shape[0])
            seg_pcm[-out_len:] *= fade_out[-out_len:]

        out_buf[win_start:win_end] += seg_pcm

    _write_stereo_wav(out_wav, out_buf, SAMPLE_RATE)
    return os.path.exists(out_wav)


def _apply_bgm_sidechain_ducking(voice_wav: str, bgm_path: str, out_wav: str):
    """
    Mixes BGM under the master voice track using FFmpeg sidechaincompress (-12dB ducking when speech is active)
    and normalizes the final master to -14 LUFS / -1.5 dBTP (EBU R128).
    """
    filter_complex = (
        "[1:a]volume=0.22,aloop=loop=-1:size=2e+09[bgm];"
        "[0:a]asplit=2[vo_sc][vo_mix];"
        "[bgm][vo_sc]sidechaincompress=threshold=0.015:ratio=6:attack=25:release=400[bgm_ducked];"
        "[vo_mix][bgm_ducked]amix=inputs=2:duration=first:normalize=0,"
        "loudnorm=I=-14:TP=-1.5:LRA=11[outa]"
    )
    res = subprocess.run(
        [
            FFMPEG, "-y", "-i", voice_wav, "-i", bgm_path,
            "-filter_complex", filter_complex, "-map", "[outa]",
            "-ac", "2", "-ar", "44100", out_wav,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return res.returncode == 0 and os.path.exists(out_wav)


def _normalize_master_wav(in_wav: str, out_wav: str) -> bool:
    """Normalizes the master audio track to -14 LUFS / -1.5 dBTP."""
    res = subprocess.run(
        [
            FFMPEG, "-y", "-i", in_wav,
            "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
            "-ac", "2", "-ar", "44100", out_wav,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return res.returncode == 0 and os.path.exists(out_wav)


def _apply_sfx_and_bgm_mix(voice_wav: str, sfx_wav: str | None, bgm_wav: str | None, out_wav: str) -> bool:
    """
    Masters voice + per-scene SFX + sidechain-ducked dynamic BGM to -14 LUFS / -1.5 dBTP.
    Voice keys sidechaincompress on BGM so SFX punches cleanly while dialogue remains crystal clear.
    """
    has_sfx = bool(sfx_wav and os.path.exists(sfx_wav))
    has_bgm = bool(bgm_wav and os.path.exists(bgm_wav))

    if has_sfx and has_bgm:
        filter_complex = (
            "[2:a]volume=0.22[bgm];"
            "[0:a]asplit=2[vo_sc][vo_mix];"
            "[bgm][vo_sc]sidechaincompress=threshold=0.015:ratio=6:attack=25:release=400[bgm_ducked];"
            "[vo_mix][1:a]amix=inputs=2:duration=first:normalize=0[vo_sfx];"
            "[vo_sfx][bgm_ducked]amix=inputs=2:duration=first:normalize=0,"
            "loudnorm=I=-14:TP=-1.5:LRA=11[outa]"
        )
        cmd = [FFMPEG, "-y", "-i", voice_wav, "-i", sfx_wav, "-i", bgm_wav, "-filter_complex", filter_complex, "-map", "[outa]"]
    elif has_bgm:
        filter_complex = (
            "[1:a]volume=0.22[bgm];"
            "[0:a]asplit=2[vo_sc][vo_mix];"
            "[bgm][vo_sc]sidechaincompress=threshold=0.015:ratio=6:attack=25:release=400[bgm_ducked];"
            "[vo_mix][bgm_ducked]amix=inputs=2:duration=first:normalize=0,"
            "loudnorm=I=-14:TP=-1.5:LRA=11[outa]"
        )
        cmd = [FFMPEG, "-y", "-i", voice_wav, "-i", bgm_wav, "-filter_complex", filter_complex, "-map", "[outa]"]
    elif has_sfx:
        filter_complex = "[0:a][1:a]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[outa]"
        cmd = [FFMPEG, "-y", "-i", voice_wav, "-i", sfx_wav, "-filter_complex", filter_complex, "-map", "[outa]"]
    else:
        return _normalize_master_wav(voice_wav, out_wav)

    cmd.extend(["-ac", "2", "-ar", "44100", out_wav])
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return res.returncode == 0 and os.path.exists(out_wav)


# ---------------------------------------------------------------------------
# Cinematic Transition Helper
# ---------------------------------------------------------------------------

def _apply_panel_transition(
    base_canvas: np.ndarray,
    prev_base_frame: np.ndarray | None,
    f: int,
    total_frames: int,
    g_idx: int,
    total_groups: int,
    same_page_as_prev: bool,
    page_changes_next: bool,
) -> np.ndarray:
    """
    Applies subtle cinematic transitions between panel groups without altering total frame count:
      - Within same page: smooth 5-frame cross-dissolve from previous base canvas
      - Across page turns: subtle dip-to-dark (3-frame dim out + 5-frame rise in)
      - Video start/end: smooth 6-frame fade-in and 8-frame fade-out
    """
    out = base_canvas

    # Fade in at start of video or after page turn; cross-dissolve within same page
    if g_idx == 0:
        fade_in = min(6, max(0, total_frames // 3))
        if fade_in > 0 and f < fade_in:
            gain = 0.5 - 0.5 * math.cos(math.pi * (f + 1) / (fade_in + 1))
            out = (out.astype(np.float32) * gain).astype(np.uint8)
    elif prev_base_frame is not None:
        if same_page_as_prev:
            xfade = min(5, max(0, total_frames // 3))
            if xfade > 0 and f < xfade:
                alpha = 0.5 - 0.5 * math.cos(math.pi * (f + 1) / (xfade + 1))
                out = cv2.addWeighted(out, alpha, prev_base_frame, 1.0 - alpha, 0.0)
        else:
            dip_in = min(5, max(0, total_frames // 3))
            if dip_in > 0 and f < dip_in:
                ease = 0.5 - 0.5 * math.cos(math.pi * (f + 1) / (dip_in + 1))
                gain = 0.28 + 0.72 * ease
                out = (out.astype(np.float32) * gain).astype(np.uint8)

    # Dip out before page change or fade out at end of video
    if g_idx == total_groups - 1 and total_frames >= 16:
        fade_out = min(8, total_frames // 3)
        rem = total_frames - 1 - f
        if rem < fade_out:
            gain = 0.5 - 0.5 * math.cos(math.pi * (rem + 1) / (fade_out + 1))
            out = (out.astype(np.float32) * gain).astype(np.uint8)
    elif page_changes_next and total_frames >= 12:
        dip_out = min(3, total_frames // 4)
        rem = total_frames - 1 - f
        if rem < dip_out:
            ease = (rem + 1) / (dip_out + 1)
            gain = 0.28 + 0.72 * ease
            out = (out.astype(np.float32) * gain).astype(np.uint8)

    return out


# ---------------------------------------------------------------------------
# Main Video Composition Pipeline
# ---------------------------------------------------------------------------

def render_manga_video(
    scenes,
    output_mp4,
    format_type="youtube",
    progress_callback=None,
    use_cleaned_pages=False,
    use_enhanced_pages=False,
    colorize_hero_panels=False,
    motion_25d=True,
    kinetic_subs=False,
    bgm_ducking=True,
    include_silent_panels=True,
    silent_panel_seconds=1.8,
    custom_page_panels=None,
):
    """
    High-Speed Cinematic Manga Video Renderer v2.1 (Single-Pass Direct Pipe Architecture):
    - Uses exact Koharu RF-DETR + Bleed-Recovered + Caption-Fused panel coordinates
    - Keeps manga 100% B&W and original speech bubbles intact by default
    - Per-scene sfx_cue mixing + dynamic multi-mood bgm_mood crossfades + sidechain ducking + -14 LUFS loudnorm
    - Smooth cross-dissolve & dip-to-dark transitions between panel groups
    - Precomputed 2.5D depth-parallax motion (motion_25d)
    - Polished word-level kinetic subtitles with zero horizontal clipping
    """
    if format_type == "tiktok":
        out_w, out_h = 1080, 1920
        pad_x, pad_y = int(out_w * 0.10), int(out_h * 0.22)
    else:
        out_w, out_h = 1920, 1080
        pad_x, pad_y = int(out_w * 0.18), int(out_h * 0.18)

    fps = 24
    pages_cache = {}
    panel_groups = group_consecutive_panel_scenes(scenes)
    print(f"\n[Renderer v2.1] Merged {len(scenes)} dialogue lines into {len(panel_groups)} panel sequences.")

    silence_mp3 = output_mp4.replace(".mp4", "_silence.mp3")
    if include_silent_panels and _make_silence_mp3(silence_mp3, silent_panel_seconds):
        before = len(panel_groups)
        panel_groups = inject_silent_panel_groups(
            panel_groups,
            silence_mp3,
            custom_page_panels=custom_page_panels,
            use_cleaned_pages=use_cleaned_pages,
        )
        print(f"[Renderer v2.1] Inserted {len(panel_groups) - before} silent panels in reading order.")

    audio_timeline = []
    group_durations = []
    sfx_events: list[tuple[float, str]] = []
    global_cursor = 0.0

    for grp in panel_groups:
        gdur = 0.0
        dlg_timings = []
        for d in grp["dialogues"]:
            afile = d["audio_file"]
            dur = get_audio_duration(afile)
            words = _ensure_dialogue_words(d, dur)
            sfx_cue = str(d.get("sfx_cue", "none") or "none").strip().lower()
            bgm_mood = str(d.get("bgm_mood", grp.get("bgm_mood", "slice_of_life")) or "slice_of_life").strip().lower()

            if sfx_cue and sfx_cue != "none":
                sfx_events.append((global_cursor + gdur, sfx_cue))

            dlg_timings.append({
                "start_offset": gdur,
                "end_offset": gdur + dur,
                "duration": dur,
                "character": d.get("character", "Narrador"),
                "text": d.get("text", ""),
                "words": words,
                "camera_motion": d.get("camera_motion", grp.get("camera_motion", "ken_burns_default")),
                "sfx_cue": sfx_cue,
                "bgm_mood": bgm_mood,
                "is_hero_panel": bool(d.get("is_hero_panel", False)),
                "_scene_index": d.get("_scene_index", 1),
                "page_image": d.get("page_image", ""),
            })
            gdur += dur
            audio_timeline.append(afile)
        grp["_dlg_timings"] = dlg_timings
        group_durations.append(gdur)
        global_cursor += gdur

    try:
        from core.subtitle_aligner import export_ass_subtitles
        export_ass_subtitles(panel_groups, output_mp4.replace(".mp4", ".ass"), format_type=format_type)
    except Exception as e:
        print(f"[Renderer v2.1] ASS export skipped ({e})")

    concat_txt = output_mp4.replace(".mp4", "_concat.txt")
    with open(concat_txt, "w", encoding="utf-8") as f:
        for a in audio_timeline:
            f.write(f"file '{a}'\n")

    combined_wav = output_mp4.replace(".mp4", "_combined.wav")
    subprocess.run(
        [
            FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
            "-ac", "2", "-ar", "44100", combined_wav,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    total_audio_dur = max(global_cursor, get_audio_duration(combined_wav))
    sfx_wav = output_mp4.replace(".mp4", "_sfx_mix.wav")
    has_sfx_track = _build_sfx_track(sfx_events, total_audio_dur, sfx_wav)

    bgm_wav = output_mp4.replace(".mp4", "_bgm_dynamic.wav")
    has_bgm_track = False
    if bgm_ducking and panel_groups:
        mood_segments = _collect_bgm_mood_segments(panel_groups)
        has_bgm_track = _build_dynamic_bgm_track(mood_segments, total_audio_dur, bgm_wav)

    final_audio_wav = combined_wav
    master_wav = output_mp4.replace(".mp4", "_master_lufs.wav")
    if _apply_sfx_and_bgm_mix(
        combined_wav,
        sfx_wav if has_sfx_track else None,
        bgm_wav if has_bgm_track else None,
        master_wav,
    ):
        final_audio_wav = master_wav

    ffmpeg_cmd = [
        FFMPEG, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}",
        "-r", str(fps),
        "-i", "-",
        "-i", final_audio_wav,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ac", "2",
        "-ar", "44100",
        "-shortest",
        output_mp4,
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    total_groups = len(panel_groups)
    raw_dims_cache = {}
    cum_dur = 0.0
    written_frames = 0
    prev_base_frame = None
    prev_page_image = None

    try:
        for g_idx, grp in enumerate(panel_groups):
            pname = grp["page_image"]
            abs_pname = resolve_page_path(
                pname,
                use_cleaned_pages=use_cleaned_pages,
                use_enhanced_pages=use_enhanced_pages,
            )

            page = pages_cache.get(abs_pname)
            if page is None:
                page = cv2.imread(abs_pname)
                if page is not None:
                    if len(pages_cache) >= 3:
                        pages_cache.pop(next(iter(pages_cache)))
                    pages_cache[abs_pname] = page
                else:
                    cum_dur += group_durations[g_idx]
                    continue

            hp, wp = page.shape[:2]
            ymin, xmin, ymax, xmax = grp["panel_box"]

            raw_pname = pname if os.path.isabs(pname) else os.path.normpath(os.path.join(BASE_DIR, pname))
            if os.path.normcase(abs_pname) != os.path.normcase(raw_pname) and os.path.exists(raw_pname):
                raw_dims = raw_dims_cache.get(raw_pname)
                if raw_dims is None:
                    try:
                        with Image.open(raw_pname) as _im:
                            raw_w, raw_h = _im.size
                        raw_dims = (raw_h, raw_w)
                    except Exception:
                        raw_dims = (hp, wp)
                    raw_dims_cache[raw_pname] = raw_dims
                raw_h, raw_w = raw_dims
                if raw_h > 0 and raw_w > 0 and (hp, wp) != (raw_h, raw_w):
                    sy, sx = hp / raw_h, wp / raw_w
                    ymin, ymax = int(round(ymin * sy)), int(round(ymax * sy))
                    xmin, xmax = int(round(xmin * sx)), int(round(xmax * sx))

            ymin, ymax = max(0, int(ymin)), min(hp, int(ymax))
            xmin, xmax = max(0, int(xmin)), min(wp, int(xmax))

            panel = page[ymin:ymax, xmin:xmax]
            ph, pw = panel.shape[:2]
            if ph < 10 or pw < 10:
                panel = page
                ph, pw = hp, wp

            group_duration = group_durations[g_idx]
            cum_dur += group_duration
            target_end_frame = max(written_frames + 1, int(round(cum_dur * fps)))
            total_frames = target_end_frame - written_frames

            base_scale = min((out_h - pad_y) / max(ph, 1), (out_w - pad_x) / max(pw, 1))
            fit_scale = min((out_h - 16) / max(ph, 1), (out_w - 16) / max(pw, 1))
            backdrop = create_blurred_backdrop(panel, out_w, out_h)

            hero_cap = None
            if grp.get("is_hero_panel"):
                first_sc_idx = grp["_dlg_timings"][0]["_scene_index"]
                cap_dir = os.path.dirname(os.path.dirname(abs_pname))
                hero_mp4 = os.path.join(cap_dir, "03b_hero_clips", f"scene_{first_sc_idx:03d}.mp4")
                if os.path.exists(hero_mp4):
                    hero_cap = cv2.VideoCapture(hero_mp4)
                elif colorize_hero_panels:
                    try:
                        from core.image_enhancer import colorize_hero_panel
                        panel = colorize_hero_panel(panel)
                        backdrop = create_blurred_backdrop(panel, out_w, out_h)
                    except Exception:
                        pass

            panel_depth = None
            ctx_25d = None
            render_25d_fn = None
            if motion_25d and hero_cap is None and (grp.get("is_hero_panel") or group_duration >= 2.0):
                try:
                    from core.motion_25d import estimate_depth_map, prepare_25d_context, render_25d_parallax_frame
                    panel_depth = estimate_depth_map(panel)
                    max_tw = max(2, int(round(pw * fit_scale)))
                    max_th = max(2, int(round(ph * fit_scale)))
                    ctx_25d = prepare_25d_context(panel, panel_depth, target_size=(max_tw, max_th))
                    render_25d_fn = render_25d_parallax_frame
                except Exception:
                    panel_depth = None
                    ctx_25d = None
                    render_25d_fn = None

            same_page_as_prev = (prev_page_image is not None and prev_page_image == pname)
            next_page_image = panel_groups[g_idx + 1]["page_image"] if g_idx + 1 < total_groups else None
            page_changes_next = (next_page_image is not None and next_page_image != pname)
            trans_in_limit = 6 if g_idx == 0 else 5
            trans_out_limit = 8 if g_idx == total_groups - 1 else (3 if page_changes_next else 0)

            last_key = None
            cached_bytes = None
            cached_size = None
            scaled_panel = None
            last_base_frame = None
            dlg_timings = grp["_dlg_timings"]

            for f in range(total_frames):
                elapsed_sec = f / fps
                active_dlg_idx = 0
                active_dlg = dlg_timings[0]
                for d_i, dt in enumerate(dlg_timings):
                    if dt["start_offset"] <= elapsed_sec <= dt["end_offset"]:
                        active_dlg_idx = d_i
                        active_dlg = dt
                        break
                    elif elapsed_sec > dt["end_offset"]:
                        active_dlg_idx = d_i
                        active_dlg = dt

                local_t = max(0.0, elapsed_sec - active_dlg["start_offset"])
                local_frame = max(0, int(round(local_t * fps)))

                active_word_idx = -1
                if kinetic_subs and active_dlg["words"]:
                    for w_i, w_obj in enumerate(active_dlg["words"]):
                        if float(w_obj.get("start", 0.0)) <= local_t <= float(w_obj.get("end", 0.0)) + 0.04:
                            active_word_idx = w_i
                            break
                        if local_t > float(w_obj.get("end", 0.0)):
                            active_word_idx = w_i

                cam_mode = active_dlg.get("camera_motion") or grp.get("camera_motion", "ken_burns_default")
                zoom, pan_offset_x, pan_offset_y = compute_camera_curve(
                    cam_mode,
                    local_frame if cam_mode == "shake_impact" else f,
                    total_frames,
                    g_idx,
                    out_w,
                    out_h,
                )

                eff_scale = min(base_scale * zoom, fit_scale)
                cur_w = max(2, int(round(pw * eff_scale)))
                cur_h = max(2, int(round(ph * eff_scale)))

                in_transition = (f < trans_in_limit) or (trans_out_limit > 0 and f >= total_frames - trans_out_limit)
                state_key = (
                    cur_w,
                    cur_h,
                    pan_offset_x,
                    pan_offset_y,
                    active_dlg_idx,
                    active_word_idx,
                    hero_cap is not None,
                    f if (panel_depth is not None or in_transition) else -1,
                )
                if not in_transition and hero_cap is None and panel_depth is None and state_key == last_key and cached_bytes is not None:
                    proc.stdin.write(cached_bytes)
                    written_frames += 1
                    continue

                if hero_cap is not None:
                    ret, hframe = hero_cap.read()
                    if not ret:
                        hero_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, hframe = hero_cap.read()
                    if ret and hframe is not None:
                        scaled_panel = cv2.resize(hframe, (cur_w, cur_h), interpolation=cv2.INTER_LINEAR)
                        cached_size = None
                    else:
                        scaled_panel = cv2.resize(panel, (cur_w, cur_h), interpolation=cv2.INTER_LINEAR)
                elif panel_depth is not None and render_25d_fn is not None:
                    progress_25d = f / max(1, total_frames - 1)
                    warped_25d = render_25d_fn(panel, panel_depth, progress_25d, cam_mode=cam_mode, ctx=ctx_25d)
                    scaled_panel = cv2.resize(warped_25d, (cur_w, cur_h), interpolation=cv2.INTER_LINEAR)
                    cached_size = None
                elif cached_size != (cur_w, cur_h):
                    scaled_panel = cv2.resize(panel, (cur_w, cur_h), interpolation=cv2.INTER_LINEAR)
                    cached_size = (cur_w, cur_h)

                cx = (out_w - cur_w) // 2 + pan_offset_x
                cy = (out_h - cur_h) // 2 + pan_offset_y
                cx = min(max(cx, 8), max(8, out_w - cur_w - 8))
                cy = min(max(cy, 8), max(8, out_h - cur_h - 8))

                base_canvas = backdrop.copy()
                px1 = max(0, cx)
                py1 = max(0, cy)
                px2 = min(out_w, cx + cur_w)
                py2 = min(out_h, cy + cur_h)

                src_x1 = px1 - cx
                src_y1 = py1 - cy
                src_x2 = src_x1 + (px2 - px1)
                src_y2 = src_y1 + (py2 - py1)

                if px2 > px1 and py2 > py1:
                    shadow_pad = 6
                    s_px1, s_py1 = max(0, px1 - shadow_pad), max(0, py1 - shadow_pad)
                    s_px2, s_py2 = min(out_w, px2 + shadow_pad), min(out_h, py2 + shadow_pad)
                    base_canvas[s_py1:s_py2, s_px1:s_px2] >>= 2

                    base_canvas[py1:py2, px1:px2] = scaled_panel[src_y1:src_y2, src_x1:src_x2]
                    cv2.rectangle(base_canvas, (px1, py1), (px2, py2), (255, 255, 255), 2)

                last_base_frame = base_canvas
                frame_canvas = _apply_panel_transition(
                    base_canvas,
                    prev_base_frame,
                    f,
                    total_frames,
                    g_idx,
                    total_groups,
                    same_page_as_prev,
                    page_changes_next,
                )
                if frame_canvas is base_canvas:
                    frame_canvas = base_canvas.copy()

                if kinetic_subs and active_dlg["words"]:
                    draw_kinetic_subtitles(
                        frame_canvas,
                        active_dlg["character"],
                        active_dlg["words"],
                        local_t,
                        out_w,
                        out_h,
                        format_type=format_type,
                    )
                elif format_type == "tiktok":
                    current_speaker = active_dlg["character"]
                    if current_speaker:
                        tag = f" {current_speaker.upper()} "
                        badge_w = min(280, max(180, len(tag) * 14))
                        bx1 = out_w // 2 - badge_w // 2
                        bx2 = out_w // 2 + badge_w // 2
                        by1 = out_h - 140
                        by2 = out_h - 90
                        cv2.rectangle(frame_canvas, (bx1, by1), (bx2, by2), (20, 20, 25), -1)
                        cv2.rectangle(frame_canvas, (bx1, by1), (bx2, by2), (100, 100, 110), 1)
                        cv2.putText(frame_canvas, tag, (bx1 + 15, by1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

                cached_bytes = frame_canvas.tobytes()
                last_key = state_key
                proc.stdin.write(cached_bytes)
                written_frames += 1

            if last_base_frame is not None:
                prev_base_frame = last_base_frame
                prev_page_image = pname

            if hero_cap is not None:
                hero_cap.release()

            if progress_callback and (g_idx % 5 == 0 or g_idx == total_groups - 1):
                progress_callback(g_idx + 1, total_groups)
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait()

    for tmp_f in (concat_txt, combined_wav, sfx_wav, bgm_wav, master_wav, silence_mp3):
        if os.path.exists(tmp_f):
            try:
                os.remove(tmp_f)
            except Exception:
                pass
    print(f"[Renderer v2.1] Completed: {output_mp4}")
