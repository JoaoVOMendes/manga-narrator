import os
import re
import threading
from pathlib import Path
from typing import Any, Mapping

_LOCK = threading.Lock()
_ALIGNER_MODEL = None
_ALIGNER_TRIED = False
_PAD_SEC = 0.45

_PT_UNITS = (
    "zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove",
    "dez", "onze", "doze", "treze", "quatorze", "quinze", "dezesseis", "dezessete", "dezoito", "dezenove",
)
_PT_TENS = (
    "", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa",
)
_PT_HUNDREDS = (
    "", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos",
    "seiscentos", "setecentos", "oitocentos", "novecentos",
)


def _int_to_pt_words(n: int) -> list[str]:
    if n < 0:
        return ["menos"] + _int_to_pt_words(-n)
    if n < 20:
        return [_PT_UNITS[n]]
    if n < 100:
        t, u = divmod(n, 10)
        return [_PT_TENS[t]] if u == 0 else [_PT_TENS[t], "e", _PT_UNITS[u]]
    if n == 100:
        return ["cem"]
    if n < 1000:
        h, rem = divmod(n, 100)
        return [_PT_HUNDREDS[h]] if rem == 0 else [_PT_HUNDREDS[h], "e"] + _int_to_pt_words(rem)
    if n < 10000:
        th, rem = divmod(n, 1000)
        prefix = ["mil"] if th == 1 else [_PT_UNITS[th], "mil"]
        if rem == 0:
            return prefix
        joiner = ["e"] if (rem < 100 or rem % 100 == 0) else []
        return prefix + joiner + _int_to_pt_words(rem)
    return [_PT_UNITS[int(ch)] for ch in str(n) if ch.isdigit()]


def _expand_token_for_alignment(tok: str) -> list[str]:
    """
    Expands numbers and hyphenated manga terms into spoken Portuguese tokens
    for Whisper forced alignment while preserving display text externally.
    """
    stripped = re.sub(r"^[^\wÀ-ÿ]+|[^\wÀ-ÿ]+$", "", tok, flags=re.UNICODE)
    if not stripped:
        return []

    has_percent = "%" in tok
    parts: list[str] = []
    for seg in re.split(r"[-–—]+", stripped):
        if not seg:
            continue
        for chunk in re.findall(r"\d+|[A-Za-zÀ-ÿ]+", seg, flags=re.UNICODE):
            if chunk.isdigit():
                parts.extend(_int_to_pt_words(int(chunk)))
            else:
                parts.append(chunk)
    if has_percent and parts:
        parts.extend(["por", "cento"])
    return parts


def spoken_word_weight(word: str) -> float:
    parts = _expand_token_for_alignment(word)
    if parts:
        char_len = sum(len(p) for p in parts)
        return max(1.5, float(char_len))
    return max(1.5, float(sum(1 for c in word if c.isalnum())))


def _min_word_dur(word: str) -> float:
    return max(0.08, min(0.24, 0.032 * spoken_word_weight(word) + 0.04))


def get_aligner_model():
    global _ALIGNER_MODEL, _ALIGNER_TRIED
    if _ALIGNER_TRIED:
        return _ALIGNER_MODEL
    with _LOCK:
        if _ALIGNER_TRIED:
            return _ALIGNER_MODEL
        _ALIGNER_TRIED = True
        try:
            import stable_whisper
            _ALIGNER_MODEL = stable_whisper.load_faster_whisper(
                "base", device="cpu", compute_type="int8"
            )
        except Exception as e:
            print(f"[subtitle_aligner] stable-ts unavailable ({e})")
            _ALIGNER_MODEL = None
    return _ALIGNER_MODEL


def _load_padded_audio_16k(audio_path: str, pad_sec: float = _PAD_SEC):
    """
    Loads audio as 16kHz mono float32, estimates actual speech onset/offset
    from RMS energy, and prepends/appends silence padding so Whisper DTW
    never clips or collapses the opening/closing word.
    Returns (padded_audio, audio_dur, onset_sec, offset_sec).
    """
    try:
        import numpy as np
        import soundfile as sf
        from scipy import signal

        data, sr = sf.read(audio_path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != 16000:
            from math import gcd
            g = gcd(int(sr), 16000)
            data = signal.resample_poly(data, 16000 // g, int(sr) // g).astype(np.float32)

        audio_dur = len(data) / 16000.0
        if len(data) < 320:
            return None, audio_dur, 0.0, audio_dur

        hop = 320  # 20ms at 16kHz
        n_frames = len(data) // hop
        frames = data[: n_frames * hop].reshape(n_frames, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        thresh = max(0.008, float(np.percentile(rms, 90)) * 0.08)
        active = np.where(rms > thresh)[0]
        if len(active) > 0:
            onset_sec = max(0.0, float(active[0]) * 0.02 - 0.02)
            offset_sec = min(audio_dur, float(active[-1] + 1) * 0.02 + 0.04)
        else:
            onset_sec, offset_sec = 0.0, audio_dur

        pad = np.zeros(int(pad_sec * 16000), dtype=np.float32)
        padded = np.concatenate([pad, data, pad]).astype(np.float32)
        return padded, audio_dur, onset_sec, offset_sec
    except Exception:
        return None, 0.0, 0.0, 0.0


def _extract_words_from_result(result, shift_sec: float = 0.0, max_dur: float = 0.0) -> list[dict]:
    words: list[dict] = []
    if result is None:
        return words
    segments = getattr(result, "segments", None) or []
    for seg in segments:
        seg_words = getattr(seg, "words", None) or []
        for w in seg_words:
            tok = str(getattr(w, "word", "")).strip()
            if not tok:
                continue
            start = max(0.0, float(getattr(w, "start", 0.0)) - shift_sec)
            end = max(start, float(getattr(w, "end", start)) - shift_sec)
            if max_dur > 0.0:
                start = min(start, max_dur)
                end = min(end, max_dur)
            words.append({"word": tok, "start": start, "end": end})
    return words


def _map_aligned_to_display(display_groups: list[tuple[str, list[str]]], raw_words: list[dict]) -> list[dict]:
    if not display_groups or not raw_words:
        return []

    total_expanded = sum(len(parts) for _, parts in display_groups)
    if total_expanded == len(raw_words):
        mapped = []
        idx = 0
        for disp, parts in display_groups:
            if not parts:
                continue
            chunk = raw_words[idx : idx + len(parts)]
            idx += len(parts)
            mapped.append({"word": disp, "start": chunk[0]["start"], "end": chunk[-1]["end"]})
        return mapped

    # Sequential normalized-character fallback if Whisper split/merged tokens
    mapped = []
    r_idx = 0
    n_raw = len(raw_words)
    for g_idx, (disp, parts) in enumerate(display_groups):
        if r_idx >= n_raw:
            prev_end = mapped[-1]["end"] if mapped else 0.0
            mapped.append({"word": disp, "start": prev_end, "end": prev_end})
            continue
        target_norm = "".join(c.lower() for p in parts for c in p if c.isalnum())
        start_t = raw_words[r_idx]["start"]
        end_t = raw_words[r_idx]["end"]
        consumed = ""
        remaining_groups = len(display_groups) - 1 - g_idx
        while r_idx < n_raw:
            w_norm = "".join(c.lower() for c in raw_words[r_idx]["word"] if c.isalnum())
            consumed += w_norm
            end_t = raw_words[r_idx]["end"]
            r_idx += 1
            if not target_norm or len(consumed) >= len(target_norm) or (n_raw - r_idx) <= remaining_groups:
                break
        mapped.append({"word": disp, "start": start_t, "end": end_t})
    return mapped


def _distribute_span(words: list[dict], a: int, b: int, span_start: float, span_end: float, min_durs: list[float]):
    span_dur = max(0.05 * (b - a + 1), span_end - span_start)
    weights = [spoken_word_weight(words[k]["word"]) for k in range(a, b + 1)]
    sub_mins = min_durs[a : b + 1]
    min_sum = sum(sub_mins)
    if span_dur >= min_sum:
        extra = span_dur - min_sum
        w_sum = max(1e-6, sum(weights))
        durs = [sub_mins[i] + extra * (weights[i] / w_sum) for i in range(len(weights))]
    else:
        w_sum = max(1e-6, sum(weights))
        durs = [span_dur * (w / w_sum) for w in weights]

    cur = span_start
    for offset, dur in enumerate(durs):
        words[a + offset]["start"] = cur
        words[a + offset]["end"] = cur + dur
        cur += dur


def repair_word_timings(
    words: list[dict],
    audio_dur: float = 0.0,
    onset_sec: float = 0.0,
    offset_sec: float = 0.0,
) -> list[dict]:
    """
    Repairs collapsed zero-duration words, overlapping timestamp clusters, and
    missed speech onsets while preserving accurate Whisper acoustic anchors.
    """
    if not words:
        return []

    out = [
        {"word": str(w["word"]).strip(), "start": float(w["start"]), "end": float(w["end"])}
        for w in words
        if str(w.get("word", "")).strip()
    ]
    n = len(out)
    if n == 0:
        return []

    inferred_end = max(w["end"] for w in out)
    dur_limit = audio_dur if audio_dur > 0.0 else max(inferred_end, 0.1 * n)
    eff_offset = offset_sec if offset_sec > 0.0 else dur_limit

    for w in out:
        w["start"] = max(0.0, min(dur_limit, w["start"]))
        w["end"] = max(w["start"], min(dur_limit, w["end"]))

    min_durs = [_min_word_dur(w["word"]) for w in out]
    min_total = sum(min_durs)
    if dur_limit > 0.0 and min_total > dur_limit * 0.92:
        scale = (dur_limit * 0.92) / min_total
        min_durs = [d * scale for d in min_durs]

    # Identify collapsed/inverted words and any tiny function words absorbing abnormal slack
    anomalous = [False] * n
    for i in range(n):
        dur_i = out[i]["end"] - out[i]["start"]
        if dur_i < max(0.04, 0.45 * min_durs[i]):
            anomalous[i] = True
        if i > 0 and out[i]["start"] < out[i - 1]["end"] - 0.005:
            anomalous[i] = True
            anomalous[i - 1] = True
        if i + 1 < n and out[i]["start"] >= out[i + 1]["start"] - 0.002:
            anomalous[i] = True
            anomalous[i + 1] = True

    # Include an immediately preceding short function word if it absorbed massive slack before a collapsed cluster
    for i in range(1, n):
        if anomalous[i] and not anomalous[i - 1]:
            dur_prev = out[i - 1]["end"] - out[i - 1]["start"]
            touching = abs(out[i]["start"] - out[i - 1]["end"]) <= 0.02
            if touching and spoken_word_weight(out[i - 1]["word"]) <= 2.5 and dur_prev > max(0.42, 3.2 * min_durs[i - 1]):
                anomalous[i - 1] = True

    # Group contiguous touching words that contain any anomalous token
    idx = 0
    while idx < n:
        if not anomalous[idx]:
            idx += 1
            continue
        a = idx
        while a > 0 and anomalous[a - 1]:
            a -= 1
        b = idx
        while b + 1 < n and (anomalous[b + 1] or out[b + 1]["start"] <= out[b]["end"] + 0.015):
            if not anomalous[b + 1] and b > idx:
                # Only absorb non-anomalous trailing anchor if it starts at the collapsed timestamp
                if out[b + 1]["start"] > out[b]["start"] + 0.02:
                    break
            b += 1

        span_start = min(out[k]["start"] for k in range(a, b + 1))
        span_end = max(out[k]["end"] for k in range(a, b + 1))
        if a == 0 and span_start > onset_sec + 0.04 and (span_end - span_start) < sum(min_durs[a : b + 1]):
            span_start = onset_sec
        if b == n - 1 and span_end < eff_offset - 0.04 and (span_end - span_start) < sum(min_durs[a : b + 1]):
            span_end = eff_offset
        if a > 0:
            span_start = max(span_start, out[a - 1]["end"])
        if b + 1 < n:
            span_end = min(span_end, max(span_start + 0.05 * (b - a + 1), out[b + 1]["start"]))

        _distribute_span(out, a, b, span_start, span_end, min_durs)
        idx = b + 1

    # Opening/trailing onset energy guard for short outer words
    if (out[0]["end"] - out[0]["start"]) < min_durs[0] and out[0]["start"] > onset_sec + 0.03:
        need = min_durs[0] - (out[0]["end"] - out[0]["start"])
        out[0]["start"] = max(onset_sec, out[0]["start"] - need)
    if (out[-1]["end"] - out[-1]["start"]) < min_durs[-1] and out[-1]["end"] < eff_offset - 0.03:
        need = min_durs[-1] - (out[-1]["end"] - out[-1]["start"])
        out[-1]["end"] = min(eff_offset, out[-1]["end"] + need)

    # Expand any remaining short words into adjacent gaps or surplus neighbor slack
    for i in range(n):
        dur_i = out[i]["end"] - out[i]["start"]
        if dur_i >= min_durs[i]:
            continue
        need = min_durs[i] - dur_i
        prev_end = out[i - 1]["end"] if i > 0 else onset_sec
        next_start = out[i + 1]["start"] if i + 1 < n else eff_offset

        gap_before = max(0.0, out[i]["start"] - prev_end)
        take_before = min(need, gap_before)
        out[i]["start"] -= take_before
        need -= take_before

        if need > 1e-4:
            gap_after = max(0.0, next_start - out[i]["end"])
            take_after = min(need, gap_after)
            out[i]["end"] += take_after
            need -= take_after

        if need > 1e-4 and i + 1 < n:
            next_surplus = max(0.0, (out[i + 1]["end"] - out[i + 1]["start"]) - min_durs[i + 1])
            borrow = min(need, next_surplus * 0.6)
            if borrow > 0.0 and out[i + 1]["start"] <= out[i]["end"] + 0.01:
                out[i]["end"] += borrow
                out[i + 1]["start"] = out[i]["end"]
                need -= borrow

        if need > 1e-4 and i > 0:
            prev_surplus = max(0.0, (out[i - 1]["end"] - out[i - 1]["start"]) - min_durs[i - 1])
            borrow = min(need, prev_surplus * 0.6)
            if borrow > 0.0 and out[i]["start"] <= out[i - 1]["end"] + 0.01:
                out[i]["start"] -= borrow
                out[i - 1]["end"] = out[i]["start"]

    # Strict monotonic clamp & rounding
    prev_end = 0.0
    for i in range(n):
        s = max(prev_end, out[i]["start"])
        min_step = min(0.05, max(0.01, (dur_limit - s) / max(1, n - i)))
        e = max(s + min_step, out[i]["end"])
        if dur_limit > 0.0:
            e = min(dur_limit, e)
            s = min(s, max(prev_end, e - min_step))
        out[i]["start"] = round(s, 3)
        out[i]["end"] = round(e, 3)
        prev_end = out[i]["end"]
    return out


def align_words(audio_path: str, reference_text: str = "", language: str = "pt") -> list[dict]:
    """
    Performs word-level forced alignment using stable-ts + faster-whisper with
    leading/trailing silence padding, Portuguese number & hyphenated term
    normalization, and collapsed-cluster timing repair.
    """
    if not audio_path or not os.path.exists(audio_path):
        return []
    model = get_aligner_model()
    if model is None:
        return []

    padded_audio, audio_dur, onset_sec, offset_sec = _load_padded_audio_16k(audio_path, _PAD_SEC)
    audio_input = padded_audio if padded_audio is not None else audio_path
    shift_sec = _PAD_SEC if padded_audio is not None else 0.0

    ref = str(reference_text or "").strip()
    try:
        if ref:
            display_tokens = [t for t in ref.split() if t]
            display_groups = [(tok, _expand_token_for_alignment(tok) or [tok]) for tok in display_tokens]
            align_text = " ".join(p for _, parts in display_groups for p in parts)
            if align_text:
                for use_vad in (True, False):
                    try:
                        res = model.align(
                            audio_input,
                            align_text,
                            language=language,
                            vad=use_vad,
                            verbose=None,
                        )
                        raw_words = _extract_words_from_result(res, shift_sec=shift_sec, max_dur=audio_dur)
                        mapped = _map_aligned_to_display(display_groups, raw_words)
                        if mapped:
                            return repair_word_timings(
                                mapped,
                                audio_dur=audio_dur,
                                onset_sec=onset_sec,
                                offset_sec=offset_sec,
                            )
                    except Exception:
                        continue

        res = model.transcribe(audio_input, language=language, word_timestamps=True, verbose=None)
        words = _extract_words_from_result(res, shift_sec=shift_sec, max_dur=audio_dur)
        return repair_word_timings(words, audio_dur=audio_dur, onset_sec=onset_sec, offset_sec=offset_sec)
    except Exception:
        return []


def _format_ass_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return (
        text.replace("\r\n", "\n")
        .replace("\n", "\\N")
        .replace("{", "(")
        .replace("}", ")")
    )


def export_ass_subtitles(
    panel_groups: list[dict],
    output_ass: str,
    format_type: str = "youtube",
) -> str:
    """
    Exports dynamic word-level karaoke (.ass) subtitles synchronized to the global
    video timeline across all panel_groups.
    """
    is_tiktok = format_type == "tiktok"
    play_w, play_h = (1080, 1920) if is_tiktok else (1920, 1080)
    font_size = 46 if is_tiktok else 52
    margin_v = 175 if is_tiktok else 68

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {play_w}\n"
        f"PlayResY: {play_h}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Arial,{font_size},&H0000D7FF,&H00FFFFFF,&H00000000,&H96000000,"
        f"-1,0,0,0,100,100,0,0,1,3,1,2,40,40,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    global_cursor = 0.0

    for grp in panel_groups:
        dlg_timings = grp.get("_dlg_timings") or []
        grp_dur = 0.0
        for dt in dlg_timings:
            grp_dur = max(grp_dur, float(dt.get("end_offset", 0.0)))
            if grp.get("_silent"):
                continue
            raw_words = dt.get("words") or []
            raw_text = str(dt.get("text") or "").strip()
            if not raw_words and not raw_text:
                continue

            dlg_start = global_cursor + float(dt.get("start_offset", 0.0))
            dlg_end = global_cursor + float(dt.get("end_offset", 0.0))
            dlg_dur = dlg_end - dlg_start
            if dlg_dur <= 0.0:
                continue

            speaker = _escape_ass_text(str(dt.get("character", "")).strip())
            words = repair_word_timings(raw_words, audio_dur=dlg_dur) if raw_words else []
            if words:
                parts = []
                total_cs = max(5, int(round(dlg_dur * 100)))
                cursor_cs = 0
                n_words = len(words)
                for idx_w, w in enumerate(words):
                    w_tok = _escape_ass_text(str(w.get("word", "")).strip())
                    if not w_tok:
                        continue
                    remaining_words = max(0, n_words - 1 - idx_w)
                    max_end_cs = max(cursor_cs + 5, total_cs - 5 * remaining_words)
                    start_cs = max(cursor_cs, int(round(float(w["start"]) * 100)))
                    start_cs = min(start_cs, max_end_cs - 5)
                    end_cs = max(start_cs + 5, int(round(float(w["end"]) * 100)))
                    end_cs = min(end_cs, max_end_cs)
                    gap_cs = max(0, start_cs - cursor_cs)
                    dur_cs = max(5, end_cs - start_cs)
                    if gap_cs > 0:
                        parts.append(f"{{\\k{gap_cs}}}")
                    parts.append(f"{{\\kf{dur_cs}}}{w_tok} ")
                    cursor_cs = start_cs + dur_cs
                line_body = "".join(parts).strip()
            else:
                dur_cs = max(10, int(round(dlg_dur * 100)))
                line_body = f"{{\\kf{dur_cs}}}{_escape_ass_text(raw_text)}"

            if line_body:
                events.append(
                    f"Dialogue: 0,{_format_ass_time(dlg_start)},{_format_ass_time(dlg_end)},"
                    f"Default,{speaker},0,0,0,,{line_body}"
                )

        global_cursor += grp_dur

    os.makedirs(os.path.dirname(os.path.abspath(output_ass)), exist_ok=True)
    with open(output_ass, "w", encoding="utf-8-sig") as f:
        f.write(header)
        if events:
            f.write("\n".join(events) + "\n")
    return output_ass


def mokuro_to_narration_groups(
    source: str | Path | Mapping[str, Any],
    *,
    default_character: str = "Narrador",
    default_duration_per_word: float = 0.36,
    min_block_duration: float = 1.0,
    sort_rtl: bool = True,
) -> list[dict[str, Any]]:
    """Convert .mokuro pages -> blocks -> lines/bbox into export_ass_subtitles()-compatible groups."""
    from core.panel_detector import parse_mokuro_document

    doc = parse_mokuro_document(source, sort_rtl=sort_rtl)
    groups: list[dict[str, Any]] = []
    for page_idx, page in enumerate(doc["pages"]):
        for block_idx, blk in enumerate(page["blocks"]):
            text = str(blk.get("text") or "").strip()
            if not text:
                continue
            tokens = [tok for tok in text.split() if tok]
            weights = [spoken_word_weight(tok) for tok in tokens]
            total_weight = max(1.0, sum(weights))
            duration = max(min_block_duration, len(tokens) * float(default_duration_per_word))
            words, cursor = [], 0.0
            for tok, w in zip(tokens, weights):
                seg_dur = duration * (w / total_weight)
                words.append({"word": tok, "start": round(cursor, 3), "end": round(cursor + seg_dur, 3)})
                cursor += seg_dur
            groups.append({
                "page_index": page_idx,
                "block_index": block_idx,
                "img_path": page["img_path"],
                "img_width": page["img_width"],
                "img_height": page["img_height"],
                "bbox": list(blk["xyxy"]),
                "lines": list(blk["lines"]),
                "text": text,
                "_dlg_timings": [{
                    "character": default_character,
                    "text": text,
                    "start_offset": 0.0,
                    "end_offset": round(duration, 3),
                    "words": words,
                }],
            })
    return groups


def panel_groups_to_mokuro(
    panel_groups: list[Mapping[str, Any]],
    output_path: str | Path | None = None,
    *,
    title: str = "",
    volume: str = "",
) -> dict[str, Any]:
    """Export narration panel_groups back into .mokuro pages -> blocks -> lines/bbox JSON."""
    from core.panel_detector import export_mokuro_document

    pages_by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for grp in panel_groups:
        page_idx = int(grp.get("page_index", 0) or 0)
        img_path = str(grp.get("img_path") or f"page_{page_idx + 1:03d}.png")
        page = pages_by_key.setdefault((page_idx, img_path), {
            "img_path": img_path,
            "img_width": int(grp.get("img_width") or 0),
            "img_height": int(grp.get("img_height") or 0),
            "blocks": [],
        })
        raw_lines = grp.get("lines")
        if not raw_lines:
            timings = grp.get("_dlg_timings") or []
            raw_lines = [str(dt.get("text") or "").strip() for dt in timings if str(dt.get("text") or "").strip()]
        if not raw_lines and grp.get("text"):
            raw_lines = [str(grp["text"]).strip()]
        page["blocks"].append({"box": list(grp.get("bbox") or grp.get("box") or [0, 0, 0, 0]), "lines": list(raw_lines or [])})
    ordered_pages = [pages_by_key[k] for k in sorted(pages_by_key.keys(), key=lambda item: item[0])]
    return export_mokuro_document(ordered_pages, output_path=output_path, title=title, volume=volume)
