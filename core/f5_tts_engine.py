import os
import tempfile
import threading

import numpy as np
import soundfile as sf

BASE_DIR = r"E:\IdeaForge\projects\manga-narrator"
F5_CKPT_PATH = os.path.join(
    BASE_DIR, "assets", "models", "f5_tts_ptbr", "model_last.safetensors"
)
VOCOS_LOCAL_DIR = os.path.join(
    BASE_DIR, "assets", "models", "vocos_mel_24khz"
)

_LOCK = threading.Lock()
_F5_MODEL = None


def _patch_torchaudio_load():
    import torch
    import torchaudio

    if getattr(torchaudio.load, "_sf_patched", False):
        return
    orig_load = torchaudio.load

    def _safe_load(filepath, *args, **kwargs):
        try:
            return orig_load(filepath, *args, **kwargs)
        except Exception:
            data, sr = sf.read(str(filepath), dtype="float32")
            t = torch.from_numpy(data)
            if t.ndim == 1:
                t = t.unsqueeze(0)
            else:
                t = t.t().contiguous()
            return t, sr

    _safe_load._sf_patched = True
    torchaudio.load = _safe_load


def _get_f5_model():
    global _F5_MODEL
    if _F5_MODEL is not None:
        return _F5_MODEL
    with _LOCK:
        if _F5_MODEL is not None:
            return _F5_MODEL
        if not os.path.exists(F5_CKPT_PATH):
            raise FileNotFoundError(f"F5-TTS PT-BR checkpoint not found: {F5_CKPT_PATH}")

        _patch_torchaudio_load()
        from f5_tts.api import F5TTS

        voc_path = VOCOS_LOCAL_DIR if os.path.exists(os.path.join(VOCOS_LOCAL_DIR, "pytorch_model.bin")) else None
        last_err = None
        for model_name in ("F5TTS_v1_Base", "F5TTS_Base"):
            try:
                _F5_MODEL = F5TTS(
                    model=model_name,
                    ckpt_file=F5_CKPT_PATH,
                    vocoder_local_path=voc_path,
                    device="cpu",
                )
                return _F5_MODEL
            except Exception as e:
                last_err = e
                continue
        raise RuntimeError(f"Failed to load F5-TTS PT-BR checkpoint: {last_err}")


def _prepare_ref_audio(ref_audio_path: str, max_seconds: float = 9.0) -> tuple[str, bool]:
    """
    Slices reference audio to at most max_seconds (mono 24kHz) into a temp WAV
    when needed so CPU inference stays fast and memory-bounded.
    Returns (path, is_temp).
    """
    data, sr = sf.read(ref_audio_path, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    max_samples = int(max_seconds * sr)
    if len(data) <= max_samples and ref_audio_path.lower().endswith(".wav"):
        return ref_audio_path, False

    sliced = data[:max_samples]
    fd, tmp_wav = tempfile.mkstemp(prefix="f5_ref_", suffix=".wav")
    os.close(fd)
    sf.write(tmp_wav, sliced, sr)
    return tmp_wav, True


def _transcribe_ref_locally(ref_wav: str) -> str:
    """Uses local faster-whisper base so F5-TTS never triggers a 3GB whisper-large download."""
    try:
        from core.voice_engine import get_faster_whisper
        model = get_faster_whisper()
        if model is None:
            return ""
        segments, _ = model.transcribe(ref_wav, language="pt")
        return " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
    except Exception:
        return ""


def synthesize_f5_ptbr(
    text: str,
    ref_audio_path: str,
    out_wav: str,
    ref_text: str = "",
    nfe_step: int = 16,
    speed: float = 1.0,
) -> bool:
    """
    Zero-shot PT-BR voice cloning using F5-TTS (firstpixel/F5-TTS-pt-br).
    """
    if not text or not str(text).strip():
        return False
    if not ref_audio_path or not os.path.exists(ref_audio_path):
        return False

    prep_ref, is_temp = _prepare_ref_audio(ref_audio_path, max_seconds=9.0)
    try:
        clean_ref_text = str(ref_text or "").strip()
        if not clean_ref_text:
            clean_ref_text = _transcribe_ref_locally(prep_ref)
        if not clean_ref_text:
            clean_ref_text = "olá, tudo bem com você?"

        # firstpixel/F5-TTS-pt-br recommends lowercase text
        gen_text = str(text).strip().lower()
        f5 = _get_f5_model()
        os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
        f5.infer(
            ref_file=prep_ref,
            ref_text=clean_ref_text,
            gen_text=gen_text,
            file_wave=out_wav,
            nfe_step=nfe_step,
            speed=speed,
        )
        return os.path.exists(out_wav) and os.path.getsize(out_wav) > 4096
    except Exception as e:
        print(f"[f5_tts_engine] synthesis failed ({e})")
        return False
    finally:
        if is_temp and os.path.exists(prep_ref):
            try:
                os.remove(prep_ref)
            except Exception:
                pass
