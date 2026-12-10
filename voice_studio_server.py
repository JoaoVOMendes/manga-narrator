import os
import sys
import glob
import json
import time
import shutil
import asyncio
import tempfile
import subprocess
from collections import OrderedDict
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, Response
from pydantic import BaseModel
import edge_tts

# UTF-8 encoding on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = r"E:\IdeaForge\projects\manga-narrator"
ARVC_DIR = r"E:\IdeaForge\tools\Advanced-RVC-Inference"
MODELS_DIR = os.path.join(BASE_DIR, "assets", "rvc_models")
REGISTRY_PATH = os.path.join(MODELS_DIR, "voices_registry.json")

if ARVC_DIR not in sys.path:
    sys.path.insert(0, ARVC_DIR)

from arvc.engine.rvc.inference.convert import VoiceConverter

FFMPEG = shutil.which("ffmpeg") or r"C:\Users\musk\AppData\Local\Microsoft\WinGet\Packages\yt-dlp.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-N-127043-g5a54fcf75e-win64-gpl\bin\ffmpeg.EXE"

class RVCModelCache:
    def __init__(self, max_models: int = 3):
        self.max_models = max_models
        self.cache: OrderedDict[str, VoiceConverter] = OrderedDict()

    def get_converter(self, pth_path: str) -> Optional[VoiceConverter]:
        if not os.path.exists(pth_path):
            return None
        if pth_path in self.cache:
            self.cache.move_to_end(pth_path)
            return self.cache[pth_path]
        while len(self.cache) >= self.max_models:
            old_pth, old_cvt = self.cache.popitem(last=False)
            del old_cvt
        cvt = VoiceConverter(pth_path, sid=0)
        self.cache[pth_path] = cvt
        return cvt

CACHE = RVCModelCache(max_models=3)
MODEL_LOCK = asyncio.Lock()
app = FastAPI(title="IdeaForge Voice Studio - Seiyuu RVC v2", version="3.0.0")

def load_registry():
    if os.path.exists(REGISTRY_PATH):
        try:
            with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def apply_broadcast_postprocessing(in_audio_path: str, out_wav_path: str, target_lufs: float = -16.0):
    af_chain = (
        "highpass=f=65,"
        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11"
    )
    subprocess.run([
        FFMPEG, "-y", "-i", in_audio_path, "-af", af_chain,
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", out_wav_path
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

class TTSRequest(BaseModel):
    text: str
    voice_id: str = "narrador_epico_ptbr"
    language: str = "pt-BR"
    emotion: str = "neutro"
    speed: float = 1.0
    normalize_lufs: float = -16.0

@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "ideaforge-voice-studio",
        "engine": "rvc_v2_advanced",
        "cached_models": list(CACHE.cache.keys())
    }

@app.get("/api/v1/voices")
async def list_voices():
    reg = load_registry()
    voices = []
    for vid, meta in reg.items():
        pth_name = meta.get("pth", "")
        pth_full = os.path.join(MODELS_DIR, pth_name) if pth_name else ""
        voices.append({
            "voice_id": vid,
            "label": meta.get("label", vid),
            "rvc_ready": bool(pth_name and os.path.exists(pth_full)),
            "base_tts": meta.get("base_tts", "pt-BR-AntonioNeural")
        })
    return {"voices": voices}

@app.post("/api/v1/tts")
async def synthesize_tts(req: TTSRequest):
    reg = load_registry()
    v_meta = reg.get(req.voice_id, {})
    base_tts = v_meta.get("base_tts", "pt-BR-AntonioNeural")
    rate = v_meta.get("rate", "+4%")
    pitch = v_meta.get("pitch", "+0Hz")
    f0_up = int(v_meta.get("f0_up_key", 0))
    idx_rate = float(v_meta.get("index_rate", 0.75))
    pth_name = v_meta.get("pth", "")
    idx_name = v_meta.get("index", "")

    pth_path = os.path.join(MODELS_DIR, pth_name) if pth_name else ""
    idx_path = os.path.join(MODELS_DIR, idx_name) if idx_name else ""

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_mp3 = os.path.join(tmpdir, "guide.mp3")
        rvc_wav = os.path.join(tmpdir, "rvc.wav")
        out_wav = os.path.join(tmpdir, "final.wav")

        comm = edge_tts.Communicate(text=req.text, voice=base_tts, rate=rate, pitch=pitch)
        await comm.save(raw_mp3)

        converted_rvc = False
        if pth_name and os.path.exists(pth_path):
            async with MODEL_LOCK:
                cvt = CACHE.get_converter(pth_path)
                if cvt:
                    await asyncio.to_thread(
                        cvt.convert_audio,
                        pitch=f0_up,
                        filter_radius=3,
                        index_rate=idx_rate,
                        rms_mix_rate=0.25,
                        protect=0.33,
                        hop_length=128,
                        f0_method="rmvpe",
                        audio_input_path=raw_mp3,
                        audio_output_path=rvc_wav,
                        index_path=idx_path if os.path.exists(idx_path) else "",
                        f0_autotune=False,
                        f0_autotune_strength=1,
                        clean_audio=False,
                        clean_strength=0.7,
                        export_format="wav",
                        embedder_model="hubert_base",
                        resample_sr=44100,
                        checkpointing=False,
                        split_audio=False,
                        f0_file=None,
                        f0_onnx=False,
                        embedders_mode="fairseq",
                        formant_shifting=False,
                        formant_qfrency=0.8,
                        formant_timbre=0.8,
                        proposal_pitch=False,
                        proposal_pitch_threshold=255.0,
                        audio_processing=False,
                        alpha=0.5
                    )
                    if os.path.exists(rvc_wav) and os.path.getsize(rvc_wav) > 1000:
                        converted_rvc = True

        src_audio = rvc_wav if converted_rvc else raw_mp3
        apply_broadcast_postprocessing(src_audio, out_wav, target_lufs=req.normalize_lufs)

        with open(out_wav, "rb") as f:
            wav_bytes = f.read()

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"X-RVC-Applied": "true" if converted_rvc else "false"}
    )

@app.post("/api/v1/rvc/convert")
async def convert_rvc(
    audio: UploadFile = File(...),
    voice_id: str = Form(...),
    f0_up_key: str = Form("0"),
    index_rate: str = Form("0.75")
):
    reg = load_registry()
    v_meta = reg.get(voice_id, {})
    pth_name = v_meta.get("pth", "")
    idx_name = v_meta.get("index", "")
    default_f0 = int(v_meta.get("f0_up_key", 0))
    shift = int(f0_up_key) if f0_up_key != "0" else default_f0
    irate = float(index_rate)

    pth_path = os.path.join(MODELS_DIR, pth_name) if pth_name else ""
    idx_path = os.path.join(MODELS_DIR, idx_name) if idx_name else ""

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, audio.filename or "input.wav")
        rvc_wav = os.path.join(tmpdir, "rvc.wav")
        out_wav = os.path.join(tmpdir, "final.wav")

        with open(in_path, "wb") as f:
            f.write(await audio.read())

        converted_rvc = False
        if pth_name and os.path.exists(pth_path):
            async with MODEL_LOCK:
                cvt = CACHE.get_converter(pth_path)
                if cvt:
                    await asyncio.to_thread(
                        cvt.convert_audio,
                        pitch=shift,
                        filter_radius=3,
                        index_rate=irate,
                        rms_mix_rate=0.25,
                        protect=0.33,
                        hop_length=128,
                        f0_method="rmvpe",
                        audio_input_path=in_path,
                        audio_output_path=rvc_wav,
                        index_path=idx_path if os.path.exists(idx_path) else "",
                        f0_autotune=False,
                        f0_autotune_strength=1,
                        clean_audio=False,
                        clean_strength=0.7,
                        export_format="wav",
                        embedder_model="hubert_base",
                        resample_sr=44100,
                        checkpointing=False,
                        split_audio=False,
                        f0_file=None,
                        f0_onnx=False,
                        embedders_mode="fairseq",
                        formant_shifting=False,
                        formant_qfrency=0.8,
                        formant_timbre=0.8,
                        proposal_pitch=False,
                        proposal_pitch_threshold=255.0,
                        audio_processing=False,
                        alpha=0.5
                    )
                    if os.path.exists(rvc_wav) and os.path.getsize(rvc_wav) > 1000:
                        converted_rvc = True

        src_audio = rvc_wav if converted_rvc else in_path
        apply_broadcast_postprocessing(src_audio, out_wav, target_lufs=-16.0)

        with open(out_wav, "rb") as f:
            wav_bytes = f.read()

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"X-RVC-Applied": "true" if converted_rvc else "false"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8020)
