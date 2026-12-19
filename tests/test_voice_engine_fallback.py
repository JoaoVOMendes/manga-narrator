import asyncio
import sys
import types
import wave

import pytest

import core.voice_engine as ve


def _stub_mastering(raw_path, out_path, **kwargs):
    with open(raw_path, "rb") as src, open(out_path, "wb") as dst:
        dst.write(src.read() or b"stub-audio")


def _stub_edge_ok(monkeypatch, calls):
    class FakeCommunicate:
        def __init__(self, text, voice, rate="+0%", pitch="+0Hz"):
            calls.append(("edge", voice, text))

        async def save(self, path):
            with open(path, "wb") as f:
                f.write(b"edge-mp3-stub")

    monkeypatch.setattr(ve, "edge_tts", types.SimpleNamespace(Communicate=FakeCommunicate))


def _stub_edge_fail(monkeypatch, calls):
    class FailingCommunicate:
        def __init__(self, text, voice, rate="+0%", pitch="+0Hz"):
            calls.append(("edge_fail", voice))

        async def save(self, path):
            raise RuntimeError("offline")

    async def noop_sleep(*_args, **_kwargs):
        return None

    monkeypatch.setattr(ve, "edge_tts", types.SimpleNamespace(Communicate=FailingCommunicate))
    monkeypatch.setattr(ve.asyncio, "sleep", noop_sleep)


def test_provider_factory_and_fallback_chain(monkeypatch):
    for name in ("kokoro", "f5", "edge", "cloud"):
        monkeypatch.setenv("MANGA_TTS_PROVIDER", name)
        assert ve.create_tts_provider().name == name
        chain = ve.build_tts_fallback_chain()
        assert chain[0].name == name and chain[-1].name == "edge"

    monkeypatch.setenv("MANGA_TTS_PROVIDER", "f5_tts")
    assert ve.create_tts_provider().name == "f5"

    monkeypatch.setenv("MANGA_TTS_PROVIDER", "unknown-engine")
    assert ve.create_tts_provider().name == "edge"
    with pytest.raises(ValueError):
        ve.create_tts_provider("unknown-engine", fallback_to_offline=False)

    monkeypatch.delenv("MANGA_TTS_PROVIDER", raising=False)
    assert [p.name for p in ve.build_tts_fallback_chain()] == ["cloud", "edge"]
    assert [p.name for p in ve.build_tts_fallback_chain(engine_hint="f5_tts")] == ["f5", "cloud", "edge"]


def test_kokoro_provider_and_offline_edge_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_TTS_PROVIDER", "kokoro")
    monkeypatch.setattr(ve, "apply_vocal_mastering", _stub_mastering)
    calls = []
    _stub_edge_ok(monkeypatch, calls)
    monkeypatch.setattr(ve, "_synthesize_kokoro_raw", lambda t, v, out, is_female=False: (open(out, "wb").write(b"kokoro-wav"), True)[1])

    out_ok = tmp_path / "kokoro_ok.mp3"
    asyncio.run(ve.synthesize_speech("Olá mundo!", "Narrador", {}, str(out_ok)))
    assert out_ok.read_bytes() == b"kokoro-wav" and calls == []

    monkeypatch.setattr(ve, "_synthesize_kokoro_raw", lambda *a, **k: False)
    out_fb = tmp_path / "kokoro_fb.mp3"
    asyncio.run(ve.synthesize_speech("Fallback local.", "Narrador", {}, str(out_fb)))
    assert out_fb.read_bytes() == b"edge-mp3-stub" and len(calls) == 1


def test_f5_provider_stub_and_fallback_when_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_TTS_PROVIDER", "f5")
    monkeypatch.setattr(ve, "apply_vocal_mastering", _stub_mastering)
    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"ref")
    fake_f5 = types.SimpleNamespace(synthesize_f5_ptbr=lambda t, ref, out, rt="": (open(out, "wb").write(b"f5-wav"), True)[1])
    monkeypatch.setitem(sys.modules, "core.f5_tts_engine", fake_f5)
    calls = []
    _stub_edge_ok(monkeypatch, calls)

    obra = {"characters": {"Heroi": {"engine": "f5_tts", "voice_id": "figurante_homem", "ref_audio": str(ref_wav)}}}
    out_f5 = tmp_path / "f5_ok.mp3"
    asyncio.run(ve.synthesize_speech("Vamos lá!", "Heroi", obra, str(out_f5)))
    assert out_f5.read_bytes() == b"f5-wav" and calls == []

    out_fb = tmp_path / "f5_fb.mp3"
    asyncio.run(ve.synthesize_speech("Sem ref.", "Narrador", {}, str(out_fb)))
    assert out_fb.read_bytes() == b"edge-mp3-stub" and len(calls) == 1


def test_cloud_offline_falls_back_to_edge_then_silent_wave(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_TTS_PROVIDER", "cloud")
    monkeypatch.setattr(ve, "apply_vocal_mastering", _stub_mastering)
    monkeypatch.setattr(ve.VOICE_STUDIO, "check_health", lambda force=False: False)
    monkeypatch.setattr(ve, "get_gemini_client", lambda: None)
    monkeypatch.setattr(ve, "GEMINI_API_KEY", "")
    calls = []
    _stub_edge_fail(monkeypatch, calls)
    monkeypatch.setattr(ve.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no ffmpeg")))

    out_silent = tmp_path / "offline_silent.wav"
    res = asyncio.run(ve.synthesize_speech("Sem internet.", "Narrador", {}, str(out_silent)))
    assert res == str(out_silent) and out_silent.exists() and out_silent.stat().st_size > 44
    with wave.open(str(out_silent), "rb") as wf:
        assert wf.getframerate() == 24000 and wf.getnframes() > 0


def test_edge_provider_skips_cloud_completely(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_TTS_PROVIDER", "edge")
    monkeypatch.setattr(ve, "apply_vocal_mastering", _stub_mastering)
    monkeypatch.setattr(ve, "synthesize_gemini_tts", lambda *a, **k: (_ for _ in ()).throw(AssertionError("cloud called")))
    calls = []
    _stub_edge_ok(monkeypatch, calls)

    out_edge = tmp_path / "edge_only.mp3"
    asyncio.run(ve.synthesize_speech("Direto no Edge.", "Narrador", {}, str(out_edge)))
    assert out_edge.read_bytes() == b"edge-mp3-stub" and len(calls) == 1


def test_local_only_mode_uses_kokoro_f5_silence_chain_without_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_LOCAL_ONLY", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("ELEVEN_API_KEY", raising=False)
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("MANGA_TTS_PROVIDER", raising=False)
    monkeypatch.setattr(ve, "GEMINI_API_KEY", "")
    monkeypatch.setattr(ve, "ELEVEN_API_KEY", "")
    monkeypatch.setattr(ve, "apply_vocal_mastering", _stub_mastering)
    monkeypatch.setattr(ve, "synthesize_gemini_tts", lambda *a, **k: (_ for _ in ()).throw(AssertionError("gemini called")))

    assert ve.is_local_only_mode() is True
    assert ve.get_gemini_client() is None
    assert ve.get_eleven_client() is None
    assert [p.name for p in ve.build_tts_fallback_chain()] == ["kokoro", "f5"]
    assert ve.create_tts_provider("cloud").name == "kokoro"

    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"ref")
    fake_f5 = types.SimpleNamespace(synthesize_f5_ptbr=lambda t, ref, out, rt="": (open(out, "wb").write(b"f5-local"), True)[1])
    monkeypatch.setitem(sys.modules, "core.f5_tts_engine", fake_f5)

    monkeypatch.setattr(ve, "_synthesize_kokoro_raw", lambda t, v, out, is_female=False: (open(out, "wb").write(b"kokoro-local"), True)[1])
    out_k = tmp_path / "local_kokoro.wav"
    asyncio.run(ve.synthesize_speech("Teste kokoro.", "Narrador", {}, str(out_k)))
    assert out_k.read_bytes() == b"kokoro-local"

    monkeypatch.setattr(ve, "_synthesize_kokoro_raw", lambda *a, **k: False)
    obra = {"characters": {"Narrador": {"engine": "gemini", "voice_id": "narrador_classico", "ref_audio": str(ref_wav)}}}
    out_f5 = tmp_path / "local_f5.wav"
    asyncio.run(ve.synthesize_speech("Fallback F5.", "Narrador", obra, str(out_f5)))
    assert out_f5.read_bytes() == b"f5-local"

    monkeypatch.setattr(ve.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no ffmpeg")))
    out_sil = tmp_path / "local_silence.wav"
    asyncio.run(ve.synthesize_speech("Fallback silencio.", "Narrador", {}, str(out_sil)))
    assert out_sil.exists() and out_sil.stat().st_size > 44
    with wave.open(str(out_sil), "rb") as wf:
        assert wf.getframerate() == 24000 and wf.getnframes() > 0


def test_orchestrator_mokuro_local_deterministic_offline(tmp_path, monkeypatch):
    import json
    from core.orchestrator import process_mokuro_local

    monkeypatch.setenv("MANGA_LOCAL_ONLY", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ELEVEN_API_KEY", raising=False)
    monkeypatch.setattr(ve, "_synthesize_kokoro_raw", lambda *a, **k: False)
    monkeypatch.setattr(ve.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no ffmpeg")))

    mokuro_file = tmp_path / "cap_001.mokuro"
    mokuro_file.write_text(json.dumps({
        "version": "0.2.0",
        "title": "Demo",
        "pages": [{
            "img_path": "001.png",
            "img_width": 800,
            "img_height": 1200,
            "blocks": [
                {"box": [60, 100, 220, 260], "vertical": True, "font_size": 24, "lines": ["Segunda", "fala"]},
                {"box": [540, 80, 720, 240], "vertical": True, "font_size": 24, "lines": ["Primeira", "fala!"]},
            ],
        }],
    }), encoding="utf-8")

    out_dir = tmp_path / "out"
    res1 = asyncio.run(process_mokuro_local(mokuro_file, out_dir))
    res2 = asyncio.run(process_mokuro_local(mokuro_file, out_dir))

    assert res1["mode"] == "mokuro_local" and res1["local_only"] is True
    assert [s["text"] for s in res1["scenes"]] == ["Primeira fala!", "Segunda fala"]
    assert res1["audio_files"] == res2["audio_files"]
    assert len(res1["audio_files"]) == 2
    for af in res1["audio_files"]:
        with wave.open(af, "rb") as wf:
            assert wf.getframerate() == 24000 and wf.getnframes() > 0
