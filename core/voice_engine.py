import os
import json
import re
import time
import glob
import wave
import asyncio
import subprocess
import itertools
import urllib.request
try:
    import edge_tts
    import edge_tts.communicate
except ImportError:
    edge_tts = None

try:
    from elevenlabs.client import ElevenLabs
    from elevenlabs import VoiceSettings
except ImportError:
    ElevenLabs = None
    VoiceSettings = None

import shutil


def _get_env_api_key(*names: str) -> str:
    for name in names:
        val = (os.environ.get(name) or "").strip()
        if val:
            return val
    return ""


ELEVEN_API_KEY = _get_env_api_key("ELEVEN_API_KEY", "ELEVENLABS_API_KEY")
GEMINI_API_KEY = _get_env_api_key("GEMINI_API_KEY", "GOOGLE_API_KEY")
_ELEVEN_CLIENT = None
eleven_client = None


def is_local_only_mode() -> bool:
    """Return True when MANGA_LOCAL_ONLY enables deterministic offline-only synthesis."""
    return str(os.getenv("MANGA_LOCAL_ONLY", "")).strip().lower() in {"1", "true", "yes", "on"}


def get_eleven_client():
    global _ELEVEN_CLIENT, eleven_client, ELEVEN_API_KEY
    if is_local_only_mode():
        return None
    api_key = _get_env_api_key("ELEVEN_API_KEY", "ELEVENLABS_API_KEY") or ELEVEN_API_KEY
    if not api_key:
        return None
    if _ELEVEN_CLIENT is None:
        try:
            _ELEVEN_CLIENT = ElevenLabs(api_key=api_key)
            eleven_client = _ELEVEN_CLIENT
        except Exception:
            _ELEVEN_CLIENT = None
    return _ELEVEN_CLIENT


FFMPEG = shutil.which("ffmpeg") or (sorted(glob.glob(r"C:\Users\musk\AppData\Local\Microsoft\WinGet\Packages\yt-dlp.FFmpeg*\ffmpeg*\bin\ffmpeg.exe")) or ["ffmpeg"])[-1]

# Ensure edge_tts always forces xml:lang='pt-BR'
def _mkssml_ptbr(tc, escaped_text):
    if isinstance(escaped_text, bytes):
        escaped_text = escaped_text.decode("utf-8")
    return (
        "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='pt-BR'>"
        f"<voice name='{tc.voice}'>"
        f"<prosody pitch='{tc.pitch}' rate='{tc.rate}' volume='{tc.volume}'>"
        f"{escaped_text}"
        "</prosody>"
        "</voice>"
        "</speak>"
    )

if edge_tts is not None:
    edge_tts.communicate.mkssml = _mkssml_ptbr

_GEMINI_CLIENT = None
def get_gemini_client():
    global _GEMINI_CLIENT, GEMINI_API_KEY
    if is_local_only_mode():
        return None
    api_key = _get_env_api_key("GEMINI_API_KEY", "GOOGLE_API_KEY") or GEMINI_API_KEY
    if not api_key:
        return None
    if _GEMINI_CLIENT is None:
        try:
            from google import genai
            _GEMINI_CLIENT = genai.Client(api_key=api_key)
        except Exception:
            _GEMINI_CLIENT = None
    return _GEMINI_CLIENT

# Pool of the 4 Gemini Flash TTS models for round-robin parallel dubbing
GEMINI_TTS_MODELS = [
    "gemini-3.8-flash-lite-tts",
    "gemini-3.8-flash-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts"
]
_MODEL_CYCLE = itertools.cycle(GEMINI_TTS_MODELS)
_GEMINI_COOLDOWN_UNTIL = 0.0

EMOTION_MODIFIERS = {
    "neutro": {"desc": "tom natural e equilibrado", "rate_delta": 0, "pitch_delta": 0},
    "grito": {"desc": "gritando com alta intensidade dramática e energia", "rate_delta": 6, "pitch_delta": 4},
    "sussurro": {"desc": "sussurrando baixinho com mistério e tensão", "rate_delta": -5, "pitch_delta": -2},
    "panico": {"desc": "em pânico, voz trêmula, rápida e desesperada", "rate_delta": 8, "pitch_delta": 5},
    "pensamento": {"desc": "em tom introspectivo de pensamento interno, suave e reflexivo", "rate_delta": -3, "pitch_delta": -1},
    "comico": {"desc": "tom cômico exagerado, divertido e expressivo", "rate_delta": 5, "pitch_delta": 3},
    "solene": {"desc": "tom solene, épico, grave e imponente", "rate_delta": -4, "pitch_delta": -3},
    "narrador": {"desc": "narração cinematográfica envolvente, clara e imponente", "rate_delta": -2, "pitch_delta": -2},
}

# 15 Ultra-Realistic Anime Dubbing Profiles Locked 100% to Native PT-BR (Zero Foreign Accent)
VOICE_PROFILES = {
    # Protagonistas & Jovens
    "iruma_jovem": {
        "engine": "gemini", "gemini_voice": "Puck",
        "rvc_voice_id": "iruma_ptbr_v2", "timbre_ref": "iruma",
        "style": "garoto protagonista de anime de 14 anos, gentil, expressivo e 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+8%", "pitch": "+5Hz", "eq_freq": "165", "pitch_semitones": 3.8, "is_female": False,
        "name": "🌟 Jovem Protagonista - Puck (100% PT-BR Nativo - Estilo Iruma)"
    },
    "jovem_energico": {
        "engine": "gemini", "gemini_voice": "Fenrir",
        "rvc_voice_id": "asmodeus_nobre_v1", "timbre_ref": "asmodeus",
        "style": "jovem adulto nobre de anime, confiante, firme, leal e 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+5%", "pitch": "+1Hz", "eq_freq": "135", "pitch_semitones": 0.8, "is_female": False,
        "name": "⚡ Jovem Nobre & Firme - Fenrir (100% PT-BR Nativo - Estilo Asmodeus)"
    },
    "garota_alegre": {
        "engine": "gemini", "gemini_voice": "Leda",
        "rvc_voice_id": "clara_caotica_v1", "timbre_ref": "clara",
        "style": "garota de anime super alegre, divertida, energética e 100% em português brasileiro nativo",
        "base": "pt-BR-FranciscaNeural", "rate": "+8%", "pitch": "+5Hz", "eq_freq": "210", "pitch_semitones": 2.5, "is_female": True,
        "name": "🎀 Garota Alegre & Hiperativa - Leda (100% PT-BR Nativo - Estilo Clara)"
    },
    "garota_nobre": {
        "engine": "gemini", "gemini_voice": "Kore",
        "style": "jovem mulher nobre, firme, imponente e séria de anime, 100% em português brasileiro nativo",
        "base": "pt-BR-FranciscaNeural", "rate": "+2%", "pitch": "-3Hz", "eq_freq": "165", "pitch_semitones": -0.5, "is_female": True,
        "name": "👑 Garota Nobre & Imponente - Kore (100% PT-BR Nativo - Estilo Ameri)"
    },
    # Adultos & Lordes
    "demonio_sullivan": {
        "engine": "gemini", "gemini_voice": "Charon",
        "rvc_voice_id": "sullivan_grave_v1", "timbre_ref": "sullivan",
        "style": "senhor lorde demônio carismático, voz grave, teatral, brincalhona e 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+2%", "pitch": "-5Hz", "eq_freq": "105", "pitch_semitones": -4.5, "is_female": False,
        "name": "😈 Lorde Demônio - Charon (100% PT-BR Nativo - Estilo Sullivan)"
    },
    "professor_severo": {
        "engine": "gemini", "gemini_voice": "Alnilam",
        "style": "professor severo, voz grave, seca, séria e autoritária, 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "-2%", "pitch": "-6Hz", "eq_freq": "110", "pitch_semitones": -3.5, "is_female": False,
        "name": "⚔️ Professor Severo - Alnilam (100% PT-BR Nativo - Estilo Kalego)"
    },
    "pai_comico": {
        "engine": "gemini", "gemini_voice": "Sadachbia",
        "style": "homem adulto cômico, exagerado, despreocupado e animado, 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+10%", "pitch": "+2Hz", "eq_freq": "145", "pitch_semitones": 1.2, "is_female": False,
        "name": "🤪 Pai Cômico & Despreocupado - Sadachbia (100% PT-BR Nativo)"
    },
    "mae_madura": {
        "engine": "gemini", "gemini_voice": "Sulafat",
        "style": "mulher adulta calorosa, maternal, simpática e 100% em português brasileiro nativo",
        "base": "pt-BR-FranciscaNeural", "rate": "+3%", "pitch": "-2Hz", "eq_freq": "175", "pitch_semitones": -1.0, "is_female": True,
        "name": "🌸 Mãe / Mulher Madura - Sulafat (100% PT-BR Nativo)"
    },
    # Especiais & Criaturas
    "monstro_cavernoso": {
        "engine": "gemini", "gemini_voice": "Algenib",
        "style": "criatura gigante, voz muito grave, rouca, sombria e intimidadora, 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "-5%", "pitch": "-8Hz", "eq_freq": "90", "pitch_semitones": -7.0, "is_female": False,
        "name": "👹 Monstro / Voz Rouca Grave - Algenib (100% PT-BR Nativo)"
    },
    "anciao_sabio": {
        "engine": "gemini", "gemini_voice": "Gacrux",
        "style": "ancião sábio, voz madura, calma, pausada e experiente, 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "-4%", "pitch": "-4Hz", "eq_freq": "115", "pitch_semitones": -3.0, "is_female": False,
        "name": "📜 Ancião / Sábio Maduro - Gacrux (100% PT-BR Nativo)"
    },
    "mascote_fofo": {
        "engine": "gemini", "gemini_voice": "Zephyr",
        "style": "personagem pequeno e fofo de anime, voz aguda, brilhante e animada, 100% em português brasileiro nativo",
        "base": "pt-BR-FranciscaNeural", "rate": "+10%", "pitch": "+6Hz", "eq_freq": "230", "pitch_semitones": 4.5, "is_female": True,
        "name": "🐾 Mascote / Voz Brilhante - Zephyr (100% PT-BR Nativo)"
    },
    # Padrões & Narração
    "narrador_classico": {
        "engine": "gemini", "gemini_voice": "Orus",
        "rvc_voice_id": "narrador_epico_ptbr", "timbre_ref": "narrador",
        "style": "narrador de anime cinematográfico, envolvente, claro e expressivo, 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+4%", "pitch": "-2Hz", "eq_freq": "120", "pitch_semitones": -0.5, "is_female": False,
        "name": "🎙️ Narrador Cinematográfico - Orus (100% PT-BR Nativo)"
    },
    "narradora_suave": {
        "engine": "gemini", "gemini_voice": "Aoede",
        "style": "narradora suave, calorosa, expressiva e 100% em português brasileiro nativo",
        "base": "pt-BR-FranciscaNeural", "rate": "+3%", "pitch": "+0Hz", "eq_freq": "180", "pitch_semitones": 0.5, "is_female": True,
        "name": "📖 Narradora Suave - Aoede (100% PT-BR Nativo)"
    },
    "figurante_homem": {
        "engine": "gemini", "gemini_voice": "Achird",
        "rvc_voice_id": "figurante_comico_v1", "timbre_ref": "figurante",
        "style": "homem comum falando de forma coloquial, espontânea e 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+6%", "pitch": "+3Hz", "eq_freq": "150", "is_female": False,
        "name": "👥 Figurante Masculino - Achird (100% PT-BR Nativo)"
    },
    "figurante_mulher": {
        "engine": "gemini", "gemini_voice": "Vindemiatrix",
        "style": "jovem mulher falando de forma espontânea e 100% em português brasileiro nativo",
        "base": "pt-BR-FranciscaNeural", "rate": "+5%", "pitch": "+2Hz", "eq_freq": "195", "is_female": True,
        "name": "🛍️ Figurante Feminino - Vindemiatrix (100% PT-BR Nativo)"
    },
    "coro_alunos": {
        "engine": "gemini", "gemini_voice": "Aoede",
        "style": "coro de alunos cantando hino em uníssono de forma animada e solene, 100% em português brasileiro nativo",
        "base": "pt-BR-FranciscaNeural", "rate": "+4%", "pitch": "+1Hz", "eq_freq": "180", "pitch_semitones": 1.5, "is_female": True,
        "name": "🎶 Coro de Alunos - Canto em Uníssono (100% PT-BR Nativo)"
    },
    # Temporada 1 - Turma Anormal (Misfit Class) & Staff de Babyls
    "opera_calmo": {
        "engine": "gemini", "gemini_voice": "Aoede",
        "style": "demônio serviçal andrógino, calmo, refinado, voz suave, impassível e 100% em português brasileiro nativo",
        "base": "pt-BR-FranciscaNeural", "rate": "+2%", "pitch": "-1Hz", "eq_freq": "170", "pitch_semitones": -1.5, "is_female": False,
        "name": "🐱 Servo Calmo - Aoede (Estilo Opera / Mitsuki Saiga)"
    },
    "balam_gentil": {
        "engine": "gemini", "gemini_voice": "Orus",
        "style": "professor gigante gentil, voz profunda, calma, acolhedora e 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "-2%", "pitch": "-4Hz", "eq_freq": "110", "pitch_semitones": -3.5, "is_female": False,
        "name": "🌿 Gigante Gentil - Orus (Estilo Balam / Katsuyuki Konishi)"
    },
    "sabnock_guerreiro": {
        "engine": "gemini", "gemini_voice": "Fenrir",
        "style": "guerreiro demônio grandioso, voz potente, heroica, imponente e 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+3%", "pitch": "-3Hz", "eq_freq": "115", "pitch_semitones": -2.0, "is_female": False,
        "name": "🗡️ Guerreiro Heroico - Fenrir (Estilo Sabnock / Takuya Satou)"
    },
    "lied_gamer": {
        "engine": "gemini", "gemini_voice": "Puck",
        "style": "garoto demônio gamer, voz ágil, descontraída, jovem e 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+6%", "pitch": "+3Hz", "eq_freq": "155", "pitch_semitones": 2.0, "is_female": False,
        "name": "🎮 Jovem Gamer - Puck (Estilo Lied / Yoshitaka Yamaya)"
    },
    "kuromu_idol": {
        "engine": "gemini", "gemini_voice": "Leda",
        "style": "garota idol de anime fofa, brilhante, enérgica e 100% em português brasileiro nativo",
        "base": "pt-BR-FranciscaNeural", "rate": "+6%", "pitch": "+4Hz", "eq_freq": "215", "pitch_semitones": 3.0, "is_female": True,
        "name": "🎤 Garota Idol - Leda (Estilo Kuromu / Nao Touyama)"
    },
    "jazz_ladino": {
        "engine": "gemini", "gemini_voice": "Achird",
        "style": "jovem ladino esperto, voz descolada, confiante e 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+4%", "pitch": "+1Hz", "eq_freq": "140", "pitch_semitones": 0.5, "is_female": False,
        "name": "🃏 Ladino Confiante - Achird (Estilo Jazz / Tetsuya Kakihara)"
    },
    "kamui_coruja": {
        "engine": "gemini", "gemini_voice": "Sadachbia",
        "style": "cavalheiro excêntrico e pervertido cômico, voz cortês e animada, 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+8%", "pitch": "+2Hz", "eq_freq": "145", "pitch_semitones": -1.0, "is_female": False,
        "name": "🦉 Cavalheiro Cômico - Sadachbia (Estilo Kamui / Gakuto Kajiwara)"
    },
    "agares_dorminhoco": {
        "engine": "gemini", "gemini_voice": "Puck",
        "style": "garoto demônio sonolento, voz arrastada, preguiçosa, bocejando, 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "-8%", "pitch": "+1Hz", "eq_freq": "160", "pitch_semitones": -1.0, "is_female": False,
        "name": "☁️ Jovem Sonolento - Puck (Estilo Agares / Takuto Yoshinaga)"
    },
    "allocer_erudito": {
        "engine": "gemini", "gemini_voice": "Orus",
        "style": "jovem intelectual erudito de anime, voz formal, educada, refinada e 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+0%", "pitch": "-2Hz", "eq_freq": "125", "pitch_semitones": -2.5, "is_female": False,
        "name": "🦁 Intelectual Erudito - Orus (Estilo Allocer / Shunichi Toki)"
    },
    "goemon_samurai": {
        "engine": "gemini", "gemini_voice": "Fenrir",
        "style": "espadachim samurai formal, voz firme, respeitosa, honrada e 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+2%", "pitch": "-1Hz", "eq_freq": "130", "pitch_semitones": -1.0, "is_female": False,
        "name": "🤺 Samurai Honrado - Fenrir (Estilo Goemon / Genki Okawa)"
    },
    "elizabetha_madura": {
        "engine": "gemini", "gemini_voice": "Kore",
        "style": "mulher demônio sedutora, elegante, voz madura e aveludada, 100% em português brasileiro nativo",
        "base": "pt-BR-FranciscaNeural", "rate": "+1%", "pitch": "-1Hz", "eq_freq": "170", "is_female": True,
        "name": "🌹 Dama Elegante - Kore (Estilo Elizabetha / Kaede Hondo)"
    },
    "kiriwo_senpai": {
        "engine": "gemini", "gemini_voice": "Puck",
        "style": "veterano frágil e doce, voz suave, calma, melancólica e enigmática, 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "-2%", "pitch": "+2Hz", "eq_freq": "160", "pitch_semitones": 1.5, "is_female": False,
        "name": "👓 Veterano Suave - Puck (Estilo Kiriwo / Nobunaga Shimazaki)"
    },
    "henri_seguranca": {
        "engine": "gemini", "gemini_voice": "Charon",
        "style": "chefe de segurança rigoroso e pai superprotetor, voz séria, imponente e 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+1%", "pitch": "-4Hz", "eq_freq": "110", "pitch_semitones": -4.0, "is_female": False,
        "name": "🛡️ Autoridade Severa - Charon (Estilo Henri / Koji Yusa)"
    },
    # Aliases for direct selection
    "gemini_puck": {
        "engine": "gemini", "gemini_voice": "Puck",
        "style": "garoto protagonista de anime de 14 anos, gentil e expressivo, 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+8%", "pitch": "+5Hz", "eq_freq": "165", "pitch_semitones": 3.8, "is_female": False,
        "name": "🎭 [100% PT-BR] Puck (Iruma)"
    },
    "gemini_charon": {
        "engine": "gemini", "gemini_voice": "Charon",
        "style": "lorde demônio carismático, voz grave e teatral, 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+2%", "pitch": "-5Hz", "eq_freq": "105", "pitch_semitones": -4.5, "is_female": False,
        "name": "🎭 [100% PT-BR] Charon (Sullivan)"
    },
    "gemini_fenrir": {
        "engine": "gemini", "gemini_voice": "Fenrir",
        "style": "jovem adulto nobre, firme e leal, 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+5%", "pitch": "+1Hz", "eq_freq": "135", "pitch_semitones": 0.8, "is_female": False,
        "name": "🎭 [100% PT-BR] Fenrir (Asmodeus)"
    },
    "gemini_orus": {
        "engine": "gemini", "gemini_voice": "Orus",
        "style": "narrador cinematográfico envolvente, 100% em português brasileiro nativo",
        "base": "pt-BR-AntonioNeural", "rate": "+4%", "pitch": "-2Hz", "eq_freq": "120", "pitch_semitones": -0.5, "is_female": False,
        "name": "🎭 [100% PT-BR] Orus (Narrador)"
    },
    "gemini_aoede": {
        "engine": "gemini", "gemini_voice": "Aoede",
        "style": "voz feminina expressiva e natural, 100% em português brasileiro nativo",
        "base": "pt-BR-FranciscaNeural", "rate": "+5%", "pitch": "+2Hz", "eq_freq": "190", "pitch_semitones": 0.5, "is_female": True,
        "name": "🎭 [100% PT-BR] Aoede (Feminina)"
    }
}


class VoiceStudioClient:
    """
    Asynchronous-ready HTTP Client with Circuit Breaker (timeout=0.4s, TTL=60s)
    for IdeaForge Voice Studio RVC v2 (http://127.0.0.1:8020).
    Supports Mode 1A (direct /api/v1/tts) and Mode 1B (hybrid /api/v1/rvc/convert).
    """
    def __init__(self, base_url=None):
        self.base_url = (base_url or os.getenv("VOICE_STUDIO_URL", "http://127.0.0.1:8020")).rstrip("/")
        self._last_check = 0.0
        self._is_online = False
        self._ttl = 60.0
        self._logged_offline = False

    def check_health(self, force=False) -> bool:
        now = time.time()
        if not force and (now - self._last_check) < self._ttl:
            return self._is_online
        self._last_check = now
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=0.4) as resp:
                self._is_online = (resp.status == 200)
                if self._is_online:
                    self._logged_offline = False
        except Exception:
            self._is_online = False
            if not self._logged_offline:
                print(f"[CIRCUIT BREAKER] Voice Studio ({self.base_url}) offline -> Fallback Nível 2 (Gemini TTS)")
                self._logged_offline = True
        return self._is_online

    def list_remote_voices(self) -> list:
        if not self.check_health():
            return []
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/v1/voices", timeout=0.8) as resp:
                return json.loads(resp.read().decode("utf-8")).get("voices", [])
        except Exception:
            return []

    def synthesize_direct(self, text: str, voice_id: str, emotion: str, out_path: str) -> bool:
        if not self.check_health():
            return False
        payload = json.dumps({
            "text": text,
            "voice_id": voice_id,
            "language": "pt-BR",
            "emotion": emotion or "neutro",
            "speed": 1.0,
            "normalize_lufs": -16.0
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/v1/tts",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        wav_tmp = out_path + ".vs.wav"
        try:
            with urllib.request.urlopen(req, timeout=120.0) as resp:
                if resp.status == 200:
                    with open(wav_tmp, "wb") as f:
                        f.write(resp.read())
                    subprocess.run([FFMPEG, "-y", "-i", wav_tmp, "-ar", "44100", "-ac", "2", "-b:a", "192k", out_path],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return os.path.exists(out_path) and os.path.getsize(out_path) > 1000
        except Exception:
            self._is_online = False
        finally:
            if os.path.exists(wav_tmp):
                try:
                    os.remove(wav_tmp)
                except Exception:
                    pass
        return False

    def convert_rvc(self, guide_audio_path: str, voice_id: str, out_path: str) -> bool:
        if not self.check_health() or not os.path.exists(guide_audio_path):
            return False
        boundary = f"----IdeaForgeBoundary{int(time.time()*1000)}"
        with open(guide_audio_path, "rb") as f:
            audio_bytes = f.read()
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="voice_id"\r\n\r\n{voice_id}\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="f0_up_key"\r\n\r\n0\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="index_rate"\r\n\r\n0.75\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="audio"; filename="guide.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8") + audio_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/v1/rvc/convert",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST"
        )
        wav_tmp = out_path + ".rvc.wav"
        try:
            with urllib.request.urlopen(req, timeout=120.0) as resp:
                if resp.status == 200:
                    with open(wav_tmp, "wb") as f:
                        f.write(resp.read())
                    subprocess.run([FFMPEG, "-y", "-i", wav_tmp, "-ar", "44100", "-ac", "2", "-b:a", "192k", out_path],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return os.path.exists(out_path) and os.path.getsize(out_path) > 1000
        except Exception:
            self._is_online = False
        finally:
            if os.path.exists(wav_tmp):
                try:
                    os.remove(wav_tmp)
                except Exception:
                    pass
        return False


VOICE_STUDIO = VoiceStudioClient()


def adjust_expressive_prosody(text, base_rate, base_pitch, emotion="neutro"):
    try:
        r_val = int(base_rate.replace("%", "").replace("+", ""))
    except Exception:
        r_val = 4
    try:
        p_val = int(base_pitch.replace("Hz", "").replace("+", ""))
    except Exception:
        p_val = 0

    emo_mod = EMOTION_MODIFIERS.get(emotion or "neutro", EMOTION_MODIFIERS["neutro"])
    r_val += emo_mod["rate_delta"]
    p_val += emo_mod["pitch_delta"]

    if "!!" in text or "?!" in text or "!?" in text:
        r_val += 3
        p_val += 2
    elif "..." in text:
        r_val -= 2

    return f"{r_val:+d}%", f"{p_val:+d}Hz"


_MANGA_ONOMATOPOEIA_RULES = (
    (r'\b[Dd]oki[-\s]*[Dd]oki\b', 'Tum tum'),
    (r'\b[Bb]a[-\s]*[Dd]ump\b', 'Tum tum'),
    (r'\b[Gg]asp\b', 'Arf'),
    (r'\b[Ss]igh\b', 'Ah'),
    (r'\b[Gg]ulp\b', 'Glup'),
    (r'\b[Tt]ch\b', 'Tsc'),
    (r'\b[Kk]ya+h?\b', 'Ai'),
    (r'\b[Nn]ani\b', 'O quê'),
    (r'\b[Bb]aka+\b', 'Idiota'),
    (r'\b[Bb]oom+\b', 'Bum'),
    (r'\b[Cc]rash+\b', 'Crásh'),
    (r'\b[Ss]lash+\b', 'Zás'),
)


def normalize_manga_text_for_tts(text):
    """
    Normalizes manga dialogue, punctuation, onomatopoeia, and foreign proper nouns
    into phonetic Brazilian Portuguese for deterministic TTS pronunciation.
    """
    t = str(text or "").strip()
    t = t.translate(str.maketrans("！？。、「」『』", '!?.,""""'))
    t = re.sub(r'\*\*(?=\S)(.+?)(?<=\S)\*\*|\*(?=\S)(.+?)(?<=\S)\*|(?<!\w)_(?=\S)(.+?)(?<=\S)_(?!\w)', lambda m: m.group(1) or m.group(2) or m.group(3), t)
    t = re.sub(r'\[\s*(?:sfx|nota)\s*:[^\]]*\]', ' ', t, flags=re.IGNORECASE).strip()
    t = re.sub(r'(?<=\S)~+', '', t)
    if not t:
        return ""
    if t.isupper() and len(t) > 1:
        t = t.capitalize()
    t = re.sub(r'\s*\[pausa\]\s*', '... ', t.replace("…", "..."), flags=re.IGNORECASE)
    t = re.sub(r'\.{4,}', '...', t)
    t = re.sub(r'\.{3,}(?:\s*\.{3,})+', '...', t)
    t = re.sub(r'\s*[—–]\s*', ', ', t)
    t = re.sub(r'!{3,}', '!!', t)
    t = re.sub(r'\?{3,}', '??', t)
    t = re.sub(r'(?:!\?|\?!)[!?]*', '?!', t)
    t = re.sub(r'\s+([,.!?;:])', r'\1', t)
    t = re.sub(r'\s+', ' ', t).strip()
    t = re.sub(r'\b[Bb]orn:\s*', '', t)
    t = re.sub(r'\b[Ee][Hh]\b', 'Éé', t)
    t = re.sub(r'\b[Uu][Hh]\b', 'Ãn', t)
    t = re.sub(r'\b[Hh][Mm]+\b', 'Hãm', t)
    t = re.sub(r'\b[Ww][Oo][Ww]\b', 'Uau', t)
    t = re.sub(r'\b[Ww][Hh][Oo][Aa]\b', 'Uau', t)
    t = re.sub(r'\b[Hh][Ee][Yy]\b', 'Ei', t)
    t = re.sub(r'\b[Hh][Ii]+\b', 'Oi', t)
    t = re.sub(r'\b[Yy][Ee]+[Pp]\b', 'Sim', t)
    t = re.sub(r'\b[Yy][Ee][Aa][Hh]\b', 'Isso', t)
    t = re.sub(r'\b[Rr]eally\b', 'Sério', t)
    t = re.sub(r'\b[Oo][Kk]\b', 'Tudo bem', t)
    for pattern, repl in _MANGA_ONOMATOPOEIA_RULES:
        t = re.sub(pattern, repl, t)
    t = re.sub(r'\b[Oo]ji-san\b', 'vovô', t)
    t = re.sub(r'\b[Kk]ora\b', 'Ei', t)
    t = re.sub(r'\b[Ii]ruma-kun\b', 'Irúma-kun', t)
    t = re.sub(r'\b[Ii]ruma\b', 'Irúma', t)
    t = re.sub(r'\b[Ss]ullivan\b', 'Súlivan', t)
    t = re.sub(r'\b[Bb]abyls\b', 'Bábils', t)
    t = re.sub(r'\b[Aa]smodeus\b', 'Asmodêus', t)
    t = re.sub(r'\b[Aa]lice\b', 'álice', t)
    t = re.sub(r'\b[Kk]alego\b', 'Kalêgo', t)
    t = re.sub(r'\b[Nn]aberius\b', 'Nabérius', t)
    t = re.sub(r'\b[Vv]alac\b', 'Válac', t)
    t = re.sub(r'\b[Aa]zazel\b', 'Azazél', t)
    t = re.sub(r'\b[Aa]meri\b', 'Améri', t)
    t = re.sub(r'\b[Oo]pera\b', 'Ópera', t)
    t = re.sub(r'\b[Ss]uplex\b', 'Supléx', t)
    return t



_TIMBRE_REFS_CACHE = {}

def get_timbre_cache():
    global _TIMBRE_REFS_CACHE
    if not _TIMBRE_REFS_CACHE:
        try:
            import soundfile as sf
            import numpy as np
            from scipy import signal
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            ref_dir = os.path.join(base_dir, "assets", "previews", "timbre_samples")
            mapping = {
                "iruma": os.path.join(ref_dir, "amostra_01_suzuki_iruma.mp3"),
                "sullivan": os.path.join(ref_dir, "amostra_02_sullivan.mp3"),
                "asmodeus": os.path.join(ref_dir, "amostra_03_asmodeus.mp3"),
                "clara": os.path.join(ref_dir, "amostra_04_clara.mp3"),
                "narrador": os.path.join(ref_dir, "amostra_05_narrador.mp3"),
                "figurante": os.path.join(base_dir, "scratch", "test_first_scenes", "test_2_Figurante.mp3")
            }
            for k, ref_p in mapping.items():
                if os.path.exists(ref_p):
                    d, sr = sf.read(ref_p)
                    if len(d.shape) > 1:
                        d = d.mean(axis=1)
                    freqs, psd = signal.welch(d, sr, nperseg=4096)
                    _TIMBRE_REFS_CACHE[k] = (freqs, psd, sr)
        except Exception as e:
            print(f"[TIMBRE CACHE WARNING] {e}")
    return _TIMBRE_REFS_CACHE


def apply_acoustic_timbre_match(in_wav: str, out_wav: str, ref_key: str):
    cache = get_timbre_cache()
    if ref_key not in cache:
        shutil.copyfile(in_wav, out_wav)
        return
    try:
        import soundfile as sf
        import numpy as np
        from scipy import signal
        freqs_ref, psd_ref, _ = cache[ref_key]
        data, sr = sf.read(in_wav)
        if len(data.shape) > 1:
            data = data.mean(axis=1)
        if len(data) < 1024:
            shutil.copyfile(in_wav, out_wav)
            return
        nperseg = min(4096, len(data))
        freqs_src, psd_src = signal.welch(data, sr, nperseg=nperseg)
        psd_ref_interp = np.interp(freqs_src, freqs_ref, psd_ref)
        gain = np.sqrt((psd_ref_interp + 1e-9) / (psd_src + 1e-9))
        gain = np.clip(gain, 0.15, 6.0)
        gain_smooth = signal.medfilt(gain, kernel_size=15)
        fir = signal.firwin2(513, freqs_src / (sr / 2), gain_smooth)
        filtered = signal.convolve(data, fir, mode="same")
        filtered = filtered / (np.max(np.abs(filtered)) + 1e-6) * 0.95
        sf.write(out_wav, filtered, sr)
    except Exception as e:
        shutil.copyfile(in_wav, out_wav)


def _cleanup_files(*paths: str):
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass


def _build_loudnorm_filter(in_source: str, base_af: str) -> str:
    """
    Measures EBU R128 loudness in pass 1 and returns a two-pass linear loudnorm
    filter targeting -16 LUFS and -1.8 dBTP (leaving MP3 codec headroom < -1.5 dBTP),
    falling back safely to single-pass loudnorm when measurement is non-finite.
    """
    measure_af = f"{base_af},loudnorm=I=-16:TP=-1.8:LRA=9:print_format=json"
    try:
        probe = subprocess.run(
            [FFMPEG, "-y", "-i", in_source, "-af", measure_af, "-f", "null", "-"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", probe.stderr or "", flags=re.DOTALL)
        if matches:
            stats = json.loads(matches[-1])
            vals = (
                stats.get("input_i"),
                stats.get("input_tp"),
                stats.get("input_lra"),
                stats.get("input_thresh"),
                stats.get("target_offset"),
            )
            if all(v is not None and str(v).lower() not in ("-inf", "inf", "nan") for v in vals):
                return (
                    f"{base_af},"
                    f"loudnorm=I=-16:TP=-1.8:LRA=9:linear=true:"
                    f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                    f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                    f"offset={stats['target_offset']}"
                )
    except Exception:
        pass
    return f"{base_af},loudnorm=I=-16:TP=-1.8:LRA=9"


def apply_vocal_mastering(raw_path, out_path, is_female=False, eq_freq=None, emotion="neutro", is_narrator=False):
    temp_target = out_path + ".temp.mp3"
    fx_wav = out_path + ".fx.wav"
    body_freq = eq_freq if eq_freq else ("185" if is_female else "125")

    in_source = raw_path
    used_fx = False
    try:
        from core.audio_fx import apply_emotion_fx
        if apply_emotion_fx(
            raw_path,
            fx_wav,
            emotion=emotion,
            is_narrator=is_narrator,
            is_female=is_female,
            eq_freq=eq_freq,
        ):
            in_source = fx_wav
            used_fx = True
    except Exception:
        pass

    try:
        # When Pedalboard FX succeeded, it already applied HPF/EQ/dynamics/reverb;
        # FFmpeg only trims leading silence, applies anti-click fade, and normalizes to -16 LUFS / <= -1.5 dBTP.
        if used_fx:
            base_af = (
                "silenceremove=start_periods=1:start_duration=0.03:start_threshold=-48dB,"
                "afade=t=in:ss=0:d=0.012"
            )
        else:
            base_af = (
                "highpass=f=80,"
                f"equalizer=f={body_freq}:width_type=o:w=1.0:g=1.2,"
                "equalizer=f=430:width_type=o:w=1.1:g=-1.4,"
                "equalizer=f=2900:width_type=o:w=1.0:g=1.2,"
                "equalizer=f=7000:width_type=o:w=1.0:g=-1.5,"
                "silenceremove=start_periods=1:start_duration=0.03:start_threshold=-48dB,"
                "afade=t=in:ss=0:d=0.012"
            )

        af = _build_loudnorm_filter(in_source, base_af)
        cmd = [
            FFMPEG, "-y",
            "-i", in_source,
            "-af", af,
            "-ar", "44100",
            "-ac", "2",
            "-b:a", "192k",
            temp_target
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode == 0 and os.path.exists(temp_target):
            if os.path.exists(out_path):
                os.remove(out_path)
            os.rename(temp_target, out_path)
            if raw_path != out_path:
                _cleanup_files(raw_path)
    finally:
        _cleanup_files(fx_wav, temp_target)


async def synthesize_gemini_tts(spoken_text, voice_name, style_desc, out_path, is_female=False, eq_freq=None, emotion="neutro", is_narrator=False):
    """
    Rotates across the 4 Gemini TTS models (gemini-3.8-flash-lite-tts, gemini-3.8-flash-tts,
    gemini-3.1-flash-tts-preview, gemini-2.5-flash-preview-tts) with explicit language_code='pt-BR'
    and emotional direction.
    """
    global _GEMINI_COOLDOWN_UNTIL
    if time.time() < _GEMINI_COOLDOWN_UNTIL:
        return False

    gclient = get_gemini_client()
    if not gclient:
        return False

    from google.genai import types
    start_model = next(_MODEL_CYCLE)
    start_idx = GEMINI_TTS_MODELS.index(start_model)
    ordered_models = GEMINI_TTS_MODELS[start_idx:] + GEMINI_TTS_MODELS[:start_idx]
    emo_desc = EMOTION_MODIFIERS.get(emotion or "neutro", EMOTION_MODIFIERS["neutro"])["desc"]

    saw_rate_limit = False
    for m in ordered_models:
        raw_wav = out_path + ".gemini.wav"
        try:
            if "3.8" in m:
                prompt_content = spoken_text
            else:
                prompt_content = f"Narre em português do Brasil ({style_desc}, {emo_desc}): {spoken_text}"

            resp = await asyncio.to_thread(
                gclient.models.generate_content,
                model=m,
                contents=prompt_content,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        language_code="pt-BR",
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                        )
                    )
                )
            )
            part = resp.candidates[0].content.parts[0].inline_data
            if part.mime_type and "wav" in part.mime_type.lower():
                with open(raw_wav, "wb") as f:
                    f.write(part.data)
            else:
                with wave.open(raw_wav, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(24000)
                    wf.writeframes(part.data)
            apply_vocal_mastering(
                raw_wav,
                out_path,
                is_female=is_female,
                eq_freq=eq_freq,
                emotion=emotion,
                is_narrator=is_narrator,
            )
            print(f"[GEMINI TTS OK] {m} ({voice_name} | {emotion})")
            return True
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                saw_rate_limit = True
            continue
        finally:
            _cleanup_files(raw_wav)
    if saw_rate_limit:
        _GEMINI_COOLDOWN_UNTIL = time.time() + 45.0
    return False


TTS_PROVIDER_ALIASES = {
    "kokoro": "kokoro", "f5": "f5", "f5_tts": "f5", "f5-tts": "f5",
    "edge": "edge", "edge_tts": "edge", "edge-tts": "edge",
    "cloud": "cloud", "gemini": "cloud", "elevenlabs": "cloud",
}
SUPPORTED_TTS_PROVIDERS = ("kokoro", "f5", "edge", "cloud")


def normalize_tts_provider(provider_name):
    cleaned = str(provider_name or "").strip().lower()
    return TTS_PROVIDER_ALIASES.get(cleaned) if cleaned else None


def _write_silent_audio(out_path, duration_sec=1.2):
    cmd = [FFMPEG, "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t", str(duration_sec), "-b:a", "192k", out_path]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        with wave.open(out_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(b"\x00\x00" * int(24000 * float(duration_sec)))
    return out_path


def _synthesize_kokoro_raw(spoken_text, voice_id, out_wav, is_female=False):
    """Best-effort local Kokoro TTS hook; returns False safely when unavailable."""
    try:
        from kokoro import KPipeline  # type: ignore
        import numpy as np
        import soundfile as sf
        chunks = [audio for _, _, audio in KPipeline(lang_code="p")(spoken_text, voice="pf_dora" if is_female else "pm_alex")]
        if not chunks:
            return False
        sf.write(out_wav, np.concatenate(chunks), 24000)
        return os.path.exists(out_wav) and os.path.getsize(out_wav) > 0
    except Exception:
        return False


class BaseTTSProvider:
    name = "base"

    async def synthesize(self, req: dict) -> bool:
        raise NotImplementedError


class KokoroTTSProvider(BaseTTSProvider):
    name = "kokoro"

    async def synthesize(self, req: dict) -> bool:
        out_path, prof = req["out_path"], req["prof"]
        raw_kokoro = out_path + ".kokoro.wav"
        try:
            ok = await asyncio.to_thread(_synthesize_kokoro_raw, req["spoken_text"], req["voice_id"], raw_kokoro, prof.get("is_female", False))
            if ok and os.path.exists(raw_kokoro):
                apply_vocal_mastering(raw_kokoro, out_path, is_female=prof.get("is_female", False), eq_freq=prof.get("eq_freq"), emotion=req["emotion"], is_narrator=req["is_narrator"])
                return os.path.exists(out_path) and os.path.getsize(out_path) > 0
        except Exception as e:
            print(f"[VOICE_ENGINE WARNING] Kokoro TTS falhou ({e}).")
        finally:
            _cleanup_files(raw_kokoro)
        return False


class F5TTSProvider(BaseTTSProvider):
    name = "f5"

    async def synthesize(self, req: dict) -> bool:
        out_path, char_info, prof = req["out_path"], req["char_info"], req["prof"]
        ref_audio = char_info.get("ref_audio") or prof.get("ref_audio")
        if not ref_audio or not os.path.exists(ref_audio):
            return False
        raw_f5 = out_path + ".f5.wav"
        try:
            from core.f5_tts_engine import synthesize_f5_ptbr
            ok_f5 = await asyncio.to_thread(synthesize_f5_ptbr, req["spoken_text"], ref_audio, raw_f5, char_info.get("ref_text", ""))
            if ok_f5 and os.path.exists(raw_f5):
                apply_vocal_mastering(raw_f5, out_path, is_female=prof.get("is_female", False), eq_freq=prof.get("eq_freq"), emotion=req["emotion"], is_narrator=req["is_narrator"])
                return os.path.exists(out_path) and os.path.getsize(out_path) > 0
        except Exception as e:
            print(f"[VOICE_ENGINE WARNING] F5-TTS falhou ({e}).")
        finally:
            _cleanup_files(raw_f5)
        return False


class CloudTTSProvider(BaseTTSProvider):
    name = "cloud"

    async def synthesize(self, req: dict) -> bool:
        if is_local_only_mode():
            return False
        out_path, char_info, prof = req["out_path"], req["char_info"], req["prof"]
        engine, voice_id, spoken_text = req["engine"], req["voice_id"], req["spoken_text"]
        emotion, is_narrator = req["emotion"], req["is_narrator"]

        if engine == "elevenlabs":
            el_client = get_eleven_client()
            if el_client is None:
                print("[VOICE_ENGINE WARNING] ELEVEN_API_KEY ausente; usando fallback Edge-TTS PT-BR.")
                return False
            settings = char_info.get("settings", {})
            raw_el = out_path + ".el.mp3"
            try:
                audio_gen = el_client.text_to_speech.convert(
                    voice_id=voice_id, text=spoken_text, model_id="eleven_multilingual_v2",
                    voice_settings=VoiceSettings(stability=settings.get("stability", 0.35), similarity_boost=settings.get("similarity_boost", 0.80), style=settings.get("style", 0.40), use_speaker_boost=True),
                )
                with open(raw_el, "wb") as f:
                    for chunk in audio_gen:
                        f.write(chunk)
                apply_vocal_mastering(raw_el, out_path, is_female=prof.get("is_female", False), eq_freq=prof.get("eq_freq"), emotion=emotion, is_narrator=is_narrator)
                return os.path.exists(out_path) and os.path.getsize(out_path) > 0
            except Exception as e:
                print(f"[VOICE_ENGINE WARNING] ElevenLabs falhou ({e}).")
                return False
            finally:
                _cleanup_files(raw_el)

        rvc_target_id = char_info.get("rvc_voice_id") or (voice_id if engine == "voice_studio_rvc" else prof.get("rvc_voice_id"))
        if (engine == "voice_studio_rvc" or VOICE_STUDIO.check_health()) and rvc_target_id:
            rvc_mode = char_info.get("rvc_mode", "direct_1a" if engine == "voice_studio_rvc" else "hybrid_1b")
            if rvc_mode == "direct_1a":
                if await asyncio.to_thread(VOICE_STUDIO.synthesize_direct, spoken_text, rvc_target_id, emotion, out_path):
                    return True
            elif rvc_mode == "hybrid_1b" and prof.get("gemini_voice"):
                guide_mp3 = out_path + ".guide.mp3"
                try:
                    if await synthesize_gemini_tts(spoken_text, prof["gemini_voice"], prof.get("style", "natural em português do Brasil"), guide_mp3, is_female=prof.get("is_female", False), eq_freq=prof.get("eq_freq"), emotion=emotion, is_narrator=is_narrator) and os.path.exists(guide_mp3):
                        if await asyncio.to_thread(VOICE_STUDIO.convert_rvc, guide_mp3, rvc_target_id, out_path):
                            return True
                finally:
                    _cleanup_files(guide_mp3)

        if prof.get("gemini_voice") and (voice_id in VOICE_PROFILES or engine in ("local", "local_profile", "kokoro", "gemini", "voice_studio_rvc", "cloud")):
            if await synthesize_gemini_tts(spoken_text, prof["gemini_voice"], prof.get("style", "natural em português do Brasil"), out_path, is_female=prof.get("is_female", False), eq_freq=prof.get("eq_freq"), emotion=emotion, is_narrator=is_narrator):
                return os.path.exists(out_path) and os.path.getsize(out_path) > 0
        return False


def resolve_edge_voice(prof=None, char_info=None, *, voice_id=None) -> str:
    """Resolve PT-BR Edge-TTS neural voice from profile, character metadata, or voice_id."""
    profile = prof if isinstance(prof, dict) else (VOICE_PROFILES.get(voice_id) if voice_id else None)
    if isinstance(profile, dict):
        base = str(profile.get("base") or "").strip()
        if base:
            return base
    info = char_info if isinstance(char_info, dict) else {}
    explicit = str(info.get("edge_voice") or "").strip()
    if explicit:
        return explicit
    char_vid = info.get("voice_id")
    if char_vid in VOICE_PROFILES and VOICE_PROFILES[char_vid].get("base"):
        return str(VOICE_PROFILES[char_vid]["base"]).strip()
    genero = str(info.get("genero") or "").strip().lower()
    if genero in ("feminino", "female", "f") or (isinstance(profile, dict) and profile.get("is_female")):
        return "pt-BR-FranciscaNeural"
    return "pt-BR-AntonioNeural"


class EdgeTTSProvider(BaseTTSProvider):
    name = "edge"

    async def synthesize(self, req: dict) -> bool:
        if is_local_only_mode():
            return False
        out_path, prof, char_info = req["out_path"], req["prof"], req["char_info"]
        voice = resolve_edge_voice(prof, char_info, voice_id=req.get("voice_id"))
        rate, pitch = adjust_expressive_prosody(req["text"], prof.get("rate", "+4%"), prof.get("pitch", "+0Hz"), emotion=req["emotion"])
        raw_temp, pitched_temp, matched_temp = out_path + ".raw.mp3", out_path + ".pitched.wav", out_path + ".matched.wav"
        for attempt in range(3):
            try:
                await edge_tts.Communicate(text=req["spoken_text"], voice=voice, rate=rate, pitch=pitch).save(raw_temp)
                source_file = raw_temp
                pitch_st = float(prof.get("pitch_semitones", 0.0))
                if abs(pitch_st) >= 0.2 and (shutil.which(FFMPEG) or os.path.exists(FFMPEG)):
                    pitch_scale = 2.0 ** (pitch_st / 12.0)
                    cmd = [FFMPEG, "-y", "-i", raw_temp, "-af", f"asetrate={int(24000 * pitch_scale)},atempo={1.0 / pitch_scale:.4f},aresample=44100", pitched_temp]
                    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if os.path.exists(pitched_temp):
                        source_file = pitched_temp
                if prof.get("timbre_ref"):
                    apply_acoustic_timbre_match(source_file, matched_temp, prof["timbre_ref"])
                    if os.path.exists(matched_temp) and os.path.getsize(matched_temp) > 0:
                        source_file = matched_temp
                apply_vocal_mastering(source_file, out_path, is_female=prof.get("is_female", False), eq_freq=prof.get("eq_freq"), emotion=req["emotion"], is_narrator=req["is_narrator"])
                return os.path.exists(out_path) and os.path.getsize(out_path) > 0
            except Exception as e:
                if attempt == 2:
                    print(f"[VOICE_ENGINE WARNING] Neural TTS falhou ({e})")
                else:
                    await asyncio.sleep(0.4)
            finally:
                _cleanup_files(raw_temp, pitched_temp, matched_temp)
        return False


_TTS_PROVIDER_REGISTRY = {"kokoro": KokoroTTSProvider, "f5": F5TTSProvider, "edge": EdgeTTSProvider, "cloud": CloudTTSProvider}


def create_tts_provider(provider_name=None, *, fallback_to_offline=True, local_only=None) -> BaseTTSProvider:
    """Explicit TTS provider factory supporting kokoro|f5|edge|cloud with safe offline fallback."""
    use_local = is_local_only_mode() if local_only is None else bool(local_only)
    raw = provider_name if provider_name is not None else os.getenv("MANGA_TTS_PROVIDER", "")
    normalized = normalize_tts_provider(raw)
    if use_local:
        if normalized in {"kokoro", "f5"}:
            return _TTS_PROVIDER_REGISTRY[normalized]()
        if not fallback_to_offline:
            raise ValueError(f"Unsupported MANGA_TTS_PROVIDER in local-only mode: {raw!r}")
        return KokoroTTSProvider()
    if normalized in _TTS_PROVIDER_REGISTRY:
        return _TTS_PROVIDER_REGISTRY[normalized]()
    if not fallback_to_offline:
        raise ValueError(f"Unsupported MANGA_TTS_PROVIDER: {raw!r}")
    if str(raw or "").strip():
        print(f"[VOICE_ENGINE WARNING] Provedor TTS desconhecido '{raw}'; usando fallback offline 'edge'.")
    return EdgeTTSProvider()


def build_tts_fallback_chain(provider_name=None, engine_hint=None, *, local_only=None) -> list[BaseTTSProvider]:
    """Resolve ordered provider chain with safe offline fallback to Edge-TTS or local-only chain."""
    use_local = is_local_only_mode() if local_only is None else bool(local_only)
    raw = provider_name if provider_name is not None else os.getenv("MANGA_TTS_PROVIDER", "")
    if use_local:
        normalized = normalize_tts_provider(raw)
        if normalized == "f5" or (not str(raw or "").strip() and normalize_tts_provider(engine_hint) == "f5"):
            return [F5TTSProvider(), KokoroTTSProvider()]
        return [KokoroTTSProvider(), F5TTSProvider()]
    if str(raw or "").strip():
        primary = create_tts_provider(raw, fallback_to_offline=True)
        return [primary] if primary.name == "edge" else [primary, EdgeTTSProvider()]
    if engine_hint == "f5_tts":
        return [F5TTSProvider(), CloudTTSProvider(), EdgeTTSProvider()]
    return [CloudTTSProvider(), EdgeTTSProvider()]


async def synthesize_speech(text, character_name, obra_config, out_path, emotion="neutro", *, local_only=None):
    """Synthesize speech via MANGA_TTS_PROVIDER factory with offline Edge-TTS or local-only silent fallback."""
    char_info = obra_config.get("characters", {}).get(character_name)
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if not char_info:
        char_info = {"engine": "local", "voice_id": "narrador_classico" if "narrad" in character_name.lower() else "figurante_homem"}

    engine, voice_id = char_info.get("engine", "local"), char_info.get("voice_id", "narrador_classico")
    if not "".join(c for c in text if c.isalnum()):
        return _write_silent_audio(out_path, duration_sec=1.2)

    prof = VOICE_PROFILES.get(voice_id) or VOICE_PROFILES["figurante_mulher" if char_info.get("genero") == "feminino" else "figurante_homem"]
    req = {
        "text": text, "spoken_text": normalize_manga_text_for_tts(text), "character_name": character_name,
        "char_info": char_info, "engine": engine, "voice_id": voice_id, "prof": prof,
        "out_path": out_path, "emotion": emotion, "is_narrator": "narrad" in str(character_name or "").strip().lower(),
    }
    for provider in build_tts_fallback_chain(engine_hint=engine, local_only=local_only):
        if await provider.synthesize(req):
            return out_path
    return _write_silent_audio(out_path, duration_sec=1.2)


_WHISPER_MODEL = None
_WHISPER_TRIED = False

def get_faster_whisper():
    global _WHISPER_MODEL, _WHISPER_TRIED
    if not _WHISPER_TRIED:
        _WHISPER_TRIED = True
        try:
            from faster_whisper import WhisperModel
            _WHISPER_MODEL = WhisperModel("base", device="cpu", compute_type="int8")
        except Exception as e:
            print(f"[FASTER-WHISPER] Indisponível ({e}); usando alinhador proporcional.")
            _WHISPER_MODEL = None
    return _WHISPER_MODEL


def extract_word_timestamps(audio_path, reference_text=""):
    has_audio = bool(audio_path and os.path.exists(audio_path))
    if has_audio:
        try:
            from core.subtitle_aligner import align_words
            aligned = align_words(audio_path, reference_text=reference_text, language="pt")
            if aligned:
                return aligned
        except Exception:
            pass

        model = get_faster_whisper()
        if model is not None:
            try:
                segments, _ = model.transcribe(audio_path, language="pt", word_timestamps=True)
                words = []
                for seg in segments:
                    for w in (seg.words or []):
                        tok = w.word.strip()
                        if tok:
                            words.append({"word": tok, "start": round(float(w.start), 2), "end": round(float(w.end), 2)})
                if words:
                    return words
            except Exception:
                pass

        proc = subprocess.run([FFMPEG, "-i", audio_path, "-f", "null", "-"], stderr=subprocess.PIPE, text=True)
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", proc.stderr)
        dur = (float(m.group(1)) * 3600 + float(m.group(2)) * 60 + float(m.group(3))) if m else 2.5
    else:
        dur = max(1.4, min(12.0, len(reference_text.strip()) * 0.068))

    tokens = [t for t in reference_text.strip().split() if t]
    if not tokens:
        return []
    try:
        from core.subtitle_aligner import spoken_word_weight
        weights = [spoken_word_weight(t) for t in tokens]
    except Exception:
        weights = [max(1.5, float(len(t))) for t in tokens]
    total_w = max(1.0, sum(weights))
    cursor = 0.05
    usable = max(0.4, dur - 0.10)
    out = []
    for t, w in zip(tokens, weights):
        wd = usable * (w / total_w)
        out.append({"word": t, "start": round(cursor, 3), "end": round(cursor + wd, 3)})
        cursor += wd
    return out


def align_existing_chapter_audio(slug="mairimashita-iruma-kun", cap="cap_001"):
    base_dir = r"E:\IdeaForge\projects\manga-narrator"
    cap_dir = os.path.join(base_dir, "mangas", slug, cap)
    script_path = os.path.join(cap_dir, "02_script_analysis.json")
    audio_dir = os.path.join(cap_dir, "03_audio_tracks")
    if not os.path.exists(script_path):
        return {"status": "error", "detail": "Roteiro não encontrado"}
    from run_gemini_vision import upgrade_legacy_script_json
    data = upgrade_legacy_script_json(script_path)
    scenes = data.get("scenes", [])
    aligned = 0
    for idx, sc in enumerate(scenes):
        afile = sc.get("audio_file")
        if not afile or not os.path.exists(afile):
            matches = sorted(glob.glob(os.path.join(audio_dir, f"scene_{idx+1:03d}_*.mp3")))
            if matches:
                afile = matches[0]
                sc["audio_file"] = afile
        sc["words"] = extract_word_timestamps(afile, sc.get("text", ""))
        if sc["words"]:
            aligned += 1
    with open(script_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return {"status": "ok", "chapter": cap, "aligned_tracks": aligned, "total_scenes": len(scenes)}
