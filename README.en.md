# Manga Narrator — English Overview

Autonomous manga narration pipeline combining panel/text layout ingestion (`.mokuro` or ONNX/OCR), multi-voice TTS synthesis, forced word alignment (`.ass`), and 2.5D video composition (`mangas/<slug>/cap_XXX/`).

## Architecture Overview

```text
01_raw_pages / *.mokuro ─▶ core/panel_detector.py ─▶ core/subtitle_aligner.py
                                   │                          │
                                   ▼                          ▼
                         core/orchestrator.py ──────▶ core/voice_engine.py
                                   │
                                   ▼
                         core/video_composer.py ─▶ 04_output/*.mp4 + subtitles.ass
```

- **`core/panel_detector.py`**: Parses and exports `.mokuro` JSON layouts (`parse_mokuro_document`, `export_mokuro_document`) with RTL manga reading order and ONNX/Koharu panel detection.
- **`core/subtitle_aligner.py`**: Decouples `.mokuro` blocks into narration groups (`mokuro_to_narration_groups`), aligns word timestamps via `faster-whisper` (or proportional fallback), and exports `subtitles.ass` (`export_ass_subtitles`).
- **`core/voice_engine.py`**: Multi-provider TTS router (`create_tts_provider`, `build_tts_fallback_chain`, `synthesize_speech`) with emotion modifiers and vocal mastering.
- **`core/orchestrator.py`**: End-to-end chapter runner (`process_chapter`, `process_mokuro_local`) reading `obra_characters.json` and producing `02_script_analysis.json`, `03_audio_tracks/`, and subtitles.
- **`core/video_composer.py`**: Proportional 1080p video composition with audio/subtitle synchronization.

## Decoupled `.mokuro` Pipeline Sample

Run the `.mokuro` pipeline offline without OCR or cloud keys:

```python
import asyncio
from core.orchestrator import process_mokuro_local
from core.panel_detector import parse_mokuro_document
from core.subtitle_aligner import export_ass_subtitles, mokuro_to_narration_groups

doc = parse_mokuro_document("mangas/demo/cap_001/chapter.mokuro", sort_rtl=True)
groups = mokuro_to_narration_groups(doc, default_character="Narrador")
export_ass_subtitles(groups, "mangas/demo/cap_001/subtitles.ass")

result = asyncio.run(
    process_mokuro_local(doc, "mangas/demo/cap_001", local_only=True)
)
print(result["scene_count"], result["ass_path"])
```

## Zero-Key Local Mode (`MANGA_LOCAL_ONLY=1`)

Set `MANGA_LOCAL_ONLY=1` (`1`, `true`, `yes`, or `on`) to disable all cloud clients (`ELEVEN_API_KEY`, `GEMINI_API_KEY`) and run deterministically offline:

```bash
MANGA_LOCAL_ONLY=1 python -m pytest -q
```

In local-only mode, `process_chapter` automatically picks up `*.mokuro` files in the chapter directory and writes silent-safe WAV tracks when local neural models are unavailable.

## `MANGA_TTS_PROVIDER` Options

`create_tts_provider()` and `build_tts_fallback_chain()` support four provider keys via `MANGA_TTS_PROVIDER`:

| Value | Provider Class | Mode | Fallback Behavior |
| --- | --- | --- | --- |
| `kokoro` | `KokoroTTSProvider` | Local neural | Falls back to `f5` (local-only) or `edge` |
| `f5` | `F5TTSProvider` | Local voice cloning | Falls back to `kokoro` (local-only) or `edge` |
| `edge` | `EdgeTTSProvider` | Free Edge-TTS (`pt-BR`) | Default fallback when unset/unknown |
| `cloud` | `CloudTTSProvider` | ElevenLabs / Gemini / RVC | Disabled under `MANGA_LOCAL_ONLY=1` |

## Docker Quickstart

Build and start the containerized service (exposes `8000` with `ffmpeg` and `libsndfile1` preinstalled; defaults to `MANGA_TTS_PROVIDER=edge`):

```bash
docker build -t manga-narrator .
docker run --rm -p 8000:8000 -e MANGA_LOCAL_ONLY=1 -e MANGA_TTS_PROVIDER=kokoro manga-narrator
```

## BYOK vs Cloud Comparison

| Capability | Local / Zero-Key (`MANGA_LOCAL_ONLY=1`) | BYOK (Bring Your Own Key) | Managed Cloud Hybrid |
| --- | --- | --- | --- |
| API Keys Required | None | `GEMINI_API_KEY` / `ELEVEN_API_KEY` | Merchant cloud + RVC server |
| TTS Engines | `kokoro`, `f5` (plus deterministic WAV fallback) | `edge`, Gemini TTS pool, ElevenLabs | `CloudTTSProvider` + Voice Studio RVC |
| Layout Ingestion | Pre-parsed `.mokuro` / local ONNX | `.mokuro` + local OCR / Gemini Vision | Full automated OCR + script analysis |
| Network Dependency | Zero (`100%` offline) | Outbound TTS/LLM API calls | Outbound API + local RVC endpoint |
| Per-Chapter API Cost | `$0.00` | Pay-per-token / character to provider | Provider quota + GPU hosting |
