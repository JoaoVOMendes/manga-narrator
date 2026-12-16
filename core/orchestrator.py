import os
import json
import asyncio
import sys
from pathlib import Path
from typing import Any, Mapping

# Ensure core modules importable
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.append(_PROJECT_ROOT)

from core.subtitle_aligner import export_ass_subtitles, mokuro_to_narration_groups
from core.voice_engine import is_local_only_mode, synthesize_speech


def _build_scenes_from_mokuro(
    mokuro_source: str | Path | Mapping[str, Any],
    *,
    default_character: str = "Narrador",
    sort_rtl: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups = mokuro_to_narration_groups(
        mokuro_source,
        default_character=default_character,
        sort_rtl=sort_rtl,
    )
    scenes: list[dict[str, Any]] = []
    for grp in groups:
        timings = grp.get("_dlg_timings") or []
        dlg = timings[0] if timings else {}
        scenes.append({
            "page_index": grp["page_index"],
            "block_index": grp["block_index"],
            "img_path": grp["img_path"],
            "bbox": list(grp["bbox"]),
            "character": str(dlg.get("character") or default_character),
            "text": grp["text"],
            "words": list(dlg.get("words") or []),
        })
    return groups, scenes


async def process_mokuro_local(
    mokuro_source: str | Path | Mapping[str, Any],
    output_dir: str | Path,
    *,
    obra_config: Mapping[str, Any] | None = None,
    default_character: str = "Narrador",
    sort_rtl: bool = True,
    local_only: bool | None = None,
) -> dict[str, Any]:
    """Run deterministic 100% local narration pipeline from a .mokuro layout without cloud keys."""
    use_local = True if local_only is None else bool(local_only)
    out_root = Path(output_dir)
    audio_dir = out_root / "03_audio_tracks"
    out_root.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    groups, scenes = _build_scenes_from_mokuro(
        mokuro_source,
        default_character=default_character,
        sort_rtl=sort_rtl,
    )
    cfg = dict(obra_config or {})
    audio_files: list[str] = []
    for idx, scene in enumerate(scenes, start=1):
        safe_char = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in scene["character"]).strip("_") or "Narrador"
        out_audio = audio_dir / f"scene_{idx:03d}_{safe_char}.wav"
        scene["audio_file"] = str(out_audio)
        if not out_audio.exists() or out_audio.stat().st_size == 0:
            await synthesize_speech(scene["text"], scene["character"], cfg, str(out_audio), local_only=use_local)
        audio_files.append(str(out_audio))

    script_path = out_root / "02_script_analysis.json"
    script_payload = {"mode": "mokuro_local", "local_only": use_local, "scenes": scenes}
    script_path.write_text(json.dumps(script_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    ass_path = out_root / "subtitles.ass"
    export_ass_subtitles(groups, str(ass_path))

    return {
        "mode": "mokuro_local",
        "local_only": use_local,
        "scene_count": len(scenes),
        "audio_files": audio_files,
        "script_path": str(script_path),
        "ass_path": str(ass_path),
        "scenes": scenes,
    }


async def process_chapter(manga_slug, cap_name):
    base_dir = f"{_PROJECT_ROOT}/mangas/{manga_slug}"
    cap_dir = f"{base_dir}/{cap_name}"

    obra_config_path = f"{base_dir}/obra_characters.json"
    if not os.path.exists(obra_config_path):
        print(f"Error: {obra_config_path} not found!")
        return None

    with open(obra_config_path, 'r', encoding='utf-8') as f:
        obra_config = json.load(f)

    if is_local_only_mode():
        mokuro_candidates = sorted(Path(cap_dir).glob("*.mokuro"))
        if mokuro_candidates:
            return await process_mokuro_local(mokuro_candidates[0], cap_dir, obra_config=obra_config, local_only=True)

    # 2. Load Chapter Script (Detected dialogues and panels)
    script_path = f"{cap_dir}/02_script_analysis.json"
    if not os.path.exists(script_path):
        from prepare_cap1_script import create_cap1_script
        create_cap1_script()

    with open(script_path, 'r', encoding='utf-8') as f:
        chapter_script = json.load(f)

    # 3. Audio generation according to rules in obra_characters.json
    audio_dir = f"{cap_dir}/03_audio_tracks"
    os.makedirs(audio_dir, exist_ok=True)

    print(f"\n>>> [Pipeline] Processing Audio for {manga_slug} - {cap_name} <<<")
    for idx, scene in enumerate(chapter_script['scenes']):
        char_name = scene['character']
        text = scene['text']
        out_audio = f"{audio_dir}/scene_{idx+1:03d}_{char_name.replace(' ', '_')}.mp3"
        scene['audio_file'] = out_audio

        if not os.path.exists(out_audio) or os.path.getsize(out_audio) < 1000:
            print(f"[{idx+1}/{len(chapter_script['scenes'])}] Generating ({char_name}): '{text[:30]}...'")
            await synthesize_speech(text, char_name, obra_config, out_audio)
        else:
            print(f"[{idx+1}/{len(chapter_script['scenes'])}] Reusing existing: {char_name}")

    with open(script_path, 'w', encoding='utf-8') as f:
        json.dump(chapter_script, f, indent=2, ensure_ascii=False)

    # 4. Video Rendering (YouTube Horizontal 1080p)
    out_dir = f"{cap_dir}/04_output"
    os.makedirs(out_dir, exist_ok=True)

    from core.video_composer import render_manga_video
    video_horizontal = f"{out_dir}/video_horizontal_1080p.mp4"
    render_manga_video(chapter_script["scenes"], video_horizontal, format_type="youtube")

    print(f"\n=======================================================")
    print(f"CAPÍTULO CONCLUÍDO COM SUCESSO!")
    print(f"Local do Vídeo: {video_horizontal}")
    print(f"=======================================================")
    return {"video": video_horizontal, "script_path": script_path}


if __name__ == '__main__':
    asyncio.run(process_chapter("mairimashita-iruma-kun", "cap_001"))
