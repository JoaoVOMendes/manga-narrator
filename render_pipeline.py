import os
import json
import asyncio
import sys
import hashlib
import glob

BASE_DIR = "E:/IdeaForge/projects/manga-narrator"
sys.path.append(BASE_DIR)

from core.voice_engine import synthesize_speech, extract_word_timestamps
from core.video_composer import render_manga_video
from run_gemini_vision import upgrade_legacy_script_json

PROGRESS_FILE = os.path.join(BASE_DIR, "progress.json")


def update_progress(step, percent, detail=""):
    try:
        with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
            json.dump({"step": step, "percent": percent, "detail": detail}, f)
    except Exception as e:
        print(f"Error updating progress: {e}")


async def render_chapter_pipeline(
    slug="mairimashita-iruma-kun",
    cap="cap_001",
    format_type="youtube",
    use_cleaned_pages=False,
    kinetic_subs=True,
    bgm_ducking=True,
    use_enhanced_pages=False,
    colorize_hero_panels=False,
    motion_25d=True,
    max_pages=None,
    output_filename=None,
):
    cap_dir = os.path.join(BASE_DIR, "mangas", slug, cap)
    obra_config_path = os.path.join(BASE_DIR, "mangas", slug, "obra_characters.json")
    script_path = os.path.join(cap_dir, "02_script_analysis.json")
    audio_dir = os.path.join(cap_dir, "03_audio_tracks")
    out_dir = os.path.join(cap_dir, "04_output")

    os.makedirs(audio_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    if output_filename:
        final_mp4 = os.path.join(out_dir, output_filename)
    elif format_type == "tiktok":
        final_mp4 = os.path.join(out_dir, "video_tiktok_vertical.mp4")
    else:
        final_mp4 = os.path.join(out_dir, "video_perfeito_sincronizado_1080p.mp4")

    update_progress("Iniciando Renderização v2.0...", 5, f"Carregando roteiro e vozes 100% PT-BR para {format_type.upper()}")

    if os.path.exists(obra_config_path):
        with open(obra_config_path, "r", encoding="utf-8") as f:
            obra_config = json.load(f)
    else:
        obra_config = {"characters": {}}

    if not os.path.exists(script_path):
        update_progress("Erro: Roteiro não encontrado", 100, "Execute a Etapa 1 primeiro.")
        return

    script_data = upgrade_legacy_script_json(script_path)

    all_scenes = script_data.get("scenes", [])
    if not all_scenes:
        update_progress("Nenhuma cena no roteiro", 100, "O roteiro está vazio.")
        return

    if max_pages and int(max_pages) > 0:
        allowed_pages = []
        for sc in all_scenes:
            p = sc.get("page_image", "")
            if p and p not in allowed_pages:
                allowed_pages.append(p)
                if len(allowed_pages) >= int(max_pages):
                    break
        allowed_set = set(allowed_pages)
        scenes = [sc for sc in all_scenes if sc.get("page_image") in allowed_set]
    else:
        scenes = all_scenes

    # Parallel Audio Generation rotating across the 4 Gemini TTS models (Semaphore(4) = 1 per model)
    total_scenes = len(scenes)
    sem = asyncio.Semaphore(4)
    completed_count = 0
    active_audio_files = set()

    # Minimum valid modification time (broadcast mastering fix today)
    MIN_VALID_MTIME = 1794255000.0

    async def process_scene_audio(idx, sc):
        nonlocal completed_count
        char = sc.get("character", "Narrador")
        text = sc.get("text", "").strip()
        emotion = sc.get("emotion", "neutro")
        char_cfg = obra_config.get("characters", {}).get(char, {})
        voice_id = char_cfg.get("voice_id", "default")

        # Distinct signature tying scene to exact character, voice_id, emotion and text
        sig_input = f"v10_timbre_cloned|{char}|{voice_id}|{emotion}|{text}"
        sig = hashlib.md5(sig_input.encode("utf-8")).hexdigest()[:10]
        safe_char = "".join(c for c in char if c.isalnum() or c in (' ', '_')).replace(' ', '_')
        audio_file = os.path.join(audio_dir, f"scene_{idx+1:03d}_{safe_char}_{sig}.mp3")

        # Verify existing track: MUST match character name, signature, and be freshly mastered
        existing_af = sc.get("audio_file")
        is_valid = False
        if existing_af and os.path.exists(existing_af) and os.path.getsize(existing_af) >= 1000:
            base = os.path.basename(existing_af)
            if safe_char.lower() in base.lower() and sig in base and os.path.getmtime(existing_af) >= MIN_VALID_MTIME:
                audio_file = existing_af
                is_valid = True
            elif os.path.basename(existing_af).startswith(f"scene_{idx+1:03d}_"):
                try:
                    os.remove(existing_af)
                except Exception:
                    pass

        if not is_valid and os.path.exists(audio_file) and os.path.getsize(audio_file) >= 1000:
            if os.path.getmtime(audio_file) >= MIN_VALID_MTIME:
                is_valid = True

        sc["audio_file"] = audio_file
        active_audio_files.add(os.path.normcase(os.path.abspath(audio_file)))

        async with sem:
            if not is_valid:
                await synthesize_speech(text, char, obra_config, audio_file, emotion=emotion)
                sc["words"] = extract_word_timestamps(audio_file, text) if kinetic_subs else []
            elif kinetic_subs and not sc.get("words"):
                sc["words"] = extract_word_timestamps(audio_file, text)

            completed_count += 1
            if completed_count % 4 == 0 or completed_count == total_scenes:
                pct = int(10 + (completed_count / total_scenes) * 48)
                update_progress(f"Dublando / Sincronizando ({completed_count}/{total_scenes})", pct, f"{char}: {text[:40]}...")

    await asyncio.gather(*(process_scene_audio(i, s) for i, s in enumerate(scenes)))

    if not max_pages:
        for old_mp3 in glob.glob(os.path.join(audio_dir, "*.mp3")):
            if os.path.normcase(os.path.abspath(old_mp3)) not in active_audio_files:
                try:
                    os.remove(old_mp3)
                except Exception:
                    pass

    with open(script_path, "w", encoding="utf-8") as f:
        json.dump(script_data, f, indent=2, ensure_ascii=False)

    render_scenes = []
    target_raw_pages = []
    seen_pages = set()
    for sc in scenes:
        sc_copy = dict(sc)
        if not os.path.isabs(sc_copy["page_image"]):
            sc_copy["page_image"] = os.path.normpath(os.path.join(BASE_DIR, sc_copy["page_image"]))
        render_scenes.append(sc_copy)
        p_norm = os.path.normcase(sc_copy["page_image"])
        if p_norm not in seen_pages:
            seen_pages.add(p_norm)
            target_raw_pages.append(sc_copy["page_image"])

    if use_cleaned_pages and target_raw_pages:
        from core.balloon_cleaner import clean_single_page
        from core.koharu_client import shutdown_koharu
        try:
            for idx_p, raw_p in enumerate(target_raw_pages, 1):
                cleaned_p = raw_p.replace("01_raw_pages", "01b_cleaned_pages")
                if not os.path.exists(cleaned_p) and os.path.exists(raw_p):
                    update_progress(f"Limpando balões LaMa ({idx_p}/{len(target_raw_pages)})", 58, os.path.basename(raw_p))
                    clean_single_page(raw_p, cleaned_p)
        finally:
            shutdown_koharu()

    if use_enhanced_pages and target_raw_pages:
        from core.image_enhancer import upscale_manga_image
        for idx_p, raw_p in enumerate(target_raw_pages, 1):
            cleaned_p = raw_p.replace("01_raw_pages", "01b_cleaned_pages")
            src_p = cleaned_p if (use_cleaned_pages and os.path.exists(cleaned_p)) else raw_p
            enh_dir = os.path.dirname(raw_p).replace("01_raw_pages", "01c_enhanced_pages")
            enh_p = os.path.join(enh_dir, os.path.splitext(os.path.basename(raw_p))[0] + ".png")
            if not os.path.exists(enh_p) and os.path.exists(src_p):
                update_progress(f"Restaurando HD MangaJaNai 2x ({idx_p}/{len(target_raw_pages)})", 59, os.path.basename(raw_p))
                upscale_manga_image(src_p, enh_p)

    active_modules = []
    if use_enhanced_pages:
        active_modules.append("MangaJaNai 2x HD")
    if motion_25d:
        active_modules.append("2.5D Parallax")
    if kinetic_subs:
        active_modules.append("Legendas Cinéticas + .ASS")
    if bgm_ducking:
        active_modules.append("BGM -14 LUFS")
    active_modules.append("Colorização Hero" if colorize_hero_panels else "100% P&B")
    active_modules.append("Balões Limpos LaMa" if use_cleaned_pages else "Balões Intactos")
    modules_summary = " • ".join(active_modules)

    def on_render_progress(current, total):
        pct = int(60 + (current / total) * 35)
        update_progress(f"Compondo Vídeo v2.0 ({current}/{total})", pct, modules_summary)

    update_progress("Compondo Vídeo v2.0...", 60, f"Gerando {os.path.basename(final_mp4)} ({modules_summary})")
    render_manga_video(
        render_scenes,
        final_mp4,
        format_type=format_type,
        progress_callback=on_render_progress,
        use_cleaned_pages=use_cleaned_pages,
        use_enhanced_pages=use_enhanced_pages,
        colorize_hero_panels=colorize_hero_panels,
        motion_25d=motion_25d,
        kinetic_subs=kinetic_subs,
        bgm_ducking=bgm_ducking,
        custom_page_panels=script_data.get("custom_page_panels", {})
    )

    update_progress(f"Renderização {format_type.upper()} Concluída!", 100, f"Salvo em: {os.path.basename(final_mp4)}")


def _parse_bool(val, default=False):
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on", "sim"):
        return True
    if s in ("0", "false", "no", "off", "nao", "não"):
        return False
    return default


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Manga Narrator Render Pipeline (Fases 1-5)")
    parser.add_argument("positional", nargs="*", help="Legacy positional args: slug cap format_type [use_cleaned] [kinetic_subs] [bgm_ducking] [use_enhanced] [colorize_hero] [motion_25d] [max_pages]")
    parser.add_argument("--slug", default=None)
    parser.add_argument("--cap", default=None)
    parser.add_argument("--format-type", "--format", dest="format_type", default=None)
    parser.add_argument("--use-cleaned", dest="use_cleaned", default=None)
    parser.add_argument("--kinetic-subs", dest="kinetic_subs", default=None)
    parser.add_argument("--bgm-ducking", dest="bgm_ducking", default=None)
    parser.add_argument("--use-enhanced", dest="use_enhanced", default=None)
    parser.add_argument("--colorize-hero", dest="colorize_hero", default=None)
    parser.add_argument("--motion-25d", dest="motion_25d", default=None)
    parser.add_argument("--max-pages", dest="max_pages", type=int, default=None)
    parser.add_argument("--output-filename", dest="output_filename", default=None)

    args = parser.parse_args()
    pos = args.positional

    slug = args.slug or (pos[0] if len(pos) > 0 else "mairimashita-iruma-kun")
    cap = args.cap or (pos[1] if len(pos) > 1 else "cap_001")
    ftype = args.format_type or (pos[2] if len(pos) > 2 else "youtube")

    use_clean = _parse_bool(args.use_cleaned if args.use_cleaned is not None else (pos[3] if len(pos) > 3 else None), default=False)
    kin_subs = _parse_bool(args.kinetic_subs if args.kinetic_subs is not None else (pos[4] if len(pos) > 4 else None), default=True)
    bgm_duck = _parse_bool(args.bgm_ducking if args.bgm_ducking is not None else (pos[5] if len(pos) > 5 else None), default=True)
    use_enh = _parse_bool(args.use_enhanced if args.use_enhanced is not None else (pos[6] if len(pos) > 6 else None), default=False)
    col_hero = _parse_bool(args.colorize_hero if args.colorize_hero is not None else (pos[7] if len(pos) > 7 else None), default=False)
    mot_25d = _parse_bool(args.motion_25d if args.motion_25d is not None else (pos[8] if len(pos) > 8 else None), default=True)
    max_p = args.max_pages if args.max_pages is not None else (int(pos[9]) if len(pos) > 9 else None)

    asyncio.run(
        render_chapter_pipeline(
            slug=slug,
            cap=cap,
            format_type=ftype,
            use_cleaned_pages=use_clean,
            kinetic_subs=kin_subs,
            bgm_ducking=bgm_duck,
            use_enhanced_pages=use_enh,
            colorize_hero_panels=col_hero,
            motion_25d=mot_25d,
            max_pages=max_p,
            output_filename=args.output_filename,
        )
    )
