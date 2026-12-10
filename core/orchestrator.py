import os
import json
import asyncio
import sys

# Ensure core modules importable
sys.path.append('E:/IdeaForge/projects/manga-narrator')
from core.voice_engine import synthesize_speech
from core.video_composer import compose_clean_manga_video

async def process_chapter(manga_slug, cap_name):
    base_dir = f"E:/IdeaForge/projects/manga-narrator/mangas/{manga_slug}"
    cap_dir = f"{base_dir}/{cap_name}"
    
    # 1. Load Obra Characters Master Form
    obra_config_path = f"{base_dir}/obra_characters.json"
    if not os.path.exists(obra_config_path):
        print(f"Error: {obra_config_path} not found!")
        return

    with open(obra_config_path, 'r', encoding='utf-8') as f:
        obra_config = json.load(f)

    # 2. Load Chapter Script (Detected dialogues and panels)
    script_path = f"{cap_dir}/02_script_analysis.json"
    if not os.path.exists(script_path):
        # We prepare chapter 1 script directly from our previous detection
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
    
    video_horizontal = f"{out_dir}/video_horizontal_1080p.mp4"
    compose_clean_manga_video(script_path, video_horizontal, width=1920, height=1080)

    print(f"\n=======================================================")
    print(f"CAPÍTULO CONCLUÍDO COM SUCESSO!")
    print(f"Local do Vídeo: {video_horizontal}")
    print(f"=======================================================")

if __name__ == '__main__':
    # Test on cap_001
    asyncio.run(process_chapter("mairimashita-iruma-kun", "cap_001"))
