import os
import json
import glob
import time
import sys
import asyncio
import itertools
import cv2
from PIL import Image
import math
from google import genai
from google.genai import types

BASE_DIR = "E:/IdeaForge/projects/manga-narrator"
sys.path.insert(0, BASE_DIR)

from core.panel_detector import detect_panels_yolo, detect_panels_yolo_with_text, sort_manga_reading_order, sort_bubbles_inside_panel_rtl

PROGRESS_FILE = os.path.join(BASE_DIR, "progress.json")
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")

client = genai.Client(api_key=GEMINI_KEY)

FAST_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash"
]
_VISION_CYCLE = itertools.cycle(FAST_MODELS)

VALID_EMOTIONS = {"neutro", "grito", "sussurro", "panico", "comico", "solene", "pensamento"}
VALID_CAMERAS = {"ken_burns_default", "zoom_in_fast", "shake_impact", "pan_up"}
VALID_SFX = {"none", "impact_boom", "whoosh_fast", "crowd_murmur", "magic_chime"}
VALID_BGM = {"slice_of_life", "epic_battle", "comedy_quirky", "tension_dark"}


def upgrade_legacy_script_json(script_path):
    if not os.path.exists(script_path):
        return {"chapter_title": "cap_001", "scenes": []}
    with open(script_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    changed = False
    for sc in data.get("scenes", []):
        for k, dval in [
            ("emotion", "neutro"),
            ("camera_motion", "ken_burns_default"),
            ("sfx_cue", "none"),
            ("bgm_mood", "slice_of_life"),
            ("is_hero_panel", False),
            ("words", [])
        ]:
            if k not in sc:
                sc[k] = dval
                changed = True
    if changed:
        with open(script_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    return data


def update_progress(step, percent, detail=""):
    try:
        with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
            json.dump({"step": step, "percent": percent, "detail": detail}, f)
    except Exception as e:
        print(f"Error progress: {e}")


def annotate_page_with_yolo_panels(ppath, yolo_panels, text_boxes=None):
    """
    Draws numbered green borders ('QUADRO 1', 'QUADRO 2', ...) on a copy of the manga page
    and numbers the speech bubbles ('B1', 'B2', ...) inside each panel in strict Japanese
    Manga order (Top-to-Bottom, Right-to-Left) using Recursive XY-Cut!
    """
    img_bgr = cv2.imread(ppath)
    if img_bgr is None:
        return Image.open(ppath)
    vis = img_bgr.copy()

    # 1. Group and sort text_boxes inside each panel in strict Right-to-Left, Top-to-Bottom order
    if text_boxes:
        panel_tboxes = {i: [] for i in range(len(yolo_panels))}
        for tb in text_boxes:
            ty1, tx1, ty2, tx2 = tb[:4]
            tcy, tcx = (ty1 + ty2) / 2.0, (tx1 + tx2) / 2.0
            if yolo_panels:
                best_pi = min(
                    range(len(yolo_panels)),
                    key=lambda pi: max(0, yolo_panels[pi][0] - tcy, tcy - yolo_panels[pi][2]) ** 2
                    + max(0, yolo_panels[pi][1] - tcx, tcx - yolo_panels[pi][3]) ** 2
                )
                panel_tboxes[best_pi].append([ty1, tx1, ty2, tx2])

        for pi, tlist in panel_tboxes.items():
            ordered_tb = sort_bubbles_inside_panel_rtl(tlist)
            for b_idx, (ty1, tx1, ty2, tx2) in enumerate(ordered_tb):
                cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (255, 110, 0), 2)
                blabel = f"B{b_idx+1}"
                by_top = max(0, ty1 - 20)
                bx_left = max(0, tx2 - 36)
                cv2.rectangle(vis, (bx_left, by_top), (min(vis.shape[1], bx_left + 36), by_top + 20), (220, 90, 0), -1)
                cv2.putText(vis, blabel, (bx_left + 3, by_top + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

    # 2. Draw green panel borders and QUADRO labels
    for idx, (y1, x1, y2, x2) in enumerate(yolo_panels):
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 4)
        label = f"QUADRO {idx+1}"
        cv2.rectangle(vis, (x1, y1), (min(x2, x1 + 170), min(y2, y1 + 38)), (0, 180, 0), -1)
        cv2.putText(vis, label, (x1 + 8, y1 + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def sort_panel_bubbles_rtl(bubbles):
    """
    Sorts bubbles inside the same panel in strict Japanese Manga reading order:
    Right-to-Left columns FIRST, then Top-to-Bottom inside the same column.
    Uses the real balloon box ('_box' in page pixels) when available.
    """
    if len(bubbles) <= 1:
        return bubbles
    indexed_boxes = []
    for idx, b in enumerate(bubbles):
        if b.get("_box"):
            y1, x1, y2, x2 = b["_box"]
        else:
            xp = float(b.get("x_pct", 50))
            yp = float(b.get("y_pct", 50))
            y1, x1, y2, x2 = yp - 6.0, xp - 3.0, yp + 6.0, xp + 3.0
        indexed_boxes.append([y1, x1, y2, x2, idx])
    ordered_boxes = sort_bubbles_inside_panel_rtl(indexed_boxes)
    return [bubbles[b[4]] for b in ordered_boxes]


def _parse_box_2d(sc, page_w, page_h):
    """Converts Gemini box_2d [ymin, xmin, ymax, xmax] (0-1000) into page pixels. Returns None if invalid."""
    box = sc.get("box_2d")
    try:
        y1, x1, y2, x2 = [float(v) for v in box[:4]]
    except Exception:
        return None
    if not (0 <= y1 < y2 <= 1000 and 0 <= x1 < x2 <= 1000):
        return None
    return [y1 * page_h / 1000.0, x1 * page_w / 1000.0, y2 * page_h / 1000.0, x2 * page_w / 1000.0]


def _panel_for_point(cy, cx, yolo_panels):
    """Returns the 1-based index of the smallest YOLO panel containing (cy, cx), or None."""
    best, best_area = None, None
    for i, (py1, px1, py2, px2) in enumerate(yolo_panels):
        if py1 <= cy <= py2 and px1 <= cx <= px2:
            area = (py2 - py1) * (px2 - px1)
            if best_area is None or area < best_area:
                best, best_area = i + 1, area
    return best


async def process_single_page(ppath, slug, cap, sem, total_pages, finished_tracker):
    pname = os.path.basename(ppath)

    async with sem:
        yolo_panels, text_boxes = detect_panels_yolo_with_text(ppath)
        num_panels = len(yolo_panels)
        annotated_pil = annotate_page_with_yolo_panels(ppath, yolo_panels, text_boxes)
        page_w, page_h = annotated_pil.size

        obra_path = os.path.join(BASE_DIR, "mangas", slug, "obra_characters.json")
        known_chars = ["Narrador", "Suzuki Iruma", "Sullivan", "Asmodeus Alice", "Clara Valac", "Figurante"]
        if os.path.exists(obra_path):
            try:
                with open(obra_path, "r", encoding="utf-8") as f:
                    cdata = json.load(f)
                    chars = list(cdata.get("characters", {}).keys())
                    if chars:
                        known_chars = [c for c in chars if c]
            except Exception:
                pass
        chars_list_str = ", ".join(f"'{c}'" for c in known_chars)

        speaker_hints_block = ""
        try:
            smap_path = os.path.join(BASE_DIR, "mangas", slug, cap, "01e_speaker_map.json")
            if os.path.exists(smap_path):
                from core.speaker_tracker import format_speaker_hints_for_page
                with open(smap_path, "r", encoding="utf-8") as sf:
                    smap = json.load(sf)
                speaker_hints_block = format_speaker_hints_for_page(smap, pname)
        except Exception:
            speaker_hints_block = ""

        prompt = (
            "Você é um diretor profissional de dublagem de mangás japoneses.\n"
            f"Esta página já foi dividida em {num_panels} quadros numerados em verde de QUADRO 1 até QUADRO {num_panels} na ordem de leitura oriental.\n"
            "Alguns balões foram destacados em azul (B1, B2...), mas a detecção azul é INCOMPLETA: transcreva TODOS os balões e caixas de texto, inclusive os não destacados.\n"
            "REGRAS OBRIGATÓRIAS:\n"
            "1. Retorne UMA entrada por balão/caixa. NUNCA junte dois balões diferentes na mesma entrada.\n"
            "2. Ignore onomatopeias japonesas desenhadas, créditos de scan e notas do tradutor (N/T).\n"
            "3. Caixas retangulares sem rabicho de fala pertencem SEMPRE ao 'Narrador'.\n"
            f"4. Identifique com precisão quem fala cada balão pelo rabicho. Elenco conhecido desta obra: ({chars_list_str}). Se for outro personagem, use o nome exato dele ou 'Figurante'.\n"
            f"{speaker_hints_block}\n"
            "Para cada balão/caixa de texto individual, retorne:\n"
            "- 'box_2d': caixa delimitadora do balão [ymin, xmin, ymax, xmax] normalizada de 0 a 1000\n"
            f"- 'panel_number': número inteiro do quadro verde que contém o balão (1 a {num_panels})\n"
            "- 'character': nome exato do personagem\n"
            "- 'text': texto daquele balão/caixa em português natural (junte hifenizações de quebra de linha: 'PRI-MEIRO' -> 'PRIMEIRO')\n"
            "- 'emotion': direção vocal ('neutro', 'grito', 'sussurro', 'panico', 'comico', 'solene')\n"
            "- 'camera_motion': movimento de câmera ('ken_burns_default', 'zoom_in_fast', 'shake_impact', 'pan_up')\n"
            "- 'sfx_cue': efeito sonoro ('none', 'impact_boom', 'whoosh_fast', 'crowd_murmur', 'magic_chime')\n"
            "- 'bgm_mood': clima musical ('slice_of_life', 'epic_battle', 'comedy_quirky', 'tension_dark')\n"
            "- 'is_hero_panel': booleano (true apenas para quadros splash épicos de impacto máximo, caso contrário false).\n\n"
            "Responda estritamente em JSON válido:\n"
            "{\"scenes\": [{\"box_2d\": [120, 700, 260, 820], \"panel_number\": 1, \"character\": \"...\", \"text\": \"...\", \"emotion\": \"neutro\", \"camera_motion\": \"ken_burns_default\", \"sfx_cue\": \"none\", \"bgm_mood\": \"slice_of_life\", \"is_hero_panel\": false}]}"
        )

        scenes = []
        start_m = next(_VISION_CYCLE)
        start_i = FAST_MODELS.index(start_m)
        ordered_models = FAST_MODELS[start_i:] + FAST_MODELS[:start_i]

        for round_idx in range(2):
            for model_name in ordered_models:
                try:
                    res = await client.aio.models.generate_content(
                        model=model_name,
                        contents=[annotated_pil, prompt],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json"
                        )
                    )
                    data = json.loads(res.text)
                    page_scenes = data.get("scenes", [])
                    last_pnum = 1

                    # Group by panel_number first
                    by_panel = {p_i: [] for p_i in range(1, num_panels + 1)}
                    for sc in page_scenes:
                        raw_text = sc.get("text", "").strip()
                        if raw_text.upper() in ["N/A", "NA", "[N/A]", "NONE", ""] or not any(c.isalnum() for c in raw_text):
                            continue

                        pnum = sc.get("panel_number", last_pnum)
                        try:
                            pnum = int(pnum)
                        except Exception:
                            pnum = last_pnum
                        pnum = max(1, min(num_panels, pnum))
                        # Real balloon box wins over Gemini's panel guess: assign to the YOLO panel containing its center
                        bbox_px = _parse_box_2d(sc, page_w, page_h)
                        if bbox_px:
                            geo_pnum = _panel_for_point((bbox_px[0] + bbox_px[2]) / 2.0, (bbox_px[1] + bbox_px[3]) / 2.0, yolo_panels)
                            if geo_pnum:
                                pnum = geo_pnum
                        last_pnum = pnum

                        cname = sc.get("character", "Narrador").strip()
                        if "asmodeus" in cname.lower():
                            cname = "Asmodeus Alice"
                        elif "iruma" in cname.lower() and "pai" not in cname.lower() and "mãe" not in cname.lower() and "mae" not in cname.lower():
                            cname = "Suzuki Iruma"
                        elif cname in ["Figurantes", "Crowd", "Alunos", "Apresentador", "Jornal Escolar", "Nenhum"]:
                            cname = "Figurante"

                        emotion = str(sc.get("emotion", "neutro")).lower()
                        if emotion not in VALID_EMOTIONS:
                            emotion = "neutro"
                        camera_motion = str(sc.get("camera_motion", "ken_burns_default")).lower()
                        if camera_motion not in VALID_CAMERAS:
                            camera_motion = "ken_burns_default"
                        sfx_cue = str(sc.get("sfx_cue", "none")).lower()
                        if sfx_cue not in VALID_SFX:
                            sfx_cue = "none"
                        bgm_mood = str(sc.get("bgm_mood", "slice_of_life")).lower()
                        if bgm_mood not in VALID_BGM:
                            bgm_mood = "slice_of_life"
                        is_hero_panel = bool(sc.get("is_hero_panel", False))

                        by_panel[pnum].append({
                            "character": cname,
                            "text": raw_text,
                            "_box": bbox_px,
                            "x_pct": sc.get("x_pct", 50),
                            "y_pct": sc.get("y_pct", 50),
                            "emotion": emotion,
                            "camera_motion": camera_motion,
                            "sfx_cue": sfx_cue,
                            "bgm_mood": bgm_mood,
                            "is_hero_panel": is_hero_panel
                        })

                    # Sort bubbles inside each panel Right-to-Left, Top-to-Bottom, then merge same-speaker consecutive bubbles
                    for pnum in range(1, num_panels + 1):
                        panel_bubbles = sort_panel_bubbles_rtl(by_panel[pnum])
                        panel_box = list(yolo_panels[pnum - 1])
                        for b in panel_bubbles:
                            cname = b["character"]
                            raw_text = b["text"]
                            if scenes and scenes[-1]["panel_box"] == panel_box and scenes[-1]["character"] == cname:
                                scenes[-1]["text"] = scenes[-1]["text"].rstrip() + " " + raw_text.lstrip()
                            else:
                                scenes.append({
                                    "page_image": f"mangas/{slug}/{cap}/01_raw_pages/{pname}",
                                    "character": cname,
                                    "text": raw_text,
                                    "panel_box": panel_box,
                                    "emotion": b["emotion"],
                                    "camera_motion": b["camera_motion"],
                                    "sfx_cue": b["sfx_cue"],
                                    "bgm_mood": b["bgm_mood"],
                                    "is_hero_panel": b["is_hero_panel"],
                                    "words": []
                                })
                    if scenes:
                        break
                except Exception as e:
                    print(f"[{pname}] {model_name} err: {e}")
                    await asyncio.sleep(2.5)
            if scenes:
                break
            await asyncio.sleep(5.0)

        finished_tracker[0] += 1
        pct = int(10 + (finished_tracker[0] / total_pages) * 85)
        update_progress(f"Análise YOLO26n + Gemini ({finished_tracker[0]}/{total_pages})", pct, f"Página concluída: {pname}")
        return scenes


def assign_smart_default_profile(char_name):
    cl = char_name.lower()
    if "narrad" in cl:
        return "narrador_classico"
    if "iruma" in cl and "pai" not in cl and "mãe" not in cl:
        return "iruma_jovem"
    if "sullivan" in cl:
        return "demonio_sullivan"
    if "asmodeus" in cl or "alice" in cl:
        return "jovem_energico"
    if "clara" in cl:
        return "garota_alegre"
    if "ameri" in cl:
        return "garota_nobre"
    if "kalego" in cl or "professor" in cl:
        return "professor_severo"
    if "pai" in cl:
        return "pai_comico"
    if "mãe" in cl or "mae" in cl:
        return "mae_madura"
    if any(w in cl for w in ["garota", "menina", "aluna", "mulher"]):
        return "figurante_mulher"
    return "figurante_homem"


async def analyze_all_pages_fast(slug="mairimashita-iruma-kun", cap="cap_001", auto_render_format=None):
    cap_dir = os.path.join(BASE_DIR, "mangas", slug, cap)
    raw_dir = os.path.join(cap_dir, "01_raw_pages")
    script_out = os.path.join(cap_dir, "02_script_analysis.json")
    golden_ref = os.path.join(cap_dir, "golden_scenes.json")

    pages = sorted(glob.glob(f"{raw_dir}/*.[jp][pn][g]*"))
    total_pages = len(pages)

    if total_pages == 0:
        update_progress("Nenhuma página encontrada", 100, "Adicione imagens em 01_raw_pages")
        return

    update_progress("Iniciando Detecção YOLO26n + Roteiro IA...", 5, f"Processando {total_pages} páginas em paralelo")

    sem = asyncio.Semaphore(6)
    finished_tracker = [0]

    tasks = [process_single_page(p, slug, cap, sem, total_pages, finished_tracker) for p in pages]
    results = await asyncio.gather(*tasks)

    all_scenes = []
    for r in results:
        all_scenes.extend(r)

    obra_path = os.path.join(BASE_DIR, "mangas", slug, "obra_characters.json")
    if os.path.exists(obra_path):
        with open(obra_path, "r", encoding="utf-8") as f:
            obra_data = json.load(f)
    else:
        obra_data = {"obra": slug, "characters": {}}

    existing_chars = obra_data.setdefault("characters", {})
    new_chars_added = 0

    for sc in all_scenes:
        c = sc.get("character")
        if c and c not in existing_chars and c != "None":
            prof_id = assign_smart_default_profile(c)
            existing_chars[c] = {
                "descricao": f"Personagem detectado automaticamente: {c}",
                "engine": "local",
                "voice_id": prof_id,
                "voice_label": prof_id,
                "settings": {}
            }
            new_chars_added += 1

    if new_chars_added > 0:
        with open(obra_path, "w", encoding="utf-8") as f:
            json.dump(obra_data, f, indent=2, ensure_ascii=False)

    final_payload = {"chapter_title": cap, "scenes": all_scenes}
    with open(script_out, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2, ensure_ascii=False)

    with open(golden_ref, "w", encoding="utf-8") as f:
        json.dump(all_scenes, f, indent=2, ensure_ascii=False)

    if auto_render_format:
        from render_pipeline import render_chapter_pipeline
        await render_chapter_pipeline(slug, cap, auto_render_format)
    else:
        update_progress("Análise Concluída com Sucesso!", 100, f"{len(all_scenes)} cenas prontas na Aba 2!")


if __name__ == "__main__":
    slug = sys.argv[1] if len(sys.argv) > 1 else "mairimashita-iruma-kun"
    cap = sys.argv[2] if len(sys.argv) > 2 else "cap_001"
    auto_fmt = sys.argv[3] if len(sys.argv) > 3 else None
    asyncio.run(analyze_all_pages_fast(slug, cap, auto_fmt))
