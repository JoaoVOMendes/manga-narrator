import os
import json
import glob
import time
import sys
import cv2
import easyocr

BASE_DIR = "E:/IdeaForge/projects/manga-narrator"
sys.path.append(BASE_DIR)

from core.panel_detector import detect_panels_autonomous

PROGRESS_FILE = os.path.join(BASE_DIR, "progress.json")

def update_progress(step, percent, detail=""):
    try:
        with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
            json.dump({"step": step, "percent": percent, "detail": detail}, f)
    except Exception as e:
        print(f"Error progress: {e}")

def point_in_box(px, py, box):
    # box: [y1, x1, y2, x2]
    return box[1] <= px <= box[3] and box[0] <= py <= box[2]

def clean_ocr_text(lines):
    # Filter short noise and join
    clean = []
    for l in lines:
        t = l.strip()
        if len(t) >= 2 and not t.startswith('#') and not t.startswith('_'):
            clean.append(t)
    return " ".join(clean)

def analyze_chapter_pages(slug="mairimashita-iruma-kun", cap="cap_001"):
    cap_dir = os.path.join(BASE_DIR, "mangas", slug, cap)
    raw_dir = os.path.join(cap_dir, "01_raw_pages")
    script_out = os.path.join(cap_dir, "02_script_analysis.json")
    golden_ref = os.path.join(cap_dir, "golden_scenes.json")

    # If this chapter already has an approved golden script/storyboard, preserve it!
    if os.path.exists(golden_ref):
        update_progress("Carregando Roteiro Aprovado...", 20, "Preservando falas reais e cortes aprovados")
        time.sleep(0.5)
        with open(golden_ref, "r", encoding="utf-8") as f:
            golden_data = json.load(f)
        with open(script_out, "w", encoding="utf-8") as f:
            json.dump(golden_data, f, indent=2, ensure_ascii=False)
        update_progress("Roteiro Aprovado Restaurado com Sucesso!", 100, f"{len(golden_data.get('scenes', []))} cenas prontas na Aba 2")
        return

    update_progress("Iniciando Motor de OCR e Leitura...", 5, "Carregando EasyOCR (pt/en)")
    reader = easyocr.Reader(['pt', 'en'], gpu=False)

    pages = sorted(glob.glob(f"{raw_dir}/*.[jp][pn][g]*"))
    total_pages = len(pages)

    if total_pages == 0:
        update_progress("Nenhuma página encontrada", 100, "Adicione imagens em 01_raw_pages")
        return

    all_scenes = []

    for idx, ppath in enumerate(pages):
        pname = os.path.basename(ppath)
        pct = int(10 + (idx / total_pages) * 80)
        update_progress(f"Extraindo Balões da Página {idx+1}/{total_pages}", pct, f"Lendo texto de {pname}")

        img = cv2.imread(ppath)
        if img is None:
            continue
        h, w = img.shape[:2]

        # 1. Detect panels
        try:
            panels = detect_panels_autonomous(ppath)
        except Exception:
            panels = []

        if not panels:
            panels = [{'x1': 0, 'y1': 0, 'x2': w, 'y2': h}]

        # 2. Run OCR on page
        try:
            ocr_results = reader.readtext(img)
        except Exception:
            ocr_results = []

        # Map each OCR detected text to its enclosing panel
        # ocr_item: [ [[x1,y1],[x2,y1],[x2,y2],[x1,y2]], text, confidence ]
        panel_texts = {p_i: [] for p_i in range(len(panels))}

        for ocr_item in ocr_results:
            bbox, text, conf = ocr_item
            if conf < 0.25:
                continue
            
            # Center of text box
            cx = int(sum(pt[0] for pt in bbox) / 4)
            cy = int(sum(pt[1] for pt in bbox) / 4)

            for p_i, p in enumerate(panels):
                box = [p['y1'], p['x1'], p['y2'], p['x2']]
                if point_in_box(cx, cy, box):
                    panel_texts[p_i].append(text)
                    break

        for p_i, p in enumerate(panels):
            extracted = clean_ocr_text(panel_texts[p_i])
            
            # Default dialogue if panel has no text (sound effect or visual action)
            if not extracted or len(extracted) < 3:
                char = "Narrador"
                dialogue = f"[Cena na página {pname}]"
            else:
                char = "Suzuki Iruma" if ("iruma" in extracted.lower() or p_i > 0) else "Narrador"
                dialogue = extracted

            all_scenes.append({
                "page_image": f"mangas/{slug}/{cap}/01_raw_pages/{pname}",
                "character": char,
                "text": dialogue,
                "panel_box": [p['y1'], p['x1'], p['y2'], p['x2']]
            })

    update_progress("Salvando Roteiro 02_script_analysis.json...", 95, f"{len(all_scenes)} cenas com textos reais!")

    with open(script_out, "w", encoding="utf-8") as f:
        json.dump({"chapter_title": cap, "scenes": all_scenes}, f, indent=2, ensure_ascii=False)

    update_progress("Mapeamento e OCR Concluídos!", 100, f"{len(all_scenes)} cenas prontas para edição e dublagem na Aba 2")

if __name__ == '__main__':
    slug = sys.argv[1] if len(sys.argv) > 1 else "mairimashita-iruma-kun"
    cap = sys.argv[2] if len(sys.argv) > 2 else "cap_001"
    analyze_chapter_pages(slug, cap)
