import os
import json
import shutil
import asyncio
import subprocess
from typing import List
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, Request, HTTPException, Body
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = "E:/IdeaForge/projects/manga-narrator"
MANGAS_DIR = os.path.join(BASE_DIR, "mangas")

from run_gemini_vision import upgrade_legacy_script_json
from core.voice_engine import VOICE_STUDIO, align_existing_chapter_audio
from core.balloon_cleaner import clean_chapter_balloons
from core.koharu_client import shutdown_koharu


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        yield
    finally:
        shutdown_koharu()


app = FastAPI(title="Manga Narrator Control Center v2.0", lifespan=lifespan)

PROGRESS_FILE = "E:/IdeaForge/projects/manga-narrator/progress.json"

@app.get("/api/progress")
async def get_progress():
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"step": "Aguardando", "percent": 0, "detail": ""}

app.mount("/static_mangas", StaticFiles(directory=MANGAS_DIR), name="static_mangas")
os.makedirs(os.path.join(BASE_DIR, "assets", "previews"), exist_ok=True)
app.mount("/static_previews", StaticFiles(directory=os.path.join(BASE_DIR, "assets", "previews")), name="static_previews")

HTML_CONTROL_CENTER = """
<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Manga Narrator v2.0 | Control Center</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg: #090b10;
            --surface: #111520;
            --surface-card: #171c2b;
            --surface-hover: #1e2438;
            --border: #232a3e;
            --accent: #6366f1;
            --accent-glow: rgba(99, 102, 241, 0.25);
            --text-main: #f8fafc;
            --text-muted: #a8b6ca;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background-color: var(--bg);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
        }

        /* SIDEBAR DE OBRAS & CAPÍTULOS */
        aside {
            width: 340px;
            background: var(--surface);
            border-right: 1px solid var(--border);
            padding: 24px 20px;
            display: flex;
            flex-direction: column;
            gap: 20px;
        }
        .brand {
            font-size: 18px;
            font-weight: 800;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }
        .brand span {
            background: linear-gradient(135deg, #6366f1, #10b981);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .vs-badge {
            font-size: 10px;
            padding: 3px 8px;
            border-radius: 999px;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            border: 1px solid var(--border);
        }
        .section-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
        }
        .section-title {
            font-size: 11px;
            font-weight: 700;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .select-input {
            width: 100%;
            background: var(--bg);
            border: 1px solid var(--border);
            color: var(--text-main);
            padding: 10px 12px;
            border-radius: 8px;
            font-weight: 600;
            font-size: 13px;
        }
        .chapter-list {
            display: flex;
            flex-direction: column;
            gap: 6px;
            overflow-y: auto;
            max-height: 280px;
        }
        .chapter-card {
            background: var(--surface-card);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 10px 14px;
            cursor: pointer;
            transition: all 0.2s;
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 13px;
            font-weight: 600;
        }
        .chapter-card:hover, .chapter-card.active {
            background: var(--accent);
            border-color: var(--accent);
            box-shadow: 0 0 15px var(--accent-glow);
        }
        .btn-sm-action {
            background: transparent;
            border: 1px dashed var(--border);
            color: var(--text-muted);
            padding: 8px 12px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 12px;
            font-weight: 600;
            width: 100%;
            transition: all 0.2s;
        }
        .btn-sm-action:hover {
            border-color: var(--accent);
            color: var(--text-main);
        }

        /* PATH INSPECTOR */
        .path-box {
            background: var(--bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 10px 12px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: var(--text-muted);
            word-break: break-all;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .path-box a {
            color: var(--accent);
            text-decoration: none;
            font-weight: 700;
            margin-left: 8px;
            cursor: pointer;
        }

        /* MAIN CONTENT AREA */
        main {
            flex: 1;
            padding: 32px 40px;
            overflow-y: auto;
            max-width: 1500px;
        }

        /* PROGRESS MONITOR */
        .progress-container {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 16px 20px;
            margin-bottom: 24px;
            display: none;
        }
        .progress-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
            font-size: 13px;
        }
        .progress-track {
            width: 100%;
            height: 10px;
            background: var(--surface-card);
            border-radius: 6px;
            overflow: hidden;
            border: 1px solid var(--border);
        }
        .progress-fill {
            height: 100%;
            width: 0%;
            background: linear-gradient(90deg, #6366f1, #10b981);
            border-radius: 6px;
            transition: width 0.3s ease;
        }
        .progress-subtext {
            font-size: 11px;
            font-family: 'JetBrains Mono', monospace;
            color: var(--text-muted);
            margin-top: 6px;
        }

        /* TABS */
        .tab-bar {
            display: flex;
            gap: 12px;
            margin-bottom: 24px;
            border-bottom: 1px solid var(--border);
            padding-bottom: 12px;
        }
        .tab-btn {
            background: transparent;
            border: none;
            color: var(--text-muted);
            font-size: 14px;
            font-weight: 700;
            padding: 8px 16px;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.2s;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .tab-btn.active {
            background: var(--surface-card);
            color: var(--text-main);
            border: 1px solid var(--border);
        }

        .tab-content { display: none; }
        .tab-content.active { display: block; }

        .card {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 24px;
        }
        .card h2 {
            font-size: 18px;
            margin-bottom: 16px;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        /* GRID DE PÁGINAS */
        .pages-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
            gap: 16px;
            margin-top: 16px;
        }
        .page-card {
            background: var(--surface-card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 10px;
            position: relative;
        }
        .page-card img {
            width: 100%;
            aspect-ratio: 1/1.5;
            object-fit: cover;
            border-radius: 6px;
            display: block;
            margin-bottom: 8px;
        }
        .page-card-actions {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .btn-icon-danger {
            background: rgba(239, 68, 68, 0.15);
            color: var(--danger);
            border: 1px solid rgba(239, 68, 68, 0.3);
            border-radius: 6px;
            padding: 4px 8px;
            cursor: pointer;
            font-size: 11px;
            font-weight: 700;
        }

        /* SCENES TABLE */
        .scene-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
        }
        .scene-table th {
            text-align: left;
            padding: 10px 10px;
            border-bottom: 1px solid var(--border);
            color: var(--text-muted);
            font-size: 11px;
            text-transform: uppercase;
        }
        .scene-table td {
            padding: 10px 10px;
            border-bottom: 1px solid var(--border);
        }
        .scene-table tr:hover {
            background: var(--surface-hover);
        }
        .input-inline {
            background: var(--bg);
            border: 1px solid var(--border);
            color: var(--text-main);
            padding: 6px 8px;
            border-radius: 6px;
            font-size: 12px;
            width: 100%;
            user-select: text !important;
            -webkit-user-select: text !important;
            cursor: text;
        }

        /* BUTTONS */
        .btn-action {
            background: var(--accent);
            color: #fff;
            border: none;
            padding: 11px 18px;
            border-radius: 10px;
            font-weight: 700;
            font-size: 13px;
            cursor: pointer;
            box-shadow: 0 4px 15px var(--accent-glow);
            transition: all 0.2s;
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }
        .btn-action:hover { opacity: 0.9; transform: translateY(-1px); }
        .btn-secondary {
            background: var(--surface-card);
            border: 1px solid var(--border);
            color: var(--text-main);
            padding: 10px 16px;
            border-radius: 10px;
            font-weight: 600;
            font-size: 13px;
            cursor: pointer;
        }
        .btn-secondary:hover { background: var(--surface-hover); }

        .btn-tiktok {
            background: linear-gradient(135deg, #00f2fe, #4facfe);
            color: #000;
            font-weight: 800;
        }
        .btn-youtube {
            background: linear-gradient(135deg, #ff0000, #c4302b);
            color: #fff;
            font-weight: 800;
        }

        /* DUAL PLAYERS GRID */
        .players-grid {
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 24px;
        }
        .video-box {
            width: 100%;
            border-radius: 12px;
            background: #000;
            border: 1px solid var(--border);
            display: block;
        }
        .pipeline-panel {
            background: var(--surface-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px;
            margin-bottom: 20px;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }
        .pipeline-status-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding-bottom: 12px;
            border-bottom: 1px solid var(--border);
            font-size: 12px;
        }
        .render-options-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 12px;
        }
        .render-toggle-item {
            display: flex;
            align-items: flex-start;
            gap: 10px;
            padding: 10px 12px;
            background: var(--bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            cursor: pointer;
            font-size: 13px;
            font-weight: 600;
            color: var(--text-main);
            transition: border-color 0.15s ease;
        }
        .render-toggle-item:hover {
            border-color: var(--accent);
        }
        .render-toggle-item input[type="checkbox"] {
            margin-top: 3px;
            accent-color: var(--accent);
            width: 16px;
            height: 16px;
            flex-shrink: 0;
        }
        .render-toggle-sub {
            display: block;
            font-size: 11px;
            font-weight: 500;
            color: var(--text-muted);
            margin-top: 2px;
        }
        .opt-in-group {
            background: rgba(245, 158, 11, 0.06);
            border: 1px solid rgba(245, 158, 11, 0.35);
            border-radius: 10px;
            padding: 12px;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        .opt-in-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            font-size: 12px;
            font-weight: 700;
            color: #fbbf24;
        }
        .fase1-toolbar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            background: var(--surface-card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 16px;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
            border: 1px solid var(--border);
            background: var(--bg);
            color: var(--text-muted);
        }
        .status-pill.ok {
            color: #34d399;
            border-color: rgba(16, 185, 129, 0.45);
            background: rgba(16, 185, 129, 0.12);
        }

        /* SCRIPT APPROVAL HUMAN-IN-THE-LOOP */
        .active-mode {
            background: var(--accent) !important;
            color: #fff !important;
            border-color: var(--accent) !important;
        }
        .approval-nav-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: var(--surface-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 12px 16px;
            margin-bottom: 20px;
            flex-wrap: wrap;
            gap: 12px;
        }
        .approval-split-layout {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
            align-items: start;
        }
        .page-viewer-pane {
            background: var(--surface-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px;
            position: sticky;
            top: 20px;
            max-height: calc(100vh - 120px);
            overflow-y: auto;
        }
        .page-canvas-wrapper {
            position: relative;
            width: 100%;
            margin-top: 12px;
            line-height: 0;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        }
        .panel-svg-box {
            fill: rgba(16, 185, 129, 0.12);
            stroke: #10b981;
            stroke-width: 4;
            pointer-events: all;
            cursor: pointer;
            transition: fill 0.15s ease, stroke 0.15s ease;
        }
        .panel-svg-box:hover, .panel-svg-box.highlighted {
            fill: rgba(99, 102, 241, 0.28);
            stroke: #818cf8;
            stroke-width: 5;
            filter: drop-shadow(0 0 10px rgba(99, 102, 241, 0.7));
        }
        .panel-svg-box.selected-active {
            fill: rgba(56, 189, 248, 0.24);
            stroke: #38bdf8;
            stroke-width: 5;
            stroke-dasharray: 8 4;
            cursor: move;
            filter: drop-shadow(0 0 14px rgba(56, 189, 248, 0.85));
        }
        .panel-resize-handle {
            fill: #ffffff;
            stroke: #0284c7;
            stroke-width: 3;
            pointer-events: all;
            transition: transform 0.1s ease, fill 0.1s ease;
        }
        .panel-resize-handle:hover {
            fill: #38bdf8;
            transform: scale(1.25);
        }
        .panel-edge-handle {
            fill: transparent;
            stroke: transparent;
            pointer-events: all;
        }
        .panel-edge-handle:hover {
            stroke: rgba(56, 189, 248, 0.85);
            stroke-width: 6;
        }
        .panel-control-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 8px 12px;
            margin-top: 10px;
            margin-bottom: 8px;
            font-size: 12px;
        }
        .btn-nudge {
            background: #1e293b;
            color: #cbd5e1;
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 3px 8px;
            font-size: 11px;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .btn-nudge:hover {
            background: var(--accent);
            color: #ffffff;
            border-color: var(--accent);
        }
        .panel-svg-label {
            fill: #ffffff;
            font-size: 20px;
            font-weight: 800;
            font-family: 'JetBrains Mono', monospace;
            pointer-events: none;
            letter-spacing: 0.5px;
        }
        .scenes-inspector-pane {
            display: flex;
            flex-direction: column;
            gap: 14px;
            max-height: calc(100vh - 120px);
            overflow-y: auto;
            padding-right: 6px;
        }
        .scene-review-card {
            background: var(--surface-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 14px 16px;
            transition: all 0.2s ease;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        .scene-review-card:hover, .scene-review-card.card-highlighted {
            border-color: var(--accent);
            box-shadow: 0 4px 20px rgba(99, 102, 241, 0.2);
            background: var(--surface-hover);
        }
        .scene-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 12px;
        }
        .badge-panel {
            background: rgba(16, 185, 129, 0.15);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.35);
            padding: 2px 8px;
            border-radius: 6px;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            font-size: 11px;
        }
        .badge-counter {
            background: rgba(99, 102, 241, 0.15);
            color: #818cf8;
            border: 1px solid rgba(99, 102, 241, 0.35);
            padding: 6px 14px;
            border-radius: 20px;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            font-size: 12px;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }
        .badge-voice-pill {
            font-size: 11px;
            color: var(--text-muted);
            font-family: 'JetBrains Mono', monospace;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--border);
            padding: 2px 8px;
            border-radius: 6px;
        }
        .drag-handle {
            cursor: grab;
            font-size: 16px;
            color: var(--text-muted);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            padding: 2px 4px;
            border-radius: 4px;
            user-select: none;
            transition: all 0.15s ease;
        }
        .drag-handle:hover, .drag-handle:active {
            color: var(--accent);
            background: rgba(99, 102, 241, 0.15);
            cursor: grabbing;
        }
        .btn-icon-move {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid var(--border);
            color: var(--text-muted);
            border-radius: 4px;
            padding: 2px 6px;
            font-size: 10px;
            cursor: pointer;
            line-height: 1;
            transition: all 0.15s ease;
        }
        .btn-icon-move:hover:not(:disabled) {
            background: var(--surface-hover);
            color: #fff;
            border-color: var(--accent);
        }
        .scene-review-card.dragging {
            opacity: 0.45;
            border: 2px dashed var(--accent) !important;
            transform: scale(0.99);
        }
        .scene-review-card.drag-over {
            border-color: #10b981 !important;
            box-shadow: 0 0 12px rgba(16, 185, 129, 0.4) !important;
            background: rgba(16, 185, 129, 0.08) !important;
        }
    </style>
</head>
<body>
    <!-- SIDEBAR -->
    <aside>
        <div class="brand">
            <span>⚡ MANGA NARRATOR v2.0</span>
            <div id="voiceStudioBadge" class="vs-badge" style="color: var(--text-muted);">RVC: ...</div>
        </div>

        <div>
            <div class="section-header">
                <span class="section-title">Obra Selecionada</span>
                <button class="btn-icon-danger" style="padding: 2px 6px;" onclick="deleteCurrentManga()">Excluir</button>
            </div>
            <select class="select-input" id="mangaSelect" onchange="switchManga(this.value)">
                <!-- Manga options -->
            </select>
            <button class="btn-sm-action" style="margin-top: 8px;" onclick="promptNewManga()">+ Nova Obra (Mangá / HQ)</button>
        </div>

        <div style="flex: 1; display: flex; flex-direction: column;">
            <div class="section-header">
                <span class="section-title">Capítulos</span>
                <span id="chapterCount" style="color: var(--accent); font-weight: 700; font-size: 12px;">0</span>
            </div>
            <div class="chapter-list" id="chapterList">
                <!-- Chapters items -->
            </div>
            <button class="btn-sm-action" style="margin-top: 10px;" onclick="promptNewChapter()">+ Novo Capítulo</button>
        </div>

        <div style="border-top: 1px solid var(--border); padding-top: 16px;">
            <div class="section-title" style="margin-bottom: 6px;">Caminho Real no Disco (E:)</div>
            <div class="path-box">
                <span id="diskPathText">E:/IdeaForge/projects/manga-narrator/...</span>
                <a onclick="openFolderInExplorer()" title="Abrir no Windows Explorer">Abrir ↗</a>
            </div>
        </div>
    </aside>

    <!-- MAIN DASHBOARD -->
    <main>
        <!-- PROGRESS MONITOR BAR -->
        <div class="progress-container" id="globalProgressBox">
            <div class="progress-header">
                <span style="font-weight: 700; display: flex; align-items: center; gap: 8px;">
                    <span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #10b981; animation: pulse 1.5s infinite;"></span>
                    <span id="progressTitle">Processando etapa...</span>
                </span>
                <span id="progressPercent" style="font-weight: 800; font-family: 'JetBrains Mono'; color: #10b981;">0%</span>
            </div>
            <div class="progress-track">
                <div class="progress-fill" id="progressBar"></div>
            </div>
            <div class="progress-subtext" id="progressDetail">Aguardando início...</div>
        </div>

        <div class="tab-bar">
            <button class="tab-btn active" id="tabbtn_pages" onclick="switchTab('pages')">📁 1. Gerenciar Páginas</button>
            <button class="tab-btn" id="tabbtn_script" onclick="switchTab('script')">📜 2. Roteiro & Direção IA</button>
            <button class="tab-btn" id="tabbtn_cast" onclick="switchTab('cast')">🎭 3. Elenco de Vozes & RVC</button>
            <button class="tab-btn" id="tabbtn_render" onclick="switchTab('render')">🎬 4. Renderizar (YouTube / TikTok)</button>
        </div>

        <!-- ABA 1: GERENCIAR PÁGINAS -->
        <div class="tab-content active" id="tab_pages">
            <div class="card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 12px;">
                    <div>
                        <h2>Páginas Brutas (<span id="pagesBadge">0</span>)</h2>
                        <p style="font-size: 13px; color: var(--text-muted);">Adicione, visualize ou remova páginas do capítulo atual em <code id="rawPathBadge">01_raw_pages/</code></p>
                    </div>
                    <div style="display: flex; gap: 10px; align-items: center; flex-wrap: wrap;">
                        <button class="btn-secondary" title="Opt-in: apaga texto dos balões via Koharu LaMa" onclick="cleanBalloonsChapter(this)">
                            🧹 Limpar Balões (LaMa Opt-in)
                        </button>
                        <button class="btn-action" style="background: linear-gradient(135deg, #f59e0b, #ea580c);" onclick="automatizarTudoUmClique()">
                            🚀 Automação 1-Clique (Analisar + Dublar + Gerar Vídeo)
                        </button>
                        <button class="btn-action" style="background: linear-gradient(135deg, #10b981, #059669);" onclick="processarCapituloCompleto()">
                            ⚡ 1. Apenas Analisar Quadros & Roteiro
                        </button>
                        <label class="btn-action" style="cursor: pointer;">
                            + Upload de Imagens
                            <input type="file" multiple accept="image/*" style="display: none;" onchange="uploadPages(this.files)">
                        </label>
                    </div>
                </div>

                <div class="fase1-toolbar">
                    <div style="display: flex; align-items: center; gap: 12px; flex-wrap: wrap;">
                        <label for="selDetectorEngine" style="font-size: 12px; font-weight: 700; color: var(--text-main);">
                            Motor de Layout (Fase 1):
                        </label>
                        <select id="selDetectorEngine" class="select-input" style="width: auto; padding: 6px 12px; font-size: 12px;" onchange="syncPipelineLabels()">
                            <option value="koharu" selected>Koharu RF-DETR Seg 2XL (Padrão)</option>
                            <option value="yolo">YOLO26n ONNX (Fallback Rápido)</option>
                        </select>
                        <span id="speakerMapBadge" class="status-pill">MAGIv2: Pendente</span>
                    </div>
                    <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
                        <button class="btn-secondary" id="btnTrackSpeakers" style="padding: 8px 12px; font-size: 12px;" title="Executa MAGIv2 para mapear personagens e consistência de fala no capítulo" onclick="trackSpeakersChapter(this)">
                            🎭 Rastrear Falantes (MAGIv2)
                        </button>
                    </div>
                </div>

                <div class="pages-grid" id="pagesContainer">
                    <!-- Pages cards with delete button -->
                </div>
            </div>
        </div>

        <!-- ABA 2: ROTEIRO & DIÁLOGOS -->
        <div class="tab-content" id="tab_script">
            <div class="card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 12px;">
                    <div>
                        <h2>Roteiro Cinematográfico das Cenas (<span id="scenesBadge">0</span>)</h2>
                        <p style="font-size: 13px; color: var(--text-muted);">Inspecione página a página com quadros unificados, ouça o áudio, altere personagens/vozes e aprove para renderizar.</p>
                    </div>
                    <div style="display: flex; gap: 10px; flex-wrap: wrap;">
                        <button class="btn-secondary" onclick="trackSpeakersChapter(this)">🎭 Rastrear Falantes (MAGIv2)</button>
                        <button class="btn-secondary" onclick="alignWhisperChapter(this)">⚡ Alinhar Whisper (Timestamps)</button>
                        <button class="btn-secondary" title="Opt-in: gera cópias em 01b_cleaned_pages/" onclick="cleanBalloonsChapter(this)">🧹 Limpar Balões (LaMa Opt-in)</button>
                        <button class="btn-action" onclick="saveScenesChanges()">Salvar Alterações do Roteiro</button>
                    </div>
                </div>

                <!-- SELETOR DE MODO: APROVAÇÃO VISUAL VS TABELA GERAL -->
                <div style="display: flex; gap: 10px; margin-bottom: 20px; border-bottom: 1px solid var(--border); padding-bottom: 12px;">
                    <button id="btnModeApproval" class="btn-secondary active-mode" onclick="switchScriptViewMode('approval')">
                        👁️ Aprovação Visual Página por Página
                    </button>
                    <button id="btnModeTable" class="btn-secondary" onclick="switchScriptViewMode('table')">
                        📋 Tabela Geral (Todas as Cenas)
                    </button>
                </div>

                <!-- 1. MODO APROVAÇÃO VISUAL (PÁGINA POR PÁGINA) -->
                <div id="scriptApprovalContainer">
                    <div class="approval-nav-bar">
                        <div style="display: flex; align-items: center; gap: 8px;">
                            <button class="btn-secondary" style="padding: 8px 14px;" onclick="prevPageApproval()">◀ Anterior</button>
                            <select id="approvalPageSelect" class="select-input" style="width: auto; min-width: 280px;" onchange="loadPageReview(this.value)">
                                <!-- Options populated dynamically: 04.png [✅ Aprovada] -->
                            </select>
                            <button class="btn-secondary" style="padding: 8px 14px;" onclick="nextPageApproval()">Próxima ▶</button>
                        </div>
                        <div style="display: flex; align-items: center; gap: 12px;">
                            <span id="approvalProgressBadge" class="badge-counter">Progresso: 0 / 0 Páginas</span>
                            <button id="btnApprovePage" class="btn-action" style="background: linear-gradient(135deg, #10b981, #059669);" onclick="approveCurrentPage()">
                                ✅ Aprovar Página & Próxima ➔
                            </button>
                        </div>
                    </div>

                    <div class="approval-split-layout">
                        <!-- COLUNA ESQUERDA: VISUALIZADOR DA PÁGINA COM OVERLAY SVG -->
                        <div class="page-viewer-pane">
                            <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 10px;">
                                <div>
                                    <h3 id="pageViewerTitle" style="font-size: 15px;">Página --</h3>
                                    <div style="display: flex; align-items: center; gap: 8px; margin-top: 4px; flex-wrap: wrap;">
                                        <span id="pagePanelsBadge" style="font-size: 12px; color: #10b981; font-weight: 700;">0 Quadros Unificados</span>
                                        <span id="pageEngineBadge" class="status-pill" style="font-size: 10px; padding: 2px 8px;">Koharu RF-DETR</span>
                                    </div>
                                </div>
                                <span style="font-size: 11px; color: var(--text-muted);">Clique no quadro para redimensionar com as alças</span>
                            </div>

                            <div class="panel-control-strip" id="panelControlStrip">
                                <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
                                    <span style="font-weight: 800; color: #38bdf8; display: flex; align-items: center; gap: 4px;">
                                        <span>📐 Quadro:</span>
                                        <select id="selActivePanel" class="input-inline" style="width: auto; padding: 2px 8px; font-weight: 800; font-size: 11px;" onchange="selectActivePanel(parseInt(this.value))">
                                        </select>
                                    </span>
                                    <button class="btn-nudge" style="background: rgba(99, 102, 241, 0.25); color: #818cf8; border-color: rgba(99, 102, 241, 0.5); padding: 4px 10px;" title="Adicionar um novo quadro nesta página" onclick="addNewPanelToPage()">
                                        ➕ Novo Quadro
                                    </button>
                                    <button class="btn-nudge" style="background: rgba(239, 68, 68, 0.2); color: #f87171; border-color: rgba(239, 68, 68, 0.4); padding: 4px 10px;" title="Excluir o quadro selecionado" onclick="deleteActivePanel()">
                                        🗑️ Excluir
                                    </button>
                                    <span id="panelCoordsBadge" style="font-family: 'JetBrains Mono', monospace; font-size: 11px; background: rgba(0,0,0,0.4); padding: 3px 8px; border-radius: 6px; border: 1px solid var(--border); color: #94a3b8;">
                                        Y: -- | X: --
                                    </span>
                                </div>
                                <div style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap;">
                                    <div style="display: inline-flex; align-items: center; gap: 3px; background: rgba(0,0,0,0.3); padding: 2px 6px; border-radius: 6px;">
                                        <span style="color: var(--text-muted); font-size: 10px;">Topo:</span>
                                        <button class="btn-nudge" title="Expandir Topo (-20px)" onclick="nudgeActivePanel('ymin', -20)">▲</button>
                                        <button class="btn-nudge" title="Encolher Topo (+20px)" onclick="nudgeActivePanel('ymin', 20)">▼</button>
                                        <span style="color: var(--text-muted); font-size: 10px; margin-left: 3px;">Base:</span>
                                        <button class="btn-nudge" title="Encolher Base (-20px)" onclick="nudgeActivePanel('ymax', -20)">▲</button>
                                        <button class="btn-nudge" title="Expandir Base (+20px)" onclick="nudgeActivePanel('ymax', 20)">▼</button>
                                    </div>
                                    <div style="display: inline-flex; align-items: center; gap: 3px; background: rgba(0,0,0,0.3); padding: 2px 6px; border-radius: 6px;">
                                        <span style="color: var(--text-muted); font-size: 10px;">Esq:</span>
                                        <button class="btn-nudge" title="Expandir Esq (-20px)" onclick="nudgeActivePanel('xmin', -20)">◀</button>
                                        <button class="btn-nudge" title="Encolher Esq (+20px)" onclick="nudgeActivePanel('xmin', 20)">▶</button>
                                        <span style="color: var(--text-muted); font-size: 10px; margin-left: 3px;">Dir:</span>
                                        <button class="btn-nudge" title="Encolher Dir (-20px)" onclick="nudgeActivePanel('xmax', -20)">◀</button>
                                        <button class="btn-nudge" title="Expandir Dir (+20px)" onclick="nudgeActivePanel('xmax', 20)">▶</button>
                                    </div>
                                    <button class="btn-nudge" style="background: rgba(16, 185, 129, 0.2); color: #34d399; border-color: rgba(16, 185, 129, 0.4);" title="Fazer quadro ocupar 100% da largura da página" onclick="makeActivePanelBleed()">
                                        ↔️ Sangrado
                                    </button>
                                    <button class="btn-nudge" style="background: rgba(239, 68, 68, 0.15); color: #f87171; border-color: rgba(239, 68, 68, 0.3);" title="Restaurar detecção automática (Koharu RF-DETR / Fallback)" onclick="resetActivePanelToAuto()">
                                        🔄 Reset IA
                                    </button>
                                </div>
                            </div>

                            <div class="page-canvas-wrapper" id="pageCanvasWrapper">
                                <img id="approvalPageImg" src="" alt="Página do Mangá" style="width: 100%; height: auto; display: block; border-radius: 8px; border: 1px solid var(--border);">
                                <svg id="approvalSvgOverlay" style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none;" viewBox="0 0 1000 1000">
                                    <!-- Dynamic SVG rectangles -->
                                </svg>
                            </div>
                        </div>

                        <!-- COLUNA DIREITA: INSPETOR DE FALAS DA PÁGINA -->
                        <div class="scenes-inspector-pane">
                            <div style="display: flex; justify-content: space-between; align-items: center; padding: 4px 0; border-bottom: 1px solid var(--border); padding-bottom: 8px;">
                                <div>
                                    <h3 style="font-size: 15px; font-weight: 700;">Falas & Balões desta Página (<span id="pageScenesCount">0</span>)</h3>
                                    <span style="font-size: 11px; color: var(--text-muted);">Edite o texto e ouça a voz antes de aprovar</span>
                                </div>
                                <button class="btn-action" style="font-size: 12px; padding: 6px 14px; background: linear-gradient(135deg, #6366f1, #4f46e5); display: flex; align-items: center; gap: 6px;" onclick="addNewSceneToPage()">
                                    ➕ Adicionar Fala
                                </button>
                            </div>
                            <div id="pageScenesList">
                                <!-- Cards populated dynamically -->
                            </div>
                        </div>
                    </div>
                </div>

                <!-- 2. MODO TABELA GERAL (EXISTENTE) -->
                <div id="scriptTableContainer" style="display: none;">
                    <table class="scene-table">
                        <thead>
                            <tr>
                                <th style="width: 40px;">#</th>
                                <th style="width: 90px;">Página</th>
                                <th style="width: 145px;">Personagem</th>
                                <th>Texto da Fala / Narração</th>
                                <th style="width: 115px;">Emoção</th>
                                <th style="width: 145px;">Câmera</th>
                                <th style="width: 120px;">SFX Cue</th>
                                <th style="width: 65px;">Hero</th>
                                <th style="width: 60px;">Words</th>
                                <th style="width: 45px;">Ação</th>
                            </tr>
                        </thead>
                        <tbody id="scenesBody">
                            <!-- Scenes editable rows -->
                        </tbody>
                    </table>
                </div>
            </div>
        </div>

        <!-- ABA 3: ELENCO DE VOZES -->
        <div class="tab-content" id="tab_cast">
            <div class="card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
                    <div>
                        <h2>Bíblia da Obra (obra_characters.json)</h2>
                        <p style="font-size: 13px; color: var(--text-muted);">Configuração de vozes persistentes (Voice Studio RVC v2, Pool Gemini TTS PT-BR ou ElevenLabs).</p>
                    </div>
                    <div style="display: flex; gap: 8px;">
                        <button class="btn-action" style="background: rgba(99,102,241,0.2); border: 1px solid var(--accent); color: white;" onclick="promptAddCharacter()">+ Adicionar Personagem</button>
                        <button class="btn-action" onclick="saveCastConfig()">Salvar Elenco da Obra</button>
                    </div>
                </div>
                <div style="background: rgba(99,102,241,0.08); border: 1px solid rgba(99,102,241,0.3); border-radius: 12px; padding: 16px; margin-bottom: 20px;">
                    <div style="font-weight: 700; font-size: 14px; margin-bottom: 6px; color: #818cf8;">🎬 Referências Reais da Dublagem Brasileira Oficial (Estúdio UniDub / Crunchyroll)</div>
                    <div style="font-size: 12px; color: var(--text-muted); margin-bottom: 12px;">
                        Ouça o timbre original dos dubladores brasileiros (<b>Iruma:</b> Vii Zedek / Fábio Lucindo | <b>Sullivan/Ali:</b> Francisco Brêtas | <b>Asmodeus:</b> Marcus Pejón | <b>Clara:</b> Bia Dellamonica | <b>Ameri:</b> Júlia Ribas) para comparar e escolher as vozes abaixo:
                    </div>
                    <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px;">
                        <div style="background: var(--surface-card); padding: 10px; border-radius: 8px; border: 1px solid var(--border);">
                            <div style="font-size: 11px; font-weight: 700; margin-bottom: 6px;">Ref 1: Iruma, Asmodeus, Clara e Mãe</div>
                            <audio controls preload="none" style="width: 100%; height: 32px;" src="/static_previews/ref1.mp3"></audio>
                        </div>
                        <div style="background: var(--surface-card); padding: 10px; border-radius: 8px; border: 1px solid var(--border);">
                            <div style="font-size: 11px; font-weight: 700; margin-bottom: 6px;">Ref 2: Iruma (Ciclo Maligno), Asmodeus e Clara</div>
                            <audio controls preload="none" style="width: 100%; height: 32px;" src="/static_previews/ref2.mp3"></audio>
                        </div>
                        <div style="background: var(--surface-card); padding: 10px; border-radius: 8px; border: 1px solid var(--border);">
                            <div style="font-size: 11px; font-weight: 700; margin-bottom: 6px;">Ref 3: Iruma (Nervoso), Ali/Sullivan e Ameri</div>
                            <audio controls preload="none" style="width: 100%; height: 32px;" src="/static_previews/ref3.mp3"></audio>
                        </div>
                    </div>
                </div>
                <div id="castContainer">
                    <!-- Injected Cast cards -->
                </div>
            </div>
        </div>

        <!-- ABA 4: RENDERIZADOR DUAL (YOUTUBE & TIKTOK) -->
        <div class="tab-content" id="tab_render">
            <div class="card">
                <h2>⚡ Central de Renderização & Publicação v2.0</h2>
                <p style="font-size: 13px; color: var(--text-muted); margin-bottom: 16px;">
                    Escolha o formato e os módulos cinematográficos v2.0. O pipeline usa Single-Pass FFmpeg Direct Pipe sem arquivos intermediários de vídeo.
                </p>

                <div class="pipeline-panel">
                    <div class="pipeline-status-strip">
                        <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
                            <span style="font-weight: 700; color: var(--text-main);">Fase 1 (Layout & Falantes):</span>
                            <span id="renderEngineStatus" class="status-pill ok">Koharu RF-DETR Seg 2XL</span>
                            <span id="renderMagiStatus" class="status-pill">MAGIv2: Pendente</span>
                        </div>
                        <span class="status-pill ok">Padrão: 100% P&B + Balões Intactos</span>
                    </div>

                    <div class="render-options-grid">
                        <label class="render-toggle-item">
                            <input type="checkbox" id="chkMotion25d" checked>
                            <span>
                                2.5D Parallax (Depth Anything V2)
                                <span class="render-toggle-sub">Fase 3 • Deslocamento de profundidade em quadros</span>
                            </span>
                        </label>
                        <label class="render-toggle-item">
                            <input type="checkbox" id="chkKineticSubs" checked>
                            <span>
                                Legendas Cinéticas + .ASS (stable-ts)
                                <span class="render-toggle-sub">Fase 4 • Sincronia word-level + arquivo .ass</span>
                            </span>
                        </label>
                        <label class="render-toggle-item">
                            <input type="checkbox" id="chkBgmDucking" checked>
                            <span>
                                BGM Ducking + Master -14 LUFS
                                <span class="render-toggle-sub">Fase 5 • Pedalboard + Sidechain Ducking + FFmpeg Loudnorm</span>
                            </span>
                        </label>
                        <label class="render-toggle-item">
                            <input type="checkbox" id="chkUseEnhanced">
                            <span>
                                MangaJaNai 2x HD (ESRGAN 1600p)
                                <span class="render-toggle-sub">Fase 2 • Upscale 2x em <code>01c_enhanced_pages/</code></span>
                            </span>
                        </label>
                    </div>

                    <div class="opt-in-group">
                        <div class="opt-in-header">
                            <span>Opções Opt-In (Desativadas por Padrão)</span>
                            <span style="font-weight: 500; color: var(--text-muted);">Ative apenas se desejar alterar P&B ou balões originais</span>
                        </div>
                        <div class="render-options-grid">
                            <label class="render-toggle-item">
                                <input type="checkbox" id="chkUseCleaned">
                                <span>
                                    Apagar Texto dos Balões (LaMa Opt-in)
                                    <span class="render-toggle-sub">Usa <code>01b_cleaned_pages/</code> em vez dos balões originais</span>
                                </span>
                            </label>
                            <label class="render-toggle-item">
                                <input type="checkbox" id="chkColorizeHero">
                                <span>
                                    Colorizar Quadros Hero (Opt-in)
                                    <span class="render-toggle-sub">Aplica manga-colorization-v2 apenas em quadros Hero</span>
                                </span>
                            </label>
                        </div>
                    </div>
                </div>

                <div style="display: flex; gap: 16px; margin-bottom: 24px;">
                    <button class="btn-action btn-youtube" onclick="triggerRender('youtube')">
                        ▶ Renderizar para YouTube (16:9 Horizontal 1080p)
                    </button>
                    <button class="btn-action btn-tiktok" onclick="triggerRender('tiktok')">
                        📱 Renderizar para TikTok / Shorts (9:16 Vertical)
                    </button>
                </div>

                <div class="players-grid">
                    <!-- Player YouTube -->
                    <div style="background: var(--surface-card); padding: 16px; border-radius: 12px; border: 1px solid var(--border);">
                        <h3 style="font-size: 15px; margin-bottom: 12px;">📺 Versão YouTube (1080p)</h3>
                        <video id="ytPlayer" class="video-box" style="aspect-ratio: 16/9;" controls preload="metadata">
                            <source id="ytSource" src="" type="video/mp4">
                        </video>
                        <div style="margin-top: 12px; display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-size: 11px; color: var(--text-muted);">video_perfeito_sincronizado_1080p.mp4</span>
                            <a id="ytDownload" href="" download class="btn-secondary" style="text-decoration: none; font-size: 12px;">⬇ Baixar YouTube</a>
                        </div>
                    </div>

                    <!-- Player TikTok -->
                    <div style="background: var(--surface-card); padding: 16px; border-radius: 12px; border: 1px solid var(--border);">
                        <h3 style="font-size: 15px; margin-bottom: 12px;">📱 Versão TikTok / Shorts (9:16)</h3>
                        <video id="ttPlayer" class="video-box" style="aspect-ratio: 9/16; max-height: 480px; object-fit: contain;" controls preload="metadata">
                            <source id="ttSource" src="" type="video/mp4">
                        </video>
                        <div style="margin-top: 12px; display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-size: 11px; color: var(--text-muted);">video_tiktok_vertical.mp4</span>
                            <a id="ttDownload" href="" download class="btn-secondary" style="text-decoration: none; font-size: 12px;">⬇ Baixar TikTok</a>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </main>

    <script>
        let currentManga = "mairimashita-iruma-kun";
        let currentChapter = "cap_001";
        let currentTab = "pages";
        let currentData = {};
        let voiceStudioState = { online: false, voices: [] };

        const EMOTION_OPTIONS = ["neutro", "grito", "sussurro", "panico", "comico", "solene"];
        const CAMERA_OPTIONS = ["ken_burns_default", "zoom_in_fast", "shake_impact", "pan_up"];
        const SFX_OPTIONS = ["none", "impact_boom", "whoosh_fast", "crowd_murmur", "magic_chime"];

        /* ==============================================================
           HUMAN-IN-THE-LOOP: APROVAÇÃO VISUAL PÁGINA POR PÁGINA
           ============================================================== */
        let currentScriptMode = "approval";
        let currentPageName = "";
        let currentPageReviewData = null;
        let approvalPagesList = [];

        function switchScriptViewMode(mode) {
            currentScriptMode = mode;
            const btnApp = document.getElementById("btnModeApproval");
            const btnTab = document.getElementById("btnModeTable");
            const contApp = document.getElementById("scriptApprovalContainer");
            const contTab = document.getElementById("scriptTableContainer");

            if (mode === "approval") {
                if (btnApp) btnApp.classList.add("active-mode");
                if (btnTab) btnTab.classList.remove("active-mode");
                if (contApp) contApp.style.display = "block";
                if (contTab) contTab.style.display = "none";
                loadApprovalOverview();
            } else {
                if (btnTab) btnTab.classList.add("active-mode");
                if (btnApp) btnApp.classList.remove("active-mode");
                if (contApp) contApp.style.display = "none";
                if (contTab) contTab.style.display = "block";
                renderScenes(currentData.scenes);
            }
        }

        async function loadApprovalOverview() {
            if (!currentManga || !currentChapter) return;
            try {
                const res = await fetch(`/api/manga/${currentManga}/${currentChapter}/pages_approval_status`);
                if (!res.ok) return;
                const data = await res.json();
                approvalPagesList = data.pages || [];

                const sel = document.getElementById("approvalPageSelect");
                if (!sel) return;
                sel.innerHTML = "";

                if (approvalPagesList.length === 0) {
                    const opt = document.createElement("option");
                    opt.value = "";
                    opt.innerText = "-- Nenhuma página encontrada --";
                    sel.appendChild(opt);
                    return;
                }

                approvalPagesList.forEach(p => {
                    const opt = document.createElement("option");
                    opt.value = p.page_name;
                    const badge = p.is_approved ? "[✅ Aprovada]" : "[⚠️ Pendente]";
                    const audioBadge = p.has_audio ? " 🔊" : "";
                    opt.innerText = `${p.page_name} ${badge} (${p.scenes_count} falas)${audioBadge}`;
                    sel.appendChild(opt);
                });

                const badgeElem = document.getElementById("approvalProgressBadge");
                if (badgeElem) {
                    badgeElem.innerText = `Progresso: ${data.approved_count} / ${data.total_pages} Páginas Aprovadas`;
                }

                let targetPage = currentPageName;
                if (!targetPage || !approvalPagesList.some(p => p.page_name === targetPage)) {
                    const firstUnapproved = approvalPagesList.find(p => !p.is_approved);
                    targetPage = firstUnapproved ? firstUnapproved.page_name : approvalPagesList[0].page_name;
                }
                sel.value = targetPage;
                await loadPageReview(targetPage);
            } catch (err) {
                console.error("Erro ao carregar status de aprovação:", err);
            }
        }

        let activePanelIndex = 1;
        let panelDragState = null;

        function getSvgPoint(evt, svg) {
            try {
                const pt = svg.createSVGPoint();
                pt.x = evt.clientX;
                pt.y = evt.clientY;
                const ctm = svg.getScreenCTM();
                if (ctm) return pt.matrixTransform(ctm.inverse());
            } catch (e) {}
            const rect = svg.getBoundingClientRect();
            const vb = svg.viewBox.baseVal;
            const x = ((evt.clientX - rect.left) / rect.width) * vb.width;
            const y = ((evt.clientY - rect.top) / rect.height) * vb.height;
            return { x, y };
        }

        function selectActivePanel(panelIdx) {
            if (!currentPageReviewData || !currentPageReviewData.panels || currentPageReviewData.panels.length === 0) return;
            const found = currentPageReviewData.panels.find(p => p.index === panelIdx);
            if (!found) {
                activePanelIndex = currentPageReviewData.panels[0].index;
            } else {
                activePanelIndex = panelIdx;
            }
            updatePanelControlStripUI();
            renderSvgPanels();
            highlightPanelAndScene(activePanelIndex);
        }

        function updatePanelControlStripUI() {
            if (!currentPageReviewData || !currentPageReviewData.panels) return;
            const sel = document.getElementById("selActivePanel");
            if (sel) {
                sel.innerHTML = "";
                currentPageReviewData.panels.forEach(p => {
                    const opt = document.createElement("option");
                    opt.value = p.index;
                    opt.innerText = `Quadro ${p.index}`;
                    if (p.index === activePanelIndex) opt.selected = true;
                    sel.appendChild(opt);
                });
            }

            const activeP = currentPageReviewData.panels.find(p => p.index === activePanelIndex);
            const badge = document.getElementById("panelCoordsBadge");
            if (badge && activeP) {
                const [ymin, xmin, ymax, xmax] = activeP.box;
                const w = xmax - xmin;
                const h = ymax - ymin;
                badge.innerText = `Q${activeP.index} | Y: [${ymin}..${ymax}] (H: ${h}px) | X: [${xmin}..${xmax}] (L: ${w}px)`;
            }
        }

        function renderSvgPanels() {
            if (!currentPageReviewData || !currentPageReviewData.panels) return;
            const svg = document.getElementById("approvalSvgOverlay");
            if (!svg) return;

            svg.setAttribute("viewBox", `0 0 ${currentPageReviewData.width} ${currentPageReviewData.height}`);
            svg.innerHTML = "";

            currentPageReviewData.panels.forEach(p => {
                const [ymin, xmin, ymax, xmax] = p.box;
                const w = Math.max(10, xmax - xmin);
                const h = Math.max(10, ymax - ymin);
                const isActive = (p.index === activePanelIndex);

                const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
                g.setAttribute("id", `svg_panel_g_${p.index}`);

                // 1. Main Rectangle
                const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
                rect.setAttribute("class", `panel-svg-box ${isActive ? "selected-active" : ""}`);
                rect.setAttribute("id", `svg_panel_${p.index}`);
                rect.setAttribute("x", xmin);
                rect.setAttribute("y", ymin);
                rect.setAttribute("width", w);
                rect.setAttribute("height", h);
                rect.setAttribute("rx", "6");
                rect.onmouseover = () => highlightPanelAndScene(p.index);
                rect.onmouseout = () => clearHighlights();
                rect.onclick = (e) => {
                    e.stopPropagation();
                    selectActivePanel(p.index);
                    scrollToPanelScene(p.index);
                };
                if (isActive) {
                    rect.onmousedown = (e) => startPanelDrag(e, p.index, "move");
                }
                g.appendChild(rect);

                // 2. Panel Label Badge
                const labelBg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
                labelBg.setAttribute("id", `svg_label_bg_${p.index}`);
                labelBg.setAttribute("x", xmin + 8);
                labelBg.setAttribute("y", ymin + 8);
                labelBg.setAttribute("width", "130");
                labelBg.setAttribute("height", "32");
                labelBg.setAttribute("rx", "6");
                labelBg.setAttribute("fill", isActive ? "#0284c7" : "#10b981");
                labelBg.setAttribute("opacity", "0.95");
                labelBg.setAttribute("pointer-events", "none");
                g.appendChild(labelBg);

                const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
                text.setAttribute("id", `svg_label_text_${p.index}`);
                text.setAttribute("x", xmin + 16);
                text.setAttribute("y", ymin + 30);
                text.setAttribute("class", "panel-svg-label");
                text.textContent = `QUADRO ${p.index}`;
                g.appendChild(text);

                // 3. Interactive Handles for Active Panel
                if (isActive) {
                    const handleRadius = Math.max(9, Math.round(currentPageReviewData.width * 0.008));
                    const edgeThickness = Math.max(14, Math.round(currentPageReviewData.width * 0.012));

                    // 4 Draggable Edge Bars
                    const edges = [
                        { type: "n", x1: xmin, y1: ymin, x2: xmax, y2: ymin, cursor: "ns-resize" },
                        { type: "s", x1: xmin, y1: ymax, x2: xmax, y2: ymax, cursor: "ns-resize" },
                        { type: "w", x1: xmin, y1: ymin, x2: xmin, y2: ymax, cursor: "ew-resize" },
                        { type: "e", x1: xmax, y1: ymin, x2: xmax, y2: ymax, cursor: "ew-resize" }
                    ];
                    edges.forEach(ed => {
                        const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
                        line.setAttribute("id", `svg_edge_${p.index}_${ed.type}`);
                        line.setAttribute("x1", ed.x1);
                        line.setAttribute("y1", ed.y1);
                        line.setAttribute("x2", ed.x2);
                        line.setAttribute("y2", ed.y2);
                        line.setAttribute("stroke-width", edgeThickness);
                        line.setAttribute("class", "panel-edge-handle");
                        line.style.cursor = ed.cursor;
                        line.onmousedown = (e) => startPanelDrag(e, p.index, ed.type);
                        g.appendChild(line);
                    });

                    // 4 Draggable Corner Handles
                    const corners = [
                        { type: "nw", cx: xmin, cy: ymin, cursor: "nwse-resize" },
                        { type: "ne", cx: xmax, cy: ymin, cursor: "nesw-resize" },
                        { type: "se", cx: xmax, cy: ymax, cursor: "nwse-resize" },
                        { type: "sw", cx: xmin, cy: ymax, cursor: "nesw-resize" }
                    ];
                    corners.forEach(co => {
                        const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
                        circle.setAttribute("id", `svg_corner_${p.index}_${co.type}`);
                        circle.setAttribute("cx", co.cx);
                        circle.setAttribute("cy", co.cy);
                        circle.setAttribute("r", handleRadius);
                        circle.setAttribute("class", "panel-resize-handle");
                        circle.style.cursor = co.cursor;
                        circle.onmousedown = (e) => startPanelDrag(e, p.index, co.type);
                        g.appendChild(circle);
                    });
                }

                svg.appendChild(g);
            });
        }

        function updatePanelSvgDOM(panelIndex, box) {
            const [ymin, xmin, ymax, xmax] = box;
            const w = Math.max(10, xmax - xmin);
            const h = Math.max(10, ymax - ymin);

            const rect = document.getElementById(`svg_panel_${panelIndex}`);
            if (rect) {
                rect.setAttribute("x", xmin);
                rect.setAttribute("y", ymin);
                rect.setAttribute("width", w);
                rect.setAttribute("height", h);
            }

            const labelBg = document.getElementById(`svg_label_bg_${panelIndex}`);
            if (labelBg) {
                labelBg.setAttribute("x", xmin + 8);
                labelBg.setAttribute("y", ymin + 8);
            }
            const labelText = document.getElementById(`svg_label_text_${panelIndex}`);
            if (labelText) {
                labelText.setAttribute("x", xmin + 16);
                labelText.setAttribute("y", ymin + 30);
            }

            // Edges
            const edgeN = document.getElementById(`svg_edge_${panelIndex}_n`);
            if (edgeN) { edgeN.setAttribute("x1", xmin); edgeN.setAttribute("y1", ymin); edgeN.setAttribute("x2", xmax); edgeN.setAttribute("y2", ymin); }
            const edgeS = document.getElementById(`svg_edge_${panelIndex}_s`);
            if (edgeS) { edgeS.setAttribute("x1", xmin); edgeS.setAttribute("y1", ymax); edgeS.setAttribute("x2", xmax); edgeS.setAttribute("y2", ymax); }
            const edgeW = document.getElementById(`svg_edge_${panelIndex}_w`);
            if (edgeW) { edgeW.setAttribute("x1", xmin); edgeW.setAttribute("y1", ymin); edgeW.setAttribute("x2", xmin); edgeW.setAttribute("y2", ymax); }
            const edgeE = document.getElementById(`svg_edge_${panelIndex}_e`);
            if (edgeE) { edgeE.setAttribute("x1", xmax); edgeE.setAttribute("y1", ymin); edgeE.setAttribute("x2", xmax); edgeE.setAttribute("y2", ymax); }

            // Corners
            const cNW = document.getElementById(`svg_corner_${panelIndex}_nw`);
            if (cNW) { cNW.setAttribute("cx", xmin); cNW.setAttribute("cy", ymin); }
            const cNE = document.getElementById(`svg_corner_${panelIndex}_ne`);
            if (cNE) { cNE.setAttribute("cx", xmax); cNE.setAttribute("cy", ymin); }
            const cSE = document.getElementById(`svg_corner_${panelIndex}_se`);
            if (cSE) { cSE.setAttribute("cx", xmax); cSE.setAttribute("cy", ymax); }
            const cSW = document.getElementById(`svg_corner_${panelIndex}_sw`);
            if (cSW) { cSW.setAttribute("cx", xmin); cSW.setAttribute("cy", ymax); }
        }

        function startPanelDrag(evt, panelIndex, handleType) {
            evt.preventDefault();
            evt.stopPropagation();
            selectActivePanel(panelIndex);
            const svg = document.getElementById("approvalSvgOverlay");
            const pt = getSvgPoint(evt, svg);
            const p = currentPageReviewData.panels.find(x => x.index === panelIndex);
            if (!p) return;
            panelDragState = {
                panelIndex: panelIndex,
                handle: handleType,
                startMouse: pt,
                origBox: [...p.box],
                imgWidth: currentPageReviewData.width,
                imgHeight: currentPageReviewData.height
            };
            window.addEventListener("mousemove", onPanelDragMove);
            window.addEventListener("mouseup", onPanelDragEnd);
        }

        function onPanelDragMove(evt) {
            if (!panelDragState) return;
            evt.preventDefault();
            const svg = document.getElementById("approvalSvgOverlay");
            const cur = getSvgPoint(evt, svg);
            const dx = cur.x - panelDragState.startMouse.x;
            const dy = cur.y - panelDragState.startMouse.y;
            const [origYmin, origXmin, origYmax, origXmax] = panelDragState.origBox;
            let [ymin, xmin, ymax, xmax] = [origYmin, origXmin, origYmax, origXmax];

            const minSize = 35;
            const h = panelDragState.handle;

            if (h === "move") {
                const boxW = origXmax - origXmin;
                const boxH = origYmax - origYmin;
                xmin = Math.max(0, Math.min(panelDragState.imgWidth - boxW, origXmin + dx));
                xmax = xmin + boxW;
                ymin = Math.max(0, Math.min(panelDragState.imgHeight - boxH, origYmin + dy));
                ymax = ymin + boxH;
            } else {
                if (h.includes("n")) {
                    ymin = Math.min(origYmax - minSize, Math.max(0, origYmin + dy));
                }
                if (h.includes("s")) {
                    ymax = Math.max(origYmin + minSize, Math.min(panelDragState.imgHeight, origYmax + dy));
                }
                if (h.includes("w")) {
                    xmin = Math.min(origXmax - minSize, Math.max(0, origXmin + dx));
                }
                if (h.includes("e")) {
                    xmax = Math.max(origXmin + minSize, Math.min(panelDragState.imgWidth, origXmax + dx));
                }
            }

            ymin = Math.round(ymin);
            xmin = Math.round(xmin);
            ymax = Math.round(ymax);
            xmax = Math.round(xmax);

            const p = currentPageReviewData.panels.find(x => x.index === panelDragState.panelIndex);
            if (p) {
                p.box = [ymin, xmin, ymax, xmax];
                updatePanelSvgDOM(panelDragState.panelIndex, [ymin, xmin, ymax, xmax]);
                updatePanelControlStripUI();
            }
        }

        function onPanelDragEnd(evt) {
            if (!panelDragState) return;
            window.removeEventListener("mousemove", onPanelDragMove);
            window.removeEventListener("mouseup", onPanelDragEnd);

            const p = currentPageReviewData.panels.find(x => x.index === panelDragState.panelIndex);
            if (p) {
                propagatePanelBoxToScenes(p.index, p.box);
                autoSavePagePanels();
            }
            panelDragState = null;
            renderSvgPanels();
        }

        function propagatePanelBoxToScenes(panelIndex, box) {
            if (!currentPageReviewData || !currentPageReviewData.scenes) return;
            currentPageReviewData.scenes.forEach(s => {
                if (s.panel_index === panelIndex) {
                    s.panel_box = [...box];
                }
            });
        }

        function nudgeActivePanel(prop, delta) {
            if (!currentPageReviewData || !currentPageReviewData.panels) return;
            const p = currentPageReviewData.panels.find(x => x.index === activePanelIndex);
            if (!p) return;
            let [ymin, xmin, ymax, xmax] = p.box;
            const minSize = 35;
            const imgW = currentPageReviewData.width;
            const imgH = currentPageReviewData.height;

            if (prop === "ymin") ymin = Math.max(0, Math.min(ymax - minSize, ymin + delta));
            if (prop === "ymax") ymax = Math.min(imgH, Math.max(ymin + minSize, ymax + delta));
            if (prop === "xmin") xmin = Math.max(0, Math.min(xmax - minSize, xmin + delta));
            if (prop === "xmax") xmax = Math.min(imgW, Math.max(xmin + minSize, xmax + delta));

            p.box = [ymin, xmin, ymax, xmax];
            propagatePanelBoxToScenes(p.index, p.box);
            updatePanelControlStripUI();
            renderSvgPanels();
            autoSavePagePanels();
        }

        function makeActivePanelBleed() {
            if (!currentPageReviewData || !currentPageReviewData.panels) return;
            const p = currentPageReviewData.panels.find(x => x.index === activePanelIndex);
            if (!p) return;
            p.box[1] = 0; // xmin = 0
            p.box[3] = currentPageReviewData.width; // xmax = full page width
            propagatePanelBoxToScenes(p.index, p.box);
            updatePanelControlStripUI();
            renderSvgPanels();
            autoSavePagePanels();
        }

        function resetActivePanelToAuto() {
            const autoList = currentPageReviewData?.auto_panels;
            if (!currentPageReviewData || !currentPageReviewData.panels || !autoList) return;
            const autoP = autoList.find(x => x.index === activePanelIndex);
            const p = currentPageReviewData.panels.find(x => x.index === activePanelIndex);
            if (p && autoP) {
                p.box = [...autoP.box];
                propagatePanelBoxToScenes(p.index, p.box);
                updatePanelControlStripUI();
                renderSvgPanels();
                autoSavePagePanels();
            }
        }

        function addNewPanelToPage() {
            if (!currentPageReviewData) return;
            if (!currentPageReviewData.panels) currentPageReviewData.panels = [];

            const imgW = currentPageReviewData.width || 1000;
            const imgH = currentPageReviewData.height || 1400;

            let ymin = Math.round(imgH * 0.3);
            let xmin = 0;
            let ymax = Math.round(imgH * 0.6);
            let xmax = imgW;

            if (currentPageReviewData.panels.length > 0) {
                const lastP = currentPageReviewData.panels[currentPageReviewData.panels.length - 1];
                const lastYmax = lastP.box[2];
                if (lastYmax + 200 < imgH) {
                    ymin = lastYmax + 10;
                    ymax = Math.min(imgH, ymin + Math.round(imgH * 0.25));
                } else {
                    ymin = Math.round(imgH * 0.2);
                    ymax = Math.round(imgH * 0.5);
                }
            }

            const newIndex = currentPageReviewData.panels.length + 1;
            const newPanel = {
                index: newIndex,
                box: [ymin, xmin, ymax, xmax]
            };
            currentPageReviewData.panels.push(newPanel);
            currentPageReviewData.is_custom_panels = true;

            const panelsBadge = document.getElementById("pagePanelsBadge");
            if (panelsBadge) {
                panelsBadge.innerText = `${currentPageReviewData.panels.length} Quadros [Customizado]`;
            }

            selectActivePanel(newIndex);
            renderPageSceneCards(currentPageReviewData.scenes);
            autoSavePagePanels();
        }

        function deleteActivePanel() {
            if (!currentPageReviewData || !currentPageReviewData.panels || currentPageReviewData.panels.length === 0) return;
            if (currentPageReviewData.panels.length <= 1) {
                alert("A página deve conter ao menos 1 quadro.");
                return;
            }

            const targetIdx = activePanelIndex;
            if (!confirm(`Deseja excluir o Quadro ${targetIdx}? As falas associadas a ele serão migradas.`)) {
                return;
            }

            const removeIdx = currentPageReviewData.panels.findIndex(p => p.index === targetIdx);
            if (removeIdx === -1) return;
            currentPageReviewData.panels.splice(removeIdx, 1);
            currentPageReviewData.is_custom_panels = true;

            // Re-index remaining panels to keep 1, 2, 3...
            currentPageReviewData.panels.forEach((p, idx) => {
                p.index = idx + 1;
            });

            // Reassign scenes belonging to targetIdx or higher
            const maxIndex = currentPageReviewData.panels.length;
            currentPageReviewData.scenes.forEach(s => {
                let pIdx = s.panel_index || 1;
                if (pIdx === targetIdx) {
                    pIdx = Math.max(1, Math.min(maxIndex, targetIdx <= maxIndex ? targetIdx : maxIndex));
                } else if (pIdx > targetIdx) {
                    pIdx = pIdx - 1;
                }
                s.panel_index = pIdx;
                const matchingPanel = currentPageReviewData.panels.find(p => p.index === pIdx);
                if (matchingPanel) {
                    s.panel_box = [...matchingPanel.box];
                }
            });

            activePanelIndex = Math.max(1, Math.min(maxIndex, targetIdx <= maxIndex ? targetIdx : maxIndex));

            const panelsBadge = document.getElementById("pagePanelsBadge");
            if (panelsBadge) {
                panelsBadge.innerText = `${currentPageReviewData.panels.length} Quadros [Customizado]`;
            }

            updatePanelControlStripUI();
            renderSvgPanels();
            renderPageSceneCards(currentPageReviewData.scenes);
            autoSavePagePanels();
        }

        async function autoSavePagePanels() {
            if (!currentPageName || !currentPageReviewData || !currentPageReviewData.panels) return;
            try {
                await fetch(`/api/manga/${currentManga}/${currentChapter}/save_page_panels`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        page_name: currentPageName,
                        panels: currentPageReviewData.panels,
                        scenes: currentPageReviewData.scenes
                    })
                });
            } catch (e) {
                console.error("Auto-save panels failed:", e);
            }
        }

        async function loadPageReview(pageName) {
            if (!pageName) return;
            currentPageName = pageName;
            
            const titleElem = document.getElementById("pageViewerTitle");
            if (titleElem) titleElem.innerText = `Página ${pageName}`;
            
            const sel = document.getElementById("approvalPageSelect");
            if (sel) sel.value = pageName;

            try {
                const eng = getSelectedDetectorEngine();
                const res = await fetch(`/api/manga/${currentManga}/${currentChapter}/page_review?page_name=${encodeURIComponent(pageName)}&detector_engine=${encodeURIComponent(eng)}`);
                if (!res.ok) return;
                const data = await res.json();
                currentPageReviewData = data;

                const img = document.getElementById("approvalPageImg");
                if (img) img.src = `${data.page_url}?t=${Date.now()}`;

                const panelsBadge = document.getElementById("pagePanelsBadge");
                if (panelsBadge) {
                    const customTag = data.is_custom_panels ? " [Customizado]" : "";
                    panelsBadge.innerText = `${data.panels.length} Quadros${customTag}`;
                }

                const engineBadge = document.getElementById("pageEngineBadge");
                if (engineBadge) {
                    const isKoharu = (data.detected_engine || "koharu") === "koharu";
                    engineBadge.innerText = isKoharu ? "Koharu RF-DETR" : "YOLO26n Fallback";
                    engineBadge.className = isKoharu ? "status-pill ok" : "status-pill";
                }

                selectActivePanel(data.panels.length > 0 ? data.panels[0].index : 1);

                const countElem = document.getElementById("pageScenesCount");
                if (countElem) countElem.innerText = data.scenes.length;

                renderPageSceneCards(data.scenes);
            } catch (err) {
                console.error("Erro ao carregar dados da página:", err);
            }
        }

        let draggedSceneIndex = null;

        function syncCurrentPageScenesFromDOM() {
            if (!currentPageReviewData || !currentPageReviewData.scenes) return;
            currentPageReviewData.scenes.forEach((s, idx) => {
                const charElem = document.getElementById(`sel_char_${idx}`);
                if (charElem) s.character = charElem.value;
                const textElem = document.getElementById(`text_scene_${idx}`);
                if (textElem) s.text = textElem.value;
                const emoElem = document.getElementById(`sel_emotion_${idx}`);
                if (emoElem) s.emotion = emoElem.value;
            });
        }

        function handleDragStart(e, idx) {
            draggedSceneIndex = idx;
            e.dataTransfer.effectAllowed = 'move';
            e.dataTransfer.setData('text/plain', String(idx));
            syncCurrentPageScenesFromDOM();
            setTimeout(() => {
                const card = document.getElementById(`scene_card_${idx}`);
                if (card) card.classList.add('dragging');
            }, 0);
        }

        function handleDragOver(e, idx) {
            e.preventDefault();
            e.dataTransfer.dropEffect = 'move';
            if (draggedSceneIndex === null || draggedSceneIndex === idx) return;
            const card = document.getElementById(`scene_card_${idx}`);
            if (card) card.classList.add('drag-over');
        }

        function handleDragLeave(e, idx) {
            const card = document.getElementById(`scene_card_${idx}`);
            if (card) card.classList.remove('drag-over');
        }

        function handleDrop(e, targetIdx) {
            e.preventDefault();
            const card = document.getElementById(`scene_card_${targetIdx}`);
            if (card) card.classList.remove('drag-over');

            if (draggedSceneIndex === null || draggedSceneIndex === targetIdx) return;

            const moved = currentPageReviewData.scenes.splice(draggedSceneIndex, 1)[0];
            currentPageReviewData.scenes.splice(targetIdx, 0, moved);
            draggedSceneIndex = null;
            renderPageSceneCards(currentPageReviewData.scenes);
        }

        function handleDragEnd(e) {
            draggedSceneIndex = null;
            document.querySelectorAll('.scene-review-card').forEach(c => {
                c.setAttribute('draggable', 'false');
                c.classList.remove('dragging', 'drag-over');
            });
        }

        function moveScene(fromIdx, direction) {
            const toIdx = fromIdx + direction;
            if (!currentPageReviewData || !currentPageReviewData.scenes) return;
            if (toIdx < 0 || toIdx >= currentPageReviewData.scenes.length) return;

            syncCurrentPageScenesFromDOM();
            const moved = currentPageReviewData.scenes.splice(fromIdx, 1)[0];
            currentPageReviewData.scenes.splice(toIdx, 0, moved);
            renderPageSceneCards(currentPageReviewData.scenes);
        }

        function renderPageSceneCards(scenes) {
            const list = document.getElementById("pageScenesList");
            if (!list) return;
            list.innerHTML = "";

            const countElem = document.getElementById("pageScenesCount");
            if (countElem) countElem.innerText = scenes ? scenes.length : 0;

            if (!scenes || scenes.length === 0) {
                list.innerHTML = `
                    <div style="padding: 30px; text-align: center; color: var(--text-muted); background: var(--surface-card); border-radius: 12px; border: 1px dashed var(--border);">
                        <p style="margin-bottom: 12px;">Nenhuma fala cadastrada nesta página.</p>
                        <button class="btn-action" style="font-size: 13px;" onclick="addNewSceneToPage()">➕ Adicionar Primeira Fala</button>
                    </div>`;
                return;
            }

            const castChars = Object.keys(currentData.characters_config?.characters || {});
            const panelsList = currentPageReviewData?.panels || [];

            scenes.forEach((s, idx) => {
                const card = document.createElement("div");
                card.className = "scene-review-card";
                card.id = `scene_card_${idx}`;
                card.setAttribute("data-panel", s.panel_index || 1);
                card.setAttribute("draggable", "false");

                // Ativa arraste SOMENTE ao clicar fora das caixas de texto/inputs
                card.onmousedown = (e) => {
                    if (e.target.closest('input, textarea, select, button, audio, label, details')) {
                        card.setAttribute('draggable', 'false');
                    } else {
                        card.setAttribute('draggable', 'true');
                    }
                };

                card.onmouseup = () => {
                    card.setAttribute('draggable', 'false');
                };

                card.ondragstart = (e) => {
                    if (e.target.closest('input, textarea, select, button, audio, label, details')) {
                        e.preventDefault();
                        return false;
                    }
                    handleDragStart(e, idx);
                };
                card.ondragover = (e) => handleDragOver(e, idx);
                card.ondragleave = (e) => handleDragLeave(e, idx);
                card.ondrop = (e) => handleDrop(e, idx);
                card.ondragend = (e) => {
                    card.setAttribute('draggable', 'false');
                    handleDragEnd(e);
                };

                card.onmouseover = () => highlightPanelOnly(s.panel_index || 1);
                card.onmouseout = () => clearHighlights();

                let panelOptions = "";
                if (panelsList.length > 0) {
                    panelsList.forEach(p => {
                        const isSel = (p.index === (s.panel_index || 1)) ? "selected" : "";
                        panelOptions += `<option value="${p.index}" ${isSel}>Quadro ${p.index}</option>`;
                    });
                } else {
                    panelOptions = `<option value="1" selected>Quadro 1</option>`;
                }

                let charOptions = "";
                const allChars = Array.from(new Set([...castChars, s.character, "Narrador", "Suzuki Iruma", "Sullivan"])).filter(Boolean);
                allChars.forEach(c => {
                    charOptions += `<option value="${c}" ${c === s.character ? 'selected' : ''}>${c}</option>`;
                });
                charOptions += `<option value="__NEW__">+ Adicionar Novo Personagem...</option>`;

                const charCfg = currentData.characters_config?.characters?.[s.character];
                const voiceInfo = charCfg ? (charCfg.voice_label || charCfg.voice_id || "Gemini TTS") : "Voz Automática (Puck/Charon)";

                card.innerHTML = `
                    <div class="scene-card-header">
                        <div style="display: flex; align-items: center; gap: 6px;">
                            <span class="drag-handle" title="Arraste para reordenar a fala" onmousedown="const c = document.getElementById('scene_card_${idx}'); if (c) c.setAttribute('draggable', 'true');">⠿</span>
                            <div style="display: flex; gap: 2px;">
                                <button class="btn-icon-move" onclick="moveScene(${idx}, -1)" title="Subir fala" ${idx === 0 ? 'disabled style="opacity:0.25; cursor:not-allowed;"' : ''}>▲</button>
                                <button class="btn-icon-move" onclick="moveScene(${idx}, 1)" title="Descer fala" ${idx === scenes.length - 1 ? 'disabled style="opacity:0.25; cursor:not-allowed;"' : ''}>▼</button>
                            </div>
                            <span style="font-weight: 800; font-family: 'JetBrains Mono', monospace; color: var(--accent); margin-left: 2px;">#${idx + 1}</span>
                            <div style="display: flex; align-items: center; gap: 4px; margin-left: 4px;">
                                <span style="font-size: 11px; color: var(--text-muted); font-weight: 600;">Painel:</span>
                                <select class="input-inline" style="width: auto; padding: 2px 6px; font-size: 11px; font-weight: 700; color: #10b981; background: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.3);" onchange="handleScenePanelChange(${idx}, this.value)">
                                    ${panelOptions}
                                </select>
                            </div>
                            ${s.is_hero_panel ? '<span style="background: rgba(245, 158, 11, 0.2); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.4); padding: 2px 6px; border-radius: 6px; font-size: 10px; font-weight: 700;">HERO</span>' : ''}
                        </div>
                        <div style="display: flex; align-items: center; gap: 8px;">
                            <span class="badge-voice-pill" id="voice_pill_${idx}">${voiceInfo}</span>
                            <button class="btn-secondary" style="color: #ef4444; border-color: rgba(239,68,68,0.3); padding: 2px 8px; font-size: 11px; line-height: 1.2;" title="Excluir esta fala" onclick="deleteSceneFromPage(${idx})">🗑️</button>
                        </div>
                    </div>

                    <div style="display: grid; grid-template-columns: 1.5fr 1fr; gap: 10px;">
                        <div>
                            <label style="font-size: 11px; font-weight: 700; color: var(--text-muted); display: block; margin-bottom: 4px;">PERSONAGEM</label>
                            <select class="input-inline" id="sel_char_${idx}" onchange="handleSceneCharChange(${idx}, this.value)">
                                ${charOptions}
                            </select>
                        </div>
                        <div>
                            <label style="font-size: 11px; font-weight: 700; color: var(--text-muted); display: block; margin-bottom: 4px;">EMOÇÃO VOCAL</label>
                            <select class="input-inline" id="sel_emotion_${idx}" onchange="updateSceneReviewField(${idx}, 'emotion', this.value)">
                                ${buildOptions(EMOTION_OPTIONS, s.emotion || 'neutro')}
                            </select>
                        </div>
                    </div>

                    <div>
                        <label style="font-size: 11px; font-weight: 700; color: var(--text-muted); display: block; margin-bottom: 4px;">TEXTO DA FALA / NARRAÇÃO</label>
                        <textarea class="input-inline" id="text_scene_${idx}" rows="2" style="resize: vertical; font-size: 13px; line-height: 1.4; user-select: text; -webkit-user-select: text; cursor: text;" draggable="false" onmousedown="event.stopPropagation(); const c = document.getElementById('scene_card_${idx}'); if (c) c.setAttribute('draggable', 'false');" onchange="updateSceneReviewField(${idx}, 'text', this.value)">${(s.text || '').replace(/"/g, '&quot;')}</textarea>
                    </div>

                    <div style="display: flex; gap: 10px; align-items: center; background: rgba(0,0,0,0.25); padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);">
                        <audio id="audio_scene_${idx}" controls style="height: 32px; flex: 1;" src="${s.audio_url || ''}"></audio>
                        <button class="btn-secondary" id="btn_preview_${idx}" style="font-size: 12px; padding: 6px 12px; white-space: nowrap;" onclick="previewSceneAudio(${idx}, this)">
                            🔊 Ouvir / Regerar
                        </button>
                    </div>

                    <details style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">
                        <summary style="cursor: pointer; user-select: none;">Opções Cinematográficas Avançadas (Câmera, SFX, Hero)</summary>
                        <div style="display: grid; grid-template-columns: 1fr 1fr auto; gap: 10px; margin-top: 8px; align-items: center;">
                            <div>
                                <span style="display: block; margin-bottom: 2px;">Câmera:</span>
                                <select class="input-inline" style="font-size: 11px;" onchange="updateSceneReviewField(${idx}, 'camera_motion', this.value)">
                                    ${buildOptions(CAMERA_OPTIONS, s.camera_motion || 'ken_burns_default')}
                                </select>
                            </div>
                            <div>
                                <span style="display: block; margin-bottom: 2px;">SFX Cue:</span>
                                <select class="input-inline" style="font-size: 11px;" onchange="updateSceneReviewField(${idx}, 'sfx_cue', this.value)">
                                    ${buildOptions(SFX_OPTIONS, s.sfx_cue || 'none')}
                                </select>
                            </div>
                            <div style="padding-top: 14px;">
                                <label style="display: flex; align-items: center; gap: 6px; cursor: pointer;">
                                    <input type="checkbox" ${s.is_hero_panel ? 'checked' : ''} onchange="updateSceneReviewField(${idx}, 'is_hero_panel', this.checked)">
                                    Hero Panel
                                </label>
                            </div>
                        </div>
                    </details>
                `;
                list.appendChild(card);
            });

            const bottomBtnDiv = document.createElement("div");
            bottomBtnDiv.style.marginTop = "12px";
            bottomBtnDiv.innerHTML = `
                <button class="btn-secondary" style="width: 100%; padding: 10px; border-style: dashed; display: flex; align-items: center; justify-content: center; gap: 8px; font-weight: 600;" onclick="addNewSceneToPage()">
                    ➕ Adicionar Outra Fala nesta Página
                </button>
            `;
            list.appendChild(bottomBtnDiv);
        }

        function addNewSceneToPage() {
            if (!currentPageReviewData) return;
            syncCurrentPageScenesFromDOM();
            if (!currentPageReviewData.scenes) currentPageReviewData.scenes = [];

            const panelsList = currentPageReviewData.panels || [];
            const defaultPanel = panelsList.length > 0 ? panelsList[0].index : 1;
            const defaultBox = panelsList.length > 0 ? panelsList[0].box : null;

            const newScene = {
                global_index: null,
                character: "Narrador",
                text: "",
                emotion: "neutro",
                camera_motion: "ken_burns_default",
                sfx_cue: "none",
                is_hero_panel: false,
                panel_box: defaultBox,
                panel_index: defaultPanel,
                audio_url: "",
                audio_exists: false,
                is_new: true
            };

            currentPageReviewData.scenes.push(newScene);
            renderPageSceneCards(currentPageReviewData.scenes);

            setTimeout(() => {
                const lastIdx = currentPageReviewData.scenes.length - 1;
                const txt = document.getElementById(`text_scene_${lastIdx}`);
                if (txt) {
                    txt.focus();
                    txt.scrollIntoView({ behavior: 'smooth', block: 'center' });
                }
            }, 100);
        }

        function deleteSceneFromPage(pageIdx) {
            if (!currentPageReviewData || !currentPageReviewData.scenes) return;
            if (confirm("Deseja realmente excluir esta fala da página?")) {
                syncCurrentPageScenesFromDOM();
                currentPageReviewData.scenes.splice(pageIdx, 1);
                renderPageSceneCards(currentPageReviewData.scenes);
            }
        }

        function handleScenePanelChange(pageIdx, panelNum) {
            if (!currentPageReviewData || !currentPageReviewData.scenes[pageIdx]) return;
            const pIdx = parseInt(panelNum);
            const scene = currentPageReviewData.scenes[pageIdx];
            scene.panel_index = pIdx;

            if (currentPageReviewData.panels) {
                const found = currentPageReviewData.panels.find(p => p.index === pIdx);
                if (found) {
                    scene.panel_box = found.box;
                }
            }
            const card = document.getElementById(`scene_card_${pageIdx}`);
            if (card) {
                card.setAttribute("data-panel", pIdx);
            }
            autoSavePagePanels();
        }

        function handleSceneCharChange(pageIdx, val) {
            if (!currentPageReviewData || !currentPageReviewData.scenes[pageIdx]) return;
            if (val === "__NEW__") {
                const name = prompt("Digite o nome do novo personagem:");
                if (!name || !name.trim()) {
                    renderPageSceneCards(currentPageReviewData.scenes);
                    return;
                }
                const cleanName = name.trim();
                if (!currentData.characters_config.characters) {
                    currentData.characters_config.characters = {};
                }
                if (!currentData.characters_config.characters[cleanName]) {
                    currentData.characters_config.characters[cleanName] = {
                        descricao: "Personagem configurado na aprovação visual",
                        engine: "local",
                        voice_id: "iruma_jovem",
                        voice_label: "Jovem Protagonista - Puck (Gemini TTS)",
                        settings: {}
                    };
                    saveCastConfigSilently();
                }
                val = cleanName;
            }

            currentPageReviewData.scenes[pageIdx].character = val;

            const pill = document.getElementById(`voice_pill_${pageIdx}`);
            const charCfg = currentData.characters_config?.characters?.[val];
            if (pill) {
                pill.innerText = charCfg ? (charCfg.voice_label || charCfg.voice_id || "Gemini TTS") : "Voz Automática (Puck/Charon)";
            }
        }

        function updateSceneReviewField(pageIdx, field, val) {
            if (currentPageReviewData && currentPageReviewData.scenes[pageIdx]) {
                currentPageReviewData.scenes[pageIdx][field] = val;
            }
        }

        async function previewSceneAudio(pageIdx, btn) {
            if (!currentPageReviewData || !currentPageReviewData.scenes[pageIdx]) return;
            const scene = currentPageReviewData.scenes[pageIdx];

            const origText = btn.innerHTML;
            btn.innerHTML = "⏳ Sintetizando...";
            btn.disabled = true;

            const charName = document.getElementById(`sel_char_${pageIdx}`)?.value || scene.character;
            const textVal = document.getElementById(`text_scene_${pageIdx}`)?.value || scene.text;
            const emotionVal = document.getElementById(`sel_emotion_${pageIdx}`)?.value || scene.emotion;

            scene.character = charName;
            scene.text = textVal;
            scene.emotion = emotionVal;

            try {
                const res = await fetch(`/api/manga/${currentManga}/${currentChapter}/preview_scene_audio`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        global_index: (scene.global_index !== undefined && scene.global_index !== null) ? scene.global_index : null,
                        character: charName,
                        text: textVal,
                        emotion: emotionVal,
                        save_to_track: true
                    })
                });
                const data = await res.json();
                if (data.status === "ok" && data.audio_url) {
                    scene.audio_url = data.audio_url;
                    if (data.audio_file) scene.audio_file = data.audio_file;
                    const player = document.getElementById(`audio_scene_${pageIdx}`);
                    if (player) {
                        player.src = data.audio_url;
                        await player.play().catch(e => console.log("Audio play notice:", e));
                    }
                } else {
                    alert("Erro ao sintetizar áudio: " + (data.detail || "desconhecido"));
                }
            } catch (err) {
                alert("Falha na requisição de áudio: " + err.message);
            } finally {
                btn.innerHTML = origText;
                btn.disabled = false;
            }
        }

        async function approveCurrentPage() {
            if (!currentPageName) return;

            const btn = document.getElementById("btnApprovePage");
            const origText = btn.innerHTML;
            btn.innerHTML = "⏳ Salvando...";
            btn.disabled = true;

            try {
                const pageScenes = [];
                if (currentPageReviewData && currentPageReviewData.scenes) {
                    currentPageReviewData.scenes.forEach((s, idx) => {
                        const charVal = document.getElementById(`sel_char_${idx}`)?.value || s.character;
                        const emotionVal = document.getElementById(`sel_emotion_${idx}`)?.value || s.emotion;
                        const textVal = document.getElementById(`text_scene_${idx}`)?.value || s.text;

                        pageScenes.push({
                            global_index: s.global_index,
                            character: charVal,
                            text: textVal,
                            emotion: emotionVal,
                            camera_motion: s.camera_motion || "ken_burns_default",
                            sfx_cue: s.sfx_cue || "none",
                            is_hero_panel: !!s.is_hero_panel,
                            panel_index: s.panel_index || 1,
                            panel_box: s.panel_box || (currentPageReviewData.panels?.find(p => p.index === s.panel_index)?.box) || null,
                            audio_url: s.audio_url || "",
                            audio_file: s.audio_file || ""
                        });
                    });
                }

                const payload = {
                    page_name: currentPageName,
                    scenes: pageScenes,
                    panels: currentPageReviewData?.panels || [],
                    characters_config: currentData.characters_config
                };

                const res = await fetch(`/api/manga/${currentManga}/${currentChapter}/approve_page`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload)
                });
                const resData = await res.json();

                if (resData.status === "approved") {
                    await loadApprovalOverview();
                    if (resData.next_page) {
                        await loadPageReview(resData.next_page);
                    } else {
                        alert(`Parabéns! Todas as páginas do capítulo estão aprovadas!`);
                    }
                }
            } catch (err) {
                alert("Erro ao aprovar página: " + err.message);
            } finally {
                btn.innerHTML = origText;
                btn.disabled = false;
            }
        }

        function prevPageApproval() {
            const sel = document.getElementById("approvalPageSelect");
            if (sel && sel.selectedIndex > 0) {
                sel.selectedIndex -= 1;
                loadPageReview(sel.value);
            }
        }

        function nextPageApproval() {
            const sel = document.getElementById("approvalPageSelect");
            if (sel && sel.selectedIndex < sel.options.length - 1) {
                sel.selectedIndex += 1;
                loadPageReview(sel.value);
            }
        }

        function highlightPanelAndScene(panelIdx) {
            document.querySelectorAll(".panel-svg-box").forEach(r => r.classList.remove("highlighted"));
            const rect = document.getElementById(`svg_panel_${panelIdx}`);
            if (rect) rect.classList.add("highlighted");

            document.querySelectorAll(".scene-review-card").forEach(c => {
                if (c.getAttribute("data-panel") == panelIdx) {
                    c.classList.add("card-highlighted");
                } else {
                    c.classList.remove("card-highlighted");
                }
            });
        }

        function scrollToPanelScene(panelIdx) {
            highlightPanelAndScene(panelIdx);
            const card = document.querySelector(`.scene-review-card[data-panel="${panelIdx}"]`);
            if (card) {
                card.scrollIntoView({ behavior: "smooth", block: "nearest" });
            }
        }

        function highlightPanelOnly(panelIdx) {
            document.querySelectorAll(".panel-svg-box").forEach(r => r.classList.remove("highlighted"));
            const rect = document.getElementById(`svg_panel_${panelIdx}`);
            if (rect) rect.classList.add("highlighted");
        }

        function clearHighlights() {
            document.querySelectorAll(".panel-svg-box").forEach(r => r.classList.remove("highlighted"));
            document.querySelectorAll(".scene-review-card").forEach(c => c.classList.remove("card-highlighted"));
        }

        async function init() {
            await checkVoiceStudioStatus();
            await loadMangas();
        }

        async function checkVoiceStudioStatus() {
            try {
                const res = await fetch("/api/voice/status");
                voiceStudioState = await res.json();
                const badge = document.getElementById("voiceStudioBadge");
                if (voiceStudioState.online) {
                    badge.innerText = "RVC: ONLINE";
                    badge.style.color = "#10b981";
                    badge.style.borderColor = "#10b981";
                } else {
                    badge.innerText = "RVC: FALLBACK";
                    badge.style.color = "#f59e0b";
                    badge.style.borderColor = "#f59e0b";
                }
            } catch (e) {}
        }

        async function loadMangas() {
            const res = await fetch("/api/mangas");
            const mangas = await res.json();
            const sel = document.getElementById("mangaSelect");
            sel.innerHTML = "";
            if (mangas.length === 0) {
                currentManga = "";
                currentChapter = "";
                const opt = document.createElement("option");
                opt.value = "";
                opt.innerText = "-- Nenhuma obra (Clique em + Nova Obra) --";
                sel.appendChild(opt);
                document.getElementById("chapterList").innerHTML = "";
                document.getElementById("chapterCount").innerText = "0";
                document.getElementById("diskPathText").innerText = "E:/IdeaForge/projects/manga-narrator/mangas/";
                document.getElementById("rawPathBadge").innerText = "01_raw_pages/";
                renderPages([]);
                renderScenes([]);
                renderCast({ characters: {} });
                return;
            }
            if (!mangas.some(m => m.slug === currentManga)) {
                currentManga = mangas[0].slug;
            }
            mangas.forEach(m => {
                const opt = document.createElement("option");
                opt.value = m.slug;
                opt.innerText = m.name;
                if (m.slug === currentManga) opt.selected = true;
                sel.appendChild(opt);
            });
            await switchManga(currentManga);
        }

        async function switchManga(slug) {
            currentManga = slug;
            const res = await fetch(`/api/manga/${slug}/details`);
            const details = await res.json();

            const list = document.getElementById("chapterList");
            list.innerHTML = "";
            document.getElementById("chapterCount").innerText = details.chapters.length;

            details.chapters.forEach(c => {
                const div = document.createElement("div");
                div.className = "chapter-card " + (c === currentChapter ? "active" : "");
                div.innerHTML = `<span>${c.toUpperCase()}</span> <button class="btn-icon-danger" style="padding: 2px 5px;" onclick="deleteChapter(event, '${c}')">×</button>`;
                div.onclick = (e) => {
                    if (e.target.tagName !== "BUTTON") selectChapter(c);
                };
                list.appendChild(div);
            });

            if (details.chapters.length > 0 && !details.chapters.includes(currentChapter)) {
                currentChapter = details.chapters[0];
            }
            selectChapter(currentChapter);
        }

        async function selectChapter(cap) {
            currentChapter = cap;
            document.querySelectorAll(".chapter-card").forEach(el => {
                el.classList.toggle("active", el.innerText.toLowerCase().includes(cap.toLowerCase()));
            });

            const path = `E:/IdeaForge/projects/manga-narrator/mangas/${currentManga}/${currentChapter}/`;
            document.getElementById("diskPathText").innerText = path;
            document.getElementById("rawPathBadge").innerText = `${path}01_raw_pages/`;

            const res = await fetch(`/api/manga/${currentManga}/${currentChapter}/status`);
            currentData = await res.json();

            renderPages(currentData.pages);
            renderScenes(currentData.scenes);
            renderCast(currentData.characters_config);
            updatePlayers();
            syncPipelineLabels(currentData.pipeline_status);
            await loadApprovalOverview();
        }

        function getSelectedDetectorEngine() {
            const sel = document.getElementById("selDetectorEngine");
            return sel ? sel.value : "koharu";
        }

        function syncPipelineLabels(pipelineStatus) {
            const st = pipelineStatus || currentData?.pipeline_status || {};
            const eng = getSelectedDetectorEngine();
            const engLabel = eng === "koharu" ? "Koharu RF-DETR Seg 2XL" : "YOLO26n ONNX (Fallback)";

            const renderEng = document.getElementById("renderEngineStatus");
            if (renderEng) {
                renderEng.innerText = engLabel;
                renderEng.className = eng === "koharu" ? "status-pill ok" : "status-pill";
            }

            const hasMagi = Boolean(st.has_speaker_map);
            const magiText = hasMagi ? "MAGIv2: Ativo" : "MAGIv2: Pendente";
            ["speakerMapBadge", "renderMagiStatus"].forEach(id => {
                const el = document.getElementById(id);
                if (el) {
                    el.innerText = magiText;
                    el.className = hasMagi ? "status-pill ok" : "status-pill";
                }
            });
        }

        function renderPages(pages) {
            document.getElementById("pagesBadge").innerText = pages.length;
            const container = document.getElementById("pagesContainer");
            container.innerHTML = "";
            pages.forEach(p => {
                const div = document.createElement("div");
                div.className = "page-card";
                div.innerHTML = `
                    <img src="/static_mangas/${currentManga}/${currentChapter}/01_raw_pages/${p}?t=${Date.now()}" alt="${p}">
                    <div class="page-card-actions">
                        <span style="font-size: 11px; font-family: monospace;">${p}</span>
                        <button class="btn-icon-danger" onclick="deletePage('${p}')">Excluir</button>
                    </div>
                `;
                container.appendChild(div);
            });
        }

        function buildOptions(opts, currentVal) {
            return opts.map(o => `<option value="${o}" ${o === currentVal ? 'selected' : ''}>${o}</option>`).join("");
        }

        function renderScenes(scenes) {
            document.getElementById("scenesBadge").innerText = scenes.length;
            const tbody = document.getElementById("scenesBody");
            tbody.innerHTML = "";
            scenes.forEach((s, idx) => {
                const tr = document.createElement("tr");
                const wordsCount = (s.words && s.words.length) ? s.words.length : 0;
                tr.innerHTML = `
                    <td style="font-family: monospace; color: var(--text-muted);">${idx + 1}</td>
                    <td style="font-size: 11px; font-family: monospace;">${s.page_image.split('/').pop()}</td>
                    <td>
                        <input type="text" class="input-inline" value="${s.character}" onchange="updateSceneField(${idx}, 'character', this.value)">
                    </td>
                    <td>
                        <input type="text" class="input-inline" value="${(s.text || '').replace(/"/g, '&quot;')}" onchange="updateSceneField(${idx}, 'text', this.value)">
                    </td>
                    <td>
                        <select class="input-inline" onchange="updateSceneField(${idx}, 'emotion', this.value)">
                            ${buildOptions(EMOTION_OPTIONS, s.emotion || 'neutro')}
                        </select>
                    </td>
                    <td>
                        <select class="input-inline" onchange="updateSceneField(${idx}, 'camera_motion', this.value)">
                            ${buildOptions(CAMERA_OPTIONS, s.camera_motion || 'ken_burns_default')}
                        </select>
                    </td>
                    <td>
                        <select class="input-inline" onchange="updateSceneField(${idx}, 'sfx_cue', this.value)">
                            ${buildOptions(SFX_OPTIONS, s.sfx_cue || 'none')}
                        </select>
                    </td>
                    <td style="text-align: center;">
                        <input type="checkbox" ${s.is_hero_panel ? 'checked' : ''} onchange="updateSceneField(${idx}, 'is_hero_panel', this.checked)">
                    </td>
                    <td style="font-family: monospace; font-size: 11px; color: ${wordsCount > 0 ? '#10b981' : 'var(--text-muted)'};">
                        ${wordsCount}w
                    </td>
                    <td>
                        <button class="btn-icon-danger" onclick="removeScene(${idx})">×</button>
                    </td>
                `;
                tbody.appendChild(tr);
            });
        }

        const ELEVEN_PRESETS = [
            { id: "bIHbv24MWmeRgasZH58o", name: "Will (Jovem Otimista / Expressivo)" },
            { id: "IKne3meq5aSn9XLyUdCD", name: "Charlie (Grave, Confiante / Lorde)" },
            { id: "CwhRBWXzGAHq8TQ4Fs17", name: "Roger (Refinado, Nobre / Casual)" },
            { id: "EXAVITQu4vr4xnSDxMaL", name: "Sarah (Mulher Madura / Confiante)" },
            { id: "FGY2WhTYpPnrIDTdsKH5", name: "Laura (Jovem Entusiasmada / Cômica)" },
            { id: "cgSgspJ2msm6clMCkdW9", name: "Jessica (Brincalhona / Calorosa)" },
            { id: "SOYHLrjzK2X1ezoPC6cr", name: "Harry (Guerreiro Feroz / Intenso)" },
            { id: "TX3LPaxmHKxFdv7VOQHJ", name: "Liam (Jovem Energético)" },
            { id: "JBFqnCBsd6RMkjVDRZzb", name: "George (Narrador Caloroso)" },
            { id: "N2lVS1w4EtoT3dr4eOWO", name: "Callum (Voz Rouca / Trapaceiro)" },
            { id: "pNInz6obpgDQGcFmaJgB", name: "Adam (Dominante, Firme)" },
            { id: "pqHfZKP75CvOlQylNhV4", name: "Bill (Sábio, Idoso Equilibrado)" }
        ];

        const LOCAL_PRESETS = [
            { id: "iruma_jovem", name: "🌟 Jovem Protagonista - Puck (Gemini 3.1/3.8 TTS - Estilo Iruma)" },
            { id: "demonio_sullivan", name: "😈 Lorde Demônio - Charon (Gemini 3.1/3.8 TTS - Estilo Sullivan)" },
            { id: "jovem_energico", name: "⚡ Jovem Nobre & Firme - Fenrir (Gemini 3.1/3.8 TTS - Estilo Asmodeus)" },
            { id: "garota_alegre", name: "🎀 Garota Alegre & Hiperativa - Leda (Gemini 3.1/3.8 TTS - Estilo Clara)" },
            { id: "garota_nobre", name: "👑 Garota Nobre & Imponente - Kore (Gemini 3.1/3.8 TTS - Estilo Ameri)" },
            { id: "narrador_classico", name: "🎙️ Narrador Cinematográfico - Orus (Gemini 3.1/3.8 TTS)" },
            { id: "narradora_suave", name: "📖 Narradora Suave - Aoede (Gemini 3.1/3.8 TTS)" },
            { id: "pai_comico", name: "🤪 Pai Cômico & Despreocupado - Sadachbia (Gemini 3.1/3.8 TTS)" },
            { id: "mae_madura", name: "🌸 Mãe / Mulher Madura - Sulafat (Gemini 3.1/3.8 TTS)" },
            { id: "professor_severo", name: "⚔️ Professor Severo - Alnilam (Gemini 3.1/3.8 TTS - Estilo Kalego)" },
            { id: "monstro_cavernoso", name: "👹 Monstro / Voz Rouca Grave - Algenib (Gemini 3.1/3.8 TTS)" },
            { id: "anciao_sabio", name: "📜 Ancião / Sábio Maduro - Gacrux (Gemini 3.1/3.8 TTS)" },
            { id: "mascote_fofo", name: "🐾 Mascote / Voz Brilhante - Zephyr (Gemini 3.1/3.8 TTS)" },
            { id: "figurante_homem", name: "👥 Figurante Masculino - Achird (Gemini 3.1/3.8 TTS)" },
            { id: "figurante_mulher", name: "🛍️ Figurante Feminino - Vindemiatrix (Gemini 3.1/3.8 TTS)" }
        ];

        const RVC_PRESETS = [
            { id: "iruma_ptbr_v2", name: "🎛️ RVC v2: Suzuki Iruma (Jovem PT-BR v2)" },
            { id: "sullivan_grave_v1", name: "🎛️ RVC v2: Lord Sullivan (Barítono Teatral v1)" },
            { id: "asmodeus_nobre_v1", name: "🎛️ RVC v2: Asmodeus Alice (Nobre Firme v1)" },
            { id: "clara_caotica_v1", name: "🎛️ RVC v2: Clara Valac (Hiperativa v1)" },
            { id: "narrador_epico_ptbr", name: "🎛️ RVC v2: Narrador Cinematográfico PT-BR" },
            { id: "figurante_comico_v1", name: "🎛️ RVC v2: Figurante Cômico PT-BR" }
        ];

        function renderCast(cfg) {
            const container = document.getElementById("castContainer");
            container.innerHTML = "";
            if (!cfg || !cfg.characters) return;

            Object.entries(cfg.characters).forEach(([name, c]) => {
                const isEleven = c.engine === "elevenlabs";
                const isRvc = c.engine === "voice_studio_rvc";
                const div = document.createElement("div");
                div.style.background = "var(--surface-card)";
                div.style.border = "1px solid var(--border)";
                div.style.borderRadius = "10px";
                div.style.padding = "16px";
                div.style.marginBottom = "12px";

                const presets = isEleven ? ELEVEN_PRESETS : (isRvc ? RVC_PRESETS : LOCAL_PRESETS);
                let optionsHtml = presets.map(p => {
                    const sel = (c.voice_id === p.id) ? "selected" : "";
                    return `<option value="${p.id}" ${sel}>${p.name}</option>`;
                }).join("");

                if (!presets.some(p => p.id === c.voice_id)) {
                    optionsHtml += `<option value="${c.voice_id}" selected>Personalizada (${c.voice_id})</option>`;
                }

                div.innerHTML = `
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                        <span style="font-weight: 700; font-size: 15px;">${name}</span>
                        <div style="display: flex; gap: 8px; align-items: center;">
                            <span style="font-size: 11px; font-weight: 700; background: ${isEleven ? 'rgba(99,102,241,0.2)' : 'rgba(16,185,129,0.2)'}; color: ${isEleven ? '#818cf8' : '#10b981'}; padding: 3px 8px; border-radius: 6px;">${c.engine.toUpperCase()}</span>
                            <button class="btn-sm" style="background: rgba(239,68,68,0.2); color: #f87171; border: none; padding: 3px 8px; border-radius: 4px; cursor: pointer;" onclick="deleteCharacter('${name}')">Excluir</button>
                        </div>
                    </div>
                    <div style="font-size: 12px; color: var(--text-muted); margin-bottom: 10px;">${c.descricao || ''}</div>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px;">
                        <div>
                            <label style="font-size: 11px; color: var(--text-muted); display: block; margin-bottom: 4px;">Motor Vocal</label>
                            <select class="select-input" onchange="c.engine = this.value; c.voice_id = (this.value === 'elevenlabs' ? ELEVEN_PRESETS[0].id : (this.value === 'voice_studio_rvc' ? RVC_PRESETS[0].id : LOCAL_PRESETS[0].id)); renderCast(cfg)">
                                <option value="local" ${(!isEleven && !isRvc) ? "selected" : ""}>Local IA & Neural (Gemini TTS Pool + Edge PT-BR)</option>
                                <option value="voice_studio_rvc" ${isRvc ? "selected" : ""}>IdeaForge Voice Studio (RVC v2 :8020)</option>
                                <option value="elevenlabs" ${isEleven ? "selected" : ""}>ElevenLabs (Nuvem / Cota)</option>
                            </select>
                        </div>
                        <div>
                            <label style="font-size: 11px; color: var(--text-muted); display: block; margin-bottom: 4px;">Voz do Personagem</label>
                            <div style="display: flex; gap: 8px; align-items: center;">
                                <select class="select-input" onchange="c.voice_id = this.value; saveCastConfigSilently()">
                                    ${optionsHtml}
                                </select>
                                <button class="btn-secondary" style="white-space: nowrap; padding: 10px 14px;" onclick="previewCharacterVoice('${name}', this)">🔊 Ouvir</button>
                            </div>
                        </div>
                    </div>
                `;
                container.appendChild(div);
            });
        }

        let previewAudioPlayer = new Audio();
        async function previewCharacterVoice(charName, btn) {
            const c = currentData.characters_config.characters[charName];
            if (!c) return;
            const origText = btn.innerText;
            btn.innerText = '⏳ Gerando...';
            btn.disabled = true;
            try {
                const url = `/api/preview_voice?char_name=${encodeURIComponent(charName)}&engine=${encodeURIComponent(c.engine)}&voice_id=${encodeURIComponent(c.voice_id)}&t=${Date.now()}`;
                const res = await fetch(url);
                if (!res.ok) throw new Error('Falha ao sintetizar prévia');
                const blob = await res.blob();
                previewAudioPlayer.pause();
                previewAudioPlayer.src = URL.createObjectURL(blob);
                await previewAudioPlayer.play();
            } catch (err) {
                alert('Erro ao testar voz: ' + err.message);
            } finally {
                btn.innerText = origText;
                btn.disabled = false;
            }
        }

        async function saveCastConfigSilently() {
            await fetch(`/api/manga/${currentManga}/save_cast`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(currentData.characters_config)
            });
        }

        function deleteCharacter(name) {
            if (confirm(`Deseja remover o personagem "${name}" do elenco?`)) {
                delete currentData.characters_config.characters[name];
                renderCast(currentData.characters_config);
                saveCastConfig();
            }
        }

        function promptAddCharacter() {
            const name = prompt("Digite o nome do novo personagem (ex: Asmodeus Alice):");
            if (!name || !name.trim()) return;
            const cleanName = name.trim();
            if (!currentData.characters_config.characters) {
                currentData.characters_config.characters = {};
            }
            if (currentData.characters_config.characters[cleanName]) {
                alert("Este personagem já existe no elenco!");
                return;
            }
            currentData.characters_config.characters[cleanName] = {
                descricao: "Personagem adicionado",
                engine: "local",
                voice_id: "iruma_jovem",
                voice_label: "🌟 Jovem Protagonista - Puck (Gemini TTS)",
                settings: {}
            };
            renderCast(currentData.characters_config);
            saveCastConfig();
        }

        function updatePlayers() {
            const ytUrl = `/static_mangas/${currentManga}/${currentChapter}/04_output/video_perfeito_sincronizado_1080p.mp4?t=${Date.now()}`;
            const ttUrl = `/static_mangas/${currentManga}/${currentChapter}/04_output/video_tiktok_vertical.mp4?t=${Date.now()}`;
            
            document.getElementById("ytSource").src = ytUrl;
            document.getElementById("ytPlayer").load();
            document.getElementById("ytDownload").href = ytUrl;

            document.getElementById("ttSource").src = ttUrl;
            document.getElementById("ttPlayer").load();
            document.getElementById("ttDownload").href = ttUrl;
        }

        function switchTab(tab) {
            currentTab = tab;
            document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.id === `tabbtn_${tab}`));
            document.querySelectorAll(".tab-content").forEach(c => c.classList.toggle("active", c.id === `tab_${tab}`));
            if (tab === "script" && currentScriptMode === "approval") {
                loadApprovalOverview();
            }
        }

        /* ACTIONS */
        async function promptNewManga() {
            const name = prompt("Nome da Obra (ex: Mairimashita Iruma-kun):");
            if (name) {
                const slug = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
                currentManga = slug;
                currentChapter = "cap_001";
                await fetch(`/api/manga/create?slug=${slug}&name=${encodeURIComponent(name)}`, { method: "POST" });
                await loadMangas();
            }
        }

        async function promptNewChapter() {
            const name = prompt("Nome do capítulo (ex: cap_002):", "cap_002");
            if (name) {
                await fetch(`/api/manga/${currentManga}/new_chapter?name=${name}`, { method: "POST" });
                await switchManga(currentManga);
            }
        }

        async function deleteChapter(e, cap) {
            e.stopPropagation();
            if (confirm(`Deseja realmente excluir o ${cap}?`)) {
                await fetch(`/api/manga/${currentManga}/${cap}/delete`, { method: "POST" });
                await switchManga(currentManga);
            }
        }

        async function deleteCurrentManga() {
            if (confirm(`Deseja excluir toda a obra ${currentManga}?`)) {
                await fetch(`/api/manga/${currentManga}/delete_manga`, { method: "POST" });
                await loadMangas();
            }
        }

        async function uploadPages(files) {
            const formData = new FormData();
            for (let f of files) formData.append("files", f);
            await fetch(`/api/manga/${currentManga}/${currentChapter}/upload_pages`, {
                method: "POST",
                body: formData
            });
            selectChapter(currentChapter);
        }

        async function deletePage(fname) {
            if (confirm(`Excluir imagem ${fname}?`)) {
                await fetch(`/api/manga/${currentManga}/${currentChapter}/delete_page?filename=${fname}`, { method: "POST" });
                selectChapter(currentChapter);
            }
        }

        function updateSceneField(idx, field, val) {
            currentData.scenes[idx][field] = val;
        }
        function removeScene(idx) {
            currentData.scenes.splice(idx, 1);
            renderScenes(currentData.scenes);
        }

        async function saveScenesChanges() {
            await fetch(`/api/manga/${currentManga}/${currentChapter}/save_scenes`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(currentData.scenes)
            });
            alert("Roteiro salvo com sucesso!");
        }

        async function alignWhisperChapter(btn) {
            const orig = btn.innerText;
            btn.innerText = "⏳ Alinhando...";
            btn.disabled = true;
            try {
                const res = await fetch(`/api/manga/${currentManga}/${currentChapter}/align_whisper`, { method: "POST" });
                const data = await res.json();
                await selectChapter(currentChapter);
                alert(`Alinhamento concluído: ${data.aligned_tracks}/${data.total_scenes} faixas sincronizadas!`);
            } finally {
                btn.innerText = orig;
                btn.disabled = false;
            }
        }

        async function cleanBalloonsChapter(btn) {
            const orig = btn.innerText;
            btn.innerText = "⏳ Limpando Balões...";
            btn.disabled = true;
            try {
                const res = await fetch(`/api/manga/${currentManga}/${currentChapter}/clean_balloons`, { method: "POST" });
                const data = await res.json();
                alert(`Inpainting concluído: ${data.cleaned_pages} páginas salvas em 01b_cleaned_pages/!`);
            } finally {
                btn.innerText = orig;
                btn.disabled = false;
            }
        }

        async function saveCastConfig() {
            await fetch(`/api/manga/${currentManga}/save_cast`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(currentData.characters_config)
            });
            alert("Elenco salvo com sucesso!");
        }

        let progressInterval = null;

        function startProgressPolling() {
            document.getElementById("globalProgressBox").style.display = "block";
            if (progressInterval) clearInterval(progressInterval);
            progressInterval = setInterval(async () => {
                const res = await fetch("/api/progress");
                const p = await res.json();
                document.getElementById("progressTitle").innerText = p.step || "Processando...";
                document.getElementById("progressPercent").innerText = `${p.percent}%`;
                document.getElementById("progressBar").style.width = `${p.percent}%`;
                document.getElementById("progressDetail").innerText = p.detail || "";

                if (p.percent >= 100) {
                    clearInterval(progressInterval);
                    setTimeout(() => {
                        document.getElementById("globalProgressBox").style.display = "none";
                    }, 4000);
                    selectChapter(currentChapter);
                }
            }, 1000);
        }

        async function trackSpeakersChapter(btn) {
            const orig = btn.innerText;
            btn.innerText = "⏳ Rastreando MAGIv2...";
            btn.disabled = true;
            try {
                const res = await fetch(`/api/manga/${currentManga}/${currentChapter}/track_speakers`, { method: "POST" });
                const data = await res.json();
                await selectChapter(currentChapter);
                alert(`MAGIv2 concluído: ${data.pages_tracked || 0} páginas mapeadas em 01e_speaker_map.json!`);
            } catch (err) {
                alert("Erro ao executar MAGIv2: " + err.message);
            } finally {
                btn.innerText = orig;
                btn.disabled = false;
            }
        }

        async function automatizarTudoUmClique() {
            const count = document.getElementById("pagesBadge").innerText;
            const eng = getSelectedDetectorEngine();
            const engLabel = eng === "koharu" ? "Koharu RF-DETR Seg 2XL" : "YOLO26n ONNX";
            if (confirm(`Iniciar AUTOMAÇÃO COMPLETA (${engLabel} + Roteiro IA + Dublagem PT-BR + Render 1080p) para as ${count} páginas?`)) {
                startProgressPolling();
                await fetch(`/api/manga/${currentManga}/${currentChapter}/process_all_pages?auto_render=youtube&detector_engine=${encodeURIComponent(eng)}`, { method: "POST" });
            }
        }

        async function processarCapituloCompleto() {
            const count = document.getElementById("pagesBadge").innerText;
            const eng = getSelectedDetectorEngine();
            if (confirm(`Deseja iniciar o processamento de quadros e diálogos para as ${count} páginas deste capítulo?`)) {
                startProgressPolling();
                await fetch(`/api/manga/${currentManga}/${currentChapter}/process_all_pages?detector_engine=${encodeURIComponent(eng)}`, { method: "POST" });
            }
        }

        async function triggerRender(type) {
            const useCleaned = document.getElementById("chkUseCleaned").checked;
            const useEnhanced = document.getElementById("chkUseEnhanced").checked;
            const colorizeHero = document.getElementById("chkColorizeHero").checked;
            const motion25d = document.getElementById("chkMotion25d").checked;
            const kineticSubs = document.getElementById("chkKineticSubs").checked;
            const bgmDucking = document.getElementById("chkBgmDucking").checked;
            startProgressPolling();
            const qs = new URLSearchParams({
                type: type,
                use_cleaned: String(useCleaned),
                use_enhanced: String(useEnhanced),
                colorize_hero: String(colorizeHero),
                motion_25d: String(motion25d),
                kinetic_subs: String(kineticSubs),
                bgm_ducking: String(bgmDucking)
            });
            await fetch(`/api/manga/${currentManga}/${currentChapter}/render_format?${qs.toString()}`, { method: "POST" });
        }

        async function openFolderInExplorer() {
            await fetch(`/api/open_folder?path=${encodeURIComponent(`E:/IdeaForge/projects/manga-narrator/mangas/${currentManga}/${currentChapter}`)}`, { method: "POST" });
        }

        init();
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    return HTML_CONTROL_CENTER

@app.get("/api/voice/status")
async def get_voice_studio_status():
    online = await asyncio.to_thread(VOICE_STUDIO.check_health, True)
    voices = await asyncio.to_thread(VOICE_STUDIO.list_remote_voices) if online else []
    return {
        "online": online,
        "base_url": VOICE_STUDIO.base_url,
        "voices": voices
    }

@app.post("/api/manga/{slug}/{cap}/align_whisper")
async def api_align_whisper(slug: str, cap: str):
    return await asyncio.to_thread(align_existing_chapter_audio, slug, cap)

def _clean_chapter_balloons_safe(slug: str, cap: str) -> dict:
    try:
        return clean_chapter_balloons(slug, cap, BASE_DIR)
    finally:
        shutdown_koharu()


def _track_chapter_speakers_safe(slug: str, cap: str, force: bool = False) -> dict:
    from core.speaker_tracker import track_chapter_speakers

    cap_path = os.path.join(MANGAS_DIR, slug, cap)
    raw_dir = os.path.join(cap_path, "01_raw_pages")
    cache_path = os.path.join(cap_path, "01e_speaker_map.json")
    if not os.path.exists(raw_dir):
        return {"status": "empty", "pages_tracked": 0, "cache_file": "01e_speaker_map.json"}

    pages = sorted(
        os.path.join(raw_dir, f)
        for f in os.listdir(raw_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
    )
    if not pages:
        return {"status": "empty", "pages_tracked": 0, "cache_file": "01e_speaker_map.json"}

    if force and os.path.exists(cache_path):
        os.remove(cache_path)

    speaker_map = track_chapter_speakers(pages, cache_path=cache_path)
    return {
        "status": "ok",
        "pages_tracked": len(speaker_map),
        "cache_file": "01e_speaker_map.json",
    }


@app.post("/api/manga/{slug}/{cap}/clean_balloons")
async def api_clean_balloons(slug: str, cap: str):
    return await asyncio.to_thread(_clean_chapter_balloons_safe, slug, cap)


@app.post("/api/manga/{slug}/{cap}/track_speakers")
async def api_track_speakers(slug: str, cap: str, force: bool = False):
    return await asyncio.to_thread(_track_chapter_speakers_safe, slug, cap, force)

@app.get("/api/mangas")
async def get_mangas():
    mangas = []
    if os.path.exists(MANGAS_DIR):
        for item in os.listdir(MANGAS_DIR):
            p = os.path.join(MANGAS_DIR, item)
            if os.path.isdir(p):
                name = item.replace("-", " ").title()
                mangas.append({"slug": item, "name": name})
    return mangas

@app.post("/api/manga/create")
async def create_manga(slug: str, name: str):
    p = os.path.join(MANGAS_DIR, slug)
    os.makedirs(os.path.join(p, "cap_001", "01_raw_pages"), exist_ok=True)
    os.makedirs(os.path.join(p, "cap_001", "03_audio_tracks"), exist_ok=True)
    os.makedirs(os.path.join(p, "cap_001", "04_output"), exist_ok=True)
    cfg = {
        "obra": name,
        "engine_default_narrator": "local",
        "engine_default_characters": "local",
        "characters": {
            "Narrador": {
                "descricao": "Narrador cinematográfico da obra",
                "engine": "local",
                "voice_id": "narrador_classico",
                "voice_label": "narrador_classico"
            }
        }
    }
    with open(os.path.join(p, "obra_characters.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    return {"status": "created"}

@app.get("/api/manga/{slug}/details")
async def get_manga_details(slug: str):
    p = os.path.join(MANGAS_DIR, slug)
    chapters = []
    if os.path.exists(p):
        for it in sorted(os.listdir(p)):
            if it.startswith("cap_") and os.path.isdir(os.path.join(p, it)):
                chapters.append(it)
    return {"slug": slug, "chapters": chapters}

@app.get("/api/manga/{slug}/{cap}/status")
async def get_status(slug: str, cap: str):
    cap_path = os.path.join(MANGAS_DIR, slug, cap)
    raw_dir = os.path.join(cap_path, "01_raw_pages")
    script_path = os.path.join(cap_path, "02_script_analysis.json")
    cast_path = os.path.join(MANGAS_DIR, slug, "obra_characters.json")

    pages = []
    if os.path.exists(raw_dir):
        pages = sorted([f for f in os.listdir(raw_dir) if f.lower().endswith(('.png', '.jpg', '.webp'))])

    scenes = []
    if os.path.exists(script_path):
        data = upgrade_legacy_script_json(script_path)
        scenes = data.get("scenes", [])

    cast = {}
    if os.path.exists(cast_path):
        with open(cast_path, "r", encoding="utf-8") as f:
            cast = json.load(f)

    cleaned_dir = os.path.join(cap_path, "01b_cleaned_pages")
    enhanced_dir = os.path.join(cap_path, "01c_enhanced_pages")
    speaker_map_path = os.path.join(cap_path, "01e_speaker_map.json")

    cleaned_count = len([f for f in os.listdir(cleaned_dir) if f.lower().endswith(('.png', '.jpg', '.webp'))]) if os.path.exists(cleaned_dir) else 0
    enhanced_count = len([f for f in os.listdir(enhanced_dir) if f.lower().endswith(('.png', '.jpg', '.webp'))]) if os.path.exists(enhanced_dir) else 0

    return {
        "slug": slug,
        "chapter": cap,
        "pages": pages,
        "scenes": scenes,
        "characters_config": cast,
        "pipeline_status": {
            "has_speaker_map": os.path.exists(speaker_map_path),
            "cleaned_pages_count": cleaned_count,
            "enhanced_pages_count": enhanced_count,
            "default_detector_engine": os.environ.get("MANGA_DETECTOR_ENGINE", "koharu").lower(),
        },
    }

@app.post("/api/manga/{slug}/new_chapter")
async def new_chapter(slug: str, name: str):
    p = os.path.join(MANGAS_DIR, slug, name)
    for s in ["01_raw_pages", "03_audio_tracks", "04_output"]:
        os.makedirs(os.path.join(p, s), exist_ok=True)
    return {"status": "ok"}

@app.post("/api/manga/{slug}/{cap}/delete")
async def delete_chapter(slug: str, cap: str):
    p = os.path.join(MANGAS_DIR, slug, cap)
    if os.path.exists(p):
        shutil.rmtree(p)
    return {"status": "deleted"}

@app.post("/api/manga/{slug}/delete_manga")
async def delete_manga(slug: str):
    p = os.path.join(MANGAS_DIR, slug)
    if os.path.exists(p):
        shutil.rmtree(p)
    return {"status": "deleted"}

@app.post("/api/manga/{slug}/{cap}/upload_pages")
async def upload_pages(slug: str, cap: str, files: List[UploadFile] = File(...)):
    raw_dir = os.path.join(MANGAS_DIR, slug, cap, "01_raw_pages")
    os.makedirs(raw_dir, exist_ok=True)
    for f in files:
        with open(os.path.join(raw_dir, f.filename), "wb") as out:
            out.write(await f.read())
    return {"status": "ok"}

@app.post("/api/manga/{slug}/{cap}/delete_page")
async def delete_page(slug: str, cap: str, filename: str):
    p = os.path.join(MANGAS_DIR, slug, cap, "01_raw_pages", filename)
    if os.path.exists(p):
        os.remove(p)
    return {"status": "deleted"}

@app.post("/api/manga/{slug}/{cap}/save_scenes")
async def save_scenes(slug: str, cap: str, scenes: list = Body(...)):
    p = os.path.join(MANGAS_DIR, slug, cap, "02_script_analysis.json")
    existing_data = {}
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            existing_data = json.load(f)

    existing_data["chapter_title"] = cap

    # Ensure custom panel boxes are preserved and not overwritten by stale client state
    custom_map = existing_data.get("custom_page_panels", {})
    for s in scenes:
        p_img = s.get("page_image", "")
        p_name = os.path.basename(p_img)
        if p_name in custom_map:
            c_panels = custom_map[p_name]
            p_map = {p["index"]: (p["box"] if isinstance(p, dict) and "box" in p else p) for p in c_panels}
            p_idx = s.get("panel_index", 1)
            if p_idx in p_map:
                s["panel_box"] = p_map[p_idx]

    existing_data["scenes"] = scenes
    with open(p, "w", encoding="utf-8") as f:
        json.dump(existing_data, f, indent=2, ensure_ascii=False)
    return {"status": "ok"}

@app.post("/api/manga/{slug}/save_cast")
async def save_cast(slug: str, config: dict):
    p = os.path.join(MANGAS_DIR, slug, "obra_characters.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    return {"status": "ok"}

@app.post("/api/manga/{slug}/{cap}/process_all_pages")
async def process_all_pages(slug: str, cap: str, auto_render: str = "", detector_engine: str = "koharu"):
    engine = detector_engine.strip().lower()
    if engine not in ("koharu", "yolo"):
        engine = "koharu"
    engine_label = "Koharu RF-DETR Seg 2XL" if engine == "koharu" else "YOLO26n ONNX"

    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump({"step": "Iniciando Automação...", "percent": 5, "detail": f"Disparando pipeline {engine_label} + Gemini"}, f)

    cmd = [
        os.path.join(BASE_DIR, ".venv/Scripts/python.exe"),
        os.path.join(BASE_DIR, "run_gemini_vision.py"),
        slug,
        cap
    ]
    if auto_render:
        cmd.append(auto_render)
    env = os.environ.copy()
    env["MANGA_DETECTOR_ENGINE"] = engine
    subprocess.Popen(cmd, env=env)
    return {"status": "started", "detector_engine": engine}

@app.post("/api/manga/{slug}/{cap}/render_format")
async def render_format(
    slug: str,
    cap: str,
    type: str = "youtube",
    use_cleaned: bool = False,
    use_enhanced: bool = False,
    colorize_hero: bool = False,
    motion_25d: bool = True,
    kinetic_subs: bool = True,
    bgm_ducking: bool = True
):
    cap_dir = os.path.join(MANGAS_DIR, slug, cap)
    out_dir = os.path.join(cap_dir, "04_output")
    os.makedirs(out_dir, exist_ok=True)

    if type == "tiktok":
        out_file = os.path.join(out_dir, "video_tiktok_vertical.mp4")
    else:
        out_file = os.path.join(out_dir, "video_perfeito_sincronizado_1080p.mp4")

    active = []
    if use_enhanced:
        active.append("MangaJaNai 2x HD")
    if motion_25d:
        active.append("2.5D Parallax")
    if kinetic_subs:
        active.append("Legendas Cinéticas + .ASS")
    if bgm_ducking:
        active.append("BGM -14 LUFS")
    active.append("Colorização Hero" if colorize_hero else "100% P&B")
    active.append("Balões Limpos LaMa" if use_cleaned else "Balões Intactos")

    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump({"step": f"Iniciando Render {type.upper()}...", "percent": 5, "detail": " • ".join(active)}, f)

    cmd = [
        os.path.join(BASE_DIR, ".venv/Scripts/python.exe"),
        os.path.join(BASE_DIR, "render_pipeline.py"),
        "--slug", slug,
        "--cap", cap,
        "--format-type", type,
        "--use-cleaned", str(use_cleaned),
        "--kinetic-subs", str(kinetic_subs),
        "--bgm-ducking", str(bgm_ducking),
        "--use-enhanced", str(use_enhanced),
        "--colorize-hero", str(colorize_hero),
        "--motion-25d", str(motion_25d),
    ]
    subprocess.Popen(cmd)
    return {"status": "started", "file": out_file}

@app.post("/api/open_folder")
async def open_folder(path: str):
    norm = os.path.normpath(path)
    if os.path.exists(norm):
        subprocess.Popen(f'explorer "{norm}"')
    return {"status": "opened"}

@app.get("/api/preview_voice")
async def preview_voice(char_name: str = "Personagem", engine: str = "local", voice_id: str = "narrador_classico"):
    from core.voice_engine import synthesize_speech
    os.makedirs(os.path.join(BASE_DIR, "assets", "previews"), exist_ok=True)
    out_mp3 = os.path.join(BASE_DIR, "assets", "previews", f"preview_{voice_id}.mp3")
    sample_text = f"Olá! Eu sou {char_name}, e esta é uma demonstração da minha voz no capítulo!"
    cfg = {"characters": {char_name: {"engine": engine, "voice_id": voice_id}}}
    await synthesize_speech(sample_text, char_name, cfg, out_mp3)
    return FileResponse(out_mp3, media_type="audio/mpeg")

@app.get("/api/manga/{slug}/{cap}/pages_approval_status")
async def get_pages_approval_status(slug: str, cap: str):
    cap_path = os.path.join(MANGAS_DIR, slug, cap)
    raw_dir = os.path.join(cap_path, "01_raw_pages")
    script_path = os.path.join(cap_path, "02_script_analysis.json")

    pages = []
    if os.path.exists(raw_dir):
        pages = sorted([f for f in os.listdir(raw_dir) if f.lower().endswith(('.png', '.jpg', '.webp'))])

    scenes = []
    approved_pages = []
    if os.path.exists(script_path):
        data = upgrade_legacy_script_json(script_path)
        scenes = data.get("scenes", [])
        approved_pages = data.get("approved_pages", [])

    page_stats = []
    for p in pages:
        p_scenes = [s for s in scenes if s.get("page_image", "").endswith(f"/{p}") or s.get("page_image", "") == p]
        is_app = (p in approved_pages) or (len(p_scenes) > 0 and all(s.get("page_approved", False) for s in p_scenes))
        has_audio = len(p_scenes) > 0 and all(s.get("audio_file") and os.path.exists(s.get("audio_file", "")) for s in p_scenes)
        page_stats.append({
            "page_name": p,
            "scenes_count": len(p_scenes),
            "is_approved": is_app,
            "has_audio": has_audio
        })

    approved_count = sum(1 for ps in page_stats if ps["is_approved"])
    return {
        "pages": page_stats,
        "total_pages": len(pages),
        "approved_count": approved_count
    }

@app.get("/api/manga/{slug}/{cap}/page_review")
async def get_page_review(slug: str, cap: str, page_name: str, detector_engine: str | None = None):
    from PIL import Image
    from core.panel_detector import detect_layout_full

    cap_path = os.path.join(MANGAS_DIR, slug, cap)
    page_path = os.path.join(cap_path, "01_raw_pages", page_name)
    script_path = os.path.join(cap_path, "02_script_analysis.json")
    cast_path = os.path.join(MANGAS_DIR, slug, "obra_characters.json")

    if not os.path.exists(page_path):
        raise HTTPException(status_code=404, detail="Page not found")

    with Image.open(page_path) as img:
        img_w, img_h = img.size

    chosen_engine = detector_engine.strip().lower() if detector_engine else None
    if chosen_engine not in ("koharu", "yolo", None):
        chosen_engine = None
    layout_res = await asyncio.to_thread(detect_layout_full, page_path, 0.35, chosen_engine)
    auto_panels = layout_res.get("panels", [])
    detected_engine = layout_res.get("engine", "koharu")

    data = {}
    if os.path.exists(script_path):
        data = upgrade_legacy_script_json(script_path)
    all_scenes = data.get("scenes", [])
    approved_pages = data.get("approved_pages", [])
    custom_panels_map = data.get("custom_page_panels", {})

    custom_panels_raw = custom_panels_map.get(page_name)
    if custom_panels_raw:
        detected_panels = [p["box"] if isinstance(p, dict) and "box" in p else p for p in custom_panels_raw]
    else:
        detected_panels = auto_panels

    cast = {}
    if os.path.exists(cast_path):
        with open(cast_path, "r", encoding="utf-8") as f:
            cast = json.load(f)

    page_scenes = []
    for g_idx, s in enumerate(all_scenes):
        p_img = s.get("page_image", "")
        if p_img.endswith(f"/{page_name}") or p_img == page_name:
            p_box = s.get("panel_box")
            panel_idx = s.get("panel_index")
            if panel_idx is None and p_box and detected_panels:
                for idx, dp in enumerate(detected_panels):
                    if p_box == dp:
                        panel_idx = idx + 1
                        break
                if panel_idx is None:
                    from core.panel_detector import compute_iou_and_containment
                    best_i, best_sc = 1, -1.0
                    for idx, dp in enumerate(detected_panels):
                        iou, cont = compute_iou_and_containment(p_box, dp)
                        sc = iou + cont * 0.5
                        if sc > best_sc:
                            best_sc = sc
                            best_i = idx + 1
                    panel_idx = best_i

            audio_file = s.get("audio_file", "")
            audio_url = ""
            audio_exists = False
            if audio_file and os.path.exists(audio_file):
                audio_exists = True
                audio_name = os.path.basename(audio_file)
                audio_url = f"/static_mangas/{slug}/{cap}/03_audio_tracks/{audio_name}"

            page_scenes.append({
                "global_index": g_idx,
                "character": s.get("character", "Narrador"),
                "text": s.get("text", ""),
                "emotion": s.get("emotion", "neutro"),
                "camera_motion": s.get("camera_motion", "ken_burns_default"),
                "sfx_cue": s.get("sfx_cue", "none"),
                "is_hero_panel": s.get("is_hero_panel", False),
                "panel_box": p_box,
                "panel_index": panel_idx or 1,
                "audio_url": audio_url,
                "audio_exists": audio_exists,
                "words_count": len(s.get("words", []))
            })

    is_approved = (page_name in approved_pages) or (len(page_scenes) > 0 and all(all_scenes[ps["global_index"]].get("page_approved", False) for ps in page_scenes))

    panels_list = []
    for idx, b in enumerate(detected_panels):
        panels_list.append({
            "index": idx + 1,
            "box": b
        })

    auto_list = []
    for idx, b in enumerate(auto_panels):
        auto_list.append({
            "index": idx + 1,
            "box": b
        })

    return {
        "page_name": page_name,
        "page_url": f"/static_mangas/{slug}/{cap}/01_raw_pages/{page_name}",
        "width": img_w,
        "height": img_h,
        "panels": panels_list,
        "auto_panels": auto_list,
        "detected_engine": detected_engine,
        "is_custom_panels": bool(custom_panels_raw),
        "scenes": page_scenes,
        "is_approved": is_approved,
        "characters_config": cast
    }

@app.post("/api/manga/{slug}/{cap}/save_page_panels")
async def save_page_panels(slug: str, cap: str, payload: dict):
    page_name = payload.get("page_name")
    panels = payload.get("panels", [])
    scenes = payload.get("scenes", [])
    cap_path = os.path.join(MANGAS_DIR, slug, cap)
    script_path = os.path.join(cap_path, "02_script_analysis.json")
    if os.path.exists(script_path) and page_name and panels:
        with open(script_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "custom_page_panels" not in data:
            data["custom_page_panels"] = {}
        data["custom_page_panels"][page_name] = panels
        panel_map = {p["index"]: p["box"] for p in panels}

        if scenes:
            page_scenes_map = {s["global_index"]: s for s in scenes if s.get("global_index") is not None}
            for i, s in enumerate(data.get("scenes", [])):
                if i in page_scenes_map:
                    updated_s = page_scenes_map[i]
                    s["panel_index"] = updated_s.get("panel_index", 1)
                    p_idx = s["panel_index"]
                    if p_idx in panel_map:
                        s["panel_box"] = panel_map[p_idx]
                    if "character" in updated_s and updated_s["character"]:
                        s["character"] = updated_s["character"]
                    if "text" in updated_s:
                        s["text"] = updated_s["text"]
                    if "emotion" in updated_s and updated_s["emotion"]:
                        s["emotion"] = updated_s["emotion"]
        else:
            for s in data.get("scenes", []):
                if s.get("page_image", "").endswith(f"/{page_name}") or s.get("page_image", "") == page_name:
                    p_idx = s.get("panel_index")
                    if p_idx and p_idx in panel_map:
                        s["panel_box"] = panel_map[p_idx]

        with open(script_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    return {"status": "ok"}

@app.post("/api/manga/{slug}/{cap}/reset_page_panels")
async def reset_page_panels(slug: str, cap: str, payload: dict):
    page_name = payload.get("page_name")
    cap_path = os.path.join(MANGAS_DIR, slug, cap)
    script_path = os.path.join(cap_path, "02_script_analysis.json")
    if os.path.exists(script_path) and page_name:
        with open(script_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "custom_page_panels" in data and page_name in data["custom_page_panels"]:
            del data["custom_page_panels"][page_name]
            with open(script_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
    return {"status": "ok"}

@app.post("/api/manga/{slug}/{cap}/approve_page")
async def approve_page(slug: str, cap: str, payload: dict):
    page_name = payload.get("page_name")
    scenes_updates = payload.get("scenes", [])
    cast_updates = payload.get("characters_config")
    panels_updates = payload.get("panels", [])

    cap_path = os.path.join(MANGAS_DIR, slug, cap)
    script_path = os.path.join(cap_path, "02_script_analysis.json")
    cast_path = os.path.join(MANGAS_DIR, slug, "obra_characters.json")
    raw_dir = os.path.join(cap_path, "01_raw_pages")

    if os.path.exists(script_path):
        data = upgrade_legacy_script_json(script_path)
        all_scenes = data.get("scenes", [])
        approved_pages = set(data.get("approved_pages", []))

        if panels_updates:
            if "custom_page_panels" not in data:
                data["custom_page_panels"] = {}
            data["custom_page_panels"][page_name] = panels_updates

        panel_map = {p["index"]: p["box"] for p in panels_updates} if panels_updates else {}

        # 1. Encontra índices das cenas atuais da página
        page_indices = [
            i for i, s in enumerate(all_scenes)
            if s.get("page_image", "").endswith(f"/{page_name}") or s.get("page_image", "") == page_name
        ]

        # 2. Constrói nova lista de cenas desta página com atualizações e novas adições
        updated_page_scenes = []
        for s_in in scenes_updates:
            g_idx = s_in.get("global_index")
            existing = all_scenes[g_idx] if (g_idx is not None and isinstance(g_idx, int) and 0 <= g_idx < len(all_scenes)) else {}
            
            entry = dict(existing)
            entry["page_image"] = f"mangas/{slug}/{cap}/01_raw_pages/{page_name}"
            entry["character"] = s_in.get("character", "Narrador")
            entry["text"] = s_in.get("text", "")
            entry["emotion"] = s_in.get("emotion", "neutro")
            entry["camera_motion"] = s_in.get("camera_motion", "ken_burns_default")
            entry["sfx_cue"] = s_in.get("sfx_cue", "none")
            entry["bgm_mood"] = entry.get("bgm_mood", "slice_of_life")
            entry["is_hero_panel"] = bool(s_in.get("is_hero_panel", False))
            entry["page_approved"] = True
            
            p_idx = s_in.get("panel_index")
            if p_idx and p_idx in panel_map:
                entry["panel_box"] = panel_map[p_idx]
            elif s_in.get("panel_box"):
                entry["panel_box"] = s_in.get("panel_box")

            if s_in.get("audio_file"):
                entry["audio_file"] = s_in.get("audio_file")
            if "words" not in entry:
                entry["words"] = []
            updated_page_scenes.append(entry)

        # 3. Substitui ou insere na ordem do capítulo
        if page_indices:
            start_i = min(page_indices)
            end_i = max(page_indices) + 1
            all_scenes = all_scenes[:start_i] + updated_page_scenes + all_scenes[end_i:]
        else:
            all_raw = sorted([f for f in os.listdir(raw_dir) if f.lower().endswith(('.png', '.jpg', '.webp'))]) if os.path.exists(raw_dir) else []
            insert_pos = len(all_scenes)
            if page_name in all_raw:
                p_idx = all_raw.index(page_name)
                for i, s in enumerate(all_scenes):
                    s_page = os.path.basename(s.get("page_image", ""))
                    if s_page in all_raw and all_raw.index(s_page) > p_idx:
                        insert_pos = i
                        break
            all_scenes = all_scenes[:insert_pos] + updated_page_scenes + all_scenes[insert_pos:]

        if page_name:
            approved_pages.add(page_name)
        data["approved_pages"] = sorted(list(approved_pages))
        data["scenes"] = all_scenes

        with open(script_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    if cast_updates and os.path.exists(cast_path):
        with open(cast_path, "w", encoding="utf-8") as f:
            json.dump(cast_updates, f, indent=2, ensure_ascii=False)

    all_pages = sorted([f for f in os.listdir(raw_dir) if f.lower().endswith(('.png', '.jpg', '.webp'))]) if os.path.exists(raw_dir) else []
    next_page = None
    if page_name in all_pages:
        idx = all_pages.index(page_name)
        if idx + 1 < len(all_pages):
            next_page = all_pages[idx + 1]

    return {
        "status": "approved",
        "page_name": page_name,
        "next_page": next_page
    }

@app.post("/api/manga/{slug}/{cap}/preview_scene_audio")
async def preview_scene_audio(slug: str, cap: str, payload: dict):
    from core.voice_engine import synthesize_speech
    import time

    char_name = payload.get("character", "Narrador")
    text = payload.get("text", "")
    emotion = payload.get("emotion", "neutro")
    global_idx = payload.get("global_index")

    cast_path = os.path.join(MANGAS_DIR, slug, "obra_characters.json")
    cast_cfg = {}
    if os.path.exists(cast_path):
        with open(cast_path, "r", encoding="utf-8") as f:
            cast_cfg = json.load(f)

    if payload.get("voice_id"):
        if "characters" not in cast_cfg:
            cast_cfg["characters"] = {}
        cast_cfg["characters"][char_name] = {
            "engine": payload.get("engine", "local"),
            "voice_id": payload.get("voice_id"),
            "voice_label": payload.get("voice_id")
        }

    out_dir = os.path.join(BASE_DIR, "assets", "previews")
    os.makedirs(out_dir, exist_ok=True)
    ts = int(time.time() * 1000)
    out_filename = f"preview_{slug}_{cap}_{char_name}_{ts}.mp3"
    out_path = os.path.join(out_dir, out_filename)

    await synthesize_speech(text, char_name, cast_cfg, out_path, emotion=emotion)
    audio_url = f"/static_previews/{out_filename}?t={ts}"

    target_audio_file = ""
    if payload.get("save_to_track", False):
        cap_audio_dir = os.path.join(MANGAS_DIR, slug, cap, "03_audio_tracks")
        os.makedirs(cap_audio_dir, exist_ok=True)
        script_path = os.path.join(MANGAS_DIR, slug, cap, "02_script_analysis.json")
        
        if os.path.exists(script_path) and global_idx is not None and isinstance(global_idx, int):
            with open(script_path, "r", encoding="utf-8") as f:
                sc_data = json.load(f)
            scenes = sc_data.get("scenes", [])
            if 0 <= global_idx < len(scenes):
                target_file = scenes[global_idx].get("audio_file")
                if not target_file:
                    target_file = os.path.join(cap_audio_dir, f"scene_{global_idx+1:03d}_{char_name}.mp3")
                    scenes[global_idx]["audio_file"] = target_file
                if os.path.exists(out_path):
                    shutil.copyfile(out_path, target_file)
                scenes[global_idx]["character"] = char_name
                scenes[global_idx]["text"] = text
                scenes[global_idx]["emotion"] = emotion
                target_audio_file = target_file
                with open(script_path, "w", encoding="utf-8") as f:
                    json.dump(sc_data, f, indent=2, ensure_ascii=False)
        else:
            perm_filename = f"scene_custom_{char_name}_{ts}.mp3"
            target_file = os.path.join(cap_audio_dir, perm_filename)
            if os.path.exists(out_path):
                shutil.copyfile(out_path, target_file)
            target_audio_file = target_file

    return {
        "status": "ok",
        "audio_url": audio_url,
        "audio_file": target_audio_file
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
