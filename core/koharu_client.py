import atexit
import glob
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request

BASE_DIR = r"E:\IdeaForge\projects\manga-narrator"
KOHARU_EXE = os.environ.get(
    "KOHARU_EXE",
    os.path.join(BASE_DIR, "assets", "tools", "koharu", "koharu.exe"),
)
KOHARU_HOST = "127.0.0.1"
KOHARU_PORT = int(os.environ.get("KOHARU_PORT", "7878"))
KOHARU_MCP_URL = f"http://{KOHARU_HOST}:{KOHARU_PORT}/mcp"
CACHE_DIR = os.path.join(BASE_DIR, "assets", "cache", "koharu_layout")

_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}

_LOCK = threading.Lock()
_SPAWNED_PROC = None
_SESSION_ID = None
_REQ_ID = 10


def _next_id() -> int:
    global _REQ_ID
    _REQ_ID += 1
    return _REQ_ID


def _is_port_open(port: int = KOHARU_PORT, timeout: float = 0.4) -> bool:
    try:
        with socket.create_connection((KOHARU_HOST, port), timeout=timeout):
            return True
    except OSError:
        return False


def _cache_path_for(image_path: str) -> str:
    abs_p = os.path.abspath(image_path)
    st = os.stat(abs_p)
    sig = f"{abs_p.lower()}|{st.st_size}|{int(st.st_mtime)}|v1"
    h = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]
    return os.path.join(CACHE_DIR, f"{h}.json")


def load_cached_layout(image_path: str) -> dict | None:
    try:
        cpath = _cache_path_for(image_path)
        if os.path.exists(cpath):
            with open(cpath, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return None


def _save_cached_layout(image_path: str, data: dict) -> None:
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        cpath = _cache_path_for(image_path)
        with open(cpath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    except Exception:
        pass


def _post_mcp(payload: dict, sid: str | None = None, timeout: int = 60) -> tuple[str | None, str]:
    headers = dict(_HEADERS)
    if sid:
        headers["Mcp-Session-Id"] = sid
    req = urllib.request.Request(
        KOHARU_MCP_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        new_sid = resp.headers.get("Mcp-Session-Id") or sid
        raw = resp.read().decode("utf-8", errors="replace")
        return new_sid, raw


def _parse_mcp_response(raw: str) -> dict | None:
    raw = raw.strip()
    if not raw:
        return None
    if raw.startswith("{"):
        return json.loads(raw)
    last = None
    for line in raw.splitlines():
        if line.startswith("data:"):
            txt = line[5:].strip()
            if txt:
                last = json.loads(txt)
    return last


def _ensure_server_and_session(seed_image: str | None = None) -> str:
    global _SPAWNED_PROC, _SESSION_ID

    if not _is_port_open():
        _SESSION_ID = None
        if not os.path.exists(KOHARU_EXE):
            raise FileNotFoundError(f"Koharu binary not found: {KOHARU_EXE}")
        cmd = [KOHARU_EXE]
        if seed_image and os.path.exists(seed_image):
            cmd.append(os.path.abspath(seed_image))
        _SPAWNED_PROC = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 25.0:
            if _is_port_open():
                break
            time.sleep(0.25)
        else:
            raise TimeoutError("Koharu MCP server did not open port 7878 within 25s")
        time.sleep(1.5)

    if _SESSION_ID:
        return _SESSION_ID

    sid, _ = _post_mcp(
        {
            "jsonrpc": "2.0",
            "id": _next_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "manga-narrator", "version": "1.0"},
            },
        }
    )
    _post_mcp({"jsonrpc": "2.0", "method": "notifications/initialized"}, sid)
    _SESSION_ID = sid
    return sid


def _call_tool(name: str, arguments: dict | None = None, timeout: int = 60):
    global _SESSION_ID
    sid = _ensure_server_and_session()
    try:
        _, raw = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": _next_id(),
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            },
            sid,
            timeout=timeout,
        )
    except Exception:
        # Reset session once on transport/session error and retry
        _SESSION_ID = None
        sid = _ensure_server_and_session()
        _, raw = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": _next_id(),
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            },
            sid,
            timeout=timeout,
        )

    res = _parse_mcp_response(raw)
    if not res:
        return None
    result = res.get("result", {})
    content = result.get("content", [])
    texts = [c.get("text", "") for c in content if c.get("type") == "text"]
    joined = "\n".join(texts)
    if result.get("isError"):
        raise RuntimeError(f"Koharu MCP tool '{name}' failed: {joined}")
    try:
        return json.loads(joined)
    except Exception:
        return joined


def _extract_boxes_from_page(page_data: dict) -> dict:
    size = page_data.get("size", {})
    w = int(size.get("width", 0))
    h = int(size.get("height", 0))

    panels: list[list[int]] = []
    balloons: list[list[int]] = []
    text_boxes: list[list[int]] = []
    sfx_boxes: list[list[int]] = []

    def _to_yxyx(bounds: dict | None) -> list[int] | None:
        if not bounds:
            return None
        x1 = int(round(bounds.get("x", 0)))
        y1 = int(round(bounds.get("y", 0)))
        x2 = int(round(bounds.get("x", 0) + bounds.get("width", 0)))
        y2 = int(round(bounds.get("y", 0) + bounds.get("height", 0)))
        if w > 0 and h > 0:
            x1 = max(0, min(w, x1))
            x2 = max(0, min(w, x2))
            y1 = max(0, min(h, y1))
            y2 = max(0, min(h, y2))
        if (x2 - x1) < 2 or (y2 - y1) < 2:
            return None
        return [y1, x1, y2, x2]

    def _walk(layers: list[dict]):
        for layer in layers:
            kind = layer.get("kind")
            if kind == "panel":
                box = _to_yxyx(layer.get("bounds"))
                if box:
                    panels.append(box)
            elif kind == "balloon":
                box = _to_yxyx(layer.get("bounds"))
                if box:
                    balloons.append(box)
            elif kind == "block":
                role = layer.get("role", "text")
                b = (
                    layer.get("source", {})
                    .get("frame", {})
                    .get("box", {})
                    .get("bounds")
                )
                box = _to_yxyx(b)
                if box:
                    if role == "text":
                        text_boxes.append(box)
                    else:
                        sfx_boxes.append(box)
            _walk(layer.get("children", []))

    _walk(page_data.get("layers", []))
    return {
        "engine": "koharu",
        "image_size": [h, w],
        "panels": panels,
        "balloons": balloons,
        "text_boxes": text_boxes,
        "sfx_boxes": sfx_boxes,
    }


def _import_temp_page(abs_path: str) -> str:
    before_proj = _call_tool("get_project")
    before_ids = {p["id"] for p in (before_proj or {}).get("pages", [])}
    _call_tool("import", {"paths": [abs_path]})
    after_proj = _call_tool("get_project")
    after_pages = (after_proj or {}).get("pages", [])
    new_pages = [p["id"] for p in after_pages if p["id"] not in before_ids]
    if new_pages:
        return new_pages[-1]
    if after_pages:
        return after_pages[-1]["id"]
    raise RuntimeError("Koharu project has no pages after import")


def _run_and_wait_page(page_id: str, stages: list[str], t0: float, max_wait_s: float) -> None:
    run_res = _call_tool(
        "run",
        {"target": {"pages": [page_id]}, "stages": stages},
    )
    if isinstance(run_res, int):
        run_id = run_res
    elif isinstance(run_res, dict) and "run" in run_res:
        run_id = int(run_res["run"])
    else:
        m = re.search(r"\b(\d+)\b", str(run_res))
        if not m:
            raise RuntimeError(f"Unexpected Koharu run response: {run_res}")
        run_id = int(m.group(1))

    while time.perf_counter() - t0 < max_wait_s:
        events = _call_tool("wait", {"run": run_id}, timeout=60)
        if isinstance(events, list):
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                if ev.get("kind") == "failed":
                    raise RuntimeError(f"Koharu stage failed ({stages}): {ev}")
                if ev.get("kind") == "ended":
                    outcome = ev.get("outcome") or {}
                    if isinstance(outcome, dict) and outcome.get("kind") == "failed":
                        raise RuntimeError(f"Koharu run failed ({stages}): {ev}")
                    return
        elif isinstance(events, str) and "ended" in events.lower():
            return
    raise TimeoutError(f"Koharu run ({stages}) timed out after {max_wait_s}s")


def _remove_temp_page(page_id: str) -> None:
    try:
        _call_tool(
            "edit",
            {
                "label": "cleanup_temp_page",
                "ops": [{"op": "remove_page", "page": page_id}],
            },
        )
    except Exception:
        pass


def detect_layout_koharu(image_path: str, use_cache: bool = True, max_wait_s: float = 240.0) -> dict:
    """
    Runs Koharu's RF-DETR Seg 2XL layout detection on a manga page via local MCP.
    Returns dict with panels, balloons, text_boxes, sfx_boxes in [ymin, xmin, ymax, xmax]
    ordered in Koharu's native Japanese reading order.
    """
    abs_path = os.path.abspath(image_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Image not found: {abs_path}")

    if use_cache:
        cached = load_cached_layout(abs_path)
        if cached is not None:
            return cached

    with _LOCK:
        if use_cache:
            cached = load_cached_layout(abs_path)
            if cached is not None:
                return cached

        t0 = time.perf_counter()
        _ensure_server_and_session(seed_image=abs_path)
        page_id = _import_temp_page(abs_path)
        try:
            _run_and_wait_page(page_id, ["detect"], t0, max_wait_s)
            page_data = _call_tool("get_page", {"page": page_id})
            parsed = _extract_boxes_from_page(page_data or {})
            parsed["elapsed_s"] = round(time.perf_counter() - t0, 3)
            _save_cached_layout(abs_path, parsed)
            return parsed
        finally:
            _remove_temp_page(page_id)


def clean_page_koharu(image_path: str, output_path: str, max_wait_s: float = 360.0) -> bool:
    """
    Runs Koharu's detect + LaMa neural inpainting on a manga page via local MCP
    and exports the cleaned image as PNG to output_path.
    Also caches the detected layout for panel_detector reuse.
    """
    abs_path = os.path.abspath(image_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Image not found: {abs_path}")

    with _LOCK:
        t0 = time.perf_counter()
        _ensure_server_and_session(seed_image=abs_path)
        page_id = _import_temp_page(abs_path)
        tmp_dir = tempfile.mkdtemp(prefix="koharu_export_")
        try:
            _run_and_wait_page(page_id, ["detect", "inpaint"], t0, max_wait_s)

            # Save detected layout into cache so panel_detector skips re-running detect
            try:
                page_data = _call_tool("get_page", {"page": page_id})
                parsed = _extract_boxes_from_page(page_data or {})
                parsed["elapsed_s"] = round(time.perf_counter() - t0, 3)
                _save_cached_layout(abs_path, parsed)
            except Exception:
                pass

            _call_tool(
                "export",
                {
                    "destination": tmp_dir,
                    "pages": [page_id],
                    "format": {"images": "png"},
                },
                timeout=120,
            )
            exported = sorted(glob.glob(os.path.join(tmp_dir, "*.png")))
            if not exported:
                return False
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            shutil.copy2(exported[0], output_path)
            return os.path.exists(output_path) and os.path.getsize(output_path) > 1024
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            _remove_temp_page(page_id)


def shutdown_koharu() -> None:
    global _SPAWNED_PROC, _SESSION_ID
    if _SPAWNED_PROC is not None:
        try:
            _SPAWNED_PROC.terminate()
            _SPAWNED_PROC.wait(timeout=5)
        except Exception:
            try:
                _SPAWNED_PROC.kill()
            except Exception:
                pass
        _SPAWNED_PROC = None
        _SESSION_ID = None


atexit.register(shutdown_koharu)
