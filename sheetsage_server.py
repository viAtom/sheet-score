#!/usr/bin/env python3
"""Transcription worker: runs the standalone SheetSage2 model in plain Python.

    python sheetsage_server.py            # http://127.0.0.1:8766

Needs: torch, safetensors, soundfile, numpy (see requirements.txt).
The model weights (models/sheetsage2_bf16.safetensors, ~1.39 GB) are downloaded
automatically on first start if missing, or explicitly with download_model.py.

HTTP API:
    GET  /health                 -> model status
    POST /transcribe?mode=full   -> raw audio body (X-Filename header) -> {"abc", ...}
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HOST = os.environ.get("SHEETSAGE_HOST", "127.0.0.1")
PORT = int(os.environ.get("SHEETSAGE_PORT", "8766"))
MODEL_PATH = Path(os.environ.get("SHEETSAGE_MODEL", str(ROOT / "models" / "sheetsage2_bf16.safetensors")))
DEVICE = os.environ.get("SHEETSAGE_DEVICE", "").strip()  # "", "cuda", "mps", "cpu"
AUTO_DOWNLOAD = os.environ.get("SHEETSAGE_AUTO_DOWNLOAD", "1") != "0"

_lock = threading.Lock()
_state = {
    "model": None,
    "load_error": None,
    "downloading": False,
    "download_progress": 0.0,
    "download_error": None,
}


# --------------------------------------------------------------------------- model file

def _model_info():
    from sheetsage2.constants import MODEL_SHA256, MODEL_SIZE
    return MODEL_SIZE, MODEL_SHA256


def _file_ok(path: Path) -> bool:
    size, _ = _model_info()
    try:
        return path.is_file() and path.stat().st_size == size
    except OSError:
        return False


def download_model(dest: Path | None = None, url: str | None = None) -> Path:
    """Download the SheetSage2 weights with progress, verifying size and SHA-256."""
    import hashlib
    from sheetsage2.constants import MODEL_URL, MODEL_SHA256, MODEL_SIZE

    dest = dest or MODEL_PATH
    url = url or MODEL_URL
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    _state["downloading"] = True
    _state["download_progress"] = 0.0
    _state["download_error"] = None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "sheet-score/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
            total = int(resp.headers.get("Content-Length") or MODEL_SIZE)
            done = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                _state["download_progress"] = done / total if total else 0.0
                if done % (64 * 1024 * 1024) < 1024 * 1024:
                    print(f"  model download: {done / 1048576:.0f} / {total / 1048576:.0f} MB", flush=True)
        size = tmp.stat().st_size
        if size != MODEL_SIZE:
            raise RuntimeError(f"unexpected size {size} (expected {MODEL_SIZE})")
        h = hashlib.sha256()
        with open(tmp, "rb") as f:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != MODEL_SHA256:
            raise RuntimeError("checksum mismatch after download")
        os.replace(tmp, dest)
        _state["download_progress"] = 1.0
        return dest
    except Exception as exc:  # noqa: BLE001
        _state["download_error"] = f"{type(exc).__name__}: {exc}"
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    finally:
        _state["downloading"] = False


def _ensure_model_file() -> bool:
    if _file_ok(MODEL_PATH):
        return True
    if not AUTO_DOWNLOAD:
        return False
    print(f"  model not found at {MODEL_PATH} — downloading…", flush=True)
    download_model()
    print("  download complete", flush=True)
    return True


# --------------------------------------------------------------------------- model

def _load_model():
    if _state["model"] is not None:
        return _state["model"]
    if _state["load_error"] is not None:
        raise RuntimeError(_state["load_error"])
    try:
        import torch
        from sheetsage2.model import SheetSage2Model

        device = DEVICE or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        model = SheetSage2Model.from_file(str(MODEL_PATH), device=device)
        _state["model"] = model
        return model
    except Exception as exc:  # noqa: BLE001
        _state["load_error"] = f"{type(exc).__name__}: {exc}"
        raise


def _decode_audio(raw: bytes, filename: str):
    """Decode audio bytes into a [channels, samples] float32 tensor."""
    import tempfile
    import numpy as np
    import soundfile as sf
    import torch

    ext = Path(filename or "audio.mp3").suffix.lower() or ".mp3"
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
            f.write(raw)
            tmp = f.name
        data, sr = sf.read(tmp, dtype="float32", always_2d=True)
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    return torch.from_numpy(np.ascontiguousarray(data.T)), int(sr)


def transcribe(raw: bytes, filename: str, melody_only: bool) -> dict:
    t0 = time.time()
    model = _load_model()
    wav, sr = _decode_audio(raw, filename)
    with _lock:
        abc = model.transcribe(wav, sr, melody_only=melody_only)
    return {"abc": abc, "duration": round(wav.shape[-1] / sr, 2), "elapsed": round(time.time() - t0, 2)}


# --------------------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    server_version = "SheetScoreBackend/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _json(self, status: int, obj) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/health":
            model = _state["model"]
            info = {
                "ok": True,
                "model_exists": _file_ok(MODEL_PATH),
                "model_path": str(MODEL_PATH),
                "loaded": model is not None,
                "downloading": _state["downloading"],
                "download_progress": round(_state["download_progress"], 3),
                "download_error": _state["download_error"],
                "load_error": _state["load_error"],
                "device": DEVICE or "auto",
            }
            if model is not None:
                try:
                    info["device"] = str(model.device)
                except Exception:  # noqa: BLE001
                    pass
            return self._json(200, info)
        self.send_error(404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/transcribe":
            return self.send_error(404)
        try:
            qs = urllib.parse.parse_qs(parsed.query)
            mode = (qs.get("mode") or ["full"])[0]
            melody_only = mode == "melody"
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return self._json(400, {"error": "Empty body"})
            raw = self.rfile.read(length)
            filename = urllib.parse.unquote(self.headers.get("X-Filename") or "audio.mp3")
            result = transcribe(raw, filename, melody_only)
            return self._json(200, result)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})


def _startup():
    if not _file_ok(MODEL_PATH):
        if not AUTO_DOWNLOAD:
            print(f"  model missing: {MODEL_PATH} (auto-download disabled)", file=sys.stderr, flush=True)
            return
        try:
            _ensure_model_file()
        except Exception as exc:  # noqa: BLE001
            print(f"  model download failed: {exc}", file=sys.stderr, flush=True)
            return
    print("  loading model…", flush=True)
    try:
        _load_model()
        print("  model loaded", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  model load failed (will retry on request): {exc}", file=sys.stderr, flush=True)


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Sheet Score backend at http://{HOST}:{PORT}/")
    print(f"  model : {MODEL_PATH}")
    threading.Thread(target=_startup, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
