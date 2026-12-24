#!/usr/bin/env python3
"""Sheet Score — audio/YouTube -> ABC score + playback.

Stdlib-only web server (Python 3.10+) that serves the UI and proxies
transcription to the local Python worker (sheetsage_server.py), which is
started automatically if it isn't already running. YouTube links use the
optional yt-dlp / imageio-ffmpeg packages from requirements.txt.

    python server.py        # http://127.0.0.1:8765
"""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
DATA = ROOT / "data"
UPLOADS = DATA / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)

WORKER_URL = os.environ.get("SHEETSAGE_URL", "http://127.0.0.1:8766").rstrip("/")
AUTOSTART = os.environ.get("SHEETSAGE_AUTOSTART", "1") != "0"
PORT = int(os.environ.get("PORT", "8765"))
HOST = os.environ.get("HOST", "127.0.0.1")


def _find_ytdlp() -> list[str] | None:
    """Command prefix to run yt-dlp: YTDLP env, PATH binary, or the pip package."""
    cand = os.environ.get("YTDLP")
    if cand and Path(cand).exists():
        return [cand]
    w = shutil.which("yt-dlp")
    if w:
        return [w]
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        return None
    return [sys.executable, "-m", "yt_dlp"]


def _find_ffmpeg() -> str | None:
    cand = os.environ.get("FFMPEG")
    if cand and Path(cand).exists():
        return cand
    w = shutil.which("ffmpeg")
    if w:
        return w
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:  # noqa: BLE001
        pass
    return None


YTDLP = _find_ytdlp()
FFMPEG = _find_ffmpeg()

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".webm", ".mp4", ".wma"}

CACHE = DATA / "cache"
CACHE.mkdir(parents=True, exist_ok=True)


def cache_key_youtube(url: str) -> str:
    m = re.search(r"(?:v=|youtu\.be/|/shorts/|/embed/|/live/)([A-Za-z0-9_-]{11})", url)
    if m:
        return "yt-" + m.group(1)
    return "yt-" + hashlib.sha1(url.strip().lower().encode("utf-8")).hexdigest()[:20]


def cache_load(key: str) -> dict | None:
    p = CACHE / (key + ".json")
    if not p.exists():
        return None
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    audio = meta.get("audio")
    if not audio or not (UPLOADS / audio).is_file():
        return None
    return meta


def cache_save(key: str, meta: dict) -> None:
    tmp = CACHE / (key + ".json.tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, CACHE / (key + ".json"))


def cached_response(handler: BaseHTTPRequestHandler, meta: dict) -> None:
    json_response(handler, 200, {
        "job": meta.get("job", ""),
        "title": meta.get("title", "Score"),
        "abc": meta.get("abc", ""),
        "audio": f"/api/audio/{meta['audio']}",
        "cached": True,
    })


# --------------------------------------------------------------------------- worker

_worker_proc = None


def worker_health(timeout: float = 3.0) -> dict:
    try:
        with urllib.request.urlopen(WORKER_URL + "/health", timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reachable": False, "error": f"{type(exc).__name__}: {exc}"}


def _worker_python() -> str:
    """Interpreter for the worker: SHEETSAGE_PYTHON, local .venv, or the current one."""
    cand = os.environ.get("SHEETSAGE_PYTHON")
    if cand and Path(cand).exists():
        return cand
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python", "venv/Scripts/python.exe", "venv/bin/python"):
        p = ROOT / rel
        if p.exists():
            return str(p)
    return sys.executable


def ensure_worker() -> None:
    """Start the transcription worker if it isn't running (best effort)."""
    global _worker_proc
    h = worker_health(1.5)
    if h.get("ok"):
        return
    if not AUTOSTART or _worker_proc is not None and _worker_proc.poll() is None:
        return
    script = ROOT / "sheetsage_server.py"
    if not script.is_file():
        return
    env = dict(os.environ)
    try:
        parsed = urllib.parse.urlparse(WORKER_URL)
        if parsed.hostname:
            env.setdefault("SHEETSAGE_HOST", parsed.hostname)
        if parsed.port:
            env.setdefault("SHEETSAGE_PORT", str(parsed.port))
    except ValueError:
        pass
    try:
        _worker_proc = subprocess.Popen(
            [_worker_python(), str(script)],
            cwd=str(ROOT), env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except OSError:
        _worker_proc = None


def run_worker(filepath: Path, timeout_s: int = 900) -> str:
    """Send the audio to the transcription worker."""
    data = filepath.read_bytes()
    req = urllib.request.Request(
        WORKER_URL + "/transcribe?mode=full",
        data=data,
        headers={"Content-Type": "application/octet-stream", "X-Filename": filepath.name},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"Transcription failed ({exc.code}): {detail}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Transcription backend unreachable at {WORKER_URL} ({exc.reason})") from None
    abc = payload.get("abc")
    if not isinstance(abc, str) or not abc:
        raise RuntimeError(f"Unexpected backend response: {payload}")
    return abc


# --------------------------------------------------------------------------- utils

def json_response(handler: BaseHTTPRequestHandler, status: int, obj) -> None:
    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def download_youtube(url: str, out_dir: Path, job_id: str) -> tuple[Path, str]:
    if not YTDLP:
        raise RuntimeError("YouTube support needs yt-dlp: pip install -r requirements.txt")
    out_template = str(out_dir / f"{job_id}.%(ext)s")
    cmd = [
        *YTDLP,
        "--no-playlist",
        "--no-progress",
        "-f", "bestaudio/best",
        "-o", out_template,
        "--print", "before_dl:title:%(title)s",
        "--print", "after_move:filepath",
    ]
    if shutil.which("node"):
        cmd += ["--js-runtimes", "node"]
    cmd.append(url)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        raise RuntimeError("yt-dlp failed: " + " | ".join(tail))
    title = "YouTube audio"
    filepath = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("title:"):
            title = line[len("title:"):].strip() or title
        elif line and not line.startswith("title:") and Path(line).exists():
            filepath = Path(line)
    if filepath is None:
        found = sorted(out_dir.glob(f"{job_id}.*"))
        if not found:
            raise RuntimeError("yt-dlp did not produce a file")
        filepath = found[0]
    return filepath, title


def to_mp3(src: Path, dst: Path) -> Path:
    if src.suffix.lower() == ".mp3":
        return src
    if not FFMPEG:
        return src
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "2", "-ar", "44100", "-b:a", "192k", str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not dst.exists():
        return src
    return dst


def set_title(abc: str, title: str) -> str:
    clean = re.sub(r"[\r\n]+", " ", title).strip()
    if not clean:
        return abc
    if re.search(r"^T:\s*$", abc, re.M):
        return re.sub(r"^T:\s*$", "T:" + clean, abc, count=1, flags=re.M)
    if re.search(r"^T:", abc, re.M):
        return re.sub(r"^T:.*$", "T:" + clean, abc, count=1, flags=re.M)
    return abc


def analyze_audio(filepath: Path, job_id: str) -> dict:
    return {"abc": run_worker(filepath)}


# --------------------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    server_version = "SheetScore/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    # ---- helpers
    def _serve_file(self, path: Path, cache: bool = False):
        if not path.exists() or not path.is_file():
            self.send_error(404, "Not found")
            return
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if path.suffix == ".json":
            ctype = "application/json"
        elif path.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif path.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif path.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif path.suffix == ".svg":
            ctype = "image/svg+xml"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "public, max-age=3600" if cache else "no-cache")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ---- GET
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            return self._serve_file(STATIC / "index.html")
        if path.startswith("/static/"):
            rel = urllib.parse.unquote(path[len("/static/"):])
            target = (STATIC / rel).resolve()
            if not str(target).startswith(str(STATIC.resolve())):
                return self.send_error(403)
            is_asset = rel.startswith(("vendor/", "samples/"))
            return self._serve_file(target, cache=is_asset)
        if path == "/api/health":
            h = worker_health()
            if not h.get("ok"):
                ensure_worker()
                return json_response(self, 200, {
                    "ok": True, "ready": False, "loading": True, "downloading": False,
                    "download_progress": 0, "worker_reachable": False, "model_exists": None,
                    "error": None,
                })
            ready = bool(h.get("loaded"))
            loading = bool(h.get("downloading")) or bool(h.get("model_exists") and not h.get("loaded") and not h.get("load_error"))
            return json_response(self, 200, {
                "ok": True,
                "ready": ready,
                "model_exists": bool(h.get("model_exists")),
                "loading": loading,
                "downloading": bool(h.get("downloading")),
                "download_progress": h.get("download_progress", 0),
                "worker_reachable": True,
                "error": h.get("download_error") or h.get("load_error"),
            })
        if path.startswith("/api/audio/"):
            name = urllib.parse.unquote(path[len("/api/audio/"):])
            target = (UPLOADS / name).resolve()
            if not str(target).startswith(str(UPLOADS.resolve())):
                return self.send_error(403)
            return self._serve_file(target, cache=True)
        self.send_error(404)

    # ---- POST
    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path == "/api/analyze":
            return self.handle_analyze(parsed)
        self.send_error(404)

    def handle_analyze(self, parsed):
        job_id = uuid.uuid4().hex[:12]
        try:
            ensure_worker()
            ctype = self.headers.get("Content-Type", "")
            if ctype.startswith("application/json"):
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
                url = (payload.get("url") or "").strip()
                if not url:
                    return json_response(self, 400, {"error": "Missing url"})
                if not re.match(r"^https?://", url):
                    return json_response(self, 400, {"error": "URL must start with http(s)://"})
                cache_key = cache_key_youtube(url)
                hit = cache_load(cache_key)
                if hit:
                    return cached_response(self, hit)
                title = "YouTube audio"
                raw_path, title = download_youtube(url, UPLOADS, job_id)
                mp3 = to_mp3(raw_path, UPLOADS / f"{job_id}.mp3")
                audio_file = mp3 if mp3 != raw_path else raw_path
                if mp3 != raw_path and raw_path.exists():
                    try:
                        raw_path.unlink()
                    except OSError:
                        pass
                if audio_file.suffix.lower() != ".mp3":
                    audio_file = audio_file.rename(UPLOADS / f"{job_id}{audio_file.suffix.lower()}")
                result = analyze_audio(audio_file, job_id)
                abc = set_title(result["abc"], title)
                cache_save(cache_key, {
                    "key": cache_key, "kind": "youtube", "source": url, "job": job_id,
                    "title": title, "abc": abc, "audio": audio_file.name, "created": int(time.time()),
                })
                return json_response(self, 200, {
                    "job": job_id,
                    "title": title,
                    "abc": abc,
                    "audio": f"/api/audio/{audio_file.name}",
                    "cached": False,
                })
            else:
                filename = urllib.parse.unquote(self.headers.get("X-Filename") or "audio.mp3")
                filename = os.path.basename(filename) or "audio.mp3"
                ext = Path(filename).suffix.lower()
                if ext not in AUDIO_EXTS:
                    return json_response(self, 400, {"error": f"Unsupported audio type: {ext or 'unknown'}"})
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0:
                    return json_response(self, 400, {"error": "Empty upload"})
                if length > 200 * 1024 * 1024:
                    return json_response(self, 413, {"error": "File too large (max 200 MB)"})
                audio_file = UPLOADS / f"{job_id}{ext}"
                hasher = hashlib.sha256()
                remaining = length
                with open(audio_file, "wb") as f:
                    while remaining > 0:
                        chunk = self.rfile.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            break
                        f.write(chunk)
                        hasher.update(chunk)
                        remaining -= len(chunk)
                cache_key = "up-" + hasher.hexdigest()[:20]
                hit = cache_load(cache_key)
                if hit:
                    try:
                        audio_file.unlink()
                    except OSError:
                        pass
                    return cached_response(self, hit)
                title = Path(filename).stem
                mp3 = to_mp3(audio_file, UPLOADS / f"{job_id}.mp3")
                if mp3 != audio_file and audio_file.exists():
                    try:
                        audio_file.unlink()
                    except OSError:
                        pass
                audio_file = mp3
                result = analyze_audio(audio_file, job_id)
                abc = set_title(result["abc"], title)
                cache_save(cache_key, {
                    "key": cache_key, "kind": "upload", "source": filename, "job": job_id,
                    "title": title, "abc": abc, "audio": audio_file.name, "created": int(time.time()),
                })
                return json_response(self, 200, {
                    "job": job_id,
                    "title": title,
                    "abc": abc,
                    "audio": f"/api/audio/{audio_file.name}",
                    "cached": False,
                })
        except Exception as exc:  # noqa: BLE001
            return json_response(self, 500, {"error": str(exc)})


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Sheet Score running at http://{HOST}:{PORT}/")
    print(f"  worker: {WORKER_URL}")
    print(f"  yt-dlp: {' '.join(YTDLP) if YTDLP else 'not found (YouTube disabled)'}")
    print(f"  ffmpeg: {FFMPEG}")
    if AUTOSTART:
        ensure_worker()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
