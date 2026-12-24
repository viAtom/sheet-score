# Sheet Score

Turn an audio file or a YouTube link into a playable sheet-music score. Everything runs locally: the audio is transcribed to ABC notation by [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) (run directly in Python), rendered in the browser with abcjs, and played back with per-line instruments and a moving highlight.

> ## ⚠️ Disclaimer — only use music you have the rights to
>
> **Do not use this tool on a song unless you hold the full credits/rights for it** — for example music you composed or own, music you have a complete licence for, or music in the public domain.
>
> Uploading a file or pasting a YouTube link does not give you any rights to the underlying composition, lyrics, recording, or arrangement. Producing a score from a copyrighted song you do not have the rights to is not authorised by this project, and you are solely responsible for how you use the output. The authors provide this software as-is, without warranty, and accept no liability for misuse.

## Quick start

```sh
pip install -r requirements.txt          # torch, safetensors, soundfile, numpy, yt-dlp[default], imageio-ffmpeg
python download_model.py                 # fetch the model (~1.39 GB, one time)
python server.py                         # http://127.0.0.1:8765
```

PyTorch from PyPI is CPU-only on Windows/Linux. For GPU transcription (a few seconds per song instead of several minutes), install the CUDA wheel first, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu128`, then `pip install -r requirements.txt`. The worker picks CUDA, then Apple MPS, then CPU automatically (`SHEETSAGE_DEVICE=cuda|mps|cpu` forces one).

`server.py` starts the transcription worker (`sheetsage_server.py`) automatically on first use. The worker downloads the model on first start if `models/sheetsage2_bf16.safetensors` is missing (set `SHEETSAGE_AUTO_DOWNLOAD=0` to disable). The badge in the top-right shows **Backend ready** once the model is loaded (first load takes a few seconds on GPU, ~35 s on CPU).

YouTube links use the `yt-dlp` Python package installed by `requirements.txt` (or an external binary via `YTDLP=/path/to/yt-dlp`, or `yt-dlp` on PATH). Audio conversion to MP3 uses `imageio-ffmpeg`'s bundled ffmpeg (or `FFMPEG=/path/to/ffmpeg`, or `ffmpeg` on PATH). Uploaded audio files need neither.

The transcription worker needs a Python with PyTorch. `server.py` uses the interpreter it was started with unless `SHEETSAGE_PYTHON` or a local `.venv/` points elsewhere.

## What you get

- Upload an audio file (MP3, WAV, FLAC, M4A, OGG, … max 200 MB) or paste a YouTube URL.
- The score appears as engraved sheet music (melody lines + chord symbols).
- Play it back from local royalty-free instrument samples (FluidR3_GM, CC BY 3.0, Frank Wen). Pick an instrument per line, rename lines (updates the staff labels), transpose by semitones (−12…+12, affects notation, chords and playback).
- The played note turns red with a dotted red playhead; the active staff is highlighted.
- Download the `.abc` source.
- Results are cached in `data/cache/` — re-uploading the same file or the same YouTube video returns instantly (`from cache`). Delete a JSON file there to force re-transcription.

## Disclaimer

Only transcribe music you have the full credits/rights for (your own music, fully licensed music, or public domain). A score generated from a copyrighted recording you don't own or license is not covered by any permission from this project. See the disclaimer at the top.

## Files

- `server.py` — stdlib HTTP server and UI host; proxies transcription to the worker, handles uploads, YouTube extraction (yt-dlp), the cache, and `/api/health`.
- `sheetsage_server.py` — transcription worker (`POST /transcribe`, `GET /health`); loads the model once, serializes requests.
- `sheetsage2/` — standalone SheetSage2 implementation (pure PyTorch, no ComfyUI):
  - `model.py` — `SheetSage2Model.from_file(...)` / `.transcribe(waveform, sample_rate)`.
  - `sheetsage2.py`, `mert2.py` — model code (port of ComfyUI's implementation; same weights/math).
  - `sheetsage2_abc.py` — decoded events → two-voice ABC.
  - `audio.py` — sinc resampler; `ops.py` — layer namespace; `constants.py` — model URL/size/SHA-256.
- `download_model.py` — downloads `models/sheetsage2_bf16.safetensors` and verifies size + SHA-256.
- `static/` — `index.html`, `app.js`, `style.css`, `vendor/abcjs-basic-min.js` (abcjs 6.4.4, MIT), `samples/*.json` (32 instruments × 88 notes).

## Model

- Weights: `models/sheetsage2_bf16.safetensors` (1,386,868,122 bytes, sha256 `5fd960ce…b6adc5`) from `Comfy-Org/YuE2` on Hugging Face — the merged BF16 conversion of `m-a-p/SheetSage2` + `m-a-p/MERT-v2-FullSong`.
- License: SheetSage2 is CC BY-NC 4.0 (non-commercial). Using the model's output is also subject to the rights of the music you feed it — see the disclaimer at the top.
- Environment overrides: `PORT`, `HOST`, `SHEETSAGE_URL` (worker URL, default `http://127.0.0.1:8766`), `SHEETSAGE_AUTOSTART`, `SHEETSAGE_PYTHON`, `SHEETSAGE_MODEL`, `SHEETSAGE_DEVICE` (`cuda`/`mps`/`cpu`), `SHEETSAGE_AUTO_DOWNLOAD`, `YTDLP`, `FFMPEG`.
- Without `yt-dlp` installed, YouTube requests fail with an explicit message; uploaded files still work.
