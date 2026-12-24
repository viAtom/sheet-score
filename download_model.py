#!/usr/bin/env python3
"""Download the SheetSage2 weights (models/sheetsage2_bf16.safetensors, ~1.39 GB).

    python download_model.py [--dest PATH] [--url URL] [--force]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    from sheetsage2.constants import MODEL_SHA256, MODEL_SIZE, MODEL_URL

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=str(ROOT / "models" / "sheetsage2_bf16.safetensors"))
    ap.add_argument("--url", default=MODEL_URL)
    ap.add_argument("--force", action="store_true", help="re-download even if the file looks valid")
    args = ap.parse_args()

    dest = Path(args.dest)
    if not args.force and dest.is_file() and dest.stat().st_size == MODEL_SIZE:
        print(f"Already present: {dest} ({MODEL_SIZE / 1048576:.0f} MB)")
        return

    import sheetsage_server
    sheetsage_server.MODEL_PATH = dest
    print(f"Downloading {MODEL_URL}")
    print(f"  -> {dest} ({MODEL_SIZE / 1048576:.0f} MB, sha256 {MODEL_SHA256[:16]}…)")
    sheetsage_server.download_model(dest, args.url)
    print("Done.")


if __name__ == "__main__":
    main()
