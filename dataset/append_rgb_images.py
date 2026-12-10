"""Fast incremental appender: decodes 1,500 local .jpg images to 24x24 RGB raw bytes (0xA6) and appends to bitllm_corpus.bin."""
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

OUT_DIR = Path(r"C:\Leisure\BinaryLLM\dataset")
CORPUS_PATH = OUT_DIR / "bitllm_corpus.bin"
MANIFEST_PATH = OUT_DIR / "manifest.json"
IMAGE_DIRS = [
    r"C:\Users\nguye\OneDrive - National University of Singapore\Machine Learning",
    r"C:\Users\nguye\OneDrive - National University of Singapore\ClaudeProjects",
]
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "site-packages"}
IMG_HDR = 0xA6
EOF_BYTE = 0xFF
SIZE = 24
TARGET_IMAGES = 1500


def byte_entropy(data: bytes) -> float:
    arr = np.frombuffer(data, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    probs = counts[counts > 0] / len(arr)
    return float(-(probs * np.log2(probs)).sum())


def decode_one(fp: Path) -> bytes | None:
    try:
        with Image.open(fp) as im:
            rgb = im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            raw = rgb.tobytes()
        return bytes([IMG_HDR]) + f"<rgb:{SIZE}x{SIZE}>\n".encode("utf-8") + raw + bytes([EOF_BYTE])
    except Exception:
        return None


def main():
    candidates = []
    for base in IMAGE_DIRS:
        p = Path(base)
        if not p.exists():
            continue
        for root, dirs, files in os.walk(p):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for fn in files:
                if fn.lower().endswith((".jpg", ".jpeg")):
                    candidates.append(Path(root) / fn)
                    if len(candidates) >= TARGET_IMAGES * 2:
                        break
            if len(candidates) >= TARGET_IMAGES * 2:
                break
        if len(candidates) >= TARGET_IMAGES * 2:
            break

    print(f"Found {len(candidates)} candidate JPGs, decoding {TARGET_IMAGES} to {SIZE}x{SIZE} RGB...", flush=True)
    rng = random.Random(42)
    rng.shuffle(candidates)
    selected = candidates[:TARGET_IMAGES]

    buf = bytearray()
    n_ok = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        for res in pool.map(decode_one, selected):
            if res is not None:
                buf.extend(res)
                n_ok += 1
                if n_ok % 500 == 0:
                    print(f"  Decoded {n_ok}/{TARGET_IMAGES} images...", flush=True)

    # Append to existing corpus (or replace if 0xA6 already present)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if "image_rgb" in manifest.get("domains", {}):
        # Trim old image_rgb tail before appending fresh
        old_bytes = manifest["domains"]["image_rgb"]["bytes"]
        base_data = CORPUS_PATH.read_bytes()[:-old_bytes]
        CORPUS_PATH.write_bytes(base_data + buf)
    else:
        with open(CORPUS_PATH, "ab") as f:
            f.write(buf)

    total_bytes = CORPUS_PATH.stat().st_size
    img_stats = {
        "images": n_ok,
        "resolution": f"{SIZE}x{SIZE}x3",
        "bytes": len(buf),
        "entropy": round(byte_entropy(bytes(buf)), 3),
    }
    manifest["framing"]["image_rgb"] = f"0x{IMG_HDR:02X}"
    manifest["domains"]["image_rgb"] = img_stats
    manifest["total_bytes"] = total_bytes
    manifest["total_bits"] = total_bytes * 8
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[0xA6 RGB Img] {img_stats}", flush=True)
    print(f"Updated corpus: {CORPUS_PATH} ({total_bytes/1e6:.2f} MB = {total_bytes*8:,} bits)", flush=True)


if __name__ == "__main__":
    main()
