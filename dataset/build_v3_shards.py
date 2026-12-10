"""Build 4 Domain-Balanced Shards in dataset/v3/ for Omni-Modal BitLLM v3:
  - text_qa.bin    (0xA1 YouTube, 0xA7 TinyStories, 0xA8 Alpaca Q&A)
  - code.bin       (0xA2 GitHub, 0xA3 Local, 0xA4 Embedded C, 0xA9 CodeAlpaca + python-codes-25k)
  - music.bin      (0xA5 MuseScore .mscx + HuggingFace irishman ABC notation)
  - images_rgb.bin (0xA6 1,500 local 24x24 RGB images; Colab script auto-adds 20K CIFAR-10 RGB!)
"""

import json
import random
import re
import urllib.request
from pathlib import Path

OUT_DIR = Path(r"C:\Leisure\BinaryLLM\dataset")
RAW_DIR = OUT_DIR / "raw"
V3_DIR = OUT_DIR / "v3"
V3_DIR.mkdir(parents=True, exist_ok=True)
MEGA_CORPUS = OUT_DIR / "bitllm_mega_corpus.bin"
EOF_BYTE = 0xFF

HF_NEW = [
    ("python-codes-25k.jsonl", "https://huggingface.co/datasets/flytech/python-codes-25k/resolve/main/python-codes-25k.jsonl"),
    ("irishman_val.json", "https://huggingface.co/datasets/sander-wood/irishman/resolve/main/validation.json"),
    ("irishman_train.json", "https://huggingface.co/datasets/sander-wood/irishman/resolve/main/train.json"),
]


def download_file(filename: str, url: str, max_download_mb: int | None = None) -> Path:
    dest = RAW_DIR / filename
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"[cached] {filename} ({dest.stat().st_size/1e6:.2f} MB)", flush=True)
        return dest
    print(f"[downloading] {filename} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "BitLLM-V3-Builder"})
    written = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            written += len(chunk)
            if max_download_mb and written >= max_download_mb * 1_000_000:
                break
    print(f"  saved {dest.stat().st_size/1e6:.2f} MB", flush=True)
    return dest


def frame(hdr: int, tag: str, text: str) -> bytes:
    return bytes([hdr]) + f"<{tag}>\n".encode("utf-8") + text.encode("utf-8", errors="ignore") + bytes([EOF_BYTE])


def load_python_codes_25k(path: Path, max_bytes: int = 20_000_000) -> list[bytes]:
    recs, total = [], 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            inst = str(obj.get("instruction") or "").strip()
            out = str(obj.get("output") or "").strip()
            if not inst or not out:
                continue
            rec = frame(0xA9, "code_qa", f"User: {inst}\nAssistant:\n{out}\n")
            if total + len(rec) > max_bytes:
                break
            recs.append(rec)
            total += len(rec)
    print(f"[+python-codes-25k] {len(recs):,} pairs | {total/1e6:.2f} MB", flush=True)
    return recs


def load_irishman_abc(paths: list[Path], max_bytes: int = 12_000_000) -> list[bytes]:
    recs, total = [], 0
    for path in paths:
        try:
            items = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception as exc:
            print(f"  [skip {path.name}]: {exc}", flush=True)
            continue
        for it in items:
            abc = str(it.get("abc notation") or it.get("abc") or "").strip()
            if len(abc) < 40:
                continue
            rec = frame(0xA5, "abc", abc + "\n")
            if total + len(rec) > max_bytes:
                break
            recs.append(rec)
            total += len(rec)
        if total >= max_bytes:
            break
    print(f"[+irishman ABC music] {len(recs):,} melodies | {total/1e6:.2f} MB", flush=True)
    return recs


def main():
    py25k_path = download_file(*HF_NEW[0])
    ir_val = download_file(*HF_NEW[1])
    ir_train = download_file(*HF_NEW[2])

    print("Splitting existing bitllm_mega_corpus.bin into domain buckets...", flush=True)
    data = MEGA_CORPUS.read_bytes()
    records = re.compile(rb"(?<=\xff)(?=[\xa1-\xa9]<)").split(data)

    buckets = {"text_qa": [], "code": [], "music": [], "images_rgb": []}
    for r in records:
        if not r:
            continue
        h = r[0]
        if h in (0xA1, 0xA7, 0xA8):
            buckets["text_qa"].append(r)
        elif h in (0xA2, 0xA3, 0xA4, 0xA9):
            buckets["code"].append(r)
        elif h == 0xA5:
            buckets["music"].append(r)
        elif h == 0xA6:
            buckets["images_rgb"].append(r)

    buckets["code"].extend(load_python_codes_25k(py25k_path, max_bytes=20_000_000))
    buckets["music"].extend(load_irishman_abc([ir_val, ir_train], max_bytes=12_000_000))

    rng = random.Random(42)
    summary = {}
    for name, recs in buckets.items():
        rng.shuffle(recs)
        blob = b"".join(recs)
        out_path = V3_DIR / f"{name}.bin"
        out_path.write_bytes(blob)
        summary[name] = {"file": str(out_path), "records": len(recs), "mb": round(len(blob) / 1e6, 2)}
        print(f"[v3/{name}.bin] {len(recs):,} records | {len(blob)/1e6:.2f} MB", flush=True)

    (V3_DIR / "manifest_v3.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== V3 SHARDS READY ===", flush=True)


if __name__ == "__main__":
    main()
