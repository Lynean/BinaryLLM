"""Build a ~100MB+ shuffled 9-domain Omni-Modal BitLLM corpus combining:
  0xA1: Full HuggingFace jamescalam/youtube-transcriptions (from local raw JSONL)
  0xA2: GitHub Lynean code (reused from existing bitllm_corpus.bin)
  0xA3: Local ML & ClaudeProjects + C:/Leisure safe code
  0xA4: SimplicityStudio Embedded C/H firmware
  0xA5: MuseScore uncompressed .mscx XML music scores
  0xA6: 1,500 decoded 24x24 Colored RGB images
  0xA7: HuggingFace roneneldan/TinyStories (TinyStoriesV2-GPT4-valid.txt)
  0xA8: HuggingFace yahma/alpaca-cleaned (User -> Assistant Q&A pairs)
  0xA9: HuggingFace sahil2801/CodeAlpaca-20k (User -> Assistant Code pairs)
"""

import json
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path
import numpy as np

OUT_DIR = Path(r"C:\Leisure\BinaryLLM\dataset")
RAW_DIR = OUT_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
BASE_CORPUS = OUT_DIR / "bitllm_corpus.bin"
MEGA_CORPUS = OUT_DIR / "bitllm_mega_corpus.bin"
MEGA_MANIFEST = OUT_DIR / "manifest_mega.json"

EOF_BYTE = 0xFF
DOMAIN_HDR = {
    "youtube": 0xA1,
    "github": 0xA2,
    "local_code": 0xA3,
    "embedded_c": 0xA4,
    "musescore": 0xA5,
    "image_rgb": 0xA6,
    "tinystories": 0xA7,
    "alpaca_qa": 0xA8,
    "code_qa": 0xA9,
}

HF_FILES = [
    ("TinyStoriesV2-GPT4-valid.txt", "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"),
    ("alpaca_data_cleaned.json", "https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json"),
    ("code_alpaca_20k.json", "https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k/resolve/main/code_alpaca_20k.json"),
]


def download_file(filename: str, url: str) -> Path:
    dest = RAW_DIR / filename
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"[cached] {filename} ({dest.stat().st_size/1e6:.2f} MB)", flush=True)
        return dest
    print(f"[downloading] {filename} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "BitLLM-Mega-Builder"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    print(f"  saved {dest.stat().st_size/1e6:.2f} MB", flush=True)
    return dest


def frame(hdr_byte: int, tag: str, text_or_bytes: str | bytes) -> bytes:
    payload = text_or_bytes.encode("utf-8", errors="ignore") if isinstance(text_or_bytes, str) else text_or_bytes
    return bytes([hdr_byte]) + f"<{tag}>\n".encode("utf-8") + payload + bytes([EOF_BYTE])


def byte_entropy(data: bytes) -> float:
    sample = data[:4_000_000] if len(data) > 4_000_000 else data
    arr = np.frombuffer(sample, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    probs = counts[counts > 0] / len(arr)
    return float(-(probs * np.log2(probs)).sum())


def load_full_youtube(max_bytes: int = 30_000_000) -> list[bytes]:
    jsonl = RAW_DIR / "youtube-transcriptions.jsonl"
    recs = []
    total = 0
    cur_title, cur_texts = None, []

    def flush(title, texts):
        nonlocal total
        body = f"Title: {title}\n" + " ".join(texts).strip() + "\n"
        if len(body) < 80:
            return True
        rec = frame(DOMAIN_HDR["youtube"], "yt", body)
        if total + len(rec) > max_bytes:
            return False
        recs.append(rec)
        total += len(rec)
        return True

    with open(jsonl, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            title = str(obj.get("title") or obj.get("video_id") or "video")
            txt = str(obj.get("text") or "").strip()
            if not txt:
                continue
            if cur_title is None:
                cur_title = title
            if title != cur_title:
                if not flush(cur_title, cur_texts):
                    break
                cur_title, cur_texts = title, [txt]
            else:
                cur_texts.append(txt)
        else:
            if cur_title and cur_texts:
                flush(cur_title, cur_texts)
    print(f"[0xA1 YouTube Full] {len(recs):,} docs | {total/1e6:.2f} MB", flush=True)
    return recs


def load_existing_local_domains() -> list[bytes]:
    """Reuse already-verified clean records 0xA2..0xA6 from bitllm_corpus.bin."""
    data = BASE_CORPUS.read_bytes()
    pattern = re.compile(rb"(?<=\xff)(?=[\xa1-\xa6]<)")
    parts = pattern.split(data)
    kept = [r for r in parts if r and r[0] in (0xA2, 0xA3, 0xA4, 0xA5, 0xA6)]
    print(f"[0xA2..0xA6 Existing Local+GitHub+Music+RGB] {len(kept):,} records | {sum(len(r) for r in kept)/1e6:.2f} MB", flush=True)
    return kept


def load_tinystories(path: Path, max_bytes: int = 25_000_000) -> list[bytes]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    stories = text.split("<|endoftext|>")
    recs = []
    total = 0
    for s in stories:
        s = s.strip()
        if len(s) < 80:
            continue
        rec = frame(DOMAIN_HDR["tinystories"], "story", s + "\n")
        if total + len(rec) > max_bytes:
            break
        recs.append(rec)
        total += len(rec)
    print(f"[0xA7 TinyStories] {len(recs):,} stories | {total/1e6:.2f} MB", flush=True)
    return recs


def load_alpaca_json(path: Path, domain_key: str, tag: str, max_bytes: int = 35_000_000) -> list[bytes]:
    items = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    recs = []
    total = 0
    for it in items:
        inst = str(it.get("instruction") or "").strip()
        inp = str(it.get("input") or "").strip()
        out = str(it.get("output") or "").strip()
        if not inst or not out:
            continue
        user_part = f"{inst}\n{inp}" if inp else inst
        body = f"User: {user_part}\nAssistant: {out}\n"
        rec = frame(DOMAIN_HDR[domain_key], tag, body)
        if total + len(rec) > max_bytes:
            break
        recs.append(rec)
        total += len(rec)
    print(f"[0x{DOMAIN_HDR[domain_key]:02X} {domain_key}] {len(recs):,} pairs | {total/1e6:.2f} MB", flush=True)
    return recs


def main():
    ts_path = download_file(*HF_FILES[0])
    alp_path = download_file(*HF_FILES[1])
    code_path = download_file(*HF_FILES[2])

    all_records = []
    all_records.extend(load_full_youtube(max_bytes=30_000_000))
    all_records.extend(load_existing_local_domains())
    all_records.extend(load_tinystories(ts_path, max_bytes=25_000_000))
    all_records.extend(load_alpaca_json(alp_path, "alpaca_qa", "qa", max_bytes=35_000_000))
    all_records.extend(load_alpaca_json(code_path, "code_qa", "code_qa", max_bytes=12_000_000))

    print(f"\nShuffling {len(all_records):,} total records across 9 domains...", flush=True)
    rng = random.Random(42)
    rng.shuffle(all_records)

    corpus = b"".join(all_records)
    MEGA_CORPUS.write_bytes(corpus)

    by_domain_bytes = Counter()
    by_domain_recs = Counter()
    for r in all_records:
        hdr = f"0x{r[0]:02X}"
        by_domain_bytes[hdr] += len(r)
        by_domain_recs[hdr] += 1

    manifest = {
        "corpus_file": str(MEGA_CORPUS),
        "total_bytes": len(corpus),
        "total_bits": len(corpus) * 8,
        "total_records": len(all_records),
        "sampled_entropy_bits_per_byte": round(byte_entropy(corpus), 3),
        "framing": {k: f"0x{v:02X}" for k, v in DOMAIN_HDR.items()},
        "eof_marker": "0xFF",
        "domain_breakdown": {
            hdr: {"records": by_domain_recs[hdr], "mb": round(by_domain_bytes[hdr] / 1e6, 2)}
            for hdr in sorted(by_domain_bytes)
        },
    }
    MEGA_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n=== MEGA CORPUS READY ===", flush=True)
    print(f"File: {MEGA_CORPUS} ({len(corpus)/1e6:.2f} MB = {len(corpus)*8:,} bits)", flush=True)
    print(f"Records: {len(all_records):,} | Entropy: {manifest['sampled_entropy_bits_per_byte']} bits/byte", flush=True)
    print("Breakdown:", json.dumps(manifest["domain_breakdown"], indent=2), flush=True)


if __name__ == "__main__":
    main()
