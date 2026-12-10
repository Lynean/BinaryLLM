"""Build a balanced, multi-domain, entropy-filtered binary corpus for BitLLM.

Sources:
  0xA1: HuggingFace jamescalam/youtube-transcriptions (clean transcript text)
  0xA2: GitHub Lynean public repositories (clean source code)
  0xA3: Local Machine Learning & ClaudeProjects (clean code & markdown)
  0xA4: Local SimplicityStudio v4_workspace (embedded C/H firmware)
  0xA5: Local Musecore (.mscx XML extracted from .mscz archives)
"""

import io
import json
import os
import random
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image

OUT_DIR = Path(r"C:\Leisure\BinaryLLM\dataset")
RAW_DIR = OUT_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

DOMAIN_HDR = {
    "youtube": 0xA1,
    "github": 0xA2,
    "local_code": 0xA3,
    "embedded_c": 0xA4,
    "musescore": 0xA5,
    "image_rgb": 0xA6,
}
EOF_BYTE = 0xFF

SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env",
    "site-packages", "dist-packages", "Lib", "Scripts", "Include",
    "dist", "build", ".next", ".idea", ".vscode", ".mypy_cache",
    "Debug", "Release", "GNU ARM v7.2.1 - Debug",
}
SECRET_KEYWORDS = ("secret", "token", "credential", "password", "apikey", "api_key", "private", "id_rsa", ".env")
SKIP_FILENAMES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "uv.lock"}
CODE_EXTS = {".py", ".ts", ".tsx", ".js", ".jsx", ".c", ".h", ".cpp", ".hpp", ".dart", ".md", ".txt", ".sas"}

GITHUB_REPOS = [
    ("2D-Kinematics-Simulator", "main"),
    ("2D-Kinematics-Simulator-Python-Version", "main"),
    ("GemmaYTAgent", "main"),
    ("FDuy_MultiAgents_ClaudeCode", "001-will-build-this"),
    ("Gridsnake", "main"),
    ("Path-Forge", "main"),
    ("all4health", "main"),
    ("coffee-spark-ai", "main"),
    ("HR-OS-Recruiter", "claude/hr-recruiter-cv-matching-011CV3uB9R2mRcYCnZs4bpVA"),
    ("SAS-AIMLNetwork", "main"),
    ("single-prompt-snake-game", "main"),
    ("skills", "main"),
    ("Smart-RGB-LED-strip-dual-controlled-using-Lumi-Life-App-physical-control-board", "main"),
    ("BuildAnything", "main"),
]

LOCAL_CODE_DIRS = [
    r"C:\Users\nguye\OneDrive - National University of Singapore\Machine Learning",
    r"C:\Users\nguye\OneDrive - National University of Singapore\ClaudeProjects",
]
EMBEDDED_DIR = r"C:\Users\nguye\SimplicityStudio\v4_workspace"
MUSESCORE_DIR = r"C:\Users\nguye\OneDrive - National University of Singapore\Musecore"


def byte_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    arr = np.frombuffer(data, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    probs = counts[counts > 0] / len(arr)
    return float(-(probs * np.log2(probs)).sum())


def is_safe_filename(name: str) -> bool:
    low = name.lower()
    if low in SKIP_FILENAMES:
        return False
    if any(k in low for k in SECRET_KEYWORDS):
        return False
    if low.endswith((".pem", ".key", ".p12", ".pfx", ".sqlite", ".db")):
        return False
    return True


def frame_record(domain: str, label: str, payload: bytes) -> bytes:
    header = bytes([DOMAIN_HDR[domain]]) + f"<{label}>\n".encode("utf-8", errors="ignore")
    return header + payload + bytes([EOF_BYTE])


def collect_youtube(max_bytes: int = 8_000_000) -> tuple[bytearray, dict]:
    jsonl_path = RAW_DIR / "youtube-transcriptions.jsonl"
    if not jsonl_path.exists():
        url = "https://huggingface.co/datasets/jamescalam/youtube-transcriptions/resolve/main/youtube-transcriptions.jsonl"
        print(f"Downloading {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "BitLLM-Dataset-Builder"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(jsonl_path, "wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        print(f"  Saved {jsonl_path.stat().st_size:,} bytes")

    buf = bytearray()
    n_docs = 0
    cur_title = None
    cur_texts = []

    def flush_doc(title: str, texts: list[str]) -> bool:
        nonlocal n_docs
        body = f"Title: {title}\n" + " ".join(texts).strip() + "\n"
        payload = body.encode("utf-8", errors="ignore")
        if len(payload) < 64:
            return True
        framed = frame_record("youtube", "yt", payload)
        if len(buf) + len(framed) > max_bytes:
            return False
        buf.extend(framed)
        n_docs += 1
        return True

    with open(jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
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
                if not flush_doc(cur_title, cur_texts):
                    break
                cur_title = title
                cur_texts = [txt]
            else:
                cur_texts.append(txt)
        else:
            if cur_title and cur_texts:
                flush_doc(cur_title, cur_texts)

    stats = {"docs": n_docs, "bytes": len(buf), "entropy": round(byte_entropy(bytes(buf)), 3)}
    print(f"[0xA1 YouTube] {stats}")
    return buf, stats


def collect_github(max_bytes: int = 4_000_000) -> tuple[bytearray, dict]:
    buf = bytearray()
    n_files = 0
    repos_ok = 0
    for repo, branch in GITHUB_REPOS:
        if len(buf) >= max_bytes:
            break
        url = f"https://github.com/Lynean/{repo}/archive/refs/heads/{branch}.zip"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "BitLLM-Dataset-Builder"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                zbytes = resp.read()
            repos_ok += 1
            with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
                for info in zf.infolist():
                    if info.is_dir() or info.file_size < 64 or info.file_size > 150_000:
                        continue
                    parts = Path(info.filename).parts
                    if any(p in SKIP_DIRS for p in parts):
                        continue
                    fname = parts[-1]
                    ext = Path(fname).suffix.lower()
                    if ext not in CODE_EXTS or not is_safe_filename(fname):
                        continue
                    data = zf.read(info.filename)
                    if byte_entropy(data) >= 7.2:
                        continue
                    framed = frame_record("github", f"gh:{repo}/{fname}", data)
                    if len(buf) + len(framed) > max_bytes:
                        break
                    buf.extend(framed)
                    n_files += 1
        except Exception as exc:
            print(f"  [skip repo {repo}]: {exc}")

    stats = {"repos": repos_ok, "files": n_files, "bytes": len(buf), "entropy": round(byte_entropy(bytes(buf)), 3)}
    print(f"[0xA2 GitHub]  {stats}")
    return buf, stats


def collect_local_code(max_bytes: int = 4_000_000) -> tuple[bytearray, dict]:
    buf = bytearray()
    n_files = 0
    for base in LOCAL_CODE_DIRS:
        p = Path(base)
        if not p.exists():
            continue
        for root, dirs, files in os.walk(p):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
            for fn in files:
                if len(buf) >= max_bytes:
                    break
                ext = Path(fn).suffix.lower()
                if ext not in CODE_EXTS or not is_safe_filename(fn):
                    continue
                fp = Path(root) / fn
                try:
                    sz = fp.stat().st_size
                    if sz < 64 or sz > 150_000:
                        continue
                    data = fp.read_bytes()
                except OSError:
                    continue
                if byte_entropy(data) >= 7.2:
                    continue
                framed = frame_record("local_code", f"{p.name}/{fn}", data)
                if len(buf) + len(framed) > max_bytes:
                    break
                buf.extend(framed)
                n_files += 1

    stats = {"files": n_files, "bytes": len(buf), "entropy": round(byte_entropy(bytes(buf)), 3)}
    print(f"[0xA3 Local]   {stats}")
    return buf, stats


def collect_embedded(max_bytes: int = 2_500_000) -> tuple[bytearray, dict]:
    buf = bytearray()
    n_files = 0
    p = Path(EMBEDDED_DIR)
    if p.exists():
        for root, dirs, files in os.walk(p):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for fn in files:
                if len(buf) >= max_bytes:
                    break
                ext = Path(fn).suffix.lower()
                if ext not in {".c", ".h", ".s", ".mk"} or not is_safe_filename(fn):
                    continue
                fp = Path(root) / fn
                try:
                    sz = fp.stat().st_size
                    if sz < 64 or sz > 150_000:
                        continue
                    data = fp.read_bytes()
                except OSError:
                    continue
                if byte_entropy(data) >= 7.2:
                    continue
                framed = frame_record("embedded_c", f"emb/{fn}", data)
                if len(buf) + len(framed) > max_bytes:
                    break
                buf.extend(framed)
                n_files += 1

    stats = {"files": n_files, "bytes": len(buf), "entropy": round(byte_entropy(bytes(buf)), 3)}
    print(f"[0xA4 Embed C] {stats}")
    return buf, stats


def collect_musescore(max_bytes: int = 2_000_000) -> tuple[bytearray, dict]:
    buf = bytearray()
    n_scores = 0
    p = Path(MUSESCORE_DIR)
    if p.exists():
        for fp in sorted(p.glob("*.mscz")):
            try:
                with zipfile.ZipFile(fp) as zf:
                    for name in zf.namelist():
                        if name.lower().endswith(".mscx"):
                            xml_bytes = zf.read(name)
                            if byte_entropy(xml_bytes) < 7.2:
                                framed = frame_record("musescore", f"score/{fp.stem}.mscx", xml_bytes)
                                if len(buf) + len(framed) <= max_bytes:
                                    buf.extend(framed)
                                    n_scores += 1
            except Exception as exc:
                print(f"  [skip score {fp.name}]: {exc}")

    stats = {"scores": n_scores, "bytes": len(buf), "entropy": round(byte_entropy(bytes(buf)), 3)}
    print(f"[0xA5 Music]   {stats}")
    return buf, stats


def collect_images_rgb(max_images: int = 2000, size: int = 24) -> tuple[bytearray, dict]:
    jpg_paths = []
    for base in LOCAL_CODE_DIRS:
        p = Path(base)
        if not p.exists():
            continue
        for root, dirs, files in os.walk(p):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for fn in files:
                if fn.lower().endswith((".jpg", ".jpeg")):
                    jpg_paths.append(Path(root) / fn)

    rng = random.Random(42)
    rng.shuffle(jpg_paths)

    buf = bytearray()
    n_imgs = 0
    for fp in jpg_paths:
        if n_imgs >= max_images:
            break
        try:
            with Image.open(fp) as im:
                rgb = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                raw_pixels = rgb.tobytes()
            framed = frame_record("image_rgb", f"rgb:{size}x{size}", raw_pixels)
            buf.extend(framed)
            n_imgs += 1
        except Exception:
            continue

    stats = {"images": n_imgs, "resolution": f"{size}x{size}x3", "bytes": len(buf), "entropy": round(byte_entropy(bytes(buf)), 3)}
    print(f"[0xA6 RGB Img] {stats}")
    return buf, stats


def main():
    yt_buf, yt_stats = collect_youtube()
    gh_buf, gh_stats = collect_github()
    lc_buf, lc_stats = collect_local_code()
    em_buf, em_stats = collect_embedded()
    ms_buf, ms_stats = collect_musescore()
    im_buf, im_stats = collect_images_rgb(max_images=2000, size=24)

    corpus = bytearray()
    for part in (yt_buf, gh_buf, lc_buf, em_buf, ms_buf, im_buf):
        corpus.extend(part)

    corpus_path = OUT_DIR / "bitllm_corpus.bin"
    corpus_path.write_bytes(corpus)

    manifest = {
        "corpus_file": str(corpus_path),
        "total_bytes": len(corpus),
        "total_bits": len(corpus) * 8,
        "overall_entropy_bits_per_byte": round(byte_entropy(bytes(corpus)), 3),
        "framing": {k: f"0x{v:02X}" for k, v in DOMAIN_HDR.items()},
        "eof_marker": f"0x{EOF_BYTE:02X}",
        "domains": {
            "youtube": yt_stats,
            "github": gh_stats,
            "local_code": lc_stats,
            "embedded_c": em_stats,
            "musescore": ms_stats,
            "image_rgb": im_stats,
        },
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== DONE ===")
    print(f"Corpus: {corpus_path} ({len(corpus)/1e6:.2f} MB = {len(corpus)*8:,} bits)")
    print(f"Overall Entropy: {manifest['overall_entropy_bits_per_byte']} bits/byte")


if __name__ == "__main__":
    main()
