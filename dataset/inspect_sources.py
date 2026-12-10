"""Read-only inspector for local folders, GitHub user Lynean, and HuggingFace youtube-transcriptions."""
import json
import os
import urllib.request
from collections import Counter
from pathlib import Path

LOCAL_DIRS = [
    r"C:\Users\nguye\OneDrive - National University of Singapore\Musecore",
    r"C:\Users\nguye\OneDrive - National University of Singapore\Machine Learning",
    r"C:\Users\nguye\SimplicityStudio\v4_workspace",
    r"C:\Users\nguye\OneDrive - National University of Singapore\ClaudeProjects",
]

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", "dist", "build", ".next", ".idea", ".vscode"}

print("=== 1. LOCAL DIRECTORIES ===")
for d in LOCAL_DIRS:
    p = Path(d)
    if not p.exists():
        print(f"[MISSING] {d}")
        continue
    ext_counts = Counter()
    ext_bytes = Counter()
    total_files = 0
    for root, dirs, files in os.walk(p):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for fn in files:
            fp = Path(root) / fn
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            ext = fp.suffix.lower() or "(noext)"
            ext_counts[ext] += 1
            ext_bytes[ext] += sz
            total_files += 1
    top_exts = ", ".join(f"{e}:{c}({ext_bytes[e]/1024:.0f}KB)" for e, c in ext_counts.most_common(8))
    print(f"[OK] {p.name}: {total_files} files | Top: {top_exts}")

print("\n=== 2. GITHUB REPOS (Lynean) ===")
try:
    req = urllib.request.Request(
        "https://api.github.com/users/Lynean/repos?per_page=100",
        headers={"User-Agent": "BitLLM-Dataset-Inspector"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        repos = json.loads(resp.read().decode("utf-8"))
    for r in repos:
        print(f"  - {r['name']} | lang={r.get('language')} | size={r.get('size')}KB | branch={r.get('default_branch')}")
except Exception as exc:
    print(f"GitHub error: {exc}")

print("\n=== 3. HUGGINGFACE DATASET (jamescalam/youtube-transcriptions) ===")
try:
    req = urllib.request.Request(
        "https://huggingface.co/api/datasets/jamescalam/youtube-transcriptions",
        headers={"User-Agent": "BitLLM-Dataset-Inspector"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        hf = json.loads(resp.read().decode("utf-8"))
    siblings = [s.get("rfilename") for s in hf.get("siblings", [])]
    print(f"  Files in HF repo: {siblings[:15]}")
except Exception as exc:
    print(f"HF error: {exc}")
