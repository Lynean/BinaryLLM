"""Collects permissively licensed source code from codeparrot/github-code-clean into per-language byte shards.

    !python -u collect_code.py --total-mb 500 --out corpus_v4
Writes <out>/train_<lang>.bin, <out>/val_<lang>.bin and manifest.json. Validation files come from repositories
that never appear in training. Record: 0xA2 + "<lang>\n" + source + 0xFF.
"""

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

REPO = "codeparrot/github-code-clean"
N_SHARDS = 880
PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "unlicense", "cc0-1.0", "isc"}
LANGS = {"Python": "python", "JavaScript": "javascript", "TypeScript": "typescript", "C": "c", "C++": "cpp",
         "Rust": "rust", "Markdown": "markdown"}
MIX = {"python": 0.34, "javascript": 0.17, "typescript": 0.12, "c": 0.13, "cpp": 0.13, "rust": 0.03, "markdown": 0.08}
SECRET = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16}")
VAL_PERCENT = 2


# @desc Assigns a whole repository to the train or val split by hashing its name.
# @in repo: str - Repository name
# @out split: str - "val" for about 2% of repositories, else "train"
# @group Corpus | Filter
# @color teal
def split_of(repo):
    split = "val" if int(hashlib.sha1(repo.encode("utf-8")).hexdigest(), 16) % 100 < VAL_PERCENT else "train"
    return split


# @desc Cleans one source file and frames it as a corpus record, or rejects it.
# @in code: str - Source text
# @in lang: str - Language tag
# @out record: bytes - Framed record, empty when rejected
# @example make_record("short", "python") => b''
# @group Corpus | Filter
# @color teal
def make_record(code, lang):
    text = code.replace("\r\n", "\n").replace("\r", "\n").strip("\n") + "\n"
    record = b""
    if 200 <= len(text) <= 60000 and "\x00" not in text and "\ufffd" not in text and not SECRET.search(text) \
            and max(map(len, text.split("\n"))) <= 400:
        record = b"\xa2" + f"<{lang}>\n".encode() + text.encode("utf-8", "ignore") + b"\xff"
    return record


# @desc Streams one parquet shard into the open output files until each language reaches its quota.
# @in path: str - Parquet file
# @in files: dict - (split, lang) to open binary file
# @in quota: dict - (split, lang) to maximum bytes
# @in sizes: dict - (split, lang) to bytes written, updated in place
# @in seen: set - Content hashes already written, updated in place
# @group Corpus | Collect
# @color blue
def process_shard(path, files, quota, sizes, seen):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(1000, columns=["code", "repo_name", "language", "license"]):
        for row in batch.to_pylist():
            lang = LANGS.get(row["language"])
            # @if unwanted language or licence
            if lang is None or row["license"] not in PERMISSIVE:
                continue
            key = (split_of(row["repo_name"]), lang)
            if sizes[key] >= quota[key]:
                continue
            record = make_record(row["code"], lang)
            digest = hashlib.sha1(b"".join(record.split())).digest()[:10]
            if not record or digest in seen:
                continue
            seen.add(digest)
            files[key].write(record)
            sizes[key] += len(record)


# @entry
# @desc Downloads evenly spaced shards one at a time until all quotas are full, then writes manifest.json.
# @color amber
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total-mb", type=float, default=500)
    ap.add_argument("--val-mb", type=float, default=0.5, help="Validation MB per language")
    ap.add_argument("--max-shards", type=int, default=60, help="Stop after this many shards (about 0.36 GB download each)")
    ap.add_argument("--out", default="corpus_v4")
    ap.add_argument("--local-shards", nargs="*", help="Use these parquet files instead of downloading")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already holds a finished corpus; choose another --out")
    quota = {("train", l): int(args.total_mb * 1e6 * w) for l, w in MIX.items()}
    quota.update({("val", l): int(args.val_mb * 1e6) for l in MIX})
    sizes, seen, t0, used = dict.fromkeys(quota, 0), set(), time.time(), 0
    files = {k: open(out / f"{k[0]}_{k[1]}.bin", "wb") for k in quota}
    shards = args.local_shards or [f"data/train-{(i * 137 + 11) % N_SHARDS:05d}-of-00880.parquet" for i in range(args.max_shards)]
    for shard in shards:
        tmp = Path("hf_tmp")
        if args.local_shards:
            process_shard(shard, files, quota, sizes, seen)
        else:
            from huggingface_hub import hf_hub_download
            process_shard(hf_hub_download(REPO, shard, repo_type="dataset", local_dir=tmp), files, quota, sizes, seen)
            shutil.rmtree(tmp, ignore_errors=True)
        used += 1
        train = {l: round(sizes["train", l] / 1e6, 1) for l in MIX}
        print(f"shard {used} | train {sum(train.values()):.0f}/{args.total_mb:.0f} MB {train} | {time.time() - t0:.0f}s")
        # Rust is rare in this dataset, so it never blocks completion
        if all(sizes[k] >= quota[k] for k in quota if k[1] != "rust"):
            break
    for f in files.values():
        f.close()
    manifest = {"source": REPO, "licenses": sorted(PERMISSIVE), "shards": used, "bytes": {f"{s}_{l}": n for (s, l), n in sizes.items()}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"Done -> {out}")


if __name__ == "__main__":
    main()
