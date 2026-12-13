"""Merges the Python v2 SFT split with the verified C / C++ / Rust / JS / TS tasks into out/sft_multi.

  python build_multi_dataset.py

The Python part stays byte-identical to sft_python_v2, so a model trained here differs only by the added languages.
Tasks of other languages that re-state a Python eval spec (same name, description or example values) are dropped.
sft_eval_<lang>.jsonl holds specs that share no name, description or example values with any training record.
"""

import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from build_gen_dataset import OUT, pack, task_key, to_record
from langs import LANGS

BASE = OUT / "sft_python_v2"
DEST = OUT / "sft_multi"
OTHERS = ["c", "cpp", "rust", "javascript", "typescript"]
MAX_BYTES, EVAL_CAP, VAL_CAP = 1024, 100, 150
EVAL_FILES = ["sft_eval.jsonl", "sft_eval_gen.jsonl", "sft_eval_lib.jsonl"]


# @desc Reads a JSON-lines file.
# @in path: Path - File to read
# @out rows: list - Parsed records
# @group Multi | Load
# @color slate
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return rows


# @desc Language-independent fingerprints of a spec: its name, its description and its example values.
# @in prompt: str - Spec text ending with the signature line
# @in name: str - Function name
# @out keys: set - Fingerprints; two specs sharing one are treated as the same task
# @example sorted(spec_keys("# @desc Add a.\\n# @example add_one(1) => 2\\n", "add_one")) => ['d:add a', 'n:addone']
# @group Multi | Leakage
# @color red
def spec_keys(prompt, name):
    keys = {"n:" + re.sub(r"[^a-z0-9]", "", name.lower())}
    desc = re.search(r"@desc (.*)", prompt)
    if desc:
        keys.add("d:" + " ".join(re.findall(r"[a-z0-9]+", desc.group(1).lower())))
    values = [" ".join(re.findall(r"-?[A-Za-z0-9.]+", ex.replace(name, "", 1).replace("vec!", "").lower()))
              for ex in re.findall(r"@example (.*)", prompt)]
    # short example pairs such as "0 => 0" collide by chance, so only informative ones count
    if len(values) > 1 and sum(len(v.split()) for v in values) >= 7:
        keys.add("e:" + " | ".join(values))
    return keys


# @desc Loads the verified, deduplicated records of one language, plain and library tasks together.
# @in lang: str - Language key
# @out records: list - SFT records that fit the record limit
# @group Multi | Load
# @color teal
def load_lang(lang):
    records, seen = [], set()
    for path in (OUT / f"tasks_{lang}.jsonl", OUT / f"tasks_{lang}_lib.jsonl"):
        for row in read_jsonl(path) if path.exists() else []:
            key = task_key(row["task"]) if row["verified"] else None
            if key is None or key in seen:
                continue
            seen.add(key)
            rec = to_record(row["task"], lang, row)
            if rec["record_nbytes"] <= MAX_BYTES:
                records.append(rec)
    return records


# @entry
# @desc Builds out/sft_multi with mixed train/val blobs, the unchanged Python evals and one clean eval per language.
# @color amber
def main():
    DEST.mkdir(parents=True, exist_ok=True)
    py_eval = [r for name in EVAL_FILES for r in read_jsonl(BASE / name)]
    banned = set().union(*(spec_keys(r["prompt"], r["func_name"]) for r in py_eval))
    banned_libs = {lib for r in py_eval for lib in r.get("libs", {})}
    blobs = {s: [(BASE / f"sft_{s}.bin").read_bytes()] for s in ("train", "val")}
    indexes = {s: [np.load(BASE / f"sft_{s}_index.npy")] for s in ("train", "val")}
    raw, train_keys = blobs["train"][0], set()
    for start, body, _ in indexes["train"][0]:
        prompt = raw[start:body].decode("utf-8", errors="replace").split("\n", 1)[1]
        train_keys |= spec_keys(prompt, re.search(r"def (\w+)\(", prompt).group(1))

    stats, held = {}, {}
    for lang in OTHERS:
        fixed = {r["prompt"] for r in read_jsonl(OUT / f"sft_{lang}" / "sft_eval_gen.jsonl")}
        fixed_names = {r["func_name"] for r in read_jsonl(OUT / f"sft_{lang}" / "sft_eval_gen.jsonl")}
        split, count = {"train": [], "val": []}, Counter()
        held[lang] = []
        for r in load_lang(lang):
            if r["prompt"] in fixed:
                held[lang].append(r)
            elif r["func_name"] in fixed_names:
                count["own_eval_name"] += 1
            elif spec_keys(r["prompt"], r["func_name"]) & banned or banned_libs & set(r.get("libs", {})):
                count["python_eval_match"] += 1
            elif int(task_key({"name": r["func_name"], "body": r["body"]})[:8], 16) % 100 >= 98 and len(split["val"]) < VAL_CAP:
                split["val"].append(r)
            else:
                split["train"].append(r)
                train_keys |= spec_keys(r["prompt"], r["func_name"])
        for s, recs in split.items():
            blob, index = pack(recs, LANGS[lang]["tag"].encode("utf-8"))
            indexes[s].append(index + sum(map(len, blobs[s])))
            blobs[s].append(blob)
        stats[lang] = {"train": len(split["train"]), "val": len(split["val"]),
                       "library": sum("libs" in r for r in split["train"]), **count}

    for lang in OTHERS:
        clean = [r for r in held[lang] if not spec_keys(r["prompt"], r["func_name"]) & train_keys]
        clean.sort(key=lambda r: hashlib.sha1(r["prompt"].encode("utf-8")).hexdigest())
        stats[lang]["eval_clean_available"] = len(clean)
        with open(DEST / f"sft_eval_{lang}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in clean[:EVAL_CAP])
    for s in ("train", "val"):
        (DEST / f"sft_{s}.bin").write_bytes(b"".join(blobs[s]))
        np.save(DEST / f"sft_{s}_index.npy", np.concatenate(indexes[s]))
    for name in EVAL_FILES:
        shutil.copyfile(BASE / name, DEST / name)
    manifest = {"lang": "multi", "tag": LANGS["python"]["tag"], "max_record_bytes": MAX_BYTES,
                "python_train": len(indexes["train"][0]), "train": sum(map(len, indexes["train"])),
                "val": sum(map(len, indexes["val"])), "languages": stats}
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
