"""Adds the second-generation Python tasks (--seeds v2) to sft_multi and writes out/sft_round3.

  python build_round3.py

The sft_multi records stay byte-identical. New tasks that match any eval spec by name, description, example values or
solution structure are dropped. sft_eval_new.jsonl comes from topics that are held out completely, and it shares no
such fingerprint with any training record.
"""

import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from build_gen_dataset import OUT, pack, task_key, to_record, verify_python_records
from build_multi_dataset import DEST as BASE
from build_multi_dataset import read_jsonl, spec_keys
from langs import LANGS
from topics_v2 import TOPICS_V2

V4 = Path(__file__).resolve().parent.parent / "v4"
sys.path.insert(0, str(V4))
from build_eval_flags import canonical  # noqa: E402

DEST = OUT / "sft_round3"
HELD_TOPICS, EVAL_CAP, VAL_CAP, MAX_BYTES = 14, 300, 200, 1024


# @desc Structure fingerprint of a Python record.
# @in rec: dict - SFT record
# @out key: str - Canonical AST dump with names removed
# @group Round 3 | Leakage
# @color red
def structure(rec):
    key = canonical(rec["prompt"] + rec["body"], set(rec.get("libs") or ()))
    return key


# @entry
# @desc Builds out/sft_round3, refreshes eval_flags.json with the new eval specs and prints the manifest.
# @color amber
def main():
    DEST.mkdir(parents=True, exist_ok=True)
    evals = {p.name: read_jsonl(p) for p in BASE.glob("sft_eval*.jsonl")}
    banned = set().union(*(spec_keys(r["prompt"], r["func_name"]) for rows in evals.values() for r in rows))
    py_rows = [r for rows in evals.values() for r in rows if r.get("lang", "python") == "python"]
    banned_structs = {structure(r) for r in py_rows}

    blob, index = (BASE / "sft_train.bin").read_bytes(), np.load(BASE / "sft_train_index.npy")
    keys, structs, seen_bodies = set(), set(), set()
    for start, body, end in index:
        tag, prompt = blob[start + 1:body].decode("utf-8", errors="replace").split("\n", 1)
        name = re.search(r"(\w+)\s*(?:<[^>]*>)?\(", prompt.rstrip("\n").splitlines()[-1])
        keys |= spec_keys(prompt, name.group(1) if name else "")
        if tag == "<blockide>":
            text = blob[body:end - 1].decode("utf-8")
            structs.add(canonical(prompt + text))
            seen_bodies.add(" ".join(text.lower().split()))

    held = set(random.Random("round3-heldout").sample(TOPICS_V2, HELD_TOPICS))
    stats, records, seen = Counter(), [], set()
    for row in read_jsonl(OUT / "tasks_python.jsonl"):
        if not row["request"].startswith("pyv2"):
            continue
        stats["rows"] += 1
        key = task_key(row["task"])
        if not row["verified"] or key in seen:
            stats["unverified_or_duplicate"] += 1
            continue
        seen.add(key)
        topic = row["topic"].split(".\nUse these input shapes")[0]
        rec = to_record(row["task"], "python", {**row, "topic": topic})
        struct = structure(rec)
        if rec["record_nbytes"] > MAX_BYTES:
            stats["too_long"] += 1
        elif spec_keys(rec["prompt"], rec["func_name"]) & banned or struct in banned_structs:
            stats["eval_match"] += 1
        elif " ".join(rec["body"].lower().split()) in seen_bodies:
            stats["body_already_in_train"] += 1
        else:
            rec["_struct"] = struct
            records.append(rec)
    records = verify_python_records(records)

    train, val, pool = [], [], []
    for r in records:
        h = int(hashlib.sha1(r["prompt"].encode("utf-8")).hexdigest()[:8], 16) % 100
        (pool if r["topic"] in held else val if h >= 98 and len(val) < VAL_CAP else train).append(r)
    for r in train + val:
        keys |= spec_keys(r["prompt"], r["func_name"])
        structs.add(r["_struct"])
    new_eval = [r for r in pool if r["_struct"] not in structs and not spec_keys(r["prompt"], r["func_name"]) & keys]
    new_eval.sort(key=lambda r: hashlib.sha1(r["prompt"].encode("utf-8")).hexdigest())
    stats["held_out_topic_specs"], stats["held_out_clean"] = len(pool), len(new_eval)
    new_eval = new_eval[:EVAL_CAP]
    for r in train + val + new_eval:
        r.pop("_struct")

    for name, recs in (("train", train), ("val", val)):
        old_blob, old_index = (BASE / f"sft_{name}.bin").read_bytes(), np.load(BASE / f"sft_{name}_index.npy")
        add_blob, add_index = pack(recs, LANGS["python"]["tag"].encode("utf-8"))
        (DEST / f"sft_{name}.bin").write_bytes(old_blob + add_blob)
        np.save(DEST / f"sft_{name}_index.npy", np.concatenate([old_index, add_index + len(old_blob)]))
        stats[f"{name}_added"], stats[f"{name}_total"] = len(recs), len(old_index) + len(recs)
    for name in evals:
        shutil.copyfile(BASE / name, DEST / name)
    with open(DEST / "sft_eval_new.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new_eval)
    flags = json.loads((V4 / "eval_flags.json").read_text(encoding="utf-8"))
    flags.update({r["prompt"]: {"dup": False, "dup_v2": False, "difficulty": r["difficulty"]} for r in new_eval})
    (V4 / "eval_flags.json").write_text(json.dumps(flags, ensure_ascii=False), encoding="utf-8")
    manifest = {"lang": "multi", "tag": LANGS["python"]["tag"], "max_record_bytes": MAX_BYTES, "held_topics": sorted(held),
                "stats": dict(stats), "new_eval": dict(Counter(r["difficulty"] for r in new_eval))}
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
