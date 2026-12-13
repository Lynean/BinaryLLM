"""Adds filtered OpenCodeInstruct records (convert_opencode.py) to sft_round3, writes out/sft_round4 and the Colab bundle.

  python build_round4.py

The sft_round3 records and eval files stay byte-identical. A new record is dropped when it matches any eval spec by
name, description, example values or solution structure, or repeats a structure that is already in the training data.
At most NAME_CAP records share one function name. sft_eval_oci.jsonl holds names and structures never seen in training.
"""

import hashlib
import json
import re
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from build_gen_dataset import OUT, PHASE1, pack, verify_python_records
from build_multi_dataset import read_jsonl, spec_keys
from build_round3 import DEST as BASE
from build_round3 import V4, structure
from langs import LANGS

from build_eval_flags import canonical

DEST = OUT / "sft_round4"
NAME_CAP, EVAL_CAP, VAL_CAP = 5, 300, 200


# @desc Stable hash of a text as an integer.
# @in text: str - Text
# @out number: int - First 32 bits of its sha1
# @example stable_hash("a") => 2264392922
# @group Round 4 | Split
# @color teal
def stable_hash(text):
    number = int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)
    return number


# @entry
# @desc Builds out/sft_round4, refreshes eval_flags.json, prints the manifest and writes the upload zip.
# @color amber
def main():
    DEST.mkdir(parents=True, exist_ok=True)
    tag = LANGS["python"]["tag"].encode("utf-8")
    evals = {p.name: read_jsonl(p) for p in BASE.glob("sft_eval*.jsonl")}
    banned = set().union(*(spec_keys(r["prompt"], r["func_name"]) for rows in evals.values() for r in rows))
    banned_structs = {structure(r) for rows in evals.values() for r in rows if r.get("lang", "python") == "python"}
    blob, index = (BASE / "sft_train.bin").read_bytes(), np.load(BASE / "sft_train_index.npy")
    old_keys, structs = set(), set()
    for start, body, end in index:
        head, prompt = blob[start + 1:body].decode("utf-8", errors="replace").split("\n", 1)
        name = re.search(r"(\w+)\s*(?:<[^>]*>)?\(", prompt.rstrip("\n").splitlines()[-1])
        old_keys |= spec_keys(prompt, name.group(1) if name else "")
        if head == "<blockide>":
            structs.add(canonical(prompt + blob[body:end - 1].decode("utf-8")))

    stats, rows = Counter(), []
    for path in sorted((OUT / "opencode").glob("oci_*.jsonl")):
        rows += read_jsonl(path)
    stats["rows"] = len(rows)
    rows.sort(key=lambda r: stable_hash(r["src_id"]))
    seen, names, descs, records = set(structs), Counter(), set(), []
    for r in rows:
        struct, keys = structure(r), spec_keys(r["prompt"], r["func_name"])
        name = next(k for k in keys if k.startswith("n:"))
        desc = next((k for k in keys if k.startswith("d:")), None)
        if keys & banned or struct in banned_structs:
            stats["eval_match"] += 1
        elif struct in seen:
            stats["structure_already_seen"] += 1
        elif desc in descs:
            stats["same_description"] += 1
        elif names[name] >= NAME_CAP:
            stats["name_cap"] += 1
        else:
            seen.add(struct)
            descs.add(desc)
            names[name] += 1
            records.append({**r, "_struct": struct, "_keys": keys, "_name": name})
    stats["selected"] = len(records)
    before, records = len(records), verify_python_records(records)
    stats["spec_runner_reject"] = before - len(records)

    train, val, pool = [], [], []
    for r in records:
        held = stable_hash("held:" + r["_name"]) % 100 < 2 and r["_name"] not in old_keys
        (pool if held else val if stable_hash(r["prompt"]) % 100 >= 98 and len(val) < VAL_CAP else train).append(r)
    keys = old_keys.union(*(r["_keys"] for r in train + val))
    new_eval = [r for r in pool if not r["_keys"] & keys][:EVAL_CAP]
    stats["held_out_pool"] = len(pool)
    for r in records:
        for k in ("_struct", "_keys", "_name"):
            r.pop(k)

    for name, recs in (("train", train), ("val", val)):
        old_blob, old_index = (BASE / f"sft_{name}.bin").read_bytes(), np.load(BASE / f"sft_{name}_index.npy")
        add_blob, add_index = pack(recs, tag)
        (DEST / f"sft_{name}.bin").write_bytes(old_blob + add_blob)
        np.save(DEST / f"sft_{name}_index.npy", np.concatenate([old_index, add_index + len(old_blob)]))
        stats[f"{name}_added"], stats[f"{name}_total"] = len(recs), len(old_index) + len(recs)
    for name in evals:
        shutil.copyfile(BASE / name, DEST / name)
    for path, recs in ((DEST / "sft_eval_oci.jsonl", new_eval), (OUT / "opencode" / "selected_train.jsonl", train)):
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    flags = json.loads((V4 / "eval_flags.json").read_text(encoding="utf-8"))
    dup = [p for rows_ in evals.values() for p in rows_ if p.get("lang", "python") == "python"
           and not flags.get(p["prompt"], {"dup": True})["dup"] and structure(p) in seen]
    assert not dup, f"{len(dup)} clean eval structures are in the training data"
    flags.update({r["prompt"]: {"dup": False, "dup_v2": False, "difficulty": r["topic"]} for r in new_eval})
    (V4 / "eval_flags.json").write_text(json.dumps(flags, ensure_ascii=False), encoding="utf-8")
    manifest = {"lang": "multi", "tag": LANGS["python"]["tag"], "max_record_bytes": 1024, "stats": dict(stats),
                "new_eval": len(new_eval), "attribution": "Includes data derived from nvidia/OpenCodeInstruct (CC BY 4.0)"}
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))

    with zipfile.ZipFile(OUT / "agent2_round4_upload.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(DEST.iterdir()):
            z.write(p, f"sft_round4/{p.name}")
        for p in (PHASE1 / "train_sft_colab.py", PHASE1 / "sandbox_worker.py", V4.parent / "v3" / "bitllm_fast.py",
                  V4.parent / "v3" / "bitllm_batch.py", V4 / "compare_evals.py", V4 / "eval_flags.json"):
            z.write(p, p.name)


if __name__ == "__main__":
    main()
