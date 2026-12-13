"""Pack verified generated tasks (out/tasks_<lang>.jsonl) into a train_sft_colab.py data directory.

  python build_gen_dataset.py --lang python            # merges Phase-1 train data and keeps its 272-spec eval
  python build_gen_dataset.py --lang javascript --max-record-bytes 768 --no-phase1

Output: out/sft_<lang>/ with sft_train.bin + _index.npy, sft_val.bin + _index.npy, sft_eval.jsonl
(Python: the Phase-1 272 eval specs, for comparable Pass@1), sft_eval_gen.jsonl (held-out generated specs),
manifest.json. Generated tasks that collide with an eval spec (same name or same body) are dropped from training.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PHASE1 = HERE.parent / "sft_blockide"
sys.path.insert(0, str(PHASE1))
from build_sft_dataset import BLOCK_IDE_DIR, run_sandbox  # noqa: E402

from langs import DOMAIN_BYTE, EOF_BYTE, LANGS, format_spec  # noqa: E402

OUT = HERE / "out"


# @desc Normalised dedupe key of a task: function name plus lower-cased, whitespace-collapsed body.
# @in task: dict - Generated task
# @out key: str - sha1 hex digest
# @example len(task_key({"name": "f", "body": "  x = 1\n"})) => 40
# @group Packing | Dedupe
# @color teal
def task_key(task):
    norm = task["name"] + "|" + " ".join(task["body"].lower().split())
    key = hashlib.sha1(norm.encode("utf-8")).hexdigest()
    return key


# @desc Converts a generated task to the Phase-1 record shape (prompt without header/tag, body without 0xFF).
# @in task: dict - Generated task
# @in lang: str - Language key
# @in meta: dict - Generation metadata (topic, difficulty, model)
# @out rec: dict - SFT record with byte sizes
# @group Packing | Records
# @color teal
def to_record(task, lang, meta):
    prompt = format_spec(task, lang)
    head = 1 + len(LANGS[lang]["tag"].encode("utf-8"))
    rec = {"source": f"gen:{meta.get('model')}", "lang": lang, "func_name": task["name"], "topic": meta.get("topic"),
           "difficulty": meta.get("difficulty"), "prompt": prompt, "body": task["body"],
           "examples": task["examples"], "verified": True,
           "n_lines": 1 + task["body"].rstrip("\n").count("\n") + 1,
           "prompt_nbytes": head + len(prompt.encode("utf-8")), "body_nbytes": len(task["body"].encode("utf-8")) + 1}
    rec["record_nbytes"] = rec["prompt_nbytes"] + rec["body_nbytes"]
    if task.get("lib"):
        rec["libs"] = {task["lib"]["name"]: task["lib"]["impl"]}
    return rec


# @desc Packs records into one byte blob plus an (N, 3) int64 index [record_start, body_start, record_end].
# @in records: list - SFT records
# @in tag: bytes - Language tag line
# @out packed: tuple - (blob_bytes, index_array)
# @group Packing | Save
# @color slate
def pack(records, tag):
    chunks, index, pos = [], [], 0
    for r in records:
        pb = bytes([DOMAIN_BYTE]) + tag + r["prompt"].encode("utf-8")
        bb = r["body"].encode("utf-8") + bytes([EOF_BYTE])
        chunks.append(pb + bb)
        index.append((pos, pos + len(pb), pos + len(pb) + len(bb)))
        pos += len(pb) + len(bb)
    packed = (b"".join(chunks), np.asarray(index, dtype=np.int64).reshape(-1, 3))
    return packed


# @desc Re-checks Python records with the real block_ide_poc analyzer + spec_runner (same gate as Phase 1).
# @in records: list - Python SFT records
# @out kept: list - Records whose every example passes and whose @out is parsed correctly
# @group Packing | Verify
# @color green
def verify_python_records(records):
    kept = records
    if BLOCK_IDE_DIR.exists():
        tasks = [{"id": i, "func_name": r["func_name"], "module_src": r["prompt"] + r["body"]} for i, r in enumerate(records)]
        res = run_sandbox(tasks, "verify")
        kept = []
        for i, r in enumerate(records):
            v = res.get(str(i), {})
            out_name = r["prompt"].split("# @out ", 1)[1].split(":", 1)[0]
            if v.get("status") == "pass" and v.get("total") == len(r["examples"]) and v.get("meta_outs") == [out_name]:
                kept.append(r)
    else:
        print("[verify] block_ide_poc not found: keeping sandbox-executed verdicts only")
    return kept


# @desc Loads verified tasks, dedupes, removes eval collisions, splits, merges Phase-1 data and writes the data dir.
# @entry
# @group Packing | Entry
# @color slate
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", default="python", choices=sorted(LANGS))
    ap.add_argument("--max-record-bytes", type=int, default=512)
    ap.add_argument("--eval-gen-cap", type=int, default=300, help="held-out generated specs")
    ap.add_argument("--val-cap", type=int, default=400)
    ap.add_argument("--with-lib", action="store_true", help="add tasks_<lang>_lib.jsonl; its held-out part goes to sft_eval_lib.jsonl")
    ap.add_argument("--eval-lib-cap", type=int, default=200)
    ap.add_argument("--fixed-eval-gen", help="reuse this sft_eval_gen.jsonl unchanged so scores stay comparable")
    ap.add_argument("--dest", help="output folder name under out/ (default sft_<lang>)")
    ap.add_argument("--no-phase1", action="store_true", help="do not merge Phase-1 Python data")
    args = ap.parse_args()
    lang, tag = args.lang, LANGS[args.lang]["tag"].encode("utf-8")
    use_phase1 = lang == "python" and not args.no_phase1

    phase1_eval = []
    if use_phase1:
        phase1_eval = [json.loads(line) for line in open(PHASE1 / "out" / "sft_eval.jsonl", encoding="utf-8")]
    banned_names = {r["func_name"] for r in phase1_eval}
    banned_bodies = {" ".join(r["body"].lower().split()) for r in phase1_eval}

    fixed_eval = []
    if args.fixed_eval_gen:
        fixed_eval = [json.loads(line) for line in open(args.fixed_eval_gen, encoding="utf-8")]
        banned_names |= {r["func_name"] for r in fixed_eval}
        banned_bodies |= {" ".join(r["body"].lower().split()) for r in fixed_eval}

    rows = [json.loads(line) for line in open(OUT / f"tasks_{lang}.jsonl", encoding="utf-8")]
    if args.with_lib:
        rows += [json.loads(line) for line in open(OUT / f"tasks_{lang}_lib.jsonl", encoding="utf-8")]
    stats = {"rows": len(rows), "unverified": 0, "duplicate": 0, "eval_collision": 0, "too_long": 0}
    records, seen = [], set()
    for row in rows:
        task = row["task"]
        if not row["verified"]:
            stats["unverified"] += 1
            continue
        key = task_key(task)
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        if task["name"] in banned_names or " ".join(task["body"].lower().split()) in banned_bodies:
            stats["eval_collision"] += 1
            continue
        rec = to_record(task, lang, row)
        if rec["record_nbytes"] > args.max_record_bytes:
            stats["too_long"] += 1
            continue
        records.append(rec)
    if lang == "python":
        before = len(records)
        # library tasks need their injected module, which spec_runner lacks; the sandbox already executed them
        records = verify_python_records([r for r in records if "libs" not in r]) + [r for r in records if "libs" in r]
        stats["spec_runner_reject"] = before - len(records)

    splits = {"train": [], "val": [], "eval_gen": list(fixed_eval), "eval_lib": []}
    # a library is shared by several tasks, so whole libraries are held out, not single tasks
    lib_hash = lambda r: int(hashlib.sha1(next(iter(r["libs"])).encode("utf-8")).hexdigest()[:8], 16) % 100  # noqa: E731
    for r in records:
        h = int(task_key({"name": r["func_name"], "body": r["body"]})[:8], 16) % 100
        if "libs" in r:
            if lib_hash(r) < 5:
                if len(splits["eval_lib"]) < args.eval_lib_cap:
                    splits["eval_lib"].append(r)
            else:
                splits["train"].append(r)
        elif h < 3 and not fixed_eval and len(splits["eval_gen"]) < args.eval_gen_cap:
            splits["eval_gen"].append(r)
        elif h >= 97 and len(splits["val"]) < args.val_cap:
            splits["val"].append(r)
        else:
            splits["train"].append(r)

    dest = OUT / (args.dest or f"sft_{lang}")
    dest.mkdir(parents=True, exist_ok=True)
    manifest = {"lang": lang, "tag": tag.decode(), "domain_byte": DOMAIN_BYTE, "eof_byte": EOF_BYTE,
                "max_record_bytes": args.max_record_bytes, "filter": stats, "splits": {}}
    for name in ("train", "val"):
        blob, index = pack(splits[name], tag)
        if use_phase1:
            old_blob = (PHASE1 / "out" / f"sft_{name}.bin").read_bytes()
            old_index = np.load(PHASE1 / "out" / f"sft_{name}_index.npy")
            blob, index = old_blob + blob, np.concatenate([old_index, index + len(old_blob)])
        blob_path = dest / f"sft_{name}.bin"
        blob_path.write_bytes(blob)
        np.save(dest / f"sft_{name}_index.npy", index)
        with open(dest / f"sft_{name}_gen.jsonl", "w", encoding="utf-8") as f:
            for r in splits[name]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest["splits"][name] = {"records": int(len(index)), "generated": len(splits[name]), "bytes": len(blob)}
    with open(dest / "sft_eval_gen.jsonl", "w", encoding="utf-8") as f:
        for r in splits["eval_gen"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if args.with_lib:
        with open(dest / "sft_eval_lib.jsonl", "w", encoding="utf-8") as f:
            for r in splits["eval_lib"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest["splits"]["eval_lib"] = {"records": len(splits["eval_lib"])}
        manifest["splits"]["train"]["library_tasks"] = sum("libs" in r for r in splits["train"])
    eval_main = dest / "sft_eval.jsonl"
    if use_phase1:
        shutil.copyfile(PHASE1 / "out" / "sft_eval.jsonl", eval_main)
    else:
        shutil.copyfile(dest / "sft_eval_gen.jsonl", eval_main)
    manifest["splits"]["eval"] = {"records": len(phase1_eval) if use_phase1 else len(splits["eval_gen"]),
                                  "source": "phase1" if use_phase1 else "generated"}
    manifest["splits"]["eval_gen"] = {"records": len(splits["eval_gen"])}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
