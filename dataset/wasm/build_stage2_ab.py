"""Build 1-to-1 matched Stage 2 A/B datasets (Arm A: spec -> C source, Arm B: spec -> .wasm + Bit Gym).

Both arms use the EXACT same 11,322 C tasks (train), 359 (val), and 296 (eval) that compiled and passed
in Stage 0, so the A/B comparison is 100% fair.
"""

import json
import random
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WASM_OUT = HERE / "out"
BITGYM_DIR = HERE / "bit_gym"
AB_DIR = HERE / "stage2_ab"
ARM_A_DIR = AB_DIR / "arm_a_c"
ARM_B_DIR = AB_DIR / "arm_b_wasm"

C_DOMAIN = 0xA9
C_TAG = "<blockide:c>\n"
EOF_BYTE = 0xFF

WASM_DOMAIN = 0xAA
WASM_TAG = "<blockide:wasm>\n"
MAX_RECORD_BYTES = 1024


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def pack_c_split(records: list[dict], out_prefix: Path) -> dict:
    hdr = bytes([C_DOMAIN]) + C_TAG.encode("utf-8")
    blob = bytearray()
    index = []
    skipped = 0
    for r in records:
        p_b = hdr + r["prompt"].encode("utf-8")
        b_b = r["body"].encode("utf-8") + bytes([EOF_BYTE])
        if len(p_b) + len(b_b) > MAX_RECORD_BYTES:
            skipped += 1
            continue
        s = len(blob)
        b = s + len(p_b)
        blob.extend(p_b)
        blob.extend(b_b)
        index.append((s, b, len(blob)))
    out_prefix.with_suffix(".bin").write_bytes(blob)
    np.save(str(out_prefix) + "_index.npy", np.array(index, dtype=np.int64))
    return {"kept": len(index), "skipped_too_long": skipped, "bytes": len(blob)}


def pack_wasm_split(records: list[dict], out_prefix: Path) -> dict:
    hdr = bytes([WASM_DOMAIN]) + WASM_TAG.encode("utf-8")
    blob = bytearray()
    index = []
    skipped = 0
    for r in records:
        p_b = hdr + r["prompt"].encode("utf-8")
        w_b = bytes.fromhex(r["wasm_hex"])
        b_b = struct.pack(">H", len(w_b)) + w_b
        if len(p_b) + len(b_b) > MAX_RECORD_BYTES:
            skipped += 1
            continue
        s = len(blob)
        b = s + len(p_b)
        blob.extend(p_b)
        blob.extend(b_b)
        index.append((s, b, len(blob)))
    out_prefix.with_suffix(".bin").write_bytes(blob)
    np.save(str(out_prefix) + "_index.npy", np.array(index, dtype=np.int64))
    return {"kept": len(index), "skipped_too_long": skipped, "bytes": len(blob)}


def main():
    ARM_A_DIR.mkdir(parents=True, exist_ok=True)
    ARM_B_DIR.mkdir(parents=True, exist_ok=True)

    train_recs = load_jsonl(WASM_OUT / "wasm_train.jsonl")
    val_recs = load_jsonl(WASM_OUT / "wasm_val.jsonl")
    eval_recs = load_jsonl(WASM_OUT / "wasm_eval.jsonl")
    bitgym_train = load_jsonl(BITGYM_DIR / "bitgym_train.jsonl")

    # Arm A: spec -> C source (exact same 11,322 train, 359 val, 296 eval)
    a_train_stats = pack_c_split(train_recs, ARM_A_DIR / "sft_train")
    a_val_stats = pack_c_split(val_recs, ARM_A_DIR / "sft_val")
    with open(ARM_A_DIR / "sft_eval_c.jsonl", "w", encoding="utf-8") as f:
        for r in eval_recs:
            clean = {k: v for k, v in r.items() if k not in ("wasm_hex", "wasm_nbytes")}
            clean["lang"] = "c"
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")

    # Arm B: spec -> .wasm + Bit Gym (shuffled 11,322 + 1,472 = 12,794 train, 359 val, 296 eval)
    rng = random.Random(42)
    b_train_all = list(train_recs) + list(bitgym_train)
    rng.shuffle(b_train_all)
    b_train_stats = pack_wasm_split(b_train_all, ARM_B_DIR / "sft_train")
    b_val_stats = pack_wasm_split(val_recs, ARM_B_DIR / "sft_val")
    with open(ARM_B_DIR / "sft_eval_wasm.jsonl", "w", encoding="utf-8") as f:
        for r in eval_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "max_record_bytes": MAX_RECORD_BYTES,
        "eval_tasks_matched": len(eval_recs),
        "arm_a_c": {"train": a_train_stats, "val": a_val_stats},
        "arm_b_wasm_plus_bitgym": {"train": b_train_stats, "val": b_val_stats},
    }
    (AB_DIR / "stage2_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
