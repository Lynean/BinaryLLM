"""Score BitLLM generated WebAssembly (.wasm hex) samples in Node 22 sandbox.

Usage:
    python dataset/wasm/score_wasm.py path/to/model.bitgym_eval_unseen_inputs.gens.jsonl
"""

import argparse
import json
from pathlib import Path

from compile_c_to_wasm import verify_wasm_batch


def score_file(gens_path: Path):
    recs = [json.loads(l) for l in gens_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    tasks_vis, tasks_all = [], []
    for i, r in enumerate(recs):
        sig = r["prompt"].rstrip("\n").splitlines()[-1]
        vis = r["examples"]
        hid = r.get("hidden_examples", [])
        for k, hex_str in enumerate(r.get("samples_hex", [])):
            tid = f"{i}_{k}"
            tasks_vis.append({"id": tid, "wasm_hex": hex_str, "func_name": r["func_name"], "sig": sig, "examples": vis})
            if hid:
                tasks_all.append({"id": tid, "wasm_hex": hex_str, "func_name": r["func_name"], "sig": sig, "examples": vis + hid})

    res_vis = verify_wasm_batch(tasks_vis, chunk_size=200)
    res_all = verify_wasm_batch(tasks_all, chunk_size=200) if tasks_all else res_vis

    n = len(recs)
    k_max = max((len(r.get("samples_hex", [])) for r in recs), default=1)
    valid_wasm = 0
    total_samples = 0
    pass1_vis, passk_vis, passk_strict = 0, 0, 0
    bit_only_passk, bit_only_total = 0, 0

    for i, r in enumerate(recs):
        samples = r.get("samples_hex", [])
        got_vis, got_strict = False, False
        for k in range(len(samples)):
            total_samples += 1
            rv = res_vis.get(f"{i}_{k}", {})
            ra = res_all.get(f"{i}_{k}", rv)
            if rv.get("error") != "invalid_wasm":
                valid_wasm += 1
            if rv.get("ok"):
                if k == 0:
                    pass1_vis += 1
                got_vis = True
                if ra.get("ok"):
                    got_strict = True
        passk_vis += int(got_vis)
        passk_strict += int(got_strict)
        if r.get("bit_only"):
            bit_only_total += 1
            bit_only_passk += int(got_strict)

    print(f"=== Wasm Score: {gens_path.name} ({n} tasks x {k_max} samples) ===")
    print(f"Valid Wasm modules:   {valid_wasm}/{total_samples} ({100*valid_wasm/max(1,total_samples):.1f}%)")
    print(f"Pass@1 (visible):     {pass1_vis}/{n} ({100*pass1_vis/max(1,n):.1f}%)")
    print(f"Pass@{k_max} (visible):     {passk_vis}/{n} ({100*passk_vis/max(1,n):.1f}%)")
    print(f"Strict Pass@{k_max} (+hid): {passk_strict}/{n} ({100*passk_strict/max(1,n):.1f}%)")
    if bit_only_total:
        print(f"  Bit-Only (no Eng):  {bit_only_passk}/{bit_only_total} ({100*bit_only_passk/bit_only_total:.1f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("gens_jsonl", type=Path)
    args = ap.parse_args()
    score_file(args.gens_jsonl)
