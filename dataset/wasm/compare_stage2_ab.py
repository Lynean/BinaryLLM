"""Side-by-side Stage 2 A/B scorer: Arm A (spec -> C source) vs Arm B (spec -> .wasm bytes).

Usage:
    python dataset/wasm/compare_stage2_ab.py <arm_a.eval_c.gens.jsonl> <arm_b.eval_wasm.gens.jsonl>
"""

import argparse
import collections
import concurrent.futures
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from compile_c_to_wasm import compile_one_c_to_wasm, verify_wasm_batch


def score_arm_a_c(gens_path: Path, workers: int = 8) -> dict:
    recs = [json.loads(l) for l in gens_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(recs)
    k_max = max((len(r.get("samples", [])) for r in recs), default=1)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        work_dir = td_path / "work"
        zig_cache = td_path / "zig_cache"
        work_dir.mkdir()
        zig_cache.mkdir()

        items = []
        meta = {}
        idx = 0
        for i, r in enumerate(recs):
            for k, body in enumerate(r.get("samples", [])):
                rec = {"func_name": r["func_name"], "prompt": r["prompt"], "body": body}
                items.append((idx, rec, work_dir, zig_cache))
                meta[idx] = (i, k, r)
                idx += 1

        compiled_tasks = []
        compile_ok = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for c_idx, wasm_bytes, err in ex.map(compile_one_c_to_wasm, items):
                if wasm_bytes is not None:
                    compile_ok += 1
                    i, k, r = meta[c_idx]
                    sig = r["prompt"].rstrip("\n").splitlines()[-1]
                    compiled_tasks.append({
                        "id": f"{i}_{k}",
                        "wasm_hex": wasm_bytes.hex(),
                        "func_name": r["func_name"],
                        "sig": sig,
                        "examples": r["examples"],
                    })

    res = verify_wasm_batch(compiled_tasks, chunk_size=200)
    pass1 = 0
    passk_flags = [False] * n
    for i, r in enumerate(recs):
        for k in range(len(r.get("samples", []))):
            rv = res.get(f"{i}_{k}", {})
            if rv.get("ok"):
                if k == 0:
                    pass1 += 1
                passk_flags[i] = True
    return {
        "n": n, "k": k_max, "pass1": pass1, "passk": sum(passk_flags),
        "compile_ok_pct": round(100.0 * compile_ok / max(1, len(items)), 1),
        "flags": passk_flags,
    }


def score_arm_b_wasm(gens_path: Path) -> dict:
    recs = [json.loads(l) for l in gens_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(recs)
    k_max = max((len(r.get("samples_hex", [])) for r in recs), default=1)

    tasks = []
    for i, r in enumerate(recs):
        sig = r["prompt"].rstrip("\n").splitlines()[-1]
        for k, h in enumerate(r.get("samples_hex", [])):
            tasks.append({"id": f"{i}_{k}", "wasm_hex": h, "func_name": r["func_name"], "sig": sig, "examples": r["examples"]})
    res = verify_wasm_batch(tasks, chunk_size=200)

    valid_wasm, total_s = 0, 0
    pass1 = 0
    passk_flags = [False] * n
    err_counts = collections.Counter()
    for i, r in enumerate(recs):
        for k in range(len(r.get("samples_hex", []))):
            total_s += 1
            rv = res.get(f"{i}_{k}", {})
            err = rv.get("error", "")
            if err != "invalid_wasm":
                valid_wasm += 1
            if rv.get("ok"):
                if k == 0:
                    pass1 += 1
                passk_flags[i] = True
            else:
                err_counts[err or "unknown"] += 1
    return {
        "n": n, "k": k_max, "pass1": pass1, "passk": sum(passk_flags),
        "valid_wasm_pct": round(100.0 * valid_wasm / max(1, total_s), 1),
        "err_counts": dict(err_counts.most_common(6)),
        "flags": passk_flags,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm_a_gens", type=Path)
    ap.add_argument("arm_b_gens", type=Path)
    args = ap.parse_args()

    a = score_arm_a_c(args.arm_a_gens)
    b = score_arm_b_wasm(args.arm_b_gens)

    n = min(a["n"], b["n"])
    both = sum(1 for i in range(n) if a["flags"][i] and b["flags"][i])
    only_a = sum(1 for i in range(n) if a["flags"][i] and not b["flags"][i])
    only_b = sum(1 for i in range(n) if b["flags"][i] and not a["flags"][i])

    print("\n================ STAGE 2 A/B COMPARISON ================")
    print(f"Arm A (spec -> C -> zig cc): Pass@1 = {a['pass1']:3d}/{a['n']} ({100*a['pass1']/a['n']:5.1f}%) | Pass@{a['k']} = {a['passk']:3d}/{a['n']} ({100*a['passk']/a['n']:5.1f}%) | Compile OK = {a['compile_ok_pct']}%")
    print(f"Arm B (spec -> .wasm raw):   Pass@1 = {b['pass1']:3d}/{b['n']} ({100*b['pass1']/b['n']:5.1f}%) | Pass@{b['k']} = {b['passk']:3d}/{b['n']} ({100*b['passk']/b['n']:5.1f}%) | Valid Wasm = {b['valid_wasm_pct']}%")
    print(f"Overlap (Pass@{a['k']}):           Both = {both} | Only A = {only_a} | Only B = {only_b}")
    print(f"Arm B top errors:            {b['err_counts']}")
    print("========================================================")


if __name__ == "__main__":
    main()
