"""Score Stage 2C (Body-Only Wasm Opcodes) generations by wrapping with deterministic Wasm framing.

Usage:
    python dataset/wasm/score_opcodes.py dataset/wasm/stage2_arm_c_opcodes.opcodes.gens.jsonl
"""

import argparse
import collections
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_body_only_wasm import wrap_wasm_body
from compile_c_to_wasm import verify_wasm_batch


def pick_valid_trimmed(cands_list: list[list[str]]) -> list[str]:
    """For each sample, picks the first candidate (raw or 0x0b-trimmed) that passes WebAssembly.Module()."""
    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / "cands.json"
        p_in.write_text(json.dumps(cands_list), encoding="utf-8")
        js = (
            "const fs=require('fs');"
            "const arr=JSON.parse(fs.readFileSync(process.argv[1],'utf8'));"
            "const out=arr.map(cands=>{"
            "for(const h of cands){try{new WebAssembly.Module(Buffer.from(h,'hex'));return h;}catch(e){}}"
            "return cands[0];});"
            "process.stdout.write(JSON.stringify(out));"
        )
        out = subprocess.check_output(["node", "-e", js, str(p_in)], text=True)
        return json.loads(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gens_path", type=Path)
    ap.add_argument("--trim-end", action="store_true", help="Trim trailing bytes after function-closing 0x0b")
    args = ap.parse_args()

    recs = [json.loads(l) for l in args.gens_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(recs)
    k_max = max((len(r.get("samples_hex", [])) for r in recs), default=1)

    meta = []
    cands_list = []
    for i, r in enumerate(recs):
        sig = r["prompt"].rstrip("\n").splitlines()[-1]
        for k, h in enumerate(r.get("samples_hex", [])):
            body = bytes.fromhex(h)
            cands = [body]
            if args.trim_end:
                for pos in range(len(body) - 1, 0, -1):
                    if body[pos - 1] == 0x0B:
                        cands.append(body[:pos])
                        if len(cands) >= 10:
                            break
            meta.append((i, k, r, sig))
            cands_list.append([wrap_wasm_body(sig, r["func_name"], c).hex() for c in cands])

    chosen = pick_valid_trimmed(cands_list) if args.trim_end else [c[0] for c in cands_list]

    tasks = []
    for (i, k, r, sig), wh in zip(meta, chosen):
        tasks.append({
            "id": f"{i}_{k}",
            "wasm_hex": wh,
            "func_name": r["func_name"],
            "sig": sig,
            "examples": r["examples"],
        })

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

    print("\n================ STAGE 2C (BODY-ONLY WASM OPCODES) ================")
    print(f"Tasks evaluated:    {n} (out of 296 Stage 2 tasks; 5 Data-section tasks excluded)")
    print(f"Valid Wasm (Node):  {valid_wasm}/{total_s} ({100*valid_wasm/max(1,total_s):.1f}%)")
    print(f"Pass@1:             {pass1:3d}/{n} ({100*pass1/n:5.1f}%)  [of 296: {100*pass1/296:5.1f}%]")
    print(f"Pass@{k_max}:             {sum(passk_flags):3d}/{n} ({100*sum(passk_flags)/n:5.1f}%)  [of 296: {100*sum(passk_flags)/296:5.1f}%]")
    print(f"Top errors:         {dict(err_counts.most_common(6))}")
    print("-------------------------------------------------------------------")
    print("Reference Stage 2A (Spec -> C -> zig cc): Pass@1 = 36.5% | Pass@5 = 57.1% | Valid = 90.9%")
    print("Reference Stage 2B (Spec -> raw .wasm):   Pass@1 =  4.7% | Pass@5 =  7.4% | Valid =  3.5%")
    print("===================================================================")


if __name__ == "__main__":
    main()
