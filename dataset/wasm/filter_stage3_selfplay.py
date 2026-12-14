"""Stage 3 Self-Play Anti-Reward-Hacking Filter & Dataset Builder.

Takes raw Stage 3 generations (1,500 tasks x 8 samples = 12,000 candidates), applies:
  1. Deterministic wrap_wasm_body + 0x0b end-trimming
  2. Visible @example verification in Node 22
  3. Differential Oracle Fuzzing: runs BOTH candidate .wasm and reference .wasm on 12
     hidden randomized + edge-case inputs to prevent reward hacking (hardcoding @example).
  4. Superoptimization tracking: records candidates strictly SHORTER than zig cc -Os!
  5. Packs verified Self-Play winners (upsampled x3) + Stage 2C base train into
     dataset/wasm/stage3_selfplay/sft_train.bin & sft_train_index.npy (3-column index).

Usage:
    python dataset/wasm/filter_stage3_selfplay.py dataset/wasm/stage2_arm_c_opcodes.selfplay_pool.gens.jsonl
"""

import argparse
import concurrent.futures
import json
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_body_only_wasm import DOMAIN_TAG, MAX_RECORD_BYTES, parse_c_sig_types, wrap_wasm_body
from compile_c_to_wasm import verify_wasm_batch

OUT_DIR = HERE / "stage3_selfplay"

ORACLE_JS = r"""
const fs = require('fs');
const tasks = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));

function genInputs(paramTypes, seed) {
  let s = seed >>> 0;
  const rand = () => { s = (Math.imul(1664525, s) + 1013904223) >>> 0; return s / 4294967296; };
  const i32Edges = [0, 1, -1, 2, -2, 7, 15, 42, -99, 255, 1024, -1024];
  const f64Edges = [0.0, 1.0, -1.0, 2.5, -3.25, 0.5, 10.0, -42.5, 100.0, 0.125, -0.75, 7.25];
  const cases = [];
  for (let t = 0; t < 12; t++) {
    const args = [];
    for (let p = 0; p < paramTypes.length; p++) {
      const vt = paramTypes[p];
      if (vt === 0x7f) {
        const v = t < 6 ? i32Edges[(t + p * 3) % i32Edges.length] : ((rand() * 2000 - 1000) | 0);
        args.push(v);
      } else if (vt === 0x7e) {
        const v = t < 6 ? BigInt(i32Edges[(t + p * 3) % i32Edges.length]) : BigInt((rand() * 20000 - 10000) | 0);
        args.push(v);
      } else if (vt === 0x7d || vt === 0x7c) {
        const v = t < 6 ? f64Edges[(t + p * 3) % f64Edges.length] : Math.round((rand() * 200 - 100) * 4) / 4;
        args.push(v);
      }
    }
    cases.push(args);
  }
  return cases;
}

const results = {};
for (const t of tasks) {
  try {
    const refMod = new WebAssembly.Module(Buffer.from(t.ref_wasm_hex, 'hex'));
    const candMod = new WebAssembly.Module(Buffer.from(t.cand_wasm_hex, 'hex'));
    const refInst = new WebAssembly.Instance(refMod, {});
    const candInst = new WebAssembly.Instance(candMod, {});
    const refFn = refInst.exports[t.func_name];
    const candFn = candInst.exports[t.func_name];
    if (typeof refFn !== 'function' || typeof candFn !== 'function') {
      results[t.id] = false; continue;
    }
    const cases = genInputs(t.param_types, t.seed);
    let ok = true;
    for (const args of cases) {
      let r1, r2;
      try { r1 = refFn(...args); } catch { continue; }
      try { r2 = candFn(...args); } catch { ok = false; break; }
      if (typeof r1 === 'bigint') {
        if (r1 !== r2) { ok = false; break; }
      } else if (Number.isNaN(r1) && Number.isNaN(r2)) {
        continue;
      } else if (Math.abs(r1 - r2) > 1e-4) {
        ok = false; break;
      }
    }
    results[t.id] = ok;
  } catch {
    results[t.id] = false;
  }
}
fs.writeFileSync(process.argv[3], JSON.stringify(results));
"""


def pick_trimmed_bodies(cands_list: list[list[tuple[bytes, str]]]) -> list[tuple[bytes, str] | None]:
    """Returns first (trimmed_body_bytes, wrapped_hex) that passes WebAssembly.Module(), else None."""
    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / "cands.json"
        p_in.write_text(json.dumps([[wh for _, wh in c] for c in cands_list]), encoding="utf-8")
        js = (
            "const fs=require('fs');"
            "const arr=JSON.parse(fs.readFileSync(process.argv[1],'utf8'));"
            "const out=arr.map(cands=>{"
            "for(let j=0;j<cands.length;j++){try{new WebAssembly.Module(Buffer.from(cands[j],'hex'));return j;}catch(e){}}"
            "return -1;});"
            "process.stdout.write(JSON.stringify(out));"
        )
        idxs = json.loads(subprocess.check_output(["node", "-e", js, str(p_in)], text=True))
        return [cands_list[i][j] if j >= 0 else None for i, j in enumerate(idxs)]


def run_oracle_fuzz(oracle_tasks: list[dict], chunk_size: int = 40, workers: int = 8) -> dict[str, bool]:
    results = {}
    if not oracle_tasks:
        return results
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        js_path = td_path / "oracle.js"
        js_path.write_text(ORACLE_JS, encoding="utf-8")
        chunks = [(start, oracle_tasks[start:start + chunk_size]) for start in range(0, len(oracle_tasks), chunk_size)]

        def run_one_chunk(tag, chunk):
            if not chunk:
                return {}
            p_in = td_path / f"in_{tag}.json"
            p_out = td_path / f"out_{tag}.json"
            p_in.write_text(json.dumps(chunk), encoding="utf-8")
            try:
                proc = subprocess.run(["node", "--max-old-space-size=128", str(js_path), str(p_in), str(p_out)],
                                      capture_output=True, text=True, timeout=1.5 if len(chunk) > 1 else 0.7)
                if proc.returncode == 0 and p_out.exists():
                    return json.loads(p_out.read_text(encoding="utf-8"))
            except subprocess.TimeoutExpired:
                pass
            if len(chunk) == 1:
                return {chunk[0]["id"]: False}
            mid = len(chunk) // 2
            res = run_one_chunk(f"{tag}_L", chunk[:mid])
            res.update(run_one_chunk(f"{tag}_R", chunk[mid:]))
            return res

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for part in ex.map(lambda c: run_one_chunk(*c), chunks):
                results.update(part)
    return results


def pack_3col(records: list[tuple[bytes, bytes]], out_bin: Path, out_idx: Path) -> dict:
    buf = bytearray()
    index = []
    kept, skipped = 0, 0
    for prompt_b, body_b in records:
        payload = struct.pack(">H", len(body_b)) + body_b
        if len(prompt_b) + len(payload) > MAX_RECORD_BYTES:
            skipped += 1
            continue
        s = len(buf)
        buf.extend(prompt_b)
        b = len(buf)
        buf.extend(payload)
        e = len(buf)
        index.append([s, b, e])
        kept += 1
    out_bin.write_bytes(bytes(buf))
    np.save(out_idx, np.array(index, dtype=np.int64))
    return {"kept": kept, "skipped": skipped, "bytes": len(buf)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gens_path", type=Path)
    ap.add_argument("--base-dir", type=Path, default=HERE / "stage2_ab" / "arm_c_opcodes")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    recs = [json.loads(l) for l in args.gens_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta, cands_list = [], []
    for i, r in enumerate(recs):
        sig = r["prompt"].rstrip("\n").splitlines()[-1]
        for k, h in enumerate(r.get("samples_hex", [])):
            b = bytes.fromhex(h)
            cands = [b] + [b[:pos] for pos in range(len(b) - 1, 0, -1) if b[pos - 1] == 0x0B][:9]
            meta.append((i, k, r, sig))
            cands_list.append([(c, wrap_wasm_body(sig, r["func_name"], c).hex()) for c in cands])

    print(f"Validating & trimming {len(cands_list)} Self-Play candidates...", flush=True)
    valid_picks = pick_trimmed_bodies(cands_list)

    vtasks = []
    pick_map = {}
    for (i, k, r, sig), pick in zip(meta, valid_picks):
        if pick is None:
            continue
        body_b, wh = pick
        tid = f"{i}_{k}"
        pick_map[tid] = (i, k, r, sig, body_b, wh)
        vtasks.append({"id": tid, "wasm_hex": wh, "func_name": r["func_name"], "sig": sig, "examples": r["examples"]})

    print(f"Valid Wasm modules: {len(vtasks)}/{len(cands_list)} ({100*len(vtasks)/max(1,len(cands_list)):.1f}%)", flush=True)
    vis_res = verify_wasm_batch(vtasks, chunk_size=40)
    vis_pass = [tid for tid, v in vis_res.items() if v.get("ok")]
    print(f"Passed visible @example: {len(vis_pass)}", flush=True)

    # Anti-reward-hacking: Differential Oracle Fuzzing on 12 hidden inputs for all scalar functions
    oracle_tasks = []
    pointer_pass = []
    for tid in vis_pass:
        i, k, r, sig, body_b, wh = pick_map[tid]
        params, _res, needs_mem = parse_c_sig_types(sig)
        if needs_mem or not params:
            pointer_pass.append(tid)
        else:
            oracle_tasks.append({
                "id": tid,
                "func_name": r["func_name"],
                "ref_wasm_hex": r["ref_wasm_hex"],
                "cand_wasm_hex": wh,
                "param_types": params,
                "seed": i * 31 + k + 7,
            })

    oracle_res = run_oracle_fuzz(oracle_tasks, chunk_size=40, workers=8)
    oracle_pass = [tid for tid, ok in oracle_res.items() if ok]
    hacked_caught = len(oracle_tasks) - len(oracle_pass)
    print(f"Differential Oracle Fuzzing (12 hidden inputs): {len(oracle_pass)}/{len(oracle_tasks)} PASS | Reward-hacks/bugs caught: {hacked_caught}", flush=True)

    verified_tids = set(oracle_pass) | set(pointer_pass)
    by_task = {}
    shorter_than_zig = 0
    for tid in verified_tids:
        i, k, r, sig, body_b, wh = pick_map[tid]
        by_task.setdefault(i, []).append((len(body_b), body_b, r))

    sp_pairs = []
    for i, sol_list in by_task.items():
        # Deduplicate by exact bytes and sort shortest first (AlphaDev-style!)
        seen = set()
        uniq = []
        for blen, bb, r in sorted(sol_list, key=lambda x: x[0]):
            if bb not in seen:
                seen.add(bb)
                uniq.append((blen, bb, r))
        best_len, best_bb, r = uniq[0]
        if best_len < r["ref_body_len"]:
            shorter_than_zig += 1
        # Keep up to 2 shortest distinct passing solutions per task, upsampled x3
        for _, bb, r in uniq[:2]:
            p_b = DOMAIN_TAG + r["prompt"].encode("utf-8")
            for _ in range(3):
                sp_pairs.append((p_b, bb))

    print(f"Unique tasks solved by Self-Play: {len(by_task)}/{len(recs)} ({100*len(by_task)/max(1,len(recs)):.1f}%)")
    print(f"Superoptimized (STRICTLY SHORTER than zig cc -Os!): {shorter_than_zig} tasks!")

    # Combine with base train records (e.g. Stage 2C or Stage 3 Round 1) so model retains broad coverage
    base_dir = args.base_dir
    out_dir = args.out_dir
    base_blob = (base_dir / "sft_train.bin").read_bytes()
    base_idx = np.load(base_dir / "sft_train_index.npy")[:, :3]
    base_pairs = []
    for s, b, e in base_idx:
        p_b = base_blob[s:b]
        body_b = base_blob[b + 2:e]  # strip 2-byte length prefix
        base_pairs.append((p_b, body_b))

    all_pairs = base_pairs + sp_pairs
    random.Random(42).shuffle(all_pairs)

    out_dir.mkdir(parents=True, exist_ok=True)
    stats = pack_3col(all_pairs, out_dir / "sft_train.bin", out_dir / "sft_train_index.npy")
    # Copy val & eval cleanly (ensure 3-col val index)
    shutil.copy2(base_dir / "sft_val.bin", out_dir / "sft_val.bin")
    val_idx = np.load(base_dir / "sft_val_index.npy")[:, :3]
    np.save(out_dir / "sft_val_index.npy", val_idx)
    shutil.copy2(base_dir / "sft_eval_opcodes.jsonl", out_dir / "sft_eval_opcodes.jsonl")

    summary = {
        "pool_tasks": len(recs),
        "solved_tasks": len(by_task),
        "reward_hacks_caught_by_oracle": hacked_caught,
        "shorter_than_zig_cc": shorter_than_zig,
        "selfplay_records_added": len(sp_pairs),
        "total_train_records": stats["kept"],
        "train_bytes": stats["bytes"],
    }
    (out_dir / "stage3_filter_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Stage 3 Self-Play Training Bundle Ready ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
