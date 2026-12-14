"""Stage 0 — Compile C BlockIDE tasks (out/sft_c) to standalone WebAssembly (.wasm) & verify in Node 22 sandbox.

Outputs (under dataset/wasm/out/):
  - wasm_{train,val,eval}.jsonl       : verified tasks with wasm_hex, wasm_nbytes, prompt, examples
  - wasm_{train,val}.bin + _index.npy : length-prefixed binary records for BitLLM training:
      0xAA + "<blockide:wasm>\\n" + prompt_utf8 + uint16_be(len(wasm)) + wasm_bytes
      (index row = [record_start, body_start, record_end], where body = 2-byte length + wasm_bytes)
  - stage0_report.json                : compile rate, reference pass rate, and .wasm byte size percentiles
"""

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SFT_C_DIR = HERE.parent / "blockide_gen" / "out" / "sft_c"
OUT_DIR = HERE / "out"
RUNNER_JS = HERE / "wasm_runner.mjs"

WASM_DOMAIN_BYTE = 0xAA
WASM_TAG = "<blockide:wasm>\n"

# Freestanding C prelude: zero external imports, compiles math/ctype/string helpers directly to Wasm ops
FREESTANDING_PRELUDE = r"""
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <limits.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
static inline int abs(int x) { return x < 0 ? -x : x; }
static inline long labs(long x) { return x < 0 ? -x : x; }
static inline long long llabs(long long x) { return x < 0 ? -x : x; }
static inline double fabs(double x) { return __builtin_fabs(x); }
static inline float fabsf(float x) { return __builtin_fabsf(x); }
static inline double sqrt(double x) { return __builtin_sqrt(x); }
static inline float sqrtf(float x) { return __builtin_sqrtf(x); }
static inline double floor(double x) { return __builtin_floor(x); }
static inline double ceil(double x) { return __builtin_ceil(x); }
static inline double trunc(double x) { return __builtin_trunc(x); }
static inline double fmin(double a, double b) { return a < b ? a : b; }
static inline double fmax(double a, double b) { return a > b ? a : b; }
static inline int isdigit(int c) { return c >= '0' && c <= '9'; }
static inline int islower(int c) { return c >= 'a' && c <= 'z'; }
static inline int isupper(int c) { return c >= 'A' && c <= 'Z'; }
static inline int isalpha(int c) { return islower(c) || isupper(c); }
static inline int isalnum(int c) { return isalpha(c) || isdigit(c); }
static inline int isspace(int c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }
static inline int tolower(int c) { return isupper(c) ? c + 32 : c; }
static inline int toupper(int c) { return islower(c) ? c - 32 : c; }
static inline size_t strlen(const char *s) { size_t n = 0; while (s[n]) n++; return n; }
static inline int strcmp(const char *a, const char *b) { while (*a && *a == *b) { a++; b++; } return (unsigned char)*a - (unsigned char)*b; }
static inline int strncmp(const char *a, const char *b, size_t n) { for (size_t i = 0; i < n; i++) { if (a[i] != b[i] || !a[i]) return (unsigned char)a[i] - (unsigned char)b[i]; } return 0; }
static inline char *strchr(const char *s, int c) { while (*s) { if (*s == (char)c) return (char *)s; s++; } return c == 0 ? (char *)s : NULL; }
"""


# @desc Compiles one C task record into a standalone freestanding WebAssembly module via zig cc.
# @in item: tuple - (idx, rec_dict, work_dir, zig_cache_dir)
# @out compiled: tuple - (idx, wasm_bytes or None, err_reason)
# @group Stage0 | Compile
# @color blue
def compile_one_c_to_wasm(item):
    idx, rec, work_dir, zig_cache = item
    fn = rec["func_name"]
    sig = rec["prompt"].rstrip("\n").splitlines()[-1]
    needs_mem = ("*" in sig) or ("[" in sig)
    src = FREESTANDING_PRELUDE + "\n" + sig + "\n" + rec["body"] + "\n"

    c_path = work_dir / f"t{idx}.c"
    w_path = work_dir / f"t{idx}.wasm"
    c_path.write_text(src, encoding="utf-8")

    env = os.environ.copy()
    env["ZIG_LOCAL_CACHE_DIR"] = str(zig_cache / f"loc_{idx % 16}")
    env["ZIG_GLOBAL_CACHE_DIR"] = str(zig_cache / "global")

    cmd = [
        sys.executable, "-m", "ziglang", "cc",
        "-target", "wasm32-freestanding",
        "-nostdlib",
        "-Os",
        "-Wl,--no-entry",
        f"-Wl,--export={fn}",
        "-Wl,--strip-all",
    ]
    if needs_mem:
        cmd.append("-Wl,--export-memory")
    cmd.extend(["-o", str(w_path), str(c_path)])

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, env=env)
        if proc.returncode == 0 and w_path.exists():
            data = w_path.read_bytes()
            w_path.unlink(missing_ok=True)
            c_path.unlink(missing_ok=True)
            compiled = (idx, data, "")
            return compiled
        err = (proc.stderr or "compile_failed").strip().splitlines()[0][:120]
    except subprocess.TimeoutExpired:
        err = "compile_timeout"
    c_path.unlink(missing_ok=True)
    w_path.unlink(missing_ok=True)
    compiled = (idx, None, err)
    return compiled


# @desc Executes a list of compiled Wasm tasks inside isolated Node 22 worker subprocesses with memory & time limits.
# @in tasks: list - Dicts with id, wasm_hex, func_name, sig, examples
# @in chunk_size: int - Tasks per Node subprocess batch
# @out results: dict - Mapping from str(id) -> {ok, passed, total, error}
# @group Stage0 | Sandboxed Runner
# @color green
def verify_wasm_batch(tasks, chunk_size=200):
    results = {}
    if not tasks:
        return results

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        def run_chunk(chunk_id, chunk):
            in_p = td_path / f"in_{chunk_id}.json"
            out_p = td_path / f"out_{chunk_id}.json"
            in_p.write_text(json.dumps(chunk), encoding="utf-8")
            cmd = ["node", "--max-old-space-size=128", str(RUNNER_JS), str(in_p), str(out_p)]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
                if proc.returncode == 0 and out_p.exists():
                    return json.loads(out_p.read_text(encoding="utf-8"))
            except subprocess.TimeoutExpired:
                pass
            # Fallback: isolate hung/crashing task one by one with 2s timeout
            partial = {}
            for t in chunk:
                s_in = td_path / f"one_{t['id']}.json"
                s_out = td_path / f"one_out_{t['id']}.json"
                s_in.write_text(json.dumps([t]), encoding="utf-8")
                try:
                    p2 = subprocess.run(["node", "--max-old-space-size=128", str(RUNNER_JS), str(s_in), str(s_out)],
                                        capture_output=True, text=True, timeout=2)
                    if p2.returncode == 0 and s_out.exists():
                        partial.update(json.loads(s_out.read_text(encoding="utf-8")))
                        continue
                except subprocess.TimeoutExpired:
                    pass
                partial[str(t["id"])] = {"ok": False, "passed": 0, "total": len(t["examples"]), "error": "timeout_or_crash"}
            return partial

        chunks = [(ci, tasks[i : i + chunk_size]) for ci, i in enumerate(range(0, len(tasks), chunk_size))]
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(chunks)))) as pool:
            for res in pool.map(lambda c: run_chunk(*c), chunks):
                results.update(res)
    return results


# @desc Packs verified Wasm tasks into length-prefixed binary format: 0xAA + <blockide:wasm>\n + prompt + uint16_be(len) + wasm.
# @in records: list - Verified dicts with prompt and wasm_bytes
# @in out_prefix: Path - Output path prefix (writes .bin and _index.npy)
# @in max_record_bytes: int - Maximum allowed total record size in bytes
# @out pack_stats: dict - Kept count, skipped_too_long count, and total bytes
# @group Stage0 | Binary Packing
# @color teal
def pack_length_prefixed(records, out_prefix, max_record_bytes=1024):
    hdr = bytes([WASM_DOMAIN_BYTE]) + WASM_TAG.encode("utf-8")
    blob = bytearray()
    index = []
    skipped_long = 0
    for r in records:
        prompt_b = hdr + r["prompt"].encode("utf-8")
        wasm_b = r["wasm_bytes"]
        body_b = struct.pack(">H", len(wasm_b)) + wasm_b
        total_len = len(prompt_b) + len(body_b)
        if total_len > max_record_bytes:
            skipped_long += 1
            continue
        rec_start = len(blob)
        body_start = rec_start + len(prompt_b)
        blob.extend(prompt_b)
        blob.extend(body_b)
        rec_end = len(blob)
        index.append((rec_start, body_start, rec_end))
    out_prefix.with_suffix(".bin").write_bytes(blob)
    np.save(str(out_prefix) + "_index.npy", np.array(index, dtype=np.int64))
    pack_stats = {"kept": len(index), "skipped_too_long": skipped_long, "bytes": len(blob)}
    return pack_stats


# @desc Compiles and verifies one sft_c split (train, val, or eval) into standalone Wasm modules.
# @in split_name: str - "train", "val", or "eval"
# @in src_jsonl: Path - Source sft_c JSONL file
# @in limit: int - Optional cap on tasks (0 = all)
# @in workers: int - Parallel zig cc workers
# @in max_record_bytes: int - Max total record length for packing
# @out report: dict - Split compile/verify statistics and byte size percentiles
# @group Stage0 | Pipeline
# @color amber
def process_split(split_name, src_jsonl, limit=0, workers=12, max_record_bytes=1024):
    recs = [json.loads(l) for l in src_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit > 0:
        recs = recs[:limit]
    t0 = time.time()
    print(f"\n=== [{split_name}] Compiling {len(recs):,} C tasks to WebAssembly ({workers} workers) ===", flush=True)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        work_dir = td_path / "work"
        zig_cache = td_path / "zig_cache"
        work_dir.mkdir()
        zig_cache.mkdir()

        # Warm zig global cache once with task 0 to avoid parallel race on first run
        compiled_map = {}
        compile_errs = {}
        first = compile_one_c_to_wasm((0, recs[0], work_dir, zig_cache))
        if first[1] is not None:
            compiled_map[0] = first[1]
        else:
            compile_errs[0] = first[2]

        if len(recs) > 1:
            items = [(i, recs[i], work_dir, zig_cache) for i in range(1, len(recs))]
            done = 1
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for idx, wbytes, err in pool.map(compile_one_c_to_wasm, items):
                    if wbytes is not None:
                        compiled_map[idx] = wbytes
                    else:
                        compile_errs[idx] = err
                    done += 1
                    if done % 1000 == 0 or done == len(recs):
                        print(f"  compiled {done:,}/{len(recs):,} | ok={len(compiled_map):,} | {time.time()-t0:.1f}s", flush=True)

    # Verify all compiled Wasm modules in Node 22 sandbox
    run_tasks = []
    for idx, wbytes in sorted(compiled_map.items()):
        r = recs[idx]
        sig = r["prompt"].rstrip("\n").splitlines()[-1]
        run_tasks.append({
            "id": idx,
            "wasm_hex": wbytes.hex(),
            "func_name": r["func_name"],
            "sig": sig,
            "examples": r["examples"],
        })

    t1 = time.time()
    verdicts = verify_wasm_batch(run_tasks, chunk_size=200)
    print(f"  verified {len(run_tasks):,} Wasm modules in Node 22 sandbox ({time.time()-t1:.1f}s)", flush=True)

    passed_recs = []
    fail_reasons = {}
    for idx, wbytes in sorted(compiled_map.items()):
        v = verdicts.get(str(idx), {"ok": False, "error": "missing"})
        if v.get("ok"):
            r = dict(recs[idx])
            r["wasm_hex"] = wbytes.hex()
            r["wasm_nbytes"] = len(wbytes)
            r["wasm_bytes"] = wbytes
            passed_recs.append(r)
        else:
            err_key = (v.get("error") or "unknown").split(":")[0]
            fail_reasons[err_key] = fail_reasons.get(err_key, 0) + 1

    # Save JSONL (hex) + length-prefixed .bin/.npy (for train/val)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = OUT_DIR / f"wasm_{split_name}.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in passed_recs:
            row = {k: v for k, v in r.items() if k != "wasm_bytes"}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    pack_stats = None
    if split_name in ("train", "val"):
        pack_stats = pack_length_prefixed(passed_recs, OUT_DIR / f"wasm_{split_name}", max_record_bytes=max_record_bytes)

    sizes = [r["wasm_nbytes"] for r in passed_recs]
    n_compiled = len(compiled_map)
    n_passed = len(passed_recs)
    pass_rate_of_compiled = (n_passed / n_compiled * 100.0) if n_compiled else 0.0
    report = {
        "total_c_tasks": len(recs),
        "compiled_ok": n_compiled,
        "compile_rate_pct": round(n_compiled / max(1, len(recs)) * 100.0, 2),
        "verified_pass": n_passed,
        "pass_rate_of_compiled_pct": round(pass_rate_of_compiled, 2),
        "wasm_bytes_median": int(np.median(sizes)) if sizes else 0,
        "wasm_bytes_p90": int(np.percentile(sizes, 90)) if sizes else 0,
        "wasm_bytes_max": int(max(sizes)) if sizes else 0,
        "top_verify_failures": dict(sorted(fail_reasons.items(), key=lambda x: -x[1])[:8]),
        "pack_stats": pack_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"  [{split_name}] Compiled: {n_compiled:,}/{len(recs):,} ({report['compile_rate_pct']}%) | "
          f"Verified PASS: {n_passed:,}/{n_compiled:,} ({report['pass_rate_of_compiled_pct']}%) | "
          f"Wasm size median={report['wasm_bytes_median']}B, p90={report['wasm_bytes_p90']}B, max={report['wasm_bytes_max']}B", flush=True)
    return report


# @entry
# @desc CLI entry for Stage 0 C-to-WebAssembly dataset compilation & sandbox verification.
# @group Stage0 | CLI
# @color slate
def main():
    ap = argparse.ArgumentParser(description="Stage 0: Compile sft_c to standalone Wasm & verify in Node 22")
    ap.add_argument("--limit", type=int, default=0, help="Limit tasks per split (0 = all)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-record-bytes", type=int, default=1024)
    ap.add_argument("--splits", nargs="+", default=["eval", "val", "train"])
    args = ap.parse_args()

    split_files = {
        "train": SFT_C_DIR / "sft_train_gen.jsonl",
        "val": SFT_C_DIR / "sft_val_gen.jsonl",
        "eval": SFT_C_DIR / "sft_eval_gen.jsonl",
    }
    full_report = {}
    for sp in args.splits:
        full_report[sp] = process_split(sp, split_files[sp], args.limit, args.workers, args.max_record_bytes)

    (OUT_DIR / "stage0_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {OUT_DIR / 'stage0_report.json'}", flush=True)


if __name__ == "__main__":
    main()
