"""Build Stage 2C (Body-Only Wasm Opcodes) dataset & deterministic Wasm framer.

Strips all mechanical Wasm module framing (magic, version, Type/Function/Memory/Global/Export
sections, Code section length, function body length) so BitLLM ONLY predicts:
    vec(local_decls) + Wasm instruction opcodes + 0x0b

At eval time, `wrap_wasm_body(sig, func_name, body_bytes)` deterministically reconstructs a
100% valid WebAssembly module from the C signature + function name + predicted opcode body.

Usage:
    python dataset/wasm/build_body_only_wasm.py
"""

import json
import random
import re
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from compile_c_to_wasm import verify_wasm_batch

DOMAIN_TAG = bytes([0xAA]) + b"<blockide:wasm>\n"
OUT_DIR = HERE / "stage2_ab" / "arm_c_opcodes"
MAX_RECORD_BYTES = 1024

# Standard zig cc freestanding boilerplate (verified constant across 100% of non-data tasks)
SEC_MEMORY_16P = bytes.fromhex("010010")                  # 1 memory, min 16 pages (1 MB)
SEC_GLOBAL_SP = bytes.fromhex("017f01418080c0000b")       # 1 mut i32 global = 65536 (stack ptr)


def encode_uleb128(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def read_uleb128(buf: bytes, pos: int) -> tuple[int, int]:
    val, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def make_section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + encode_uleb128(len(payload)) + payload


def c_type_to_wasm_valtype(ctype: str) -> int:
    t = ctype.strip()
    if "*" in t or "[" in t:
        return 0x7F  # i32 linear-memory pointer
    t = re.sub(r"\b(const|volatile|restrict|static|inline|register)\b", "", t).strip()
    if "double" in t:
        return 0x7C  # f64
    if "float" in t:
        return 0x7D  # f32
    if "long long" in t or "int64_t" in t or "uint64_t" in t:
        return 0x7E  # i64
    if t == "void":
        return 0x00  # void (no result)
    return 0x7F      # i32 (int, unsigned, short, char, bool, size_t, long on wasm32)


def parse_c_sig_types(sig: str) -> tuple[list[int], list[int], bool]:
    m = re.match(r"^(.*?)\b([A-Za-z_]\w*)\s*\((.*)\)\s*\{?\s*$", sig.strip())
    if not m:
        raise ValueError(f"Cannot parse C signature: {sig}")
    ret_str, _fn, params_str = m.group(1).strip(), m.group(2), m.group(3).strip()
    needs_mem = ("*" in sig) or ("[" in sig)

    ret_vt = c_type_to_wasm_valtype(ret_str)
    results = [] if ret_vt == 0x00 else [ret_vt]

    params = []
    if params_str and params_str != "void":
        for p in params_str.split(","):
            p = p.strip()
            if not p:
                continue
            # Strip trailing parameter identifier if present
            if "[" in p:
                params.append(0x7F)
            elif "*" in p:
                params.append(0x7F)
            else:
                parts = p.rsplit(" ", 1)
                t_part = parts[0] if len(parts) > 1 else parts[0]
                params.append(c_type_to_wasm_valtype(t_part))
    return params, results, needs_mem


def extract_wasm_body(wasm_bytes: bytes) -> bytes | None:
    """Returns raw function body (local_decls + opcodes + 0x0b) if single-fn & no Data section."""
    if len(wasm_bytes) < 8 or wasm_bytes[:8] != b"\x00asm\x01\x00\x00\x00":
        return None
    pos = 8
    secs = {}
    while pos < len(wasm_bytes):
        sid = wasm_bytes[pos]
        pos += 1
        slen, pos = read_uleb128(wasm_bytes, pos)
        secs[sid] = wasm_bytes[pos:pos + slen]
        pos += slen
    if 11 in secs or 10 not in secs:
        return None
    cb = secs[10]
    nfn, p = read_uleb128(cb, 0)
    if nfn != 1:
        return None
    blen, p = read_uleb128(cb, p)
    return cb[p:p + blen]


def wrap_wasm_body(sig: str, func_name: str, body_bytes: bytes) -> bytes:
    """Deterministically wraps raw Wasm function body bytes into a complete valid .wasm module."""
    params, results, needs_mem = parse_c_sig_types(sig)

    # Section 1: Type (1 func type)
    type_payload = bytes([0x01, 0x60]) + encode_uleb128(len(params)) + bytes(params) + encode_uleb128(len(results)) + bytes(results)
    # Section 3: Function (1 func -> type 0)
    func_payload = bytes([0x01, 0x00])
    # Section 7: Export (func_name + optional "memory")
    fn_b = func_name.encode("utf-8")
    exports = [encode_uleb128(len(fn_b)) + fn_b + bytes([0x00, 0x00])]
    if needs_mem:
        mem_b = b"memory"
        exports.insert(0, encode_uleb128(len(mem_b)) + mem_b + bytes([0x02, 0x00]))
    export_payload = encode_uleb128(len(exports)) + b"".join(exports)
    # Section 10: Code (1 body)
    code_payload = bytes([0x01]) + encode_uleb128(len(body_bytes)) + body_bytes

    return (
        b"\x00asm\x01\x00\x00\x00"
        + make_section(1, type_payload)
        + make_section(3, func_payload)
        + make_section(5, SEC_MEMORY_16P)
        + make_section(6, SEC_GLOBAL_SP)
        + make_section(7, export_payload)
        + make_section(10, code_payload)
    )


def pack_body_records(records: list[dict], out_bin: Path, out_idx: Path) -> dict:
    buf = bytearray()
    index = []
    kept, skipped = 0, 0
    for r in records:
        prompt_b = DOMAIN_TAG + r["prompt"].encode("utf-8")
        body_b = bytes.fromhex(r["body_hex"])
        payload = struct.pack(">H", len(body_b)) + body_b
        total_len = len(prompt_b) + len(payload)
        if total_len > MAX_RECORD_BYTES:
            skipped += 1
            continue
        start = len(buf)
        buf.extend(prompt_b)
        body_start = len(buf)
        buf.extend(payload)
        end = len(buf)
        index.append([start, body_start, end])
        kept += 1
    out_bin.write_bytes(bytes(buf))
    np.save(out_idx, np.array(index, dtype=np.int64))
    return {"kept": kept, "skipped": skipped, "bytes": len(buf)}


def convert_jsonl(in_path: Path, verify: bool = False) -> list[dict]:
    rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    verify_tasks = []
    for i, r in enumerate(rows):
        body = extract_wasm_body(bytes.fromhex(r["wasm_hex"]))
        if body is None:
            continue
        sig = r["prompt"].rstrip("\n").splitlines()[-1]
        wrapped = wrap_wasm_body(sig, r["func_name"], body)
        rec = {
            "func_name": r["func_name"],
            "prompt": r["prompt"],
            "examples": r["examples"],
            "body_hex": body.hex(),
            "wasm_hex": wrapped.hex(),
        }
        out.append(rec)
        if verify:
            verify_tasks.append({
                "id": str(len(out) - 1),
                "wasm_hex": wrapped.hex(),
                "func_name": r["func_name"],
                "sig": sig,
                "examples": r["examples"],
            })
    if verify:
        res = verify_wasm_batch(verify_tasks, chunk_size=200)
        passed = sum(1 for v in res.values() if v.get("ok"))
        print(f"  [round-trip verify] {in_path.name}: {passed}/{len(verify_tasks)} PASS ({100*passed/max(1,len(verify_tasks)):.2f}%)")
        out = [rec for idx, rec in enumerate(out) if res.get(str(idx), {}).get("ok")]
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Extracting & round-trip verifying Body-Only Wasm datasets...")
    eval_recs = convert_jsonl(HERE / "stage2_ab" / "arm_b_wasm" / "sft_eval_wasm.jsonl", verify=True)
    val_recs = convert_jsonl(HERE / "out" / "wasm_val.jsonl", verify=True)
    train_s0 = convert_jsonl(HERE / "out" / "wasm_train.jsonl", verify=True)
    train_bg = convert_jsonl(HERE / "bit_gym" / "bitgym_train.jsonl", verify=True)

    train_all = train_s0 + train_bg
    rng = random.Random(42)
    rng.shuffle(train_all)

    tr_stats = pack_body_records(train_all, OUT_DIR / "sft_train.bin", OUT_DIR / "sft_train_index.npy")
    va_stats = pack_body_records(val_recs, OUT_DIR / "sft_val.bin", OUT_DIR / "sft_val_index.npy")

    eval_out = OUT_DIR / "sft_eval_opcodes.jsonl"
    with eval_out.open("w", encoding="utf-8") as f:
        for r in eval_recs:
            # Keep wasm_hex key so train_sft_colab.py --generate-only uses length_prefixed=True & saves samples_hex!
            f.write(json.dumps({
                "func_name": r["func_name"],
                "prompt": r["prompt"],
                "examples": r["examples"],
                "body_hex": r["body_hex"],
                "wasm_hex": r["body_hex"],
            }) + "\n")

    manifest = {
        "domain_tag": "0xAA <blockide:wasm_body>\\n",
        "max_record_bytes": MAX_RECORD_BYTES,
        "train": tr_stats,
        "val": va_stats,
        "eval_count": len(eval_recs),
        "median_body_bytes_eval": sorted(len(bytes.fromhex(r["body_hex"])) for r in eval_recs)[len(eval_recs) // 2],
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== Stage 2C (Body-Only Wasm Opcodes) Ready ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
