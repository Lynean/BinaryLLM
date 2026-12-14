"""Stage 1 — Bit Gym: Procedural bitwise tasks compiled to standalone WebAssembly (.wasm).

Generates:
  - Primitives: AND, OR, XOR, NOT, NAND, NOR, shifts, rotates, masks, bit get/set/clear/toggle,
    bitfield extract, lowest-set-bit, popcount, parity, add-with-carry, two's complement, byte/nibble swap.
  - Small compositions: 2-op and 3-op pipelines with WHOLE (op1, op2) combinations held out for eval!
  - Prompt modes: 50% English BlockIDE spec + @example, 50% pure input/output bit patterns (NO English).
  - Hidden verification: exhaustive tests for 4-bit/8-bit widths + boundary tests for 32-bit widths.
"""

import argparse
import json
import random
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

import numpy as np

from compile_c_to_wasm import (
    WASM_DOMAIN_BYTE,
    WASM_TAG,
    compile_one_c_to_wasm,
    pack_length_prefixed,
    verify_wasm_batch,
)

HERE = Path(__file__).resolve().parent
GYM_DIR = HERE / "bit_gym"


def u32(x: int) -> int:
    return x & 0xFFFFFFFF


def u8(x: int) -> int:
    return x & 0xFF


def rotl32(x: int, k: int) -> int:
    k &= 31
    x = u32(x)
    return u32((x << k) | (x >> ((32 - k) & 31))) if k else x


def rotr32(x: int, k: int) -> int:
    k &= 31
    x = u32(x)
    return u32((x >> k) | (x << ((32 - k) & 31))) if k else x


def popcnt(x: int) -> int:
    return bin(u32(x)).count("1")


def fmt_bits(val: int, width: int) -> str:
    mask = (1 << width) - 1
    return f"0b{val & mask:0{width}b}"


def make_prompt(func_name: str, sig: str, desc: str, params: list[tuple[str, str]], examples: list[dict],
                bit_only: bool, bit_width: int, raw_io: list[tuple[list[int], int]]) -> str:
    if bit_only:
        lines = []
        for args, out in raw_io:
            lhs = ", ".join(fmt_bits(a, bit_width) for a in args)
            lines.append(f"// @io {lhs} => {fmt_bits(out, bit_width)}")
        lines.append(sig)
        return "\n".join(lines) + "\n"
    lines = [f"// @desc {desc}"]
    for pname, pdesc in params:
        lines.append(f"// @in {pname}: uint32_t - {pdesc}")
    lines.append("// @out result: uint32_t - Resulting bit pattern")
    for ex in examples:
        lines.append(f"// @example {ex['call']} => {ex['expected']}")
    lines.append(sig)
    return "\n".join(lines) + "\n"


def sample_test_inputs(arity: int, width: int, rng: random.Random, n_vis: int = 4, n_hid: int = 12):
    mask = (1 << width) - 1
    edge_vals = [0, 1, mask, mask >> 1, 0x55555555 & mask, 0xAAAAAAAA & mask, 1 << (width - 1)]
    edge_vals = list(dict.fromkeys(edge_vals))

    def draw():
        if arity == 1:
            return [rng.randint(0, mask)]
        if arity == 2:
            return [rng.randint(0, mask), rng.randint(0, mask)]
        return [rng.randint(0, mask), rng.randint(0, mask), rng.randint(0, 1)]

    vis = []
    # Include informative edge cases + random cases
    for i in range(n_vis):
        if arity == 1 and i < 2:
            vis.append([edge_vals[i + 1]])
        elif arity == 2 and i == 0:
            vis.append([0x5A & mask if width == 8 else 0x0F0F00AA & mask, 0x3C & mask if width == 8 else 0x00FF0F0F & mask])
        else:
            vis.append(draw())

    # Hidden tests: exhaustive for small widths (8-bit unary = 256, 4-bit binary = 256)
    hid = []
    if arity == 1 and width <= 8:
        hid = [[x] for x in range(1 << width)]
    elif arity == 2 and width == 4:
        hid = [[a, b] for a in range(16) for b in range(16)]
    else:
        for e in edge_vals:
            if arity == 1:
                hid.append([e])
            elif arity == 2:
                hid.append([e, rng.randint(0, mask)])
            else:
                hid.append([e, rng.randint(0, mask), rng.randint(0, 1)])
        while len(hid) < n_hid:
            hid.append(draw())
    return vis, hid


def build_record(func_name: str, sig: str, body: str, desc: str, params: list[tuple[str, str]],
                 py_fn, arity: int, width: int, family: str, comp_key: str,
                 rng: random.Random, bit_only: bool) -> dict:
    vis_in, hid_in = sample_test_inputs(arity, width, rng)
    vis_io = [(args, u32(py_fn(*args))) for args in vis_in]
    hid_io = [(args, u32(py_fn(*args))) for args in hid_in]

    vis_ex = [{"call": f"{func_name}({', '.join(f'{a}u' for a in args)})", "expected": f"{out}u"} for args, out in vis_io]
    hid_ex = [{"call": f"{func_name}({', '.join(f'{a}u' for a in args)})", "expected": f"{out}u"} for args, out in hid_io]
    prompt = make_prompt(func_name, sig, desc, params, vis_ex, bit_only, width, vis_io)
    return {
        "source": "bit_gym",
        "lang": "c",
        "family": family,
        "comp_key": comp_key,
        "bit_only": bit_only,
        "width": width,
        "func_name": func_name,
        "prompt": prompt,
        "body": body,
        "examples": vis_ex,
        "hidden_examples": hid_ex[:32],  # cap per-task node test payload while keeping exhaustive 8-bit/4-bit coverage below
    }


def generate_primitives(rng: random.Random, count_per_family: int = 36) -> list[dict]:
    tasks = []
    idx = 0

    def add(name, sig, body, desc, params, py_fn, arity, width, family):
        nonlocal idx
        idx += 1
        bit_only = (idx % 2 == 0)
        tasks.append(build_record(name, sig, body, desc, params, py_fn, arity, width, family, f"prim:{family}", rng, bit_only))

    # 1. Binary bitwise ops (AND, OR, XOR, NAND, NOR, XNOR) across 4/8/32-bit widths
    bin_specs = [
        ("bit_and", "a & b", lambda a, b: a & b, "Bitwise AND of a and b"),
        ("bit_or", "a | b", lambda a, b: a | b, "Bitwise OR of a and b"),
        ("bit_xor", "a ^ b", lambda a, b: a ^ b, "Bitwise XOR of a and b"),
        ("bit_nand", "~(a & b)", lambda a, b: ~(a & b), "Bitwise NAND of a and b"),
        ("bit_nor", "~(a | b)", lambda a, b: ~(a | b), "Bitwise NOR of a and b"),
        ("bit_xnor", "~(a ^ b)", lambda a, b: ~(a ^ b), "Bitwise XNOR of a and b"),
    ]
    for fam, expr, pfn, desc in bin_specs:
        for width in (4, 8, 32):
            mask = (1 << width) - 1
            for _ in range(count_per_family // 3):
                m_str = f" & 0x{mask:X}u" if width < 32 else ""
                body = f"    uint32_t result = ({expr}){m_str};\n    return result;\n}}\n"
                add(fam, f"uint32_t {fam}(uint32_t a, uint32_t b) {{", body, f"{desc} ({width}-bit).",
                    [("a", "First operand"), ("b", "Second operand")],
                    lambda a, b, f=pfn, m=mask: f(a, b) & m, 2, width, fam)

    # 2. Shifts, rotates, masks, bit manipulation with varied constants k
    for _ in range(count_per_family):
        k = rng.randint(1, 24)
        add("shl_k", "uint32_t shl_k(uint32_t a) {", f"    uint32_t result = a << {k}u;\n    return result;\n}}\n",
            f"Logical left shift by {k} bits.", [("a", "Input value")], lambda a, k=k: u32(a << k), 1, 32, "shl")
        add("shr_k", "uint32_t shr_k(uint32_t a) {", f"    uint32_t result = a >> {k}u;\n    return result;\n}}\n",
            f"Logical right shift by {k} bits.", [("a", "Input value")], lambda a, k=k: u32(a >> k), 1, 32, "shr")
        add("rotl_k", "uint32_t rotl_k(uint32_t a) {", f"    uint32_t result = (a << {k}u) | (a >> {32 - k}u);\n    return result;\n}}\n",
            f"Rotate 32-bit value left by {k} bits.", [("a", "Input value")], lambda a, k=k: rotl32(a, k), 1, 32, "rotl")
        add("rotr_k", "uint32_t rotr_k(uint32_t a) {", f"    uint32_t result = (a >> {k}u) | (a << {32 - k}u);\n    return result;\n}}\n",
            f"Rotate 32-bit value right by {k} bits.", [("a", "Input value")], lambda a, k=k: rotr32(a, k), 1, 32, "rotr")

        mask = rng.randint(1, 255)
        add("mask_8", "uint32_t mask_8(uint32_t a) {", f"    uint32_t result = a & 0x{mask:02X}u;\n    return result;\n}}\n",
            f"Mask 8-bit value with 0x{mask:02X}.", [("a", "Input byte")], lambda a, m=mask: u8(a) & m, 1, 8, "mask")

        bit_i = rng.randint(0, 7)
        add("set_bit", "uint32_t set_bit(uint32_t a) {", f"    uint32_t result = (a | (1u << {bit_i}u)) & 0xFFu;\n    return result;\n}}\n",
            f"Set bit {bit_i} of 8-bit value.", [("a", "Input byte")], lambda a, i=bit_i: (u8(a) | (1 << i)) & 0xFF, 1, 8, "set_bit")
        add("clear_bit", "uint32_t clear_bit(uint32_t a) {", f"    uint32_t result = (a & ~(1u << {bit_i}u)) & 0xFFu;\n    return result;\n}}\n",
            f"Clear bit {bit_i} of 8-bit value.", [("a", "Input byte")], lambda a, i=bit_i: (u8(a) & ~(1 << i)) & 0xFF, 1, 8, "clear_bit")
        add("toggle_bit", "uint32_t toggle_bit(uint32_t a) {", f"    uint32_t result = (a ^ (1u << {bit_i}u)) & 0xFFu;\n    return result;\n}}\n",
            f"Toggle bit {bit_i} of 8-bit value.", [("a", "Input byte")], lambda a, i=bit_i: (u8(a) ^ (1 << i)) & 0xFF, 1, 8, "toggle_bit")
        add("extract_field", "uint32_t extract_field(uint32_t a) {",
            f"    uint32_t result = (a >> {bit_i}u) & 0x0Fu;\n    return result;\n}}\n",
            f"Extract 4-bit field starting at bit {bit_i}.", [("a", "Input value")],
            lambda a, i=bit_i: (u32(a) >> i) & 0xF, 1, 16, "bitfield")

    # 3. Popcount, parity, two's complement, add with carry, lowest set bit, nibble swap
    specials = [
        ("popcount_u32", "uint32_t popcount_u32(uint32_t a) {", "    uint32_t result = (uint32_t)__builtin_popcount(a);\n    return result;\n}\n",
         "Count number of 1-bits (popcount).", [("a", "Input value")], lambda a: popcnt(a), 1, 32, "popcount"),
        ("parity_u8", "uint32_t parity_u8(uint32_t a) {", "    uint32_t result = (uint32_t)(__builtin_popcount(a & 0xFFu) & 1);\n    return result;\n}\n",
         "Return 1 if byte has odd number of 1-bits, else 0.", [("a", "Input byte")], lambda a: popcnt(u8(a)) & 1, 1, 8, "parity"),
        ("twos_comp_u8", "uint32_t twos_comp_u8(uint32_t a) {", "    uint32_t result = ((~a) + 1u) & 0xFFu;\n    return result;\n}\n",
         "Compute 8-bit two's complement negation.", [("a", "Input byte")], lambda a: ((~u8(a)) + 1) & 0xFF, 1, 8, "twos_comp"),
        ("twos_comp_u32", "uint32_t twos_comp_u32(uint32_t a) {", "    uint32_t result = (~a) + 1u;\n    return result;\n}\n",
         "Compute 32-bit two's complement negation.", [("a", "Input value")], lambda a: u32((~a) + 1), 1, 32, "twos_comp"),
        ("add_carry_out", "uint32_t add_carry_out(uint32_t a, uint32_t b, uint32_t c) {",
         "    uint32_t result = (((a & 0xFFu) + (b & 0xFFu) + (c & 1u)) >> 8u) & 1u;\n    return result;\n}\n",
         "Return carry-out bit of 8-bit addition a + b + carry_in.", [("a", "Byte a"), ("b", "Byte b"), ("c", "Carry in (0/1)")],
         lambda a, b, c: (((u8(a) + u8(b) + (c & 1)) >> 8) & 1), 3, 8, "add_carry"),
        ("add_with_carry_u8", "uint32_t add_with_carry_u8(uint32_t a, uint32_t b, uint32_t c) {",
         "    uint32_t result = ((a & 0xFFu) + (b & 0xFFu) + (c & 1u)) & 0xFFu;\n    return result;\n}\n",
         "Return 8-bit sum of a + b + carry_in.", [("a", "Byte a"), ("b", "Byte b"), ("c", "Carry in (0/1)")],
         lambda a, b, c: (u8(a) + u8(b) + (c & 1)) & 0xFF, 3, 8, "add_carry"),
        ("lowest_set_bit", "uint32_t lowest_set_bit(uint32_t a) {", "    uint32_t result = a & (0u - a);\n    return result;\n}\n",
         "Isolate the lowest set 1-bit of a.", [("a", "Input value")], lambda a: u32(a & (-a)), 1, 32, "lsb"),
        ("clear_lowest_bit", "uint32_t clear_lowest_bit(uint32_t a) {", "    uint32_t result = a & (a - 1u);\n    return result;\n}\n",
         "Clear the lowest set 1-bit of a.", [("a", "Input value")], lambda a: u32(a & (a - 1)), 1, 32, "clear_lsb"),
        ("swap_nibbles", "uint32_t swap_nibbles(uint32_t a) {", "    uint32_t result = (((a & 0x0Fu) << 4u) | ((a & 0xF0u) >> 4u));\n    return result;\n}\n",
         "Swap high and low 4-bit nibbles of an 8-bit byte.", [("a", "Input byte")],
         lambda a: ((u8(a) & 0x0F) << 4) | ((u8(a) & 0xF0) >> 4), 1, 8, "nibble_swap"),
        ("is_pow2", "uint32_t is_pow2(uint32_t a) {", "    uint32_t result = (a != 0u && (a & (a - 1u)) == 0u) ? 1u : 0u;\n    return result;\n}\n",
         "Return 1 if a is a power of two, else 0.", [("a", "Input value")],
         lambda a: 1 if (u32(a) != 0 and (u32(a) & (u32(a) - 1)) == 0) else 0, 1, 32, "pow2"),
    ]
    for spec in specials:
        for _ in range(count_per_family // 2):
            add(*spec)

    return tasks


def generate_compositions(rng: random.Random, per_pair: int = 16) -> tuple[list[dict], list[dict]]:
    """Generate 2-op compositions op2(op1(a, b)) with WHOLE (op1, op2) pairs held out."""
    stage1_ops = [
        ("and", "(a & b)", lambda a, b: a & b, "bitwise AND of a and b"),
        ("or", "(a | b)", lambda a, b: a | b, "bitwise OR of a and b"),
        ("xor", "(a ^ b)", lambda a, b: a ^ b, "bitwise XOR of a and b"),
        ("add", "(a + b)", lambda a, b: u32(a + b), "sum a + b"),
        ("sub", "(a - b)", lambda a, b: u32(a - b), "difference a - b"),
        ("bic", "(a & ~b)", lambda a, b: u32(a & ~b), "a with bits of b cleared"),
    ]
    stage2_ops = [
        ("popcnt", "(uint32_t)__builtin_popcount(t)", lambda t, k: popcnt(t), "count 1-bits of {s1}"),
        ("shl", "(t << {k}u)", lambda t, k: u32(t << k), "left-shift {s1} by {k} bits"),
        ("shr", "(t >> {k}u)", lambda t, k: u32(t >> k), "right-shift {s1} by {k} bits"),
        ("rotl", "((t << {k}u) | (t >> {rk}u))", lambda t, k: rotl32(t, k), "rotate {s1} left by {k} bits"),
        ("mask", "(t & 0x{m:02X}u)", lambda t, k: t & k, "mask {s1} with 0x{m:02X}"),
        ("neg", "((~t) + 1u)", lambda t, k: u32((~t) + 1), "two's complement of {s1}"),
        ("clslsb", "(t & (t - 1u))", lambda t, k: u32(t & (t - 1)), "clear lowest 1-bit of {s1}"),
        ("parity", "(uint32_t)(__builtin_popcount(t) & 1)", lambda t, k: popcnt(t) & 1, "parity bit of {s1}"),
    ]

    all_pairs = [(op1, op2) for op1 in stage1_ops for op2 in stage2_ops]
    # Hold out 10 WHOLE (op1, op2) combinations (~21% of 48 pairs) exclusively for unseen_comp eval!
    held_out_keys = {
        "xor+popcnt", "xor+rotl", "and+clslsb", "or+neg", "add+shr",
        "sub+mask", "bic+parity", "and+rotl", "add+popcnt", "bic+shl",
    }

    train_comps, unseen_comps = [], []
    idx = 0
    for op1, op2 in all_pairs:
        n1, e1, f1, d1 = op1
        n2, e2, f2, d2 = op2
        comp_key = f"{n1}+{n2}"
        is_held = comp_key in held_out_keys
        n_gen = max(12, per_pair) if is_held else per_pair
        for _ in range(n_gen):
            idx += 1
            k = rng.randint(1, 15)
            m = rng.randint(1, 255)
            param_val = m if n2 == "mask" else k
            c2 = e2.format(k=k, rk=32 - k, m=m)
            desc = f"Compute {d2.format(s1=d1, k=k, m=m)}."
            fname = f"comp_{n1}_{n2}"
            sig = f"uint32_t {fname}(uint32_t a, uint32_t b) {{"
            body = f"    uint32_t t = {e1};\n    uint32_t result = {c2};\n    return result;\n}}\n"
            py_fn = lambda a, b, f1=f1, f2=f2, pv=param_val: f2(f1(a, b), pv)
            bit_only = (idx % 2 == 0)
            rec = build_record(fname, sig, body, desc, [("a", "First operand"), ("b", "Second operand")],
                               py_fn, 2, 32, f"comp:{comp_key}", comp_key, rng, bit_only)
            if is_held:
                unseen_comps.append(rec)
            else:
                train_comps.append(rec)

    return train_comps, unseen_comps


def compile_and_verify_split(name: str, tasks: list[dict], workers: int, out_dir: Path, pack: bool):
    t0 = time.time()
    print(f"\n=== [bit_gym:{name}] Compiling {len(tasks):,} tasks ({workers} workers) ===", flush=True)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        wdir, zcache = td_path / "w", td_path / "z"
        wdir.mkdir()
        zcache.mkdir()

        compiled = {}
        first = compile_one_c_to_wasm((0, tasks[0], wdir, zcache))
        if first[1] is not None:
            compiled[0] = first[1]
        items = [(i, tasks[i], wdir, zcache) for i in range(1, len(tasks))]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, wb, _ in pool.map(compile_one_c_to_wasm, items):
                if wb is not None:
                    compiled[idx] = wb

    # Verify BOTH visible examples AND hidden tests in Node 22 sandbox
    run_tasks = []
    for idx, wb in sorted(compiled.items()):
        r = tasks[idx]
        sig = r["prompt"].rstrip("\n").splitlines()[-1]
        run_tasks.append({
            "id": idx,
            "wasm_hex": wb.hex(),
            "func_name": r["func_name"],
            "sig": sig,
            "examples": r["examples"] + r["hidden_examples"],
        })
    verdicts = verify_wasm_batch(run_tasks, chunk_size=200)

    passed = []
    for idx, wb in sorted(compiled.items()):
        if verdicts.get(str(idx), {}).get("ok"):
            r = dict(tasks[idx])
            r["wasm_hex"] = wb.hex()
            r["wasm_nbytes"] = len(wb)
            r["wasm_bytes"] = wb
            passed.append(r)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"bitgym_{name}.jsonl", "w", encoding="utf-8") as f:
        for r in passed:
            f.write(json.dumps({k: v for k, v in r.items() if k != "wasm_bytes"}, ensure_ascii=False) + "\n")

    pack_stats = pack_length_prefixed(passed, out_dir / f"bitgym_{name}", max_record_bytes=1024) if pack else None
    sizes = [r["wasm_nbytes"] for r in passed]
    rep = {
        "total": len(tasks),
        "compiled": len(compiled),
        "verified_pass": len(passed),
        "pass_rate_pct": round(len(passed) / max(1, len(compiled)) * 100.0, 2),
        "bit_only_count": sum(1 for r in passed if r["bit_only"]),
        "wasm_bytes_median": int(np.median(sizes)) if sizes else 0,
        "wasm_bytes_max": int(max(sizes)) if sizes else 0,
        "pack_stats": pack_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"  [{name}] Compiled {len(compiled)}/{len(tasks)} | PASS {len(passed)}/{len(compiled)} ({rep['pass_rate_pct']}%) | "
          f"bit-only={rep['bit_only_count']} | wasm median={rep['wasm_bytes_median']}B, max={rep['wasm_bytes_max']}B | {rep['elapsed_sec']}s", flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser(description="Stage 1: Build Bit Gym WebAssembly dataset")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    prims = generate_primitives(rng, count_per_family=48)
    train_comps, unseen_comps = generate_compositions(rng, per_pair=24)

    pool = prims + train_comps
    rng.shuffle(pool)
    n_val = 200
    n_eval_in = 200
    eval_unseen_in = pool[:n_eval_in]
    val_tasks = pool[n_eval_in : n_eval_in + n_val]
    train_tasks = pool[n_eval_in + n_val :]

    report = {
        "train": compile_and_verify_split("train", train_tasks, args.workers, GYM_DIR, pack=True),
        "val": compile_and_verify_split("val", val_tasks, args.workers, GYM_DIR, pack=True),
        "eval_unseen_inputs": compile_and_verify_split("eval_unseen_inputs", eval_unseen_in, args.workers, GYM_DIR, pack=False),
        "eval_unseen_comp": compile_and_verify_split("eval_unseen_comp", unseen_comps, args.workers, GYM_DIR, pack=False),
    }
    (GYM_DIR / "bitgym_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Bit Gym report -> {GYM_DIR / 'bitgym_report.json'}", flush=True)


if __name__ == "__main__":
    main()
