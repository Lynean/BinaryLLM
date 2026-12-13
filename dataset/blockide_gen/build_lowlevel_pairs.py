"""Source <-> low-level code pairs from verified TRAIN tasks (tests whether seeing "what code does underneath" helps).

  python build_lowlevel_pairs.py --lang python    # CPython bytecode (dis), from out/sft_python/sft_train_gen.jsonl
  python build_lowlevel_pairs.py --lang c         # x86-64 assembly (gcc -Os, Intel syntax), from out/sft_c/...

Each source function yields two records (prompt is loss-masked, target carries the loss):
  compile   : 0xA9 <lowlevel:py2bc>\\n <source>   ->  <bytecode> 0xFF
  decompile : 0xA9 <lowlevel:bc2py>\\n <bytecode> ->  <source>   0xFF
Writes out/sft_<lang>_ll/: the sft_<lang> train set plus these pairs (val/eval files copied unchanged), so
training on sft_<lang> vs sft_<lang>_ll is a controlled A/B experiment.
"""

import argparse
import dis
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from langs import DOMAIN_BYTE, EOF_BYTE

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SKIP_OPS = {"CACHE", "RESUME", "NOP", "PRECALL", "PUSH_NULL", "KW_NAMES", "COPY_FREE_VARS", "EXTENDED_ARG"}
C_PRELUDE = "".join(f"#include <{h}.h>\n" for h in ("stdio", "stdlib", "string", "math", "stdbool", "ctype", "limits",
                                                     "stdint"))
TAGS = {"python": ("py2bc", "bc2py"), "c": ("c2asm", "asm2c")}


# @desc Disassembles one Python function into compact "OPNAME argrepr" lines (offsets and cache slots dropped).
# @in source: str - Function source (signature line + body)
# @out text: str - Bytecode listing, or "" if the source does not compile
# @example python_bytecode("def f(a):\n    r = a + 1\n    return r\n").splitlines()[0] => 'LOAD_FAST a'
# @group LowLevel | Python
# @color purple
def python_bytecode(source):
    text = ""
    try:
        module = compile(source, "<task>", "exec")
        fn = next(c for c in module.co_consts if hasattr(c, "co_code"))
        lines = [f"{ins.opname} {ins.argrepr}".rstrip() for ins in dis.get_instructions(fn) if ins.opname not in SKIP_OPS]
        text = "\n".join(lines) + "\n"
    except (SyntaxError, StopIteration, ValueError):
        pass
    return text


# @desc Compiles C functions with gcc -Os and returns one cleaned Intel-syntax listing per function (directives dropped).
# @in sources: list - C function sources (signature line + body)
# @out listings: list - Assembly text per source ("" when compilation fails)
# @group LowLevel | C
# @color purple
def c_assembly(sources):
    listings = []
    with tempfile.TemporaryDirectory() as td:
        for i, src in enumerate(sources):
            path = Path(td) / f"t{i}.c"
            path.write_text(C_PRELUDE + src, encoding="utf-8")
            proc = subprocess.run(["gcc", "-S", "-Os", "-masm=intel", "-fno-asynchronous-unwind-tables", "-fno-ident",
                                   "-w", "-o", "-", str(path)], capture_output=True, text=True, timeout=60)
            lines = []
            for line in proc.stdout.splitlines():
                s = line.strip()
                if s and not (s.startswith(".") and not re.match(r"^\.L\w+:", s)):
                    lines.append(re.sub(r"\s+", " ", s))
            listings.append("\n".join(lines) + "\n" if proc.returncode == 0 and lines else "")
            if i % 500 == 0:
                print(f"  [gcc] {i}/{len(sources)}", end="\r", flush=True)
    print()
    return listings


# @desc Builds the two masked records (compile / decompile) for one source-lowlevel pair, dropping any over the limit.
# @in source: str - Function source
# @in low: str - Low-level listing
# @in lang: str - "python" or "c"
# @in max_bytes: int - Record byte limit (prompt + target + 0xFF)
# @out pairs: list - (prompt_bytes, target_bytes) tuples
# @example len(make_pairs("def f():\n    r = 1\n    return r\n", "LOAD_CONST 1\n", "python", 768)) => 2
# @group LowLevel | Records
# @color teal
def make_pairs(source, low, lang, max_bytes):
    fwd, back = TAGS[lang]
    pairs = []
    for tag, inp, tgt in ((fwd, source, low), (back, low, source)):
        prompt = bytes([DOMAIN_BYTE]) + f"<lowlevel:{tag}>\n".encode() + inp.encode("utf-8")
        target = tgt.encode("utf-8") + bytes([EOF_BYTE])
        if inp and tgt and len(prompt) + len(target) <= max_bytes:
            pairs.append((prompt, target))
    return pairs


# @desc Reads train tasks of a packed language dir, builds low-level pairs and writes the merged A/B data dir.
# @entry
# @group LowLevel | Entry
# @color slate
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", choices=sorted(TAGS), default="python")
    ap.add_argument("--max-record-bytes", type=int, default=768)
    args = ap.parse_args()
    src_dir, dest = OUT / f"sft_{args.lang}", OUT / f"sft_{args.lang}_ll"
    recs = [json.loads(line) for line in open(src_dir / "sft_train_gen.jsonl", encoding="utf-8")]
    sources = [r["prompt"].rstrip("\n").splitlines()[-1] + "\n" + r["body"] for r in recs]
    lows = [python_bytecode(s) for s in sources] if args.lang == "python" else c_assembly(sources)

    pairs = [p for s, low in zip(sources, lows) for p in make_pairs(s, low, args.lang, args.max_record_bytes)]
    blob = (src_dir / "sft_train.bin").read_bytes()
    index = np.load(src_dir / "sft_train_index.npy")
    extra, rows, pos = [], [], len(blob)
    for prompt, target in pairs:
        extra.append(prompt + target)
        rows.append((pos, pos + len(prompt), pos + len(prompt) + len(target)))
        pos += len(prompt) + len(target)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "sft_train.bin").write_bytes(blob + b"".join(extra))
    np.save(dest / "sft_train_index.npy", np.concatenate([index, np.asarray(rows, dtype=np.int64).reshape(-1, 3)]))
    for name in ("sft_val.bin", "sft_val_index.npy", "sft_eval.jsonl", "sft_eval_gen.jsonl", "manifest.json"):
        if (src_dir / name).exists():
            shutil.copyfile(src_dir / name, dest / name)
    with open(dest / "lowlevel_samples.txt", "w", encoding="utf-8") as f:
        for prompt, target in pairs[:6]:
            f.write(prompt[1:].decode("utf-8") + "\n=== target ===\n" + target[:-1].decode("utf-8") + "\n\n")
    stats = {"lang": args.lang, "train_tasks": len(recs), "lowered": sum(bool(x) for x in lows),
             "pair_records": len(pairs), "base_records": int(len(index)), "total_records": int(len(index) + len(pairs))}
    (dest / "lowlevel_manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
