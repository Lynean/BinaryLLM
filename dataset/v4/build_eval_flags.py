"""Flags eval specs whose solution is structurally identical to a training body (only names differ).

Writes eval_flags.json, read by compare_evals.py:  python dataset/v4/build_eval_flags.py
"""

import ast
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "blockide_gen" / "out"
TAG = b"\xa9<blockide>\n"


# @desc Canonical form of a spec's function: function, argument, local-variable and invented-library names are replaced by order of appearance.
# @in source: str - Prompt plus body
# @in libs: list - Invented library names used by the spec
# @out key: str - AST dump, or None when the source does not parse
# @group Leakage
# @color green
def canonical(source, libs=()):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            names.setdefault(node.arg, f"v{len(names)}")
        elif isinstance(node, ast.Name) and (isinstance(node.ctx, ast.Store) or node.id in libs):
            names.setdefault(node.id, f"v{len(names)}")
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            names.setdefault(node.name, f"f{len(names)}")
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            node.arg, node.annotation = names[node.arg], None
        elif isinstance(node, ast.Name):
            node.id = names.get(node.id, node.id)
        elif isinstance(node, ast.FunctionDef):
            node.name, node.returns = names[node.name], None
    key = ast.dump(tree)
    return key


# @desc Canonical forms of every record in a packed SFT training split.
# @in folder: Path - Folder with sft_train.bin and sft_train_index.npy
# @out keys: set - Canonical forms
# @group Leakage
# @color green
def train_keys(folder):
    raw = (folder / "sft_train.bin").read_bytes()
    keys, bad = set(), 0
    for start, _, end in np.load(folder / "sft_train_index.npy"):
        source = raw[start + len(TAG):end - 1].decode("utf-8")
        libs = {ln.split()[2].split(".")[0] for ln in source.splitlines() if ln.startswith("# @api ") and "." in ln.split()[2]}
        key = canonical(source, libs)
        bad += key is None
        keys.add(key)
    keys.discard(None)
    print(f"{folder.name}: {len(keys)} distinct structures, {bad} unparsable")
    return keys


# @entry
# @desc Writes {prompt: {dup, dup_v2, difficulty}} for the three eval files and prints the counts.
# @color amber
def main():
    v2 = train_keys(OUT / "sft_python_v2")
    old = train_keys(OUT / "sft_python")
    flags = {}
    for name in ("sft_eval", "sft_eval_gen", "sft_eval_lib"):
        lines = (OUT / "sft_python_v2" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        rows = []
        for r in map(json.loads, lines):
            key = canonical(r["prompt"] + r["body"], set(r.get("libs") or ()))
            row = {"dup": key in v2 or key in old, "dup_v2": key in v2, "difficulty": r.get("difficulty")}
            flags[r["prompt"]] = row
            rows.append(row)
        print(name, len(rows), "dup(v2 or old)", sum(x["dup"] for x in rows), "dup(v2)", sum(x["dup_v2"] for x in rows),
              Counter((x["difficulty"], x["dup"]) for x in rows))
    (HERE / "eval_flags.json").write_text(json.dumps(flags, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
