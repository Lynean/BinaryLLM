"""Re-checks bodies that passed their @example rows against the reference body on extra, mutated inputs.

    python mutation_check.py <folder with sft_eval*.jsonl> model.new.eval.jsonl [...]
Mutations keep the argument types and integer signs; inputs where the reference raises are ignored.
A disagreement can also come from an input the spec does not define, so read the printed cases.
"""

import ast
import json
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORKER = Path(__file__).resolve().parent.parent / "sft_blockide" / "sandbox_worker.py"
N_INPUTS = 40


# @desc Returns a slightly changed copy of a literal value with the same type.
# @in v: object - Python literal
# @in rng: Random - Random source
# @out new: object - Mutated literal
# @group Mutation
# @color orange
def mutate(v, rng):
    new = v
    if isinstance(v, bool):
        new = not v
    elif isinstance(v, int):
        new = max(0, v + rng.choice([-2, -1, 1, 2, 3])) if v >= 0 else min(-1, v + rng.choice([-2, -1, 1, 2]))
    elif isinstance(v, float):
        new = round(v + rng.choice([0.5, 1.0, 0.25]) * (1 if v >= 0 else -1), 3)
    elif isinstance(v, str) and v:
        i, j = rng.randrange(len(v)), rng.randrange(len(v))
        new = rng.choice([v[:i] + v[i + 1:], v[:i] + v[j] + v[i:], v[:i] + v[j] + v[i + 1:]])
    elif isinstance(v, (list, tuple)) and v:
        items, i = list(v), rng.randrange(len(v))
        op = rng.choice(["edit", "edit", "edit", "dup", "drop", "shuffle"])
        if isinstance(v, tuple) or op == "edit":
            items[i] = mutate(items[i], rng)
        elif op == "dup":
            items.insert(rng.randrange(len(items) + 1), items[i])
        elif op == "drop":
            items.pop(i)
        else:
            rng.shuffle(items)
        new = type(v)(items)
    elif isinstance(v, dict) and v:
        new, key = dict(v), rng.choice(list(v))
        if rng.random() < 0.25:
            new.pop(key)
        else:
            new[key] = mutate(new[key], rng)
    return new


# @desc Builds distinct mutated call expressions from the @example calls of one record.
# @in rec: dict - Evaluation record joined with its examples
# @out calls: list - Call expressions
# @group Mutation
# @color orange
def mutated_calls(rec):
    rng, calls, seeds = random.Random(rec["func_name"]), [], []
    for ex in rec["examples"]:
        node = ast.parse(ex["call"], mode="eval").body
        try:
            if not node.keywords:
                seeds.append([ast.literal_eval(a) for a in node.args])
        except ValueError:
            continue
    originals = {ex["call"] for ex in rec["examples"]}
    for _ in range(N_INPUTS * 6 if seeds else 0):
        args = list(rng.choice(seeds))
        for _ in range(rng.choice([1, 1, 2, 3])):
            if args:
                i = rng.randrange(len(args))
                args[i] = mutate(args[i], rng)
        call = f"{rec['func_name']}({', '.join(map(repr, args))})"
        if call not in calls and call not in originals:
            calls.append(call)
    return calls[:N_INPUTS]


# @desc Runs one body on many calls inside sandbox_worker in its own process.
# @in rec: dict - Record with prompt and optional libs
# @in body: str - Function body
# @in calls: list - Call expressions
# @out rows: list - Sandbox rows, or None when the process failed
# @group Execution
# @color red
def run_body(rec, body, calls):
    task = {"id": 0, "src": rec["prompt"].rstrip("\n").splitlines()[-1] + "\n" + body, "calls": calls, "libs": rec.get("libs")}
    with tempfile.TemporaryDirectory() as td:
        tin, tout, rows = Path(td) / "t.json", Path(td) / "o.json", None
        tin.write_text(json.dumps([task]), encoding="utf-8")
        try:
            subprocess.run([sys.executable, "-I", str(WORKER), "exec", str(tin), str(tout)], capture_output=True, timeout=60, cwd=td)
            rows = json.loads(tout.read_text(encoding="utf-8"))["0"] if tout.exists() else None
        except subprocess.TimeoutExpired:
            pass
    return rows


# @desc Compares one passing body with the reference on mutated inputs.
# @in rec: dict - Record with reference and passing_body
# @out result: dict - {"used", "bad", "case"}
# @group Execution
# @color green
def check(rec):
    calls = mutated_calls(rec)
    ref, got = run_body(rec, rec["reference"], calls), run_body(rec, rec["passing_body"], calls)
    result = {"used": 0, "bad": 0, "case": None}
    for i, a in enumerate(ref or []):
        if a["ok"]:
            b = got[i] if got else {"ok": False, "err": "process failed"}
            result["used"] += 1
            if not b["ok"] or ast.literal_eval(a["repr"]) != ast.literal_eval(b["repr"]):
                result["bad"] += 1
                result["case"] = result["case"] or (a["call"], a["repr"], b.get("repr", b.get("err")))
    return result


# @entry
# @desc Prints how many passing bodies also agree with the reference on mutated inputs.
# @color amber
def main():
    eval_path, files = Path(sys.argv[1]), sys.argv[2:]
    examples = {}
    for p in eval_path.glob("sft_eval*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            examples[r["prompt"]] = r
    for path in files:
        rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()]
        passed = [{**examples[r["prompt"]], **r} for r in rows if r["first_pass_attempt"] is not None]
        with ThreadPoolExecutor(8) as pool:
            res = list(pool.map(check, passed))
        tested = [(r, x) for r, x in zip(passed, res) if x["used"] >= 5]
        agree = sum(x["bad"] == 0 for _, x in tested)
        print(f"\n== {Path(path).name}: {len(passed)} passed examples | {len(tested)} testable | {agree} agree on all mutated inputs")
        for r, x in tested:
            if x["bad"]:
                print(f"  {r['func_name']}: {x['bad']}/{x['used']} differ, e.g. {x['case'][0]} ref {x['case'][1]} got {x['case'][2]}")


if __name__ == "__main__":
    main()
