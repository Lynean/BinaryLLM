"""Converts shards of nvidia/OpenCodeInstruct (CC BY 4.0) into BlockIDE spec -> body records.

  python convert_opencode.py shard.parquet [...]        (needs pyarrow)

A row is kept when its dataset tests all passed, its code is one pure standard-library function, and every literal
`assert f(...) == value` test passes again in sandbox_worker. Four tests become @example rows, the others are stored
as "hidden" tests. Output: out/opencode/<shard>.jsonl
"""

import ast
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from build_gen_dataset import OUT
from build_sft_dataset import (DESC_PREFIX_RE, EXEC_BATCH, MAX_EXAMPLE_CHARS, extract_code, find_single_function,
                               format_spec, humanize, make_candidate, merge_types, observe_param_types,
                               run_worker_batch, type_label)

DEST = OUT / "opencode"
MAX_DESC, MAX_BYTES, SHOWN, MIN_TESTS = 420, 1024, 4, 5
SECTION_RE = re.compile(
    r"\n\s*(?:[#*\-]+\s*)?(?:sample|example|input|output|constraint|note|function signature|requirement|test case|signature)s?\b[^\n]*",
    re.IGNORECASE)
TASK_RE = re.compile(
    r"\b(?:your task is|you are required|you need|you are tasked with|your goal is|your objective is|the task is)(?: to)?\s+"
    r"(?:(?:implement|implementing|write|writing|create|creating|develop|developing|design|designing)\s+"
    r"(?:a|an|the)\s+(?:python\s+)?function(?:\s+(?:named|called))?(?:\s+\w*[_A-Z]\w*|\s+\w+\([^)]*\))?(?:\([^)]*\))?,?\s+(?:that|which|to)\s+)?",
    re.IGNORECASE)


# @desc Takes the task statement before its input/output/sample sections and turns it into one line.
# @in text: str - Original instruction
# @out desc: str - One-line description, or an empty string when it is too long or refers to missing material
# @example task_statement("Write a function that adds two numbers.\n\n**Sample Input:**\n1 2") => 'Adds two numbers.'
# @example task_statement("You are given a list. Your task is to write a function add_all(x) that sums it.") => 'You are given a list. Sums it.'
# @group OpenCode | Spec
# @color teal
def task_statement(text):
    head = SECTION_RE.split("\n" + text.strip(), maxsplit=1)[0]
    line = " ".join(re.sub(r"```.*?```", " ", head, flags=re.DOTALL).replace("`", "").replace("**", "").split())
    line = (DESC_PREFIX_RE.sub("", line, count=1).strip() or line).rstrip(" ,;:")
    line = TASK_RE.sub("", line, count=1)
    line = re.sub(r"(^|[.!?] )([a-z])", lambda m: m.group(1) + m.group(2).upper(), line)
    desc = line[:1].upper() + line[1:]
    if desc and not desc.endswith((".", "?", "!")):
        desc += "."
    if not 15 <= len(desc) <= MAX_DESC or "```" in head or "=>" in desc:
        desc = ""
    return desc


# @desc Reads parameter and return descriptions from a reST or Google style docstring.
# @in doc: str - Docstring
# @out notes: dict - Parameter name -> description, with "return" for the result
# @example docstring_notes(":param n: The size.\n:return: The total.") => {'n': 'The size', 'return': 'The total'}
# @group OpenCode | Spec
# @color teal
def docstring_notes(doc):
    notes = {}
    for m in re.finditer(r"^\s*:param (?:[\w\[\], ]+ )?(\w+):\s*(.+)$|^\s*(\w+) ?\([^)\n]*\):\s*(.+)$", doc, re.MULTILINE):
        notes[m.group(1) or m.group(3)] = m.group(2) or m.group(4)
    ret = re.search(r":returns?:\s*(.+)|Returns:\s*\n\s*(?:[\w\[\], .]+:\s*)?(.+)", doc)
    if ret:
        notes["return"] = ret.group(1) or ret.group(2)
    notes = {k: " ".join(v.split()).rstrip(".")[:90] for k, v in notes.items()}
    return notes


# @desc Reads literal equality tests of one function.
# @in tests: list - Assert statements as text
# @in name: str - Function name
# @out cases: list - (call text, expected value) pairs without duplicates
# @example literal_tests(["assert f(1) == 2", "assert f(3)"], "f") => [('f(1)', 2)]
# @group OpenCode | Tests
# @color orange
def literal_tests(tests, name):
    cases = {}
    for text in tests:
        try:
            for node in ast.parse(text.strip()).body:
                t = node.test if isinstance(node, ast.Assert) else None
                if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], (ast.Eq, ast.Is)) \
                        and isinstance(t.left, ast.Call) and isinstance(t.left.func, ast.Name) and t.left.func.id == name:
                    for part in [*t.left.args, *(k.value for k in t.left.keywords)]:
                        ast.literal_eval(part)
                    cases[ast.unparse(t.left)] = ast.literal_eval(t.comparators[0])
        except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
            continue
    return list(cases.items())


# @desc Chooses the shown examples: the shortest one, then mid-sized ones, preferring results that were not shown yet.
# @in rows: list - (call, repr) pairs
# @in count: int - Number of examples to show
# @out shown: list - At most count pairs, shortest first
# @example choose_examples([("f(1)", "1"), ("f(2)", "1"), ("f(33)", "2")], 2) => [('f(1)', '1'), ('f(33)', '2')]
# @group OpenCode | Tests
# @color orange
def choose_examples(rows, count):
    size = lambda r: len(r[0] + r[1])  # noqa: E731
    fits = sorted((r for r in rows if size(r) + 4 <= MAX_EXAMPLE_CHARS and "=>" not in r[0] + r[1]), key=size)
    shown, middle = fits[:1], size(fits[len(fits) // 2]) if fits else 0
    pool = sorted(fits[1:], key=lambda r: abs(size(r) - middle))
    while pool and len(shown) < count:
        results = {r[1] for r in shown}
        pick = next((r for r in pool if r[1] not in results), pool[0])
        pool.remove(pick)
        shown.append(pick)
    shown.sort(key=size)
    return shown


# @desc Turns one dataset row into a candidate with tests, or a rejection reason.
# @in row: dict - OpenCodeInstruct row
# @out cand: dict - Candidate with "reject" empty on success
# @group OpenCode | Convert
# @color slate
def candidate(row):
    cand = {"reject": "tests failed in dataset"}
    if float(row["average_test_score"] or 0) < 0.999:
        return cand
    desc = task_statement(row["input"])
    if not desc:
        return {"reject": "description too long"}
    code = extract_code(row["output"])
    fn = find_single_function(code)[0]
    doc = (ast.get_docstring(fn) or "") if fn is not None else ""
    cand = make_candidate({"source": "opencode", "instruction": desc, "input": "", "code": code})
    if not cand["reject"]:
        if any(p in ("args", "kwargs") for p in cand["params"]):
            cand["reject"] = "star arguments"
        cand.update(desc=desc, notes=docstring_notes(doc), src_id=row["id"], domain=row["domain"],
                    cases=literal_tests(json.loads(row["unit_tests"]), cand["func_name"]))
        if len(cand["cases"]) < MIN_TESTS:
            cand["reject"] = "too few literal tests"
    return cand


# @desc Builds the final record of a candidate when every literal test passed again.
# @in cand: dict - Candidate
# @in rows: list - Sandbox rows of its tests
# @out rec: dict - SFT record, or {"reject": reason}
# @group OpenCode | Convert
# @color slate
def finish(cand, rows):
    good = [(r["call"], r["repr"]) for r, (_, want) in zip(rows or [], cand["cases"])
            if r["ok"] and ast.literal_eval(r["repr"]) == want]
    shown = choose_examples(good, SHOWN)
    if len(good) < len(cand["cases"]) or len(shown) < SHOWN:
        return {"reject": "test failed or too long in sandbox"}
    if len({r for _, r in good}) < 2:
        return {"reject": "all tests give the same result"}
    fn = ast.parse(cand["fn_ast_src"]).body[0]
    types, notes = observe_param_types(fn, [c for c, _ in good]), cand["notes"]
    ins = [(p, merge_types(types.get(p, []), cand["fallbacks"].get(p, "")), notes.get(p) or humanize(p)) for p in cand["params"]]
    out = (cand["out_var"], merge_types([type_label(ast.literal_eval(r)) for _, r in good], ""),
           notes.get("return") or humanize(cand["out_var"]))
    head, body_nbytes = 1 + len(b"<blockide>\n"), len(cand["body_text"].encode()) + 1
    for count in (SHOWN, SHOWN - 1):
        shown = choose_examples(good, count)
        prompt = format_spec(cand["desc"], ins, out, shown, cand["signature_line"])
        if head + len(prompt.encode()) + body_nbytes <= MAX_BYTES:
            break
    rec = {"source": "opencode", "src_id": cand["src_id"], "lang": "python", "func_name": cand["func_name"],
           "topic": cand["domain"], "difficulty": None, "prompt": prompt, "body": cand["body_text"],
           "examples": [{"call": c, "expected": r} for c, r in shown],
           "hidden": [{"call": c, "expected": r} for c, r in good if (c, r) not in shown], "verified": True,
           "n_lines": cand["n_lines"], "prompt_nbytes": head + len(prompt.encode()), "body_nbytes": body_nbytes}
    rec["record_nbytes"] = rec["prompt_nbytes"] + rec["body_nbytes"]
    if rec["record_nbytes"] > MAX_BYTES:
        rec = {"reject": "over 1024 bytes"}
    return rec


# @entry
# @desc Converts each shard and prints how many rows every filter removed.
# @color amber
def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for path in map(Path, sys.argv[1:]):
        stats, cands, bodies = Counter(), [], set()
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2000):
            for row in batch.to_pylist():
                stats["rows"] += 1
                cand = candidate(row)
                key = " ".join(cand.get("body_text", "").split())
                if not cand["reject"] and key in bodies:
                    cand["reject"] = "duplicate body"
                if cand["reject"]:
                    stats[re.split(r"[:]", cand["reject"])[0]] += 1
                    continue
                bodies.add(key)
                cands.append(cand)
        print(f"{path.name}: {len(cands)} candidates to execute", flush=True)
        tasks = [{"id": i, "src": c["fn_ast_src"], "calls": [call for call, _ in c["cases"]]} for i, c in enumerate(cands)]
        chunks, results = [tasks[i:i + EXEC_BATCH] for i in range(0, len(tasks), EXEC_BATCH)], {}
        with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) - 2)) as pool:
            for res in pool.map(lambda c: run_worker_batch(c, "exec", 120), chunks):
                results.update(res)
        with open(DEST / f"{path.stem}.jsonl", "w", encoding="utf-8") as f:
            for i, cand in enumerate(cands):
                rec = finish(cand, results.get(str(i)))
                if rec.get("reject"):
                    stats[rec["reject"]] += 1
                else:
                    stats["KEPT"] += 1
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps(dict(stats.most_common()), indent=1), flush=True)


if __name__ == "__main__":
    main()
