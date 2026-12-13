"""Executes the @example rows of generated BlockIDE tasks per language and returns pass/fail verdicts.

Python     -> dataset/sft_blockide/sandbox_worker.py (import whitelist + line budget), literal compare like spec_runner
JavaScript -> js_runner.js in node vm contexts (1 s timeout), JSON.stringify compare like spec_runner's JS mode
TypeScript -> same runner after ts.transpileModule (types stripped, not type-checked)
C/C++/Rust -> verify_native.py (gcc / g++ / rustc, chunked compile, == on every example)
"""

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sft_blockide"))
from build_sft_dataset import run_sandbox  # noqa: E402

from langs import format_reason  # noqa: E402
from verify_native import verify_native  # noqa: E402

JS_RUNNER = HERE / "js_runner.js"
JS_BATCH = 200


# @desc spec_runner-compatible equality: dict expectations match as subsets, everything else by ==.
# @in actual: Any - Value produced by the code under test
# @in expected: Any - Expected literal value
# @out ok: bool - Match verdict
# @example dict_subset_match({'a': 1, 'b': 2}, {'a': 1}) => True
# @example dict_subset_match([1], [1, 2]) => False
# @group Verification | Compare
# @color green
def dict_subset_match(actual, expected):
    if isinstance(actual, dict) and isinstance(expected, dict):
        ok = all(k in actual and dict_subset_match(actual[k], v) for k, v in expected.items())
    else:
        ok = actual == expected
    return ok


# @desc Verifies Python tasks through the sandbox worker: every example call must return a literal equal to its expectation.
# @in tasks: list - (key, task) pairs
# @out verdicts: dict - key -> {"ok": bool, "msg": str}
# @group Verification | Python
# @color blue
def verify_python(tasks):
    jobs = [{"id": k, "src": t["signature"].rstrip() + "\n" + t["body"], "calls": [e["call"] for e in t["examples"]],
             **({"libs": {t["lib"]["name"]: t["lib"]["impl"]}} if "lib" in t else {})}
            for k, t in tasks]
    res = run_sandbox(jobs, "exec") if jobs else {}
    verdicts = {}
    for k, t in tasks:
        rows = res.get(str(k), [])
        msg = ""
        if len(rows) != len(t["examples"]):
            msg = "sandbox crashed or timed out"
        for row, e in zip(rows, t["examples"]):
            if msg:
                break
            try:
                expected = ast.literal_eval(e["expected"])
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                msg = f"expected is not a literal: {e['expected'][:60]}"
                break
            if not row.get("ok"):
                msg = row.get("err", "error")
            elif not dict_subset_match(ast.literal_eval(row["repr"]), expected):
                msg = f"{e['call']}: got {row['repr']}, expected {e['expected']}"
        verdicts[k] = {"ok": not msg, "msg": msg}
    return verdicts


# @desc Finds the globally installed `typescript` npm package directory (needed to transpile TS tasks).
# @out ts_dir: str - Absolute path to the typescript module, or "" if not installed
# @group Verification | JavaScript
# @color amber
def find_typescript():
    ts_dir = ""
    try:
        root = subprocess.run("npm root -g", shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
        cand = Path(root) / "typescript"
        ts_dir = str(cand) if cand.exists() else ""
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ts_dir


# @desc Verifies JavaScript/TypeScript tasks in node vm sandboxes, in batches; a crashed batch is retried task by task.
# @in tasks: list - (key, task) pairs, all of one language
# @in lang: str - "javascript" or "typescript"
# @out verdicts: dict - key -> {"ok": bool, "msg": str}
# @group Verification | JavaScript
# @color amber
def verify_js(tasks, lang):
    ts_dir = find_typescript() if lang == "typescript" else ""
    if lang == "typescript" and not ts_dir:
        raise RuntimeError("TypeScript tasks need `npm install -g typescript`")
    verdicts = {}
    queue = [tasks[i : i + JS_BATCH] for i in range(0, len(tasks), JS_BATCH)]
    while queue:
        chunk = queue.pop(0)
        jobs = [{"id": str(k), "lang": lang, "examples": t["examples"],
                 "src": (t["lib"]["impl"].rstrip() + "\n" if "lib" in t else "") + t["signature"].rstrip() + "\n" + t["body"]}
                for k, t in chunk]
        res = None
        with tempfile.TemporaryDirectory() as td:
            tin, tout = Path(td) / "t.json", Path(td) / "o.json"
            tin.write_text(json.dumps(jobs), encoding="utf-8")
            try:
                subprocess.run(["node", str(JS_RUNNER), str(tin), str(tout), ts_dir], capture_output=True,
                               timeout=30 + 5 * len(jobs), cwd=td)
                res = json.loads(tout.read_text(encoding="utf-8")) if tout.exists() else None
            except subprocess.TimeoutExpired:
                res = None
        if res is None and len(chunk) > 1:
            queue = [[item] for item in chunk] + queue
            continue
        for k, t in chunk:
            rows = (res or {}).get(str(k), [])
            bad = [r["msg"] for r in rows if not r.get("ok")]
            msg = "runner crashed or timed out" if len(rows) != len(t["examples"]) else (bad[0] if bad else "")
            verdicts[k] = {"ok": not msg, "msg": msg}
    return verdicts


# @desc Format-checks then executes the examples of every task; returns one verdict per task key.
# @in tasks: list - (key, task) pairs, each task carrying a "lang" field
# @out verdicts: dict - key -> {"ok": bool, "msg": str, "stage": "format"|"exec"}
# @group Verification | Entry
# @color slate
def verify_tasks(tasks):
    verdicts, by_lang = {}, {}
    for k, t in tasks:
        reason = format_reason(t, t["lang"])
        if reason:
            verdicts[k] = {"ok": False, "msg": reason, "stage": "format"}
        else:
            by_lang.setdefault(t["lang"], []).append((k, t))
    for lang, items in by_lang.items():
        if lang == "python":
            res = verify_python(items)
        elif lang in ("javascript", "typescript"):
            res = verify_js(items, lang)
        else:
            res = verify_native(items, lang)
        for k, v in res.items():
            verdicts[k] = {**v, "stage": "exec"}
    return verdicts
