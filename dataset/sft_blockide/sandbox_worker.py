"""Sandbox worker for build_sft_dataset.py (runs in a separate subprocess).

Usage:
    python sandbox_worker.py exec  <tasks.json> <results.json>
    python sandbox_worker.py verify <tasks.json> <results.json> <block_ide_dir>

`exec`   : runs each candidate @example call against a standalone function under a
           line-event budget + import whitelist and records repr(result).
`verify` : writes each fully formatted BlockIDE record to a temp module, parses its
           comment contract with the real BlockIDE analyzer and executes the @example
           rows with the real spec_runner.verify_python_blocks.
"""

import ast
import builtins
import io
import json
import sys
import tempfile
import types
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

SAFE_MODULES = {
    "math", "re", "string", "collections", "itertools", "functools", "heapq", "bisect",
    "statistics", "datetime", "operator", "fractions", "decimal", "json", "copy", "typing",
    "random", "cmath", "numbers", "array", "textwrap", "unicodedata", "calendar",
    # pure stdlib added for generated multi-library tasks (dotted entries allow only that submodule)
    "csv", "urllib.parse", "binascii", "base64", "hashlib", "hmac", "struct", "html", "difflib", "zlib",
    "enum", "dataclasses", "abc", "graphlib", "ipaddress", "string", "pprint", "colorsys",
}
BLOCKED_BUILTINS = {"open", "input", "print", "exec", "eval", "compile", "exit", "quit",
                    "breakpoint", "help", "globals", "locals", "vars", "memoryview"}
LINE_BUDGET = 200_000
MAX_REPR = 200


class BudgetExceeded(Exception):
    pass


# @desc Builds a restricted __import__ that only allows whitelisted pure stdlib modules.
# @in real_import: callable - The original builtins.__import__
# @in extra: dict - Optional name -> injected module (task-local invented libraries)
# @out guarded_import: callable - Import hook raising ImportError for non-whitelisted modules
# @group Sandbox | Execution Guards
# @color red
def make_guarded_import(real_import, extra=None):
    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if extra and name in extra:
            return extra[name]
        targets = [name] + [f"{name}.{f}" for f in (fromlist or ()) if f != "*"]
        for target in targets:
            parts = target.split(".")
            if level or not any(".".join(parts[:i]) in SAFE_MODULES for i in range(1, len(parts) + 1)):
                # `from urllib import parse` checks urllib.parse; `urllib.request` stays blocked
                if target == name and fromlist and any(f"{name}.{f}" in SAFE_MODULES for f in fromlist):
                    continue
                raise ImportError(f"module '{target}' is not allowed in sandbox")
        return real_import(name, globals, locals, fromlist, level)
    return guarded_import


# @desc Builds a fresh globals dict with blocked side-effect builtins removed and a guarded import.
# @in libs: dict - Optional name -> source of an invented library, built in its own sandbox and injected as a module
# @out sandbox_globals: dict - Globals dict for exec() of untrusted dataset functions
# @group Sandbox | Execution Guards
# @color red
def make_sandbox_globals(libs=None):
    modules = {}
    for lib_name, lib_src in (libs or {}).items():
        lib_env = make_sandbox_globals()
        exec(lib_src, lib_env)  # noqa: S102 - same guards as the task code
        modules[lib_name] = types.SimpleNamespace(**{k: v for k, v in lib_env.items() if not k.startswith("_")})
    safe_builtins = {k: v for k, v in vars(builtins).items() if k not in BLOCKED_BUILTINS}
    safe_builtins["__import__"] = make_guarded_import(builtins.__import__, modules)
    sandbox_globals = {"__builtins__": safe_builtins, "__name__": "_sft_sandbox", **modules}
    return sandbox_globals


# @desc Evaluates one call expression under a sys.settrace line-event budget (stops infinite loops).
# @in call_expr: str - Python call expression, e.g. "add(1, 2)"
# @in env: dict - Sandbox globals containing the function under test
# @out value: Any - Return value of the call
# @group Sandbox | Execution Guards
# @color red
def run_with_budget(call_expr, env):
    counter = [0]

    def tracer(frame, event, arg):
        counter[0] += 1
        if counter[0] > LINE_BUDGET:
            raise BudgetExceeded("line budget exceeded")
        return tracer

    sys.settrace(tracer)
    try:
        value = eval(call_expr, env)  # noqa: S307 - sandboxed, statically pre-filtered
    finally:
        sys.settrace(None)
    return value


# @desc Executes all candidate calls of one task twice (determinism check) and records literal-safe reprs.
# @in task: dict - {"id", "src", "calls"} with standalone function source and candidate calls
# @out rows: list - One {"call", "ok", "repr"|"err"} dict per candidate call
# @group Sandbox | Example Execution
# @color orange
def exec_task(task):
    rows = []
    sink = io.StringIO()
    for call in task["calls"]:
        row = {"call": call, "ok": False}
        try:
            reprs = []
            for _ in range(2):
                env = make_sandbox_globals(task.get("libs"))
                with redirect_stdout(sink), redirect_stderr(sink):
                    exec(task["src"], env)  # noqa: S102
                    value = run_with_budget(call, env)
                r = repr(value)
                if len(r) > MAX_REPR:
                    raise ValueError("result repr too long")
                if ast.literal_eval(r) != value:
                    raise ValueError("result is not a round-trippable literal")
                reprs.append(r)
            if reprs[0] != reprs[1]:
                raise ValueError("non-deterministic result")
            row.update(ok=True, repr=reprs[0])
        except BaseException as exc:  # noqa: BLE001 - untrusted code may raise anything
            if isinstance(exc, KeyboardInterrupt):
                raise
            row["err"] = f"{type(exc).__name__}: {exc}"[:200]
        rows.append(row)
    return rows


# @desc Re-verifies a formatted BlockIDE record with the real analyzer meta parser + spec_runner.
# @in task: dict - {"id", "func_name", "module_src"} with the full prompt+body module source
# @in tmp_dir: Path - Scratch directory for the temporary module file
# @in extract_meta: callable - block_ide_poc analyzer._extract_leading_meta
# @in verify_blocks: callable - block_ide_poc spec_runner.verify_python_blocks
# @out verdict: dict - {"status": "pass"|"fail"|"none", "passed", "total", "rows"}
# @group Sandbox | BlockIDE Verification
# @color green
def verify_task(task, tmp_dir, extract_meta, verify_blocks):
    path = tmp_dir / f"rec_{task['id']}.py"
    path.write_text(task["module_src"], encoding="utf-8")
    lines = task["module_src"].splitlines()
    def_line = next(i for i, ln in enumerate(lines, 1) if ln.startswith(f"def {task['func_name']}("))
    meta = extract_meta(lines, def_line, "python")
    sink = io.StringIO()
    with redirect_stdout(sink), redirect_stderr(sink):
        res = verify_blocks(path, {task["func_name"]: {"cases": meta["cases"]}})
    path.unlink(missing_ok=True)
    r = res.get(task["func_name"]) or res.get("__module__")
    verdict = {"status": "none", "passed": 0, "total": 0, "rows": [], "meta_outs": meta["outs"],
               "meta_desc": meta["desc"]}
    if r:
        verdict.update(status=r["status"], passed=r["passed"], total=r["total"], rows=r.get("rows", []))
    return verdict


# @desc CLI entry: dispatches exec/verify mode over a JSON task file and writes JSON results.
# @entry
# @group Sandbox | Entry
# @color slate
def main():
    mode, tasks_path, out_path = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    results = {}
    if mode == "exec":
        for task in tasks:
            results[str(task["id"])] = exec_task(task)
    else:
        sys.path.insert(0, sys.argv[4])
        from analyzer import _extract_leading_meta  # noqa: PLC0415
        from spec_runner import verify_python_blocks  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as td:
            for task in tasks:
                try:
                    results[str(task["id"])] = verify_task(task, Path(td), _extract_leading_meta, verify_python_blocks)
                except Exception as exc:  # noqa: BLE001
                    results[str(task["id"])] = {"status": "fail", "passed": 0, "total": 0, "rows": [], "err": str(exc)[:200]}
    out_path.write_text(json.dumps(results), encoding="utf-8")


if __name__ == "__main__":
    main()
