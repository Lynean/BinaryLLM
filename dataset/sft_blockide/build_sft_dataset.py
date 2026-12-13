"""Phase 1 — BlockIDE Spec->Code SFT dataset for BitLLM Agent 2 (Leaf Implementer).

Reads the already-downloaded raw code datasets (no network):
    dataset/raw/code_alpaca_20k.json
    dataset/raw/python-codes-25k.jsonl
and emits Agent-1 -> Agent-2 contract pairs:

    prompt_bytes = 0xA9 + b"<blockide>\\n" + "# @desc ...\\n# @in ...\\n# @out ...\\n# @example ...\\ndef f(...):\\n"
    body_bytes   = "    <function body with named return>\\n" + 0xFF

Outputs (dataset/sft_blockide/out/, gitignored):
    sft_{train,val,eval}.jsonl        human-readable records (prompt/body strings + metadata)
    sft_{train,val}.bin               packed record bytes
    sft_{train,val}_index.npy         int64 (N, 3): [record_start, body_start, record_end] byte offsets
                                      -> loss_mask = 1 only on bytes [body_start, record_end)
    manifest.json                     build stats

Run:  python dataset/sft_blockide/build_sft_dataset.py [--limit N] [--max-record-bytes 512]
"""

import argparse
import ast
import builtins
import hashlib
import json
import keyword
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
RAW_DIR = REPO / "dataset" / "raw"
OUT_DIR = HERE / "out"
BLOCK_IDE_DIR = REPO / "block_ide_poc" / "ide"
WORKER = HERE / "sandbox_worker.py"

DOMAIN_BYTE = 0xA9          # same code-domain header the pre-trained BitLLM already knows
TAG = b"<blockide>\n"
EOF_BYTE = 0xFF
MIN_LINES, MAX_LINES = 3, 25
MAX_EXAMPLES = 3
MAX_EXAMPLE_CHARS = 140
EXEC_BATCH = 100
EXEC_BATCH_TIMEOUT = 60

SAFE_MODULES = {
    "math", "re", "string", "collections", "itertools", "functools", "heapq", "bisect",
    "statistics", "datetime", "operator", "fractions", "decimal", "json", "copy", "typing",
    "random", "cmath", "numbers", "array", "textwrap", "unicodedata", "calendar",
    # pure stdlib added for generated multi-library tasks (dotted entries allow only that submodule)
    "csv", "urllib.parse", "binascii", "base64", "hashlib", "hmac", "struct", "html", "difflib", "zlib",
    "enum", "dataclasses", "abc", "graphlib", "ipaddress", "string", "pprint", "colorsys",
}
FORBIDDEN_NAMES = {
    "open", "input", "print", "exec", "eval", "compile", "__import__", "globals", "locals",
    "vars", "exit", "quit", "breakpoint", "help", "setattr", "delattr", "memoryview",
}
NONDETERMINISTIC_HINTS = {"random", "datetime", "time", "uuid", "secrets"}
BUILTIN_NAMES = set(dir(builtins))
VERB_PREFIXES = {
    "get", "calculate", "calc", "compute", "find", "count", "make", "build", "create", "generate",
    "convert", "return", "extract", "parse", "remove", "filter", "sort", "merge", "reverse", "sum",
    "multiply", "add", "split", "format", "encode", "decode", "normalize", "flatten", "compress",
    "transform", "fetch", "determine", "evaluate", "detect", "list", "search", "select", "to",
}
# Instructions that only make sense next to some original code ("Edit this code to ...") give a meaningless @desc
CONTEXT_DEPENDENT_RE = re.compile(
    r"\b(?:this|the following|following|given|above|below|existing|provided|previous)\s+"
    r"(?:piece of\s+|snippet of\s+|python\s+|block of\s+)?(?:code|snippet|function|program|script|algorithm)\b",
    re.IGNORECASE,
)
DESC_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:can you\s+)?(?:write|create|develop|design|construct|generate|implement|build|code|make|"
    r"compose|program|produce|provide|define|edit|modify|rewrite|suggest|devise|draft)\s+"
    r"(?:me\s+)?(?:a|an|the|some)?\s*(?:simple\s+|short\s+|basic\s+|small\s+|recursive\s+)?"
    r"(?:python\s*3?\s+)?(?:function|method|program|script|code|algorithm|snippet|routine|procedure|solution)?"
    r"(?:\s+in\s+python\s*3?)?\s*(?:that\s+|which\s+|to\s+|for\s+|in\s+order\s+to\s+|named\s+\w+\s+(?:that|to|which)\s+)?",
    re.IGNORECASE,
)


# @desc Loads Code Alpaca records whose output contains a Python def.
# @in path: Path - Path to code_alpaca_20k.json
# @out raw_records: list - Dicts {"source", "instruction", "input", "code"}
# @group Data Sources | Raw Loaders
# @color blue
def load_code_alpaca(path):
    items = json.loads(path.read_text(encoding="utf-8"))
    raw_records = [
        {"source": "code_alpaca", "instruction": str(it.get("instruction", "")).strip(),
         "input": str(it.get("input", "")).strip(), "code": str(it.get("output", ""))}
        for it in items if "def " in str(it.get("output", ""))
    ]
    return raw_records


# @desc Loads python-codes-25k records whose output contains a Python def (fences stripped later).
# @in path: Path - Path to python-codes-25k.jsonl
# @out raw_records: list - Dicts {"source", "instruction", "input", "code"}
# @group Data Sources | Raw Loaders
# @color blue
def load_python_codes_25k(path):
    raw_records = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            out = str(obj.get("output") or "")
            if "def " in out:
                # python-codes-25k "input" is narration ("Splitting the bill..."), not data
                raw_records.append({"source": "python_codes_25k", "instruction": str(obj.get("instruction") or "").strip(),
                                    "input": "", "code": out})
    return raw_records


# @desc Strips markdown fences and returns the first Python code block (or the raw text if unfenced).
# @in text: str - Model/dataset output text
# @out code: str - Bare Python source
# @example extract_code("```python\nx = 1\n```") => 'x = 1\n'
# @example extract_code("y = 2") => 'y = 2'
# @group Extraction | Code Parsing
# @color teal
def extract_code(text):
    m = re.search(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", text, re.DOTALL)
    code = m.group(1) if m else text
    return code


# @desc Turns a raw instruction into a one-line imperative @desc summary.
# @in instruction: str - Original natural-language instruction
# @out desc: str - Cleaned single-line description (<= 160 chars, ends with a period)
# @example clean_instruction("Write a function to reverse a string.") => 'Reverse a string.'
# @example clean_instruction("Create a Python function that returns the max of a list") => 'Returns the max of a list.'
# @example clean_instruction('Count vowels in a word "<noinput>"') => 'Count vowels in a word.'
# @group Extraction | Spec Synthesis
# @color teal
def clean_instruction(instruction):
    s = re.sub(r"\s*\"?<\s*no\s*input\s*>\"?", "", instruction, flags=re.IGNORECASE)
    s = " ".join(s.replace("`", "").split()).rstrip(" ,;:")
    s = DESC_PREFIX_RE.sub("", s, count=1).strip() or s
    s = s[:1].upper() + s[1:]
    if len(s) > 160:
        cut = s[:160].rsplit(" ", 1)[0]
        s = cut.rstrip(",;:") + "..."
    desc = s if s.endswith((".", "?", "!", "...")) else s + "."
    return desc


# @desc Collects every name a function binds locally (params, assignments, loop/comprehension vars, imports, nested defs).
# @in fn: ast.FunctionDef - Function node
# @out bound: set - Locally bound identifier names
# @group Extraction | Static Analysis
# @color purple
def local_bindings(fn):
    bound = {a.arg for a in ast.walk(fn) if isinstance(a, ast.arg)}
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not fn:
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return bound


# @desc Statically rejects functions with side effects, unsafe imports, generators, globals or method signatures.
# @in fn: ast.FunctionDef - Candidate function
# @out reason: str - Empty string if the function is a safe pure leaf, else the rejection reason
# @group Extraction | Static Analysis
# @color purple
def side_effect_reason(fn):
    reason = ""
    params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
    if fn.decorator_list:
        reason = "decorated"
    elif params and params[0] in ("self", "cls"):
        reason = "method"
    for node in ast.walk(fn):
        if reason:
            break
        if isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await)):
            reason = "generator/async"
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            reason = "global state"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            reason = f"forbidden:{node.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            reason = "dunder attribute"
        elif isinstance(node, ast.Import) and any(a.name.split(".")[0] not in SAFE_MODULES for a in node.names):
            reason = "unsafe import"
        elif isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").split(".")[0] not in SAFE_MODULES):
            reason = "unsafe import"
    if not reason and not any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn)):
        reason = "no return value"
    return reason


# @desc Finds exactly one top-level pure function plus the safe module-level imports it needs.
# @in code: str - Python module source
# @out found: tuple - (fn_node, module_node, needed_import_nodes) or (None, None, reason_str)
# @group Extraction | Code Parsing
# @color teal
def find_single_function(code):
    found = (None, None, "syntax")
    try:
        module = ast.parse(code)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return found
    fns = [n for n in module.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if any(isinstance(n, ast.ClassDef) for n in module.body):
        found = (None, None, "has class")
    elif len(fns) != 1 or isinstance(fns[0], ast.AsyncFunctionDef):
        found = (None, None, f"{len(fns)} defs")
    else:
        fn = fns[0]
        reason = side_effect_reason(fn)
        imports = {}
        for node in module.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    imports[(a.asname or a.name).split(".")[0]] = node
        loaded = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        free = loaded - local_bindings(fn) - BUILTIN_NAMES - {fn.name}
        needed = []
        for name in sorted(free):
            node = imports.get(name)
            if node is None:
                reason = reason or f"free name:{name}"
            elif node not in needed:
                needed.append(node)
        for node in needed:
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if node_level := getattr(node, "level", 0):
                reason = reason or f"relative import level {node_level}"
            if any(m.split(".")[0] not in SAFE_MODULES for m in mods):
                reason = reason or "unsafe import"
        found = (None, None, reason) if reason else (fn, module, needed)
    return found


# @desc Picks the @out variable name: an already-named return variable, else a verb-stripped noun of the function name, else "result".
# @in fn: ast.FunctionDef - Function node
# @out out_var: str - Valid identifier not clashing with other names in the function
# @example choose_out_var(ast.parse("def calculate_area(r):\n    return 3 * r * r").body[0]) => 'area'
# @example choose_out_var(ast.parse("def f(x):\n    total = x + 1\n    return total").body[0]) => 'total'
# @example choose_out_var(ast.parse("def is_even(n):\n    return n % 2 == 0").body[0]) => 'result'
# @group Extraction | Spec Synthesis
# @color teal
def choose_out_var(fn):
    rets = [n.value for n in ast.walk(fn) if isinstance(n, ast.Return) and n.value is not None]
    names = {r.id for r in rets if isinstance(r, ast.Name)}
    used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | {a.arg for a in ast.walk(fn) if isinstance(a, ast.arg)}
    if len(names) == 1 and all(isinstance(r, ast.Name) for r in rets):
        out_var = names.pop()
        return out_var
    tokens = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", fn.name).lower().strip("_").split("_")
    cand = "_".join(tokens[1:]) if len(tokens) > 1 and tokens[0] in VERB_PREFIXES else ""
    ok = (cand.isidentifier() and not keyword.iskeyword(cand) and cand not in BUILTIN_NAMES
          and cand not in used and cand != fn.name and not cand[0].isdigit())
    out_var = cand if ok else "result"
    if out_var in used:
        i = 1
        while f"result_{i}" in used:
            i += 1
        out_var = f"result_{i}"
    return out_var


# @desc AST transformer that rewrites every `return <expr>` of the top function into `<out_var> = <expr>; return <out_var>`.
# @group Extraction | Named Returns
# @color amber
class NamedReturnRewriter(ast.NodeTransformer):
    # @desc Stores the target @out variable name and the function being rewritten.
    # @in out_var: str - Named return variable
    # @in top_fn: ast.FunctionDef - Function whose returns are rewritten (nested defs are skipped)
    def __init__(self, out_var, top_fn):
        self.out_var = out_var
        self.top_fn = top_fn

    # @desc Recurses into the top function only; nested functions keep their own returns.
    # @in node: ast.FunctionDef - Visited function node
    # @out visited: ast.FunctionDef - Same node, rewritten in place when it is the top function
    def visit_FunctionDef(self, node):
        visited = self.generic_visit(node) if node is self.top_fn else node
        return visited

    # @desc Lambdas contain no return statements; skip them.
    # @in node: ast.Lambda - Visited lambda node
    # @out visited: ast.Lambda - Unchanged node
    def visit_Lambda(self, node):
        visited = node
        return visited

    # @desc Replaces one return statement with an assignment to the @out variable plus `return <out_var>`.
    # @in node: ast.Return - Visited return node
    # @out replacement: list - [Assign, Return] statements (or the original node if already named)
    def visit_Return(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == self.out_var:
            replacement = node
            return replacement
        value = node.value if node.value is not None else ast.Constant(None)
        assign = ast.Assign(targets=[ast.Name(self.out_var, ast.Store())], value=value)
        replacement = [ast.copy_location(assign, node), ast.copy_location(ast.Return(ast.Name(self.out_var, ast.Load())), node)]
        return replacement


# @desc Produces the canonical `def` line (annotations stripped) and indented body text with inlined imports and named returns.
# @in fn: ast.FunctionDef - Pure function node (mutated in place)
# @in needed_imports: list - Module-level import nodes the function depends on
# @in out_var: str - Named return variable
# @out parts: tuple - (signature_line, body_text, n_lines) where body_text ends with "\n"
# @group Extraction | Named Returns
# @color amber
def render_function(fn, needed_imports, out_var):
    body = list(fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]  # docstring is replaced by the @desc contract
    fn.body = list(needed_imports) + (body or [ast.Pass()])
    NamedReturnRewriter(out_var, fn).visit(fn)
    ast.fix_missing_locations(fn)
    args = fn.args
    for a in args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]:
        if a is not None:
            a.annotation = None
    fn.returns = None
    fn.decorator_list = []
    text = ast.unparse(fn)
    signature_line, body_text = text.split("\n", 1)
    parts = (signature_line, body_text + "\n", text.count("\n") + 1)
    return parts


# @desc Converts a literal argument AST node into a literal value, resolving module-level literal constants.
# @in node: ast.AST - Argument expression
# @in env: dict - Module-level name -> literal value assignments seen so far
# @out value: tuple - (True, value) if resolvable to a Python literal, else (False, None)
# @group Examples | Call Harvesting
# @color orange
def resolve_literal(node, env):
    if isinstance(node, ast.Name) and node.id in env:
        value = (True, env[node.id])
        return value
    try:
        value = (True, ast.literal_eval(node))
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        value = (False, None)
    return value


# @desc Builds a single-line call string `fn(lit, kw=lit)` from resolved literal args, or "" if not representable.
# @in fn_name: str - Function name
# @in pos: list - Positional literal values
# @in kws: list - (keyword, literal value) pairs
# @out call: str - Call expression text
# @example format_call("add", [1, 2], []) => 'add(1, 2)'
# @example format_call("greet", ["hi"], [("n", 2)]) => "greet('hi', n=2)"
# @group Examples | Call Harvesting
# @color orange
def format_call(fn_name, pos, kws):
    try:
        parts = [repr(v) for v in pos] + [f"{k}={v!r}" for k, v in kws]
        call = f"{fn_name}({', '.join(parts)})"
        ast.literal_eval(f"[{', '.join(repr(v) for v in pos)}]")  # every arg must be a re-parsable literal
    except (ValueError, SyntaxError, RecursionError):
        call = ""
    if "=>" in call or "\n" in call or len(call) > MAX_EXAMPLE_CHARS:
        call = ""
    return call


# @desc Harvests candidate @example calls from trailing module code (literal args) and from the Code Alpaca input field.
# @in module: ast.Module - Parsed original module
# @in fn: ast.FunctionDef - The extracted function
# @in input_text: str - Code Alpaca "input" field (assignments or a bare literal), may be empty
# @out calls: list - Unique call expression strings
# @group Examples | Call Harvesting
# @color orange
def harvest_calls(module, fn, input_text):
    calls, env = [], {}
    params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
    for stmt in module.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            ok, val = resolve_literal(stmt.value, env)
            if ok:
                env[stmt.targets[0].id] = val
        for node in ast.walk(stmt) if stmt is not fn else []:
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == fn.name:
                pos = [resolve_literal(a, env) for a in node.args if not isinstance(a, ast.Starred)]
                kws = [(k.arg, resolve_literal(k.value, env)) for k in node.keywords if k.arg]
                if len(pos) == len(node.args) and len(kws) == len(node.keywords) \
                        and all(p[0] for p in pos) and all(v[0] for _, v in kws):
                    calls.append(format_call(fn.name, [p[1] for p in pos], [(k, v[1]) for k, v in kws]))
    if input_text and params:
        try:
            inp = ast.parse(input_text)
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            inp = None
        if inp and inp.body:
            assigns = {}
            for stmt in inp.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    ok, val = resolve_literal(stmt.value, assigns)
                    if ok:
                        assigns[stmt.targets[0].id] = val
            n_required = len(params) - len(fn.args.defaults)
            if assigns and all(p in assigns for p in params[:n_required]):
                calls.append(format_call(fn.name, [assigns[p] for p in params if p in assigns], []))
            elif assigns and len(assigns) == n_required:
                calls.append(format_call(fn.name, list(assigns.values()), []))
            elif len(inp.body) == 1 and isinstance(inp.body[0], ast.Expr) and n_required == 1:
                ok, val = resolve_literal(inp.body[0].value, {})
                if ok:
                    calls.append(format_call(fn.name, [val], []))
    calls = list(dict.fromkeys(c for c in calls if c))
    return calls


# @desc Runs one batch of tasks in a sandbox_worker subprocess; on timeout/crash retries each task alone.
# @in tasks: list - {"id", "src", "calls"} task dicts
# @in mode: str - "exec" or "verify"
# @in timeout: int - Batch timeout in seconds
# @out results: dict - task id (str) -> worker result
# @group Examples | Sandbox Execution
# @color red
def run_worker_batch(tasks, mode, timeout):
    results = {}
    with tempfile.TemporaryDirectory() as td:
        tin, tout = Path(td) / "tasks.json", Path(td) / "out.json"
        tin.write_text(json.dumps(tasks), encoding="utf-8")
        cmd = [sys.executable, "-I", str(WORKER), mode, str(tin), str(tout)]
        if mode == "verify":
            cmd.append(str(BLOCK_IDE_DIR))
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout, cwd=td)
            if proc.returncode == 0 and tout.exists():
                results = json.loads(tout.read_text(encoding="utf-8"))
        except subprocess.TimeoutExpired:
            pass
    if not results and len(tasks) > 1:
        for t in tasks:
            results.update(run_worker_batch([t], mode, max(10, timeout // 4)))
    return results


# @desc Executes all tasks in batches through the sandbox worker and merges results.
# @in tasks: list - Task dicts
# @in mode: str - "exec" or "verify"
# @out all_results: dict - task id (str) -> worker result
# @group Examples | Sandbox Execution
# @color red
def run_sandbox(tasks, mode):
    all_results = {}
    for i in range(0, len(tasks), EXEC_BATCH):
        all_results.update(run_worker_batch(tasks[i:i + EXEC_BATCH], mode, EXEC_BATCH_TIMEOUT))
        print(f"  [{mode}] {min(i + EXEC_BATCH, len(tasks)):,}/{len(tasks):,}", end="\r", flush=True)
    print()
    return all_results


# @desc Returns a short BlockIDE type label for a Python literal value (homogeneous containers get element types).
# @in value: Any - Literal value
# @out label: str - Type label without "-" characters (safe for the @in/@out regex)
# @example type_label([1, 2]) => 'list[int]'
# @example type_label({'a': 1.5}) => 'dict[str, float]'
# @example type_label((1, 'x')) => 'tuple'
# @example type_label(True) => 'bool'
# @group Examples | Type Inference
# @color purple
def type_label(value):
    if value is None:
        label = "None"
    elif isinstance(value, (list, set, frozenset)):
        inner = {type_label(v) for v in value}
        label = f"{type(value).__name__}[{inner.pop()}]" if len(inner) == 1 else type(value).__name__
    elif isinstance(value, dict):
        ks, vs = {type_label(k) for k in value}, {type_label(v) for v in value.values()}
        label = f"dict[{ks.pop()}, {vs.pop()}]" if len(ks) == 1 and len(vs) == 1 else "dict"
    else:
        label = type(value).__name__
    return label


# @desc Merges type labels observed across examples; falls back to annotation/default type, else "Any".
# @in observed: list - Type labels seen in examples (may be empty)
# @in fallback: str - Annotation or default-value derived label, may be empty
# @out label: str - Single type label
# @example merge_types(['int', 'int'], '') => 'int'
# @example merge_types(['int', 'float'], '') => 'float'
# @example merge_types([], 'str') => 'str'
# @example merge_types(['list[int]', 'list'], '') => 'list'
# @group Examples | Type Inference
# @color purple
def merge_types(observed, fallback):
    uniq = list(dict.fromkeys(observed))
    if len(uniq) == 1:
        label = uniq[0]
    elif set(uniq) == {"int", "float"}:
        label = "float"
    elif uniq and len({u.split("[")[0] for u in uniq}) == 1:
        label = uniq[0].split("[")[0]
    else:
        label = fallback or "Any"
    if "-" in label or not label.strip():
        label = "Any"
    return label


# @desc Derives per-parameter fallback type labels from annotations or default values.
# @in fn: ast.FunctionDef - Original function (before annotation stripping)
# @out fallbacks: dict - param name -> type label ("" when unknown)
# @group Examples | Type Inference
# @color purple
def param_fallback_types(fn):
    args = fn.args
    pos = args.posonlyargs + args.args
    defaults = dict(zip([a.arg for a in pos][len(pos) - len(args.defaults):], args.defaults))
    defaults.update({a.arg: d for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None})
    fallbacks = {}
    for a in pos + args.kwonlyargs:
        label = ""
        if a.annotation is not None:
            label = ast.unparse(a.annotation).replace("List", "list").replace("Dict", "dict").replace("Tuple", "tuple")
            label = label if len(label) <= 30 and "-" not in label else ""
        elif a.arg in defaults:
            ok, val = resolve_literal(defaults[a.arg], {})
            label = type_label(val) if ok and val is not None else ""
        fallbacks[a.arg] = label
    if args.vararg:
        fallbacks[args.vararg.arg] = "tuple"
    if args.kwarg:
        fallbacks[args.kwarg.arg] = "dict"
    return fallbacks


# @desc Binds the literal args of verified example calls to parameter names to observe their types.
# @in fn: ast.FunctionDef - Function node (for parameter order)
# @in calls: list - Verified call expression strings
# @out observed: dict - param name -> list of observed type labels
# @group Examples | Type Inference
# @color purple
def observe_param_types(fn, calls):
    params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
    observed = {}
    for call in calls:
        node = ast.parse(call, mode="eval").body
        for name, arg in list(zip(params, node.args)) + [(k.arg, k.value) for k in node.keywords]:
            observed.setdefault(name, []).append(type_label(ast.literal_eval(arg)))
    return observed


# @desc Renders the Agent-1 BlockIDE comment contract (@desc/@in/@out/@example) followed by the def line.
# @in desc: str - One-line description
# @in ins: list - (name, type, description) per input
# @in out: tuple - (out_var, type, description)
# @in examples: list - (call, expected_repr) verified rows
# @in signature_line: str - "def f(a, b):"
# @out spec_text: str - Prompt text ending with the def line and "\n"
# @example format_spec("Add.", [("a", "int", "First operand")], ("total", "int", "Sum"), [("add(1)", "1")], "def add(a):") => '# @desc Add.\n# @in a: int - First operand\n# @out total: int - Sum\n# @example add(1) => 1\ndef add(a):\n'
# @group Formatting | Contract Format
# @color green
def format_spec(desc, ins, out, examples, signature_line):
    lines = [f"# @desc {desc}"]
    lines += [f"# @in {n}: {t} - {d}" for n, t, d in ins]
    lines.append(f"# @out {out[0]}: {out[1]} - {out[2]}")
    lines += [f"# @example {c} => {r}" for c, r in examples]
    spec_text = "\n".join(lines) + "\n" + signature_line + "\n"
    return spec_text


# @desc Humanizes an identifier into a short description phrase.
# @in name: str - snake_case or camelCase identifier
# @out phrase: str - Capitalized phrase
# @example humanize("max_len") => 'Max len'
# @example humanize("inputString") => 'Input string'
# @group Formatting | Contract Format
# @color green
def humanize(name):
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).replace("_", " ").split()
    phrase = " ".join(words).capitalize() if words else name
    return phrase


# @desc Turns one raw dataset record into a candidate (function rendered, calls harvested) or a rejection reason.
# @in rec: dict - Raw record {"source", "instruction", "input", "code"}
# @out cand: dict - Candidate dict with "reject" key empty on success
# @group Pipeline | Candidate Extraction
# @color slate
def make_candidate(rec):
    cand = {"reject": ""}
    fn, module, extra = find_single_function(extract_code(rec["code"]))
    if fn is None:
        cand["reject"] = extra
        return cand
    calls = harvest_calls(module, fn, rec["input"])
    fallbacks = param_fallback_types(fn)
    has_nondet = any(isinstance(n, (ast.Import, ast.ImportFrom)) and any(
        (a.name if isinstance(n, ast.Import) else (n.module or "")).split(".")[0] in NONDETERMINISTIC_HINTS
        for a in n.names) for n in extra) or any(
        isinstance(n, ast.Name) and n.id in NONDETERMINISTIC_HINTS for n in ast.walk(fn))
    out_var = choose_out_var(fn)
    params = [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs]
    params += [a.arg for a in (fn.args.vararg, fn.args.kwarg) if a is not None]
    fn_name = fn.name
    signature_line, body_text, n_lines = render_function(fn, extra, out_var)
    if not MIN_LINES <= n_lines <= MAX_LINES:
        cand["reject"] = f"lines:{n_lines}"
        return cand
    cand.update(source=rec["source"], instruction=rec["instruction"], desc=clean_instruction(rec["instruction"]),
                func_name=fn_name, params=params, fallbacks=fallbacks, out_var=out_var,
                signature_line=signature_line, body_text=body_text, n_lines=n_lines,
                calls=[] if has_nondet else calls, fn_ast_src=signature_line + "\n" + body_text)
    if not rec["instruction"]:
        cand["reject"] = "no instruction"
    elif CONTEXT_DEPENDENT_RE.search(rec["instruction"]):
        cand["reject"] = "context-dependent instruction"
    return cand


# @desc Assembles prompt/body strings and byte lengths for a candidate using its verified examples.
# @in cand: dict - Candidate from make_candidate
# @in exec_rows: list - Worker exec rows for this candidate's calls
# @out record: dict - Final SFT record (prompt, body, examples, byte offsets)
# @group Pipeline | Record Assembly
# @color slate
def assemble_record(cand, exec_rows):
    good = [(r["call"], r["repr"]) for r in exec_rows if r.get("ok") and r["repr"] != "None"
            and len(f"{r['call']} => {r['repr']}") <= MAX_EXAMPLE_CHARS][:MAX_EXAMPLES]
    observed = observe_param_types(ast.parse(cand["fn_ast_src"]).body[0], [c for c, _ in good])
    ins = [(p, merge_types(observed.get(p, []), cand["fallbacks"].get(p, "")), humanize(p)) for p in cand["params"]]
    out_type = merge_types([type_label(ast.literal_eval(r)) for _, r in good], "")
    out = (cand["out_var"], out_type, f"{humanize(cand['out_var'])} returned by {cand['func_name']}")
    spec_text = format_spec(cand["desc"], ins, out, good, cand["signature_line"])
    prompt_bytes = bytes([DOMAIN_BYTE]) + TAG + spec_text.encode("utf-8")
    body_bytes = cand["body_text"].encode("utf-8") + bytes([EOF_BYTE])
    record = {
        "source": cand["source"], "func_name": cand["func_name"], "instruction": cand["instruction"],
        "prompt": spec_text, "body": cand["body_text"], "examples": [{"call": c, "expected": r} for c, r in good],
        "n_lines": cand["n_lines"], "prompt_nbytes": len(prompt_bytes), "body_nbytes": len(body_bytes),
        "record_nbytes": len(prompt_bytes) + len(body_bytes),
    }
    return record


# @desc Deterministic hash-based split: ~10% of example-bearing records -> eval (capped), 2% of the rest -> val.
# @in records: list - Deduplicated SFT records
# @in eval_cap: int - Maximum eval records
# @out splits: dict - {"train": [...], "val": [...], "eval": [...]}
# @group Pipeline | Split & Save
# @color slate
def split_records(records, eval_cap):
    splits = {"train": [], "val": [], "eval": []}
    for rec in records:
        h = int(hashlib.sha1(rec["body"].encode("utf-8")).hexdigest()[:8], 16) % 100
        if rec["examples"] and rec["verified"] and h < 10 and len(splits["eval"]) < eval_cap:
            splits["eval"].append(rec)
        elif h >= 98:
            splits["val"].append(rec)
        else:
            splits["train"].append(rec)
    return splits


# @desc Packs records into one byte blob + (N, 3) int64 offset index [record_start, body_start, record_end].
# @in records: list - SFT records
# @out packed: tuple - (blob_bytes, index_array)
# @group Pipeline | Split & Save
# @color slate
def pack_records(records):
    chunks, index, pos = [], [], 0
    for rec in records:
        pb = bytes([DOMAIN_BYTE]) + TAG + rec["prompt"].encode("utf-8")
        bb = rec["body"].encode("utf-8") + bytes([EOF_BYTE])
        chunks.append(pb + bb)
        index.append((pos, pos + len(pb), pos + len(pb) + len(bb)))
        pos += len(pb) + len(bb)
    packed = (b"".join(chunks), np.asarray(index, dtype=np.int64).reshape(-1, 3))
    return packed


# @desc Full Phase-1 pipeline: load -> extract -> sandbox-execute examples -> spec_runner verify -> dedupe -> split -> save.
# @entry
# @group Pipeline | Entry
# @color slate
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=0, help="Only process the first N raw records per source (dev)")
    ap.add_argument("--max-record-bytes", type=int, default=512, help="Drop records longer than the SFT window")
    ap.add_argument("--eval-cap", type=int, default=500)
    ap.add_argument("--no-verify", action="store_true", help="Skip the block_ide_poc spec_runner re-verification")
    args = ap.parse_args()

    raw = []
    for loader, fname in ((load_code_alpaca, "code_alpaca_20k.json"), (load_python_codes_25k, "python-codes-25k.jsonl")):
        recs = loader(RAW_DIR / fname)
        raw += recs[: args.limit] if args.limit else recs
        print(f"[load] {fname}: {len(recs):,} records containing 'def'")

    cands, rejects = [], {}
    for rec in raw:
        cand = make_candidate(rec)
        if cand["reject"]:
            key = cand["reject"].split(":")[0]
            rejects[key] = rejects.get(key, 0) + 1
        else:
            cands.append(cand)
    print(f"[extract] {len(cands):,} pure leaf functions | rejects: {dict(sorted(rejects.items(), key=lambda kv: -kv[1]))}")

    tasks = [{"id": i, "src": c["fn_ast_src"], "calls": c["calls"]} for i, c in enumerate(cands) if c["calls"]]
    print(f"[sandbox] executing candidate examples for {len(tasks):,} functions")
    exec_res = run_sandbox(tasks, "exec") if tasks else {}

    records, seen, too_long = [], set(), 0
    for i, cand in enumerate(cands):
        rec = assemble_record(cand, exec_res.get(str(i), []))
        key = hashlib.sha1((cand["signature_line"] + cand["body_text"]).encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        if rec["record_nbytes"] > args.max_record_bytes:
            too_long += 1
            continue
        rec["id"] = len(records)
        rec["verified"] = False
        records.append(rec)
    print(f"[assemble] {len(records):,} unique records <= {args.max_record_bytes} B (dropped {too_long:,} too long)")

    with_ex = [r for r in records if r["examples"]]
    if not args.no_verify and BLOCK_IDE_DIR.exists() and with_ex:
        vtasks = [{"id": r["id"], "func_name": r["func_name"], "module_src": r["prompt"] + r["body"]} for r in with_ex]
        print(f"[verify] re-checking {len(vtasks):,} records with block_ide_poc analyzer + spec_runner")
        vres = run_sandbox(vtasks, "verify")
        for r in with_ex:
            v = vres.get(str(r["id"]), {})
            r["verified"] = v.get("status") == "pass" and v.get("total") == len(r["examples"]) \
                and v.get("meta_outs") == [r["prompt"].split("# @out ", 1)[1].split(":", 1)[0]]
            if not r["verified"]:
                r["examples"] = []  # never ship an @example the real verifier does not confirm
        # rebuild prompts of records whose examples were dropped
        for r in with_ex:
            if not r["verified"]:
                r["prompt"] = "".join(ln for ln in r["prompt"].splitlines(keepends=True) if not ln.startswith("# @example "))
                r["prompt_nbytes"] = len(bytes([DOMAIN_BYTE]) + TAG + r["prompt"].encode("utf-8"))
                r["record_nbytes"] = r["prompt_nbytes"] + r["body_nbytes"]
    elif with_ex:
        print("[verify] skipped (block_ide_poc not found or --no-verify); examples are sandbox-executed only")
        for r in with_ex:
            r["verified"] = True

    splits = split_records(records, args.eval_cap)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"domain_byte": DOMAIN_BYTE, "tag": TAG.decode(), "eof_byte": EOF_BYTE,
                "max_record_bytes": args.max_record_bytes, "index_columns": ["record_start", "body_start", "record_end"],
                "rejects": rejects, "splits": {}}
    for name, recs in splits.items():
        with open(OUT_DIR / f"sft_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        blob, index = pack_records(recs)
        if name != "eval":
            (OUT_DIR / f"sft_{name}.bin").write_bytes(blob)
            np.save(OUT_DIR / f"sft_{name}_index.npy", index)
        sizes = [r["record_nbytes"] for r in recs] or [0]
        manifest["splits"][name] = {
            "records": len(recs), "with_verified_examples": sum(1 for r in recs if r["examples"]),
            "bytes": len(blob), "record_bytes_mean": round(float(np.mean(sizes)), 1),
            "record_bytes_p95": int(np.percentile(sizes, 95)), "body_byte_fraction": round(
                sum(r["body_nbytes"] for r in recs) / max(1, len(blob)), 3),
            "sources": {s: sum(1 for r in recs if r["source"] == s) for s in ("code_alpaca", "python_codes_25k")},
        }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["splits"], indent=2))
    pool = [r for r in records if r["examples"]] or records
    if pool:
        sample = random.Random(0).choice(pool)
        print("\n--- sample record ---\n" + sample["prompt"] + sample["body"] + "<0xFF>")


if __name__ == "__main__":
    main()
