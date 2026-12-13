"""Compile-and-run verifier for C / C++ / Rust BlockIDE tasks (used by verify_multilang.py).

Tasks are compiled in chunks: each task lives in its own scope (C: macro-renamed function, C++: namespace,
Rust: module) next to an `ex(k)` function that evaluates example k with ==. A chunk that fails to compile is
split in halves until the broken task is isolated. The binary runs all tasks at once; tasks without a printed
result (crash / timeout) are re-run one at a time, each with a timeout.
"""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

CHUNK = 40
RUN_TIMEOUT = 20
ONE_TIMEOUT = 3
FLOAT_RE = re.compile(r"\b(double|float|f32|f64)\b")

FORBIDDEN = {
    "c": ["#", "printf", "scanf", "puts", "getchar", "fopen", "system", "exit", "abort", "rand", "time(", "asm",
          "signal", "malloc", "calloc", "realloc", "free(", "goto", "static "],
    "cpp": ["#", "printf", "scanf", "std::cout", "std::cin", "std::cerr", "fstream", "fopen", "system", "exit",
            "abort", "rand", "chrono", "thread", "asm", "using namespace", "new ", "delete ", "goto", "static "],
    "rust": ["unsafe", "std::fs", "std::process", "std::net", "std::env", "std::thread", "std::io", "print!",
             "println!", "eprint", "Command", "File", "SystemTime", "Instant", "include", "extern", "asm!", "static "],
}
C_HEADERS = "".join(f"#include <{h}.h>\n" for h in ("stdio", "stdlib", "string", "math", "stdbool", "ctype", "limits",
                                                     "stdint"))
CPP_HEADERS = "".join(f"#include <{h}>\n" for h in ("string", "vector", "map", "unordered_map", "set", "unordered_set",
                                                   "algorithm", "numeric", "cmath", "cctype", "utility", "climits",
                                                   "cstdio", "cstdint"))
TOOLS = {"c": "gcc", "cpp": "g++", "rust": "rustc"}


# @desc Language-specific static reason to reject a native task before compiling it (forbidden APIs, pointer returns).
# @in task: dict - Generated task
# @in lang: str - "c", "cpp" or "rust"
# @out reason: str - Empty when the task may be compiled
# @example native_reason({"signature": "int f(int a) {", "body": "    int r = a;\n    return r;\n}\n", "examples": [{"call": "f(1)", "expected": "1"}], "output": {"type": "int"}}, "c") => ''
# @example native_reason({"signature": "char *f(void) {", "body": "    char *r = 0;\n    return r;\n}\n", "examples": [], "output": {"type": "char*"}}, "c") => 'pointer return'
# @group Verification | Native
# @color red
def native_reason(task, lang):
    text = task["signature"] + "\n" + task["body"] + "\n" + "\n".join(e["call"] + " " + e["expected"] for e in task["examples"])
    hit = [tok for tok in FORBIDDEN[lang] if tok in text]
    reason = ""
    if lang == "c" and "*" in task["output"]["type"] + task["signature"].split("(")[0]:
        reason = "pointer return"
    elif hit:
        reason = f"forbidden: {hit[0].strip()}"
    return reason


# @desc Renders the source of one task scope plus its example checker for the given language.
# @in i: int - Task slot in the chunk
# @in task: dict - Generated task
# @in lang: str - Language key
# @out src: str - Source fragment
# @group Verification | Native
# @color red
def render_task(i, task, lang):
    fl = bool(FLOAT_RE.search(task["output"]["type"] + " " + task["signature"].split("(")[0]))
    code = task["signature"].rstrip() + "\n" + task["body"]
    cases = []
    for k, e in enumerate(task["examples"]):
        if lang == "c":
            cmp = (f"fabs((double)({e['call']}) - (double)({e['expected']})) < 1e-9" if fl
                   else f"({e['call']}) == ({e['expected']})")
            cases.append(f"        case {k}: return {cmp};")
        elif lang == "cpp":
            cmp = "std::fabs((double)a - (double)e) < 1e-9" if fl else "a == e"
            cases.append(f"        case {k}: {{ auto a = ({e['call']}); decltype(a) e = {e['expected']}; return {cmp}; }}")
        else:
            cmp = f"(a - ({e['expected']})).abs() < 1e-9" if fl else f"a == ({e['expected']})"
            cases.append(f"            {k} => {{ let a = {e['call']}; {cmp} }}")
    body = "\n".join(cases)
    if lang == "c":
        name = task["name"]
        src = (f"#define {name} t{i}_{name}\n{code}\nstatic int t{i}_ex(int k) {{\n    switch (k) {{\n{body}\n    }}\n"
               f"    return 0;\n}}\n#undef {name}\n")
    elif lang == "cpp":
        src = f"namespace t{i} {{\n{code}\nint ex(int k) {{\n    switch (k) {{\n{body}\n    }}\n    return 0;\n}}\n}}\n"
    else:
        src = (f"#[allow(unused, non_snake_case, unused_mut, clippy::all)]\nmod t{i} {{\n{code}\n"
               f"pub fn ex(k: usize) -> bool {{\n    match k {{\n{body}\n            _ => false,\n    }}\n}}\n}}\n")
    return src


# @desc Builds the whole test program: headers, every task scope, and a main that prints "slot k 0|1" per example.
# @in tasks: list - Generated tasks of one chunk
# @in lang: str - Language key
# @out program: str - Complete source file
# @group Verification | Native
# @color red
def render_program(tasks, lang):
    parts = [render_task(i, t, lang) for i, t in enumerate(tasks)]
    counts = [len(t["examples"]) for t in tasks]
    if lang in ("c", "cpp"):
        head = C_HEADERS if lang == "c" else CPP_HEADERS
        ex = ", ".join((f"t{i}_ex" if lang == "c" else f"t{i}::ex") for i in range(len(tasks)))
        n = ", ".join(map(str, counts))
        main = (f"static int (*EX[])(int) = {{{ex}}};\nstatic const int NEX[] = {{{n}}};\n"
                "int main(int argc, char **argv) {\n"
                f"    int lo = 0, hi = {len(tasks)};\n"
                "    if (argc > 1) { lo = atoi(argv[1]); hi = lo + 1; }\n"
                "    for (int i = lo; i < hi; i++) {\n        for (int k = 0; k < NEX[i]; k++) {\n"
                "            printf(\"%d %d %d\\n\", i, k, EX[i](k) ? 1 : 0);\n            fflush(stdout);\n"
                "        }\n    }\n    return 0;\n}\n")
        program = head + "".join(parts) + main
    else:
        ex = ", ".join(f"t{i}::ex" for i in range(len(tasks)))
        n = ", ".join(map(str, counts))
        main = (f"const EX: [fn(usize) -> bool; {len(tasks)}] = [{ex}];\nconst NEX: [usize; {len(tasks)}] = [{n}];\n"
                "fn main() {\n    std::panic::set_hook(Box::new(|_| {}));\n"
                "    let args: Vec<String> = std::env::args().collect();\n"
                f"    let (lo, hi) = if args.len() > 1 {{ let v: usize = args[1].parse().unwrap(); (v, v + 1) }} else {{ (0, {len(tasks)}) }};\n"
                "    for i in lo..hi {\n        for k in 0..NEX[i] {\n"
                "            let ok = std::panic::catch_unwind(|| EX[i](k)).unwrap_or(false);\n"
                "            println!(\"{} {} {}\", i, k, ok as u8);\n        }\n    }\n}\n")
        program = "".join(parts) + main
    return program


# @desc Compiles a program; returns the executable path or "" on failure (with the first compiler error line).
# @in src: str - Program source
# @in lang: str - Language key
# @in work: Path - Temporary directory
# @out built: tuple - (exe path or "", error text)
# @group Verification | Native
# @color red
def compile_program(src, lang, work):
    ext = {"c": ".c", "cpp": ".cpp", "rust": ".rs"}[lang]
    srcp, exe = work / f"prog{ext}", work / "prog.exe"
    srcp.write_text(src, encoding="utf-8")
    if exe.exists():
        exe.unlink()
    cmd = {"c": ["gcc", "-std=c11", "-O1", "-w", str(srcp), "-o", str(exe), "-lm"],
           "cpp": ["g++", "-std=c++17", "-O1", "-w", str(srcp), "-o", str(exe)],
           "rust": ["rustc", "--edition", "2021", "-O", "-C", "overflow-checks=on", "-A", "warnings", str(srcp),
                    "-o", str(exe)]}[lang]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, cwd=work)
        err = proc.stderr
    except subprocess.TimeoutExpired:
        err = "compile timeout"
    ok = exe.exists()
    first = next((ln for ln in err.splitlines() if "error" in ln.lower()), err[:200])
    built = (str(exe) if ok else "", "" if ok else first.strip()[:200])
    return built


# @desc Runs a built program (all tasks, or one slot) and parses "slot k ok" lines.
# @in exe: str - Executable path
# @in slot: int - Task slot, or -1 for all
# @in timeout: int - Seconds
# @in work: Path - Working directory
# @out rows: dict - (slot, k) -> bool
# @group Verification | Native
# @color red
def run_program(exe, slot, timeout, work):
    cmd = [exe] + ([str(slot)] if slot >= 0 else [])
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=work).stdout
    except subprocess.TimeoutExpired as exc:
        raw = exc.stdout or b""
        out = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    rows = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            rows[(int(parts[0]), int(parts[1]))] = parts[2] == "1"
    return rows


# @desc Verifies one chunk; isolates compile errors by halving and crashes/timeouts by per-task reruns.
# @in items: list - (key, task) pairs
# @in lang: str - Language key
# @in work: Path - Temporary directory
# @out verdicts: dict - key -> {"ok": bool, "msg": str}
# @group Verification | Native
# @color red
def verify_chunk(items, lang, work):
    tasks = [t for _, t in items]
    exe, err = compile_program(render_program(tasks, lang), lang, work)
    verdicts = {}
    if not exe and len(items) > 1:
        mid = len(items) // 2
        verdicts.update(verify_chunk(items[:mid], lang, work))
        verdicts.update(verify_chunk(items[mid:], lang, work))
    elif not exe:
        verdicts[items[0][0]] = {"ok": False, "msg": f"compile error: {err}"}
    else:
        rows = run_program(exe, -1, RUN_TIMEOUT, work)
        for slot, (key, task) in enumerate(items):
            n = len(task["examples"])
            if any((slot, k) not in rows for k in range(n)):
                rows.update(run_program(exe, slot, ONE_TIMEOUT, work))
            got = [rows.get((slot, k)) for k in range(n)]
            if any(g is None for g in got):
                msg = "crash or timeout"
            elif not all(got):
                bad = got.index(False)
                msg = f"{task['examples'][bad]['call']}: wrong result (expected {task['examples'][bad]['expected']})"
            else:
                msg = ""
            verdicts[key] = {"ok": not msg, "msg": msg}
    return verdicts


# @desc Verifies C / C++ / Rust tasks: static screening, then chunked compile-and-run of every example.
# @in tasks: list - (key, task) pairs of one language
# @in lang: str - "c", "cpp" or "rust"
# @out verdicts: dict - key -> {"ok": bool, "msg": str}
# @group Verification | Native
# @color red
def verify_native(tasks, lang):
    if not shutil.which(TOOLS[lang]):
        raise RuntimeError(f"{lang} tasks need `{TOOLS[lang]}` on PATH")
    verdicts, todo = {}, []
    for key, t in tasks:
        reason = native_reason(t, lang)
        if reason:
            verdicts[key] = {"ok": False, "msg": reason}
        else:
            todo.append((key, t))
    with tempfile.TemporaryDirectory() as td:
        for i in range(0, len(todo), CHUNK):
            verdicts.update(verify_chunk(todo[i:i + CHUNK], lang, Path(td)))
            print(f"  [{lang}] {min(i + CHUNK, len(todo))}/{len(todo)}", end="\r", flush=True)
    if todo:
        print()
    return verdicts
