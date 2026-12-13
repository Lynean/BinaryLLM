"""Per-language BlockIDE contract formats for multi-language Agent-2 data (shared by generator, verifier, SFT builder)."""

import re

# Agent-2 records reuse the code-domain header byte; the tag names the language so one corpus can hold several.
DOMAIN_BYTE = 0xA9
EOF_BYTE = 0xFF

LANGS = {
    "python": {
        "max_task_bytes": 440,
        "comment": "#",
        "tag": "<blockide>\n",  # same tag as Phase 1 so old and new Python data mix
        "expected_syntax": "a Python literal exactly as repr() prints it (e.g. [1, 2], 'abc', {'a': 1}, True, 3.5)",
        "rules": (
            "- Write a plain top-level `def` (no classes, no decorators, no type annotations in the signature).\n"
            "- Only pure standard-library modules may be used (e.g. math, re, string, collections, itertools, functools, "
            "heapq, bisect, statistics, operator, fractions, decimal, datetime, json, copy, csv, urllib.parse, base64, "
            "hashlib, struct, html, difflib, textwrap), imported INSIDE the body; never os, sys, io, pathlib, "
            "subprocess, socket or urllib.request.\n"
            "- Never use print, input, open, eval, exec, randomness, time or the file system.\n"
            "- Indent the body with 4 spaces."
        ),
        "example": {
            "name": "count_vowels",
            "desc": "Counts how many vowels (a, e, i, o, u, case-insensitive) appear in a string.",
            "inputs": [{"name": "text", "type": "str", "desc": "Text to scan"}],
            "output": {"name": "vowel_count", "type": "int", "desc": "Number of vowels found"},
            "signature": "def count_vowels(text):",
            "body": "    vowel_count = 0\n    for ch in text.lower():\n        if ch in 'aeiou':\n            vowel_count += 1\n    return vowel_count\n",
            "examples": [{"call": "count_vowels('Hello World')", "expected": "3"},
                         {"call": "count_vowels('')", "expected": "0"}],
        },
    },
    "javascript": {
        "max_task_bytes": 440,
        "comment": "//",
        "tag": "<blockide:javascript>\n",
        "expected_syntax": "a JSON-compatible JavaScript literal (e.g. [1, 2], \"abc\", {\"a\": 1}, true, 3.5, null)",
        "rules": (
            "- Write a plain `function name(args) {` declaration (no classes, no arrow-function signature, no exports).\n"
            "- No require/import, no console, no DOM, no Date.now/Math.random, no I/O.\n"
            "- The body ends with the closing `}` on its own line. Indent with 2 spaces. Use semicolons.\n"
            "- Return values must be JSON-serialisable (no Map/Set/undefined)."
        ),
        "example": {
            "name": "countVowels",
            "desc": "Counts how many vowels (a, e, i, o, u, case-insensitive) appear in a string.",
            "inputs": [{"name": "text", "type": "string", "desc": "Text to scan"}],
            "output": {"name": "vowelCount", "type": "number", "desc": "Number of vowels found"},
            "signature": "function countVowels(text) {",
            "body": "  let vowelCount = 0;\n  for (const ch of text.toLowerCase()) {\n    if ('aeiou'.includes(ch)) {\n      vowelCount += 1;\n    }\n  }\n  return vowelCount;\n}\n",
            "examples": [{"call": "countVowels(\"Hello World\")", "expected": "3"},
                         {"call": "countVowels(\"\")", "expected": "0"}],
        },
    },
    "typescript": {
        "max_task_bytes": 600,
        "comment": "//",
        "tag": "<blockide:typescript>\n",
        "expected_syntax": "a JSON-compatible literal (e.g. [1, 2], \"abc\", {\"a\": 1}, true, 3.5, null)",
        "rules": (
            "- Write a plain `function name(arg: Type): ReturnType {` declaration with full type annotations "
            "(no classes, no arrow-function signature, no exports, no `any`).\n"
            "- No imports, no console, no DOM, no Date.now/Math.random, no I/O.\n"
            "- The body ends with the closing `}` on its own line. Indent with 2 spaces. Use semicolons.\n"
            "- Return values must be JSON-serialisable (no Map/Set/undefined). Types must not contain '-' or '=>'."
        ),
        "example": {
            "name": "countVowels",
            "desc": "Counts how many vowels (a, e, i, o, u, case-insensitive) appear in a string.",
            "inputs": [{"name": "text", "type": "string", "desc": "Text to scan"}],
            "output": {"name": "vowelCount", "type": "number", "desc": "Number of vowels found"},
            "signature": "function countVowels(text: string): number {",
            "body": "  let vowelCount: number = 0;\n  for (const ch of text.toLowerCase()) {\n    if ('aeiou'.includes(ch)) {\n      vowelCount += 1;\n    }\n  }\n  return vowelCount;\n}\n",
            "examples": [{"call": "countVowels(\"Hello World\")", "expected": "3"},
                         {"call": "countVowels(\"\")", "expected": "0"}],
        },
    },
    "c": {
        "max_task_bytes": 600,
        "comment": "//",
        "tag": "<blockide:c>\n",
        "expected_syntax": "a C scalar literal of the return type (e.g. 3, -1, 2.5, true, 'a')",
        "rules": (
            "- Write one plain C11 function `ReturnType name(params) {` (no static, no macros, no #include, no globals).\n"
            "- The return type must be a scalar: int, long, long long, unsigned, size_t, double, bool or char "
            "(never a pointer, array or struct) and output-array parameters are not allowed, so choose tasks whose "
            "answer is a single scalar.\n"
            "- Arrays are passed as `const int *arr, int n`; strings as `const char *s`. Example calls use literals, "
            "e.g. `sum_range((int[]){1, 2, 3}, 3)` or `count_char(\"banana\", 'a')`.\n"
            "- Available headers (already included): stdio, stdlib, string, math, stdbool, ctype, limits, stdint. "
            "No I/O, no printf, no malloc, no rand, no exit.\n"
            "- The body ends with the closing `}` on its own line. Indent with 4 spaces."
        ),
        "example": {
            "name": "count_vowels",
            "desc": "Counts how many vowels (a, e, i, o, u, case-insensitive) appear in a string.",
            "inputs": [{"name": "text", "type": "const char*", "desc": "Text to scan"}],
            "output": {"name": "vowel_count", "type": "int", "desc": "Number of vowels found"},
            "signature": "int count_vowels(const char *text) {",
            "body": ("    int vowel_count = 0;\n    for (int i = 0; text[i] != '\\0'; i++) {\n"
                     "        char ch = (char)tolower((unsigned char)text[i]);\n"
                     "        if (ch == 'a' || ch == 'e' || ch == 'i' || ch == 'o' || ch == 'u') {\n"
                     "            vowel_count += 1;\n        }\n    }\n    return vowel_count;\n}\n"),
            "examples": [{"call": "count_vowels(\"Hello World\")", "expected": "3"},
                         {"call": "count_vowels(\"\")", "expected": "0"}],
        },
    },
    "cpp": {
        "max_task_bytes": 600,
        "comment": "//",
        "tag": "<blockide:cpp>\n",
        "expected_syntax": ("a C++17 expression convertible to the return type, usually a literal or brace list "
                            "(e.g. 3, 2.5, true, \"abc\", {1, 2, 3}, {{\"a\", 1}})"),
        "rules": (
            "- Write one plain C++17 free function `ReturnType name(params) {` (no classes, no templates, no "
            "lambdas in the signature, no #include, no `using namespace`; always write the `std::` prefix).\n"
            "- Available headers (already included): string, vector, map, unordered_map, set, unordered_set, "
            "algorithm, numeric, cmath, cctype, utility, climits. No I/O, no rand, no threads, no exit.\n"
            "- Pass containers by const reference, e.g. `const std::vector<int>& nums`; example calls use literals "
            "such as `sum_evens({1, 2, 3, 4})` or `count_words(\"a b\")`.\n"
            "- Return values must support ==: int, long long, double, bool, char, std::string, std::vector, "
            "std::pair, std::map of those.\n"
            "- The body ends with the closing `}` on its own line. Indent with 4 spaces."
        ),
        "example": {
            "name": "count_vowels",
            "desc": "Counts how many vowels (a, e, i, o, u, case-insensitive) appear in a string.",
            "inputs": [{"name": "text", "type": "const std::string&", "desc": "Text to scan"}],
            "output": {"name": "vowel_count", "type": "int", "desc": "Number of vowels found"},
            "signature": "int count_vowels(const std::string& text) {",
            "body": ("    int vowel_count = 0;\n    for (char ch : text) {\n"
                     "        char low = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));\n"
                     "        if (std::string(\"aeiou\").find(low) != std::string::npos) {\n"
                     "            vowel_count += 1;\n        }\n    }\n    return vowel_count;\n}\n"),
            "examples": [{"call": "count_vowels(\"Hello World\")", "expected": "3"},
                         {"call": "count_vowels(\"\")", "expected": "0"}],
        },
    },
    "rust": {
        "max_task_bytes": 600,
        "comment": "//",
        "tag": "<blockide:rust>\n",
        "expected_syntax": ("a Rust expression comparable with == to the return value (e.g. 3, 2.5, true, \"abc\", "
                            "vec![1, 2], Some(4), (1, 2))"),
        "rules": (
            "- Write one plain Rust 2021 function `fn name(params) -> ReturnType {` (no pub, no generics, no "
            "lifetimes, no structs/traits, no unsafe, no macros except vec!/format!).\n"
            "- Only std may be used; `use std::collections::...;` lines go INSIDE the body. No I/O, no println!, "
            "no threads, no process, no time, no randomness.\n"
            "- Take slices and &str as inputs (e.g. `nums: &[i32]`, `s: &str`); example calls use literals such as "
            "`sum_evens(&[1, 2, 3, 4])` or `count_words(\"a b\")`.\n"
            "- Return owned values (i32, i64, usize, f64, bool, char, String, Vec<..>, Option<..>, tuples). End the "
            "body with an explicit `return <name>;` line (not a bare tail expression).\n"
            "- The body ends with the closing `}` on its own line. Indent with 4 spaces."
        ),
        "example": {
            "name": "count_vowels",
            "desc": "Counts how many vowels (a, e, i, o, u, case-insensitive) appear in a string.",
            "inputs": [{"name": "text", "type": "&str", "desc": "Text to scan"}],
            "output": {"name": "vowel_count", "type": "usize", "desc": "Number of vowels found"},
            "signature": "fn count_vowels(text: &str) -> usize {",
            "body": ("    let mut vowel_count: usize = 0;\n    for ch in text.to_lowercase().chars() {\n"
                     "        if \"aeiou\".contains(ch) {\n            vowel_count += 1;\n        }\n    }\n"
                     "    return vowel_count;\n}\n"),
            "examples": [{"call": "count_vowels(\"Hello World\")", "expected": "3"},
                         {"call": "count_vowels(\"\")", "expected": "0"}],
        },
    },
}


# @desc Renders the Agent-1 contract (comment spec + signature line) for one task in its language's comment syntax.
# @in task: dict - Generated task (desc, inputs, output, signature, examples; optional "api" lines of an invented library)
# @in lang: str - Language key of LANGS
# @out spec_text: str - Prompt text ending with the signature line and "\n"
# @example format_spec({"desc": "Add.", "inputs": [{"name": "a", "type": "int", "desc": "A"}], "output": {"name": "s", "type": "int", "desc": "Sum"}, "signature": "def add(a):", "examples": [{"call": "add(1)", "expected": "1"}]}, "python") => '# @desc Add.\n# @in a: int - A\n# @out s: int - Sum\n# @example add(1) => 1\ndef add(a):\n'
# @group Formatting | Contract
# @color green
def format_spec(task, lang):
    c = LANGS[lang]["comment"]
    lines = [f"{c} @api {line}" for line in task.get("api", [])]
    lines.append(f"{c} @desc {task['desc'].strip()}")
    lines += [f"{c} @in {i['name']}: {i['type']} - {i['desc']}" for i in task["inputs"]]
    o = task["output"]
    lines.append(f"{c} @out {o['name']}: {o['type']} - {o['desc']}")
    lines += [f"{c} @example {e['call']} => {e['expected']}" for e in task["examples"]]
    spec_text = "\n".join(lines) + "\n" + task["signature"].rstrip() + "\n"
    return spec_text


# @desc Static format checks shared by all languages (single-line fields, parser-safe types, size, named return).
# @in task: dict - Generated task
# @in lang: str - Language key
# @out reason: str - Empty when the task respects the contract format, else the rejection reason
# @example format_reason({"name": "f", "desc": "D.", "inputs": [], "output": {"name": "r", "type": "int", "desc": "R"}, "signature": "def f():", "body": "    r = 1\n    return r\n", "examples": [{"call": "f()", "expected": "1"}]}, "python") => ''
# @example format_reason({"name": "f", "desc": "D.", "inputs": [], "output": {"name": "r", "type": "int", "desc": "R"}, "signature": "def f():", "body": "    r = 1\n    return 1\n", "examples": [{"call": "f()", "expected": "1"}]}, "python") => 'unnamed return'
# @group Formatting | Contract
# @color green
def format_reason(task, lang):
    reason = ""
    one_line = [task["desc"], task["signature"], task["output"]["name"], task["output"]["type"], task["output"]["desc"]]
    one_line += [v for i in task["inputs"] for v in (i["name"], i["type"], i["desc"])]
    one_line += [v for e in task["examples"] for v in (e["call"], e["expected"])]
    types = [task["output"]["type"]] + [i["type"] for i in task["inputs"]]
    n_lines = 1 + task["body"].rstrip("\n").count("\n") + 1
    out = task["output"]["name"]
    returns = re.findall(r"^\s*return\b\s*(.*?)\s*;?\s*$", task["body"], re.M)
    if any("\n" in v for v in one_line):
        reason = "multi-line field"
    elif any("-" in t or "=>" in t for t in types):
        reason = "type breaks @in/@out parser"
    elif any("=>" in e["call"] for e in task["examples"]):
        reason = "'=>' inside example call"
    elif not 3 <= n_lines <= 25:
        reason = f"lines:{n_lines}"
    elif not task["examples"]:
        reason = "no examples"
    elif not returns or any(r != out for r in returns):
        reason = "unnamed return"
    elif not task["signature"].rstrip().endswith(":" if lang == "python" else "{"):
        reason = "bad signature line"
    elif lang != "python" and task["body"].rstrip().splitlines()[-1].strip() != "}":
        reason = "body must end with closing brace"
    elif "lib" in task and not task.get("api"):
        reason = "lib task without @api lines"
    elif "lib" in task and f"{task['lib']['name']}." not in task["body"]:
        reason = "lib task does not call its library"
    elif any("\n" in line for line in task.get("api", [])):
        reason = "multi-line field"
    return reason
