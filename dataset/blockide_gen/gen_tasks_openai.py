"""Generate verified BlockIDE leaf tasks (spec + body + @examples) per language with the OpenAI API.

  # small synchronous pilot (standard price, results in minutes)
  python gen_tasks_openai.py pilot --langs python,javascript,typescript --requests 3 --model gpt-6-luna
  # large asynchronous run through the Batch API (half price, finishes within 24 h)
  python gen_tasks_openai.py submit --lang python --requests 2500 --model gpt-6-luna
  python gen_tasks_openai.py collect            # downloads finished batches, verifies, appends tasks

Every request asks for TASKS_PER_REQUEST tasks on a seeded (topic, difficulty) pair. Each returned task is format-checked
and its @examples are executed by verify_multilang.py; only verified tasks are later used for SFT.
Outputs: out/tasks_<lang>.jsonl (one line per task with its verdict), out/raw_*.jsonl, out/batches.json.
Needs OPENAI_API_KEY in the environment.
"""

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from langs import LANGS, format_spec
from topics_v2 import SHAPES, TOPICS_V2, TWISTS, WEIGHTS_V2
from verify_multilang import verify_tasks

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
STATE = OUT / "batches.json"
TASKS_PER_REQUEST = 8
MAX_OUTPUT_TOKENS = 32000  # 2 of 9 pilot requests ran out of budget at 16000 (reasoning counts)

# USD per 1M tokens (input, output), copied from developers.openai.com/api/docs/pricing on 2026-12-11.
PRICES = {
    "standard": {"gpt-6-luna": (0.10, 0.50), "gpt-6.1-terra": (1.00, 5.00), "gpt-6.2-sol": (2.00, 10.00),
                 "gpt-5.4-nano": (0.20, 1.25), "gpt-5.4-mini": (0.75, 4.50), "gpt-4o-mini": (0.15, 0.60)},
    "batch": {"gpt-6-luna": (0.05, 0.25), "gpt-6.1-terra": (0.50, 2.50), "gpt-6.2-sol": (1.00, 5.00),
              "gpt-5.4-nano": (0.10, 0.625), "gpt-5.4-mini": (0.375, 2.25), "gpt-4o-mini": (0.075, 0.30)},
}

TOPICS = [
    "string cleaning and normalisation", "palindromes and anagrams", "word and character counting", "caesar and simple ciphers",
    "parsing key=value configuration text", "CSV line parsing", "URL and query-string handling", "email and username validation",
    "number formatting (thousands separators, padding)", "roman numerals", "base conversion (binary, hex)", "bit manipulation",
    "prime numbers and divisors", "gcd, lcm and fractions", "fibonacci-like sequences", "digit manipulation",
    "statistics (mean, median, mode, variance)", "percentages, discounts and taxes", "unit conversion", "temperature and time conversion",
    "date strings (leap years, day of week from y/m/d)", "list deduplication preserving order", "chunking and windowing lists",
    "flattening nested lists", "rotating and reversing arrays", "two-pointer array problems", "prefix sums and running totals",
    "sorting with custom keys", "binary search variants", "merging sorted lists", "matrix transpose and rotation",
    "matrix arithmetic", "grid neighbours and flood fill", "dictionary/map grouping and counting", "inverting and merging maps",
    "frequency tables and top-k", "stack-based bracket matching", "queue and sliding-window maximum", "simple run-length encoding",
    "dynamic programming (coin change, climbing stairs)", "longest common prefix/subsequence", "edit distance", "interval merging",
    "inventory and shopping cart totals", "bank account balance rules", "grading and scoring rules", "game score calculation",
    "geometry (areas, distances, points)", "vector math", "robot movement on a grid", "traffic light / state machine step",
    "sensor reading smoothing and thresholds", "PID-style clamp and scale helpers", "pagination helpers", "text wrapping and alignment",
    "camelCase / snake_case conversion", "template string filling", "simple tokenizer for arithmetic", "evaluating postfix expressions",
    "checksum and parity computation", "byte and hex encoding helpers", "graph adjacency and degree counting", "BFS shortest path on small graphs",
]
DIFFICULTIES = {
    "easy": "very small leaf: 2-5 body lines, one loop or one condition",
    "medium": "small leaf: 4-9 body lines, a loop plus conditions or a helper data structure",
    "hard": "upper-size leaf: 7-13 body lines, a small algorithm (still one function, no helpers)",
}

TASK_SCHEMA = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "desc": {"type": "string"},
                    "inputs": {"type": "array", "items": {
                        "type": "object", "properties": {"name": {"type": "string"}, "type": {"type": "string"}, "desc": {"type": "string"}},
                        "required": ["name", "type", "desc"], "additionalProperties": False}},
                    "output": {"type": "object", "properties": {"name": {"type": "string"}, "type": {"type": "string"}, "desc": {"type": "string"}},
                               "required": ["name", "type", "desc"], "additionalProperties": False},
                    "signature": {"type": "string"},
                    "body": {"type": "string"},
                    "examples": {"type": "array", "items": {
                        "type": "object", "properties": {"call": {"type": "string"}, "expected": {"type": "string"}},
                        "required": ["call", "expected"], "additionalProperties": False}},
                },
                "required": ["name", "desc", "inputs", "output", "signature", "body", "examples"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["tasks"],
    "additionalProperties": False,
}


LIB_SCHEMA = {
    "type": "object",
    "properties": {
        "library": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "functions": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"signature": {"type": "string"}, "returns": {"type": "string"}, "desc": {"type": "string"}},
                    "required": ["signature", "returns", "desc"], "additionalProperties": False}},
                "impl": {"type": "string"},
            },
            "required": ["name", "functions", "impl"],
            "additionalProperties": False,
        },
        "tasks": {"type": "array", "items": {
            **TASK_SCHEMA["properties"]["tasks"]["items"],
            "properties": {**TASK_SCHEMA["properties"]["tasks"]["items"]["properties"],
                           "uses": {"type": "array", "items": {"type": "string"}}},
            "required": TASK_SCHEMA["properties"]["tasks"]["items"]["required"] + ["uses"]}},
    },
    "required": ["library", "tasks"],
    "additionalProperties": False,
}
LIB_IMPL_RULES = {
    "python": "`impl` is plain Python: module-level `def` functions (plus allowed stdlib imports), no classes, no globals.",
    "javascript": "`impl` is one JavaScript statement `const <name> = { fnA(a, b) { ... }, fnB(x) { ... } };` (no require).",
    "typescript": "`impl` is one TypeScript statement `const <name> = { fnA(a: number, b: number): number { ... } };`.",
}


# @desc Builds the system instructions for one language: the BlockIDE contract, language rules and a worked example.
# @in lang: str - Language key of LANGS
# @out instructions: str - System prompt text
# @group Generation | Prompting
# @color purple
def build_instructions(lang):
    cfg = LANGS[lang]
    ex = cfg["example"]
    instructions = (
        "You write training data for a tiny code model that implements ONE leaf function from a BlockIDE contract.\n"
        "A BlockIDE contract is a comment block above a function signature:\n"
        "  @desc  ONE short sentence (at most 100 characters) saying what the function returns\n"
        "  @in    one line per parameter: name, type, description of at most 5 words\n"
        "  @out   the NAMED return variable: name, type, description of at most 5 words\n"
        "  @example  call => expected   (exactly 2 rows with small literal arguments; one is an edge case such as "
        "empty input or zero)\n\n"
        f"SIZE LIMIT: the rendered contract plus body must stay under {LANGS[lang]['max_task_bytes']} bytes. "
        "The tiny model has a small context window, so prefer short names, short inputs and compact bodies; "
        "if a task does not fit, make it simpler.\n"
        f"Language: {lang}\n"
        f"{cfg['rules']}\n"
        "- The body must assign the result to the exact @out variable name and every return statement must be "
        "`return <that name>` (no other returned expression).\n"
        "- The function must be pure and deterministic; the @desc must contain everything needed to implement it.\n"
        "- `signature` is only the first line of the function. `body` is every following line (with its indentation), "
        "ending with a newline.\n"
        f"- Each example `call` is a single-line call with literal arguments; `expected` is {cfg['expected_syntax']}. "
        "Compute expected values carefully: they are checked by running your body.\n"
        "- All fields are single-line except `body`. Types must not contain '-' or '=>'.\n"
        "- Make the tasks in one response clearly different from each other (different names, logic and data); "
        "avoid one-line wrappers around a single built-in call.\n\n"
        f"Worked example (one task):\n{json.dumps(ex, indent=1)}\n\n"
        "which renders as this contract + implementation:\n"
        f"{format_spec(ex, lang)}{ex['body']}"
    )
    return instructions


# @desc Instructions for "lib" requests: invent a fictional library, then leaf tasks that must call it (API-in-context skill).
# @in lang: str - Language key with an entry in LIB_IMPL_RULES
# @out instructions: str - System prompt text
# @group Generation | Prompting
# @color purple
def build_lib_instructions(lang):
    instructions = build_instructions(lang) + (
        "\n\nSPECIAL MODE - invented library. First INVENT a small, plausible but FICTIONAL library for the topic: "
        "its `name` is a made-up lowercase word that is not a real package (e.g. 'tallyx', 'geomo', 'quillkit'); it has "
        "3 to 5 pure, deterministic functions. For each function give `signature` like `dist(a, b)` (no types, no "
        "library prefix), `returns` (a short type) and `desc` (at most 8 words, enough to use it correctly). "
        f"{LIB_IMPL_RULES[lang]} Keep `impl` under 40 lines.\n"
        "Then write the tasks. Every task must solve its problem by CALLING one or two library functions as "
        "`<name>.<function>(...)`; the library is already imported under its name, so never import or re-implement "
        "it. `uses` lists the function names the task calls. The task's @desc describes the task's own result, "
        "not the library. Examples must be computed with the real library behaviour. The SIZE LIMIT includes the "
        "@api lines of the used functions, so keep task bodies short (at most 8 lines). Every task still needs exactly "
        "2 examples, and in brace languages the body still ends with the function's closing `}` line.\n"
    )
    return instructions


# @desc Chooses a reproducible (topic, difficulty) pair for request i of a run.
# @in lang: str - Language key
# @in run_tag: str - Run identifier mixed into the seed
# @in i: int - Request index
# @in seeds: str - "v1" (63 topics) or "v2" (wide topic list + input shapes + requirement twists)
# @out pick: tuple - (topic, difficulty_key); v2 topics carry their shapes and twists as text
# @group Generation | Prompting
# @color purple
def pick_seed(lang, run_tag, i, seeds="v1"):
    rng = random.Random(f"{lang}|{run_tag}|{i}")
    if seeds == "v2":
        topic = (f"{rng.choice(TOPICS_V2)}.\nUse these input shapes across the tasks: {'; '.join(rng.sample(SHAPES, 3))}.\n"
                 f"Each task should include one of these requirements where it fits naturally, turned into a concrete rule "
                 f"of that task: {'; '.join(rng.sample(TWISTS, 4))}.\n@desc states the concrete rule in plain words (which value, "
                 "which limit, which tie rule) and never quotes the requirement text. A reader who sees only @desc and the examples "
                 "must be able to write the body.\nAvoid textbook exercises (reverse a string, factorial, plain sums); "
                 "use specific function names. The examples must show the special requirement")
        pick = (topic, rng.choices(list(WEIGHTS_V2), weights=list(WEIGHTS_V2.values()))[0])
    else:
        pick = (rng.choice(TOPICS), rng.choice(list(DIFFICULTIES)))
    return pick


# @desc Builds the Responses API request body for one generation request (structured JSON output).
# @in lang: str - Language key
# @in topic: str - Topic seed
# @in difficulty: str - Difficulty key
# @in model: str - OpenAI model id
# @in effort: str - Reasoning effort ("omit" to leave the parameter out)
# @in kind: str - "leaf" (plain leaf tasks) or "lib" (tasks that call an invented library)
# @out body: dict - Keyword arguments for client.responses.create / batch line body
# @group Generation | Requests
# @color blue
def build_request(lang, topic, difficulty, model, effort, kind="leaf"):
    body = {
        "model": model,
        "instructions": build_lib_instructions(lang) if kind == "lib" else build_instructions(lang),
        "input": (f"Generate exactly {TASKS_PER_REQUEST} {lang} leaf tasks about: {topic}.\n"
                  f"Difficulty: {difficulty} ({DIFFICULTIES[difficulty]})."),
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "text": {"format": {"type": "json_schema", "name": "blockide_tasks",
                            "schema": LIB_SCHEMA if kind == "lib" else TASK_SCHEMA, "strict": True}},
    }
    if effort != "omit":
        body["reasoning"] = {"effort": effort}
    return body


# @desc Extracts the JSON text and token usage from a Responses API body (dict form, as in batch output files).
# @in resp: dict - Response JSON
# @out parsed: tuple - (tasks list or None, input_tokens, output_tokens, error string)
# @example parse_response_body({"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "{\"tasks\": []}"}]}], "usage": {"input_tokens": 5, "output_tokens": 7}}) => ([], 5, 7, '')
# @group Generation | Parsing
# @color teal
def parse_response_body(resp):
    usage = resp.get("usage") or {}
    tin, tout = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    texts = [c.get("text", "") for item in resp.get("output", []) if item.get("type") == "message"
             for c in item.get("content", []) if c.get("type") == "output_text"]
    tasks, err = None, ""
    if resp.get("status") != "completed":
        err = f"status {resp.get('status')}: {resp.get('incomplete_details')}"
    else:
        try:
            data = json.loads("".join(texts))
            tasks = data["tasks"]
            for t in tasks:  # repair the common "forgot the function's closing brace" slip; tasks are re-verified anyway
                body = t.get("body", "")
                unclosed = 1 + body.count("{") - body.count("}")  # the signature line opens one brace
                if t.get("signature", "").rstrip().endswith("{") and unclosed == 1:
                    t["body"] = body.rstrip("\n") + "\n}\n"
            lib = data.get("library")
            if lib:
                fns = {f["signature"].split("(")[0].strip(): f for f in lib["functions"]}
                for t in tasks:
                    used = [fns[u] for u in t.pop("uses", []) if u in fns]
                    t["lib"] = {"name": lib["name"], "impl": lib["impl"]}
                    t["api"] = [f"{lib['name']}.{f['signature']} -> {f['returns']} - {f['desc']}" for f in used]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            err = f"bad JSON: {exc}"
    parsed = (tasks, tin, tout, err)
    return parsed


# @desc Verifies generated tasks, appends them (with verdicts) to out/tasks_<lang>.jsonl and returns summary stats.
# @in records: list - Dicts {"lang", "model", "topic", "difficulty", "request", "task"}
# @out stats: dict - Per-language counts of tasks, verified, and top rejection reasons
# @group Generation | Verification
# @color green
def verify_and_store(records):
    keyed = [(i, {**r["task"], "lang": r["lang"]}) for i, r in enumerate(records)]
    verdicts = verify_tasks(keyed)
    stats = {}
    OUT.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(records):
        v = verdicts[i]
        s = stats.setdefault(r["lang"], {"tasks": 0, "verified": 0, "reasons": {}})
        s["tasks"] += 1
        s["verified"] += int(v["ok"])
        if not v["ok"]:
            key = f"{v['stage']}: {v['msg'].split(':')[0][:50]}"
            s["reasons"][key] = s["reasons"].get(key, 0) + 1
        suffix = "_lib" if "lib" in r["task"] else ""
        with open(OUT / f"tasks_{r['lang']}{suffix}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**r, "verified": v["ok"], "verify_msg": v["msg"], "verify_stage": v["stage"]},
                               ensure_ascii=False) + "\n")
    return stats


# @desc Estimates USD cost from token counts with the PRICES table (None when the model is not listed).
# @in model: str - Model id
# @in tier: str - "standard" or "batch"
# @in tin: int - Input tokens
# @in tout: int - Output tokens (reasoning included)
# @out usd: float - Estimated cost in USD, or None
# @example estimate_cost("gpt-6-luna", "batch", 1000000, 1000000) => 0.3
# @group Generation | Cost
# @color amber
def estimate_cost(model, tier, tin, tout):
    price = PRICES[tier].get(model)
    usd = None if price is None else round(tin / 1e6 * price[0] + tout / 1e6 * price[1], 6)
    return usd


# @desc Calls the Responses API once and returns (request meta, parsed tuple); errors are captured, never raised.
# @in client: OpenAI - API client
# @in meta: dict - {"lang", "topic", "difficulty", "request", "body"}
# @out result: tuple - (meta, (tasks, input_tokens, output_tokens, error))
# @group Generation | Requests
# @color blue
def call_once(client, meta):
    try:
        resp = client.responses.create(**meta["body"])
        result = (meta, parse_response_body(resp.model_dump()))
    except Exception as exc:  # noqa: BLE001 - report API errors per request
        result = (meta, (None, 0, 0, f"{type(exc).__name__}: {str(exc)[:300]}"))
    return result


# @desc Synchronous pilot: sends a few requests per language, verifies the tasks, prints pass rates, cost and samples.
# @in args: Namespace - langs, requests, model, effort, workers, run_tag
# @out summary: dict - Stats plus token and cost totals
# @group Generation | Modes
# @color slate
def run_pilot(args):
    client = OpenAI()
    metas = []
    for lang in args.langs.split(","):
        for i in range(args.requests):
            topic, diff = pick_seed(lang, args.run_tag, i, args.seeds)
            metas.append({"lang": lang, "topic": topic, "difficulty": diff, "request": f"{args.run_tag}-{lang}-{i}",
                          "body": build_request(lang, topic, diff, args.model, args.effort, args.kind)})
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda m: call_once(client, m), metas))
    records, tin, tout, errors = [], 0, 0, []
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"raw_pilot_{args.run_tag}.jsonl", "w", encoding="utf-8") as f:
        for meta, (tasks, a, b, err) in results:
            tin, tout = tin + a, tout + b
            f.write(json.dumps({"request": meta["request"], "error": err, "tasks": tasks}, ensure_ascii=False) + "\n")
            if err:
                errors.append(f"{meta['request']}: {err}")
            for t in tasks or []:
                records.append({"lang": meta["lang"], "model": args.model, "topic": meta["topic"],
                                "difficulty": meta["difficulty"], "request": meta["request"], "task": t})
    print(f"[pilot] {len(metas)} requests in {time.time() - t0:.0f}s | {len(records)} tasks | errors: {len(errors)}")
    for e in errors[:5]:
        print("   ", e)
    stats = verify_and_store(records) if records else {}
    cost = estimate_cost(args.model, "standard", tin, tout)
    summary = {"stats": stats, "input_tokens": tin, "output_tokens": tout, "usd_standard": cost,
               "usd_per_verified_task": (round(cost / max(1, sum(s["verified"] for s in stats.values())), 6)
                                         if cost is not None else None)}
    print(json.dumps(summary, indent=1))
    for lang in {r["lang"] for r in records}:
        good = [r for r in records if r["lang"] == lang]
        if good:
            t = good[0]["task"]
            print(f"\n--- sample {lang} ({good[0]['topic']}) ---\n{format_spec(t, lang)}{t['body']}")
    return summary


# @desc Writes a Batch API input file for one language, uploads it and creates the batch; records it in out/batches.json.
# @in args: Namespace - lang, requests, model, effort, run_tag
# @out batch_id: str - Created batch id
# @group Generation | Modes
# @color slate
def run_submit(args):
    client = OpenAI()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"batch_in_{args.lang}_{args.run_tag}.jsonl"
    meta = {}
    with open(path, "w", encoding="utf-8") as f:
        for i in range(args.requests):
            topic, diff = pick_seed(args.lang, args.run_tag, i, args.seeds)
            cid = f"{args.run_tag}-{args.lang}-{i}"
            meta[cid] = {"topic": topic, "difficulty": diff}
            f.write(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/responses",
                                "body": build_request(args.lang, topic, diff, args.model, args.effort, args.kind)}) + "\n")
    uploaded = client.files.create(file=open(path, "rb"), purpose="batch")
    batch = client.batches.create(input_file_id=uploaded.id, endpoint="/v1/responses", completion_window="24h")
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    state[batch.id] = {"lang": args.lang, "model": args.model, "requests": args.requests, "run_tag": args.run_tag,
                       "meta": meta, "collected": False}
    STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")
    batch_id = batch.id
    print(f"[submit] {args.requests} requests ({args.lang}, {args.model}) -> batch {batch_id} ({batch.status})")
    return batch_id


# @desc Polls every uncollected batch; downloads finished outputs, verifies their tasks and appends them to the task files.
# @in args: Namespace - (unused, kept for CLI symmetry)
# @out n_collected: int - Number of batches collected in this call
# @group Generation | Modes
# @color slate
def run_collect(args):
    client = OpenAI()
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    n_collected = 0
    for bid, info in state.items():
        if info["collected"]:
            continue
        batch = client.batches.retrieve(bid)
        print(f"[collect] {bid} {info['lang']}: {batch.status} {batch.request_counts}")
        if batch.status in ("cancelled", "failed", "expired") and not batch.output_file_id:
            info["collected"] = True  # nothing to download
            continue
        if batch.status not in ("completed", "expired", "cancelled") or not batch.output_file_id:
            continue
        lines = client.files.content(batch.output_file_id).text.splitlines()
        (OUT / f"raw_batch_{bid}.jsonl").write_text("\n".join(lines), encoding="utf-8")
        records, tin, tout = [], 0, 0
        for line in lines:
            row = json.loads(line)
            body = ((row.get("response") or {}).get("body")) or {}
            tasks, a, b, err = parse_response_body(body)
            tin, tout = tin + a, tout + b
            m = info["meta"].get(row["custom_id"], {})
            for t in tasks or []:
                records.append({"lang": info["lang"], "model": info["model"], "topic": m.get("topic"),
                                "difficulty": m.get("difficulty"), "request": row["custom_id"], "task": t})
        stats = verify_and_store(records) if records else {}
        info.update(collected=True, input_tokens=tin, output_tokens=tout,
                    usd_batch=estimate_cost(info["model"], "batch", tin, tout), stats=stats)
        n_collected += 1
        print(json.dumps({k: info[k] for k in ("input_tokens", "output_tokens", "usd_batch", "stats")}, indent=1))
    STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")
    return n_collected


# @desc CLI entry: pilot / submit / collect.
# @entry
# @group Generation | Entry
# @color slate
def main():
    ap = argparse.ArgumentParser(description="Generate BlockIDE leaf tasks with the OpenAI API")
    ap.add_argument("mode", choices=["pilot", "submit", "collect"])
    ap.add_argument("--langs", default="python,javascript,typescript", help="pilot: comma-separated languages")
    ap.add_argument("--lang", default="python", help="submit: one language")
    ap.add_argument("--requests", type=int, default=3, help=f"requests per language ({TASKS_PER_REQUEST} tasks each)")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--effort", default="low", help="reasoning effort, or 'omit' for models without reasoning")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--kind", choices=["leaf", "lib"], default="leaf", help="lib = tasks calling an invented library")
    ap.add_argument("--seeds", choices=["v1", "v2"], default="v1", help="v2 = wide topics, input shapes and twists")
    ap.add_argument("--run-tag", default=time.strftime("%Y%m%d-%H%M%S"))
    args = ap.parse_args()
    unknown = [lang for lang in (args.langs.split(",") + [args.lang]) if lang not in LANGS]
    if unknown:
        sys.exit(f"unsupported language(s): {unknown}; available: {sorted(LANGS)}")
    {"pilot": run_pilot, "submit": run_submit, "collect": run_collect}[args.mode](args)


if __name__ == "__main__":
    main()
