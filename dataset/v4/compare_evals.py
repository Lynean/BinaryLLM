"""Summarises saved *.eval.jsonl files, separating specs whose solution also appears in the training data.

    !python compare_evals.py bitllm_agent2_sft agent2_py_A agent2_py_B agent2_88M
Needs eval_flags.json (from build_eval_flags.py) in the same folder; it also writes evals_for_review.zip.
"""

import ast
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETS = {"": "272 Phase-1", ".gen": "300 GPT", ".lib": "200 library", ".new": "NEW unseen topics", ".oci": "OpenCode unseen tasks"}


# @desc Counts records solved by the first attempt and within five attempts.
# @in rows: list - Evaluation records with first_pass_attempt
# @out cell: str - "pass@1 / pass@5" percentages with the solved count
# @example summarise([{"first_pass_attempt": 0}, {"first_pass_attempt": None}]) => '50.0% / 50.0% (1/2)'
# @group Report
# @color green
def summarise(rows):
    hits = [r["first_pass_attempt"] for r in rows if r["first_pass_attempt"] is not None]
    first, five, n = sum(h == 0 for h in hits), sum(h < 5 for h in hits), max(1, len(rows))
    cell = f"{first / n:.1%} / {five / n:.1%} ({five}/{len(rows)})"
    return cell


# @desc Tells whether a prompt plus its generated body is valid Python.
# @in row: dict - Evaluation record
# @out valid: bool - True when it parses
# @group Report
# @color green
def parses(row):
    try:
        ast.parse(row["prompt"] + row["generated"])
        valid = True
    except (SyntaxError, ValueError):
        valid = False
    return valid


# @entry
# @desc Prints pass@1 / pass@5 for all specs, clean specs and duplicated specs, then zips the raw generations.
# @color amber
def main():
    flags = json.loads((HERE / "eval_flags.json").read_text(encoding="utf-8"))
    found = []
    for suffix, title in SETS.items():
        print(f"\n== {title}: pass@1 / pass@5 ==")
        print(f"{'model':<20}{'all':>26}{'CLEAN':>26}{'solution in train':>26}")
        for name in sys.argv[1:]:
            path = HERE / f"{name}{suffix}.eval.jsonl"
            if not path.exists():
                print(f"{name:<20}{'-':>26}")
                continue
            found.append(path)
            rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
            missing = sum(r["prompt"] not in flags for r in rows)
            if missing:
                print(f"{name}: {missing} prompts are not in eval_flags.json, skipped")
                continue
            clean = [r for r in rows if not flags[r["prompt"]]["dup"]]
            dup = [r for r in rows if flags[r["prompt"]]["dup"]]
            print(f"{name:<20}{summarise(rows):>26}{summarise(clean):>26}{summarise(dup):>26}")
            levels = Counter(flags[r["prompt"]]["difficulty"] for r in clean)
            for level in [x for x in ("easy", "medium", "hard", "generic", "algorithmic") if x in levels]:
                print(f"{'  clean, ' + level:<46}{summarise([r for r in clean if flags[r['prompt']]['difficulty'] == level]):>26}")
            print(f"{'  clean, first try valid syntax':<46}{sum(map(parses, clean)):>20}/{len(clean)}")
    with zipfile.ZipFile(HERE / "evals_for_review.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in found:
            z.write(path, path.name)
    print(f"\nWrote evals_for_review.zip ({len(found)} files)")


if __name__ == "__main__":
    main()
