"""Scores generations of train_sft_colab.py --gen-only with the per-language verifiers.

  python score_multilang.py agent2_88M_multi.c.gens.jsonl agent2_88M_multi.rust.gens.jsonl ...
"""

import json
import re
import sys
from collections import Counter

from verify_multilang import verify_js
from verify_native import verify_native


# @entry
# @desc Prints pass@1 and pass@k per generations file, plus the most frequent first-attempt errors.
# @color amber
def main():
    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        lang, tasks = rows[0]["lang"], []
        for i, r in enumerate(rows):
            base = {"name": r["func_name"], "lang": lang, "signature": r["prompt"].rstrip("\n").splitlines()[-1],
                    "examples": r["examples"],
                    "output": {"type": re.search(r"@out \w+: (.*?) - ", r["prompt"]).group(1)}}
            if r.get("libs"):
                name, impl = next(iter(r["libs"].items()))
                base["lib"] = {"name": name, "impl": impl}
            tasks += [((i, j), {**base, "body": body}) for j, body in enumerate([r["reference"], *r["samples"]])]
        verify = verify_js if lang in ("javascript", "typescript") else verify_native
        res = verify(tasks, lang)
        n, k = len(rows), len(rows[0]["samples"])
        ref = sum(res[(i, 0)]["ok"] for i in range(n))
        first = sum(res[(i, 1)]["ok"] for i in range(n))
        any_k = sum(any(res[(i, j)]["ok"] for j in range(1, k + 1)) for i in range(n))
        print(f"{lang:<11} pass@1 {first / n:.1%} | pass@{k} {any_k / n:.1%} ({any_k}/{n}) | reference bodies {ref}/{n}")
        print("   ", Counter(res[(i, 1)]["msg"][:70] for i in range(n) if not res[(i, 1)]["ok"]).most_common(3))


if __name__ == "__main__":
    main()
