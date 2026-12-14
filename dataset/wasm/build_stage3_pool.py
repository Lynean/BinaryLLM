"""Build Stage 3 Self-Play prompt pool (strictly from train split + fresh Bit Gym).

Outputs:
    dataset/wasm/stage3_selfplay/selfplay_pool.jsonl
    (Each row has func_name, prompt, examples, ref_wasm_hex, ref_body_len, wasm_hex="00")

Usage:
    python dataset/wasm/build_stage3_pool.py
"""

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_body_only_wasm import extract_wasm_body, wrap_wasm_body

OUT_DIR = HERE / "stage3_selfplay"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--count", type=int, default=1500)
    ap.add_argument("--out-name", type=str, default="selfplay_pool.jsonl")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)

    # Sample diverse single-function non-Data tasks strictly from wasm_train.jsonl
    train_rows = [json.loads(l) for l in (HERE / "out" / "wasm_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pool = []
    for r in train_rows:
        body = extract_wasm_body(bytes.fromhex(r["wasm_hex"]))
        if body is None or len(body) > 260:
            continue
        sig = r["prompt"].rstrip("\n").splitlines()[-1]
        wrapped = wrap_wasm_body(sig, r["func_name"], body)
        pool.append({
            "func_name": r["func_name"],
            "prompt": r["prompt"],
            "examples": r["examples"],
            "ref_wasm_hex": wrapped.hex(),
            "ref_body_len": len(body),
            "source": "stage0_train",
            "wasm_hex": "00",  # tells train_sft_colab.py --gen-only to use length_prefixed=True
        })

    rng.shuffle(pool)
    selected = pool[args.offset : args.offset + args.count]

    out_path = OUT_DIR / args.out_name
    with out_path.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Built Stage 3 Self-Play pool [{args.offset}:{args.offset+len(selected)}]: {len(selected)} train tasks -> {out_path}")
    print(f"Median ref opcode body length: {sorted(r['ref_body_len'] for r in selected)[len(selected)//2]} B")


if __name__ == "__main__":
    main()
