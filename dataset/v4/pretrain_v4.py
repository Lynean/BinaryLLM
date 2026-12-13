"""Long-window pre-training of BitLLM on code, with a time budget so configs can be compared at equal GPU cost.

    !python -u pretrain_v4.py --config 27M --minutes 60 --data corpus_v4
The learning rate follows elapsed time, so every config finishes its full schedule inside the same budget.
Rerunning the same command after a disconnect resumes from the last checkpoint.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from bench_throughput import CONFIGS, DEVICE, import_bitllm_class

VAL_BLOCKS = 96  # per language, identical for every config


# @desc Learning-rate multiplier: linear warm-up over the first 3% of the budget, then cosine decay to 5%.
# @in progress: float - Fraction of the time budget used
# @out factor: float - Multiplier
# @example round(lr_at(0.03), 3) => 1.0
# @example round(lr_at(1.0), 3) => 0.05
# @group Training
# @color amber
def lr_at(progress):
    if progress < 0.03:
        factor = max(0.01, progress / 0.03)
    else:
        factor = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (progress - 0.03) / 0.97)))
    return factor


# @desc Cuts every language file of a split into fixed windows.
# @in data: Path - Corpus folder
# @in split: str - "train" or "val"
# @in block: int - Window in bytes
# @out blocks: dict - Language to uint8 array (n, block)
# @group Data
# @color teal
def load_blocks(data, split, block):
    blocks = {}
    for path in sorted(data.glob(f"{split}_*.bin")):
        raw = np.fromfile(path, dtype=np.uint8)
        if len(raw) >= block:
            blocks[path.stem.split("_", 1)[1]] = raw[: len(raw) // block * block].reshape(-1, block)
    return blocks


# @desc Moves byte windows to the device and expands them to bits.
# @in rows: ndarray - uint8 (B, block)
# @out bits: Tensor - long (B, block * 8)
# @group Data
# @color teal
def to_bits(rows):
    x = torch.from_numpy(np.ascontiguousarray(rows)).to(DEVICE, non_blocking=True)
    shifts = torch.arange(7, -1, -1, device=DEVICE, dtype=torch.uint8)
    bits = ((x.unsqueeze(-1) >> shifts) & 1).flatten(1).long()
    return bits


@torch.no_grad()
# @desc Held-out loss per language in bits per byte on the same fixed windows for every config.
# @in model: BitLLM - Uncompiled model
# @in val: dict - Language to windows
# @in amp: dtype - Autocast type
# @out scores: dict - Language to bits/byte, plus "mean" over programming languages (markdown excluded)
# @group Evaluation
# @color green
def evaluate(model, val, amp):
    model.eval()
    scores = {}
    for lang, rows in val.items():
        rows = rows[np.linspace(0, len(rows) - 1, min(VAL_BLOCKS, len(rows))).astype(int)]  # spread over many files
        losses = []
        for i in range(0, len(rows), 8):
            with torch.autocast("cuda", dtype=amp, enabled=DEVICE == "cuda"):
                losses += [model(to_bits(rows[i : i + 8]), return_loss=True)[1].item()] * len(rows[i : i + 8])
        scores[lang] = round(float(np.mean(losses)) * 8 / math.log(2), 4)
    scores["mean"] = round(float(np.mean([v for k, v in scores.items() if k != "markdown"])), 4)
    model.train()
    return scores


# @desc Writes a checkpoint atomically so a disconnect cannot leave a broken file.
# @in path: Path - Destination
# @in state: dict - Checkpoint content
# @group Training
# @color amber
def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


# @entry
# @desc Trains one config for a fixed number of minutes and appends every evaluation to <out>/<name>.log.jsonl.
# @color red
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS), required=True)
    ap.add_argument("--data", default="corpus_v4")
    ap.add_argument("--out", default="runs_v4")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--block-bytes", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eval-minutes", type=float, default=5)
    ap.add_argument("--save-minutes", type=float, default=20, help="Checkpoints are about 12 bytes per parameter")
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    out, kw = Path(args.out), CONFIGS[args.config]
    out.mkdir(parents=True, exist_ok=True)
    ckpt, log = out / f"{args.config}_{args.minutes:g}min.pt", out / f"{args.config}_{args.minutes:g}min.log.jsonl"
    train, val = load_blocks(Path(args.data), "train", args.block_bytes), load_blocks(Path(args.data), "val", args.block_bytes)
    if not train or not val:
        raise SystemExit(f"no corpus in {args.data}; run collect_code.py first")
    owners = np.concatenate([np.stack([np.full(len(b), i), np.arange(len(b))], 1) for i, b in enumerate(train.values())])
    arrays = list(train.values())
    print(f"{args.config} | {len(owners) * args.block_bytes / 1e6:,.0f} MB train | val blocks { {l: min(VAL_BLOCKS, len(b)) for l, b in val.items()} }")

    # @cell Build model, optimizer (weight decay on matrices only) and resume if a checkpoint exists
    model = import_bitllm_class()(max_patches=args.block_bytes * 8 // kw["patch_size"], dropout=0.0, **kw).to(DEVICE)
    params = list(model.parameters())
    opt = torch.optim.AdamW([{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
                             {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=DEVICE == "cuda")
    step, seen, elapsed = 0, 0, 0.0
    if ckpt.exists():
        state = torch.load(ckpt, map_location=DEVICE)
        if (state["args"]["block_bytes"], state["args"]["batch"], state["args"]["accum"]) != (args.block_bytes, args.batch, args.accum):
            raise SystemExit(f"{ckpt} was made with other settings; use another --out")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step, seen, elapsed = state["step"], state["seen"], state["elapsed"]
        print(f"Resumed at step {step}, {elapsed / 60:.1f} min")
    amp = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda" and amp == torch.float16)
    net = torch.compile(model) if args.compile else model

    # @cell Time-budgeted training; evaluation, saving and the first compiled step do not consume the budget
    budget, next_eval, epoch, order = args.minutes * 60, elapsed + args.eval_minutes * 60, -1, None
    per_step, first, next_save = args.batch * args.accum, True, elapsed + args.save_minutes * 60
    if per_step > len(owners):
        raise SystemExit("corpus smaller than one optimizer step")
    steps_per_epoch = len(owners) // per_step
    model.train()
    while elapsed < budget:
        t0 = time.time()
        if step // steps_per_epoch != epoch:
            epoch = step // steps_per_epoch
            order = np.random.default_rng(epoch).permutation(len(owners))
        at = step % steps_per_epoch * per_step
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_at(elapsed / budget)
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=DEVICE)
        for m in range(args.accum):
            picks = owners[order[at + m * args.batch : at + (m + 1) * args.batch]]
            bits = to_bits(np.stack([arrays[i][j] for i, j in picks]))
            with torch.autocast("cuda", dtype=amp, enabled=DEVICE == "cuda"):
                loss = net(bits, return_loss=True)[1] / args.accum
            scaler.scale(loss).backward()
            total += loss.detach()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        loss_value = total.item()
        step, seen = step + 1, seen + per_step * args.block_bytes
        if not math.isfinite(loss_value):
            raise SystemExit(f"loss became {loss_value} at step {step}; rerun with a lower --lr and another --out")
        elapsed += 0.0 if first else time.time() - t0
        first = False
        # @if evaluation is due or the budget is used up
        if elapsed >= next_eval or elapsed >= budget:
            next_eval = elapsed + args.eval_minutes * 60
            scores = evaluate(model, val, amp)
            row = {"config": args.config, "min": round(elapsed / 60, 1), "step": step, "mb": round(seen / 1e6, 1),
                   "train": round(loss_value * 8 / math.log(2), 4), "val": scores}
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{row['min']:6.1f} min | step {step} | {row['mb']:,.0f} MB | train {row['train']:.3f} | val {scores['mean']:.3f} bits/byte {scores}")
        # @if a checkpoint is due or the budget is used up
        if elapsed >= next_save or elapsed >= budget:
            next_save = elapsed + args.save_minutes * 60
            save(ckpt, {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "seen": seen, "elapsed": elapsed,
                        "kw": kw, "args": vars(args)})
    print(f"Finished {args.config} -> {ckpt}")


if __name__ == "__main__":
    main()
