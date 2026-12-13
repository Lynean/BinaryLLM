"""Training-speed benchmark: how many hours / Colab credits does one full pre-training run cost per model size?

Needs only train_colab_v3.py next to this file (random bytes are used: speed does not depend on the data).
    !python bench_throughput.py --credits-per-hour 2.0      # put the rate Colab shows for the current GPU
It measures SPEED only. It says nothing about which config learns best.
"""

import argparse
import gc
import importlib.util
import json
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LOCAL_BATCH = 32768  # local decoder batch = micro_batch * patches; some CUDA attention kernels fail from 65536
# d_local must be divisible by 6 (BitLLM hardcodes 6 local heads)
CONFIGS = {
    "27M": dict(patch_size=16, d_global=512, d_local=192, n_global_layers=8, n_local_layers=2, n_heads=8),
    "52M": dict(patch_size=16, d_global=640, d_local=192, n_global_layers=10, n_local_layers=2, n_heads=10),
    "88M": dict(patch_size=16, d_global=768, d_local=192, n_global_layers=12, n_local_layers=2, n_heads=12),
    "88M-patch4B": dict(patch_size=32, d_global=768, d_local=192, n_global_layers=12, n_local_layers=2, n_heads=12),
}


# @desc Imports BitLLM from train_colab_v3.py next to this file or in dataset/v3.
# @out bitllm_cls: type - BitLLM class
# @group Setup
# @color purple
def import_bitllm_class():
    path = next((p for p in (HERE / "train_colab_v3.py", HERE.parent / "v3" / "train_colab_v3.py") if p.exists()), None)
    if path is None:
        raise FileNotFoundError("copy train_colab_v3.py next to bench_throughput.py")
    spec = importlib.util.spec_from_file_location("train_colab_v3", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    bitllm_cls = mod.BitLLM
    return bitllm_cls


# @desc Converts measured speed into hours and credits for one full training run.
# @in bytes_per_s: float - Training throughput
# @in corpus_gb: float - Corpus size in GB (1e9 bytes)
# @in epochs: float - Passes over the corpus
# @in credits_per_hour: float - Colab rate of this GPU (0 = unknown)
# @out cost: dict - hours and credits (None when the rate is unknown)
# @example run_cost(1000000, 3.6, 1, 2.0) => {'hours': 1.0, 'credits': 2.0}
# @group Report
# @color green
def run_cost(bytes_per_s, corpus_gb, epochs, credits_per_hour):
    hours = corpus_gb * 1e9 * epochs / bytes_per_s / 3600
    cost = {"hours": round(hours, 2), "credits": round(hours * credits_per_hour, 1) if credits_per_hour else None}
    return cost


# @desc Waits for queued GPU work so wall-clock timings are real.
# @group Measure
# @color amber
def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


# @desc Times full optimizer steps (forward, backward, clip, AdamW) after warm-up steps.
# @in net: Module - Model, possibly compiled
# @in model: BitLLM - Underlying model owning the parameters
# @in opt: Optimizer - AdamW
# @in batch: int - Micro-batch size
# @in block_bytes: int - Window in bytes
# @in seconds: float - Minimum measuring time
# @in warmup: int - Untimed steps (absorbs compilation and allocation)
# @out speed: float - Bytes trained per second
# @group Measure
# @color amber
def time_steps(net, model, opt, batch, block_bytes, seconds, warmup):
    amp = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda" and amp == torch.float16)
    bits = torch.randint(0, 2, (batch, block_bytes * 8), device=DEVICE)
    steps, t0 = 0, 0.0
    for i in range(100000):
        if i == warmup:
            sync()
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=amp, enabled=DEVICE == "cuda"):
            loss = net(bits, return_loss=True)[1]
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if i >= warmup:
            steps += 1
            sync()
            if time.time() - t0 >= seconds and steps >= 2:
                break
    speed = steps * batch * block_bytes / (time.time() - t0)
    return speed


# @desc Doubles the micro-batch until memory runs out or speed stops improving, then re-times the best one with torch.compile.
# @in bitllm_cls: type - BitLLM class
# @in kw: dict - Model hyper-parameters
# @in args: Namespace - CLI options
# @out result: dict - params, best micro-batch, eager/compiled speed and peak memory
# @group Measure
# @color amber
def bench_config(bitllm_cls, kw, args):
    patches = args.block_bytes * 8 // kw["patch_size"]
    model = bitllm_cls(max_patches=patches, **kw).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.05, fused=DEVICE == "cuda")
    result = {"params": sum(p.numel() for p in model.parameters()), "batch": 0, "eager": 0.0, "compiled": None, "peak_gb": None}
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    batch = args.start_batch
    while batch * patches <= MAX_LOCAL_BATCH:
        try:
            speed = time_steps(model, model, opt, batch, args.block_bytes, args.seconds, 2)
        except torch.cuda.OutOfMemoryError:
            print(f"    batch {batch}: out of memory")
            break
        print(f"    batch {batch}: {speed / 1e3:,.0f} KB/s")
        improved = speed > result["eager"] * 1.05
        if speed > result["eager"]:
            result.update(batch=batch, eager=speed)
        if not improved:
            break
        batch *= 2
    opt.zero_grad(set_to_none=True)
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    # @if compilation requested and at least one batch size fitted
    if args.compile and result["batch"]:
        try:
            result["compiled"] = time_steps(torch.compile(model), model, opt, result["batch"], args.block_bytes, args.seconds * 2, 5)
            print(f"    torch.compile: {result['compiled'] / 1e3:,.0f} KB/s")
        except Exception as exc:
            print(f"    torch.compile failed ({type(exc).__name__}), keeping the normal speed")
    if DEVICE == "cuda":
        result["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    return result


# @entry
# @desc Benchmarks every requested config and prints hours and credits per full pre-training run.
# @color amber
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--block-bytes", type=int, default=2048)
    ap.add_argument("--corpus-gb", type=float, default=3.0)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--credits-per-hour", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=8.0, help="Measuring time per batch size")
    ap.add_argument("--start-batch", type=int, default=4)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--out", default=None, help="JSON report (default bench_<gpu>.json)")
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
    print(f"GPU: {gpu} | torch {torch.__version__} | window {args.block_bytes} B | run = {args.corpus_gb} GB x {args.epochs}")
    bitllm_cls, report = import_bitllm_class(), {}
    for name in args.configs:
        print(f"  {name}")
        res = bench_config(bitllm_cls, CONFIGS[name], args)
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        # @if nothing fitted in memory
        if not res["batch"]:
            print("    does not fit, skipped")
            continue
        res["best"] = max(res["eager"], res["compiled"] or 0.0)
        res.update(run_cost(res["best"], args.corpus_gb, args.epochs, args.credits_per_hour))
        report[name] = res
    print(f"\n{'config':<13}{'params':>8}{'batch':>7}{'KB/s':>9}{'mem GB':>8}{'hours':>8}{'credits':>9}")
    for name, r in report.items():
        print(f"{name:<13}{r['params'] / 1e6:>7.1f}M{r['batch']:>7}{r['best'] / 1e3:>9,.0f}{str(r['peak_gb']):>8}{r['hours']:>8}{str(r['credits']):>9}")
    out = Path(args.out or f"bench_{gpu.replace(' ', '_')}.json")
    out.write_text(json.dumps({"gpu": gpu, "args": vars(args), "results": report}, indent=1), encoding="utf-8")
    print(f"\nReport -> {out}")


if __name__ == "__main__":
    main()
