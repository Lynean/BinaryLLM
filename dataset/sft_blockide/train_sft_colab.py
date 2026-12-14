"""Phase 2 — Prompt-masked SFT of the pre-trained 27.1M RoPE BitLLM into BlockIDE Agent 2.

Colab layout (all files in one Drive folder, default /content/drive/MyDrive/BitLLM):
    bitllm_omni_v3_rope.pt                 pre-trained checkpoint (Phase 0)
    train_colab_v3.py                      model definition (BitLLM class is imported from here)
    sft_train.bin / sft_train_index.npy    from build_sft_dataset.py (Phase 1)
    sft_val.bin   / sft_val_index.npy
    sft_eval.jsonl                         held-out leaf specs with verified @example rows
    sandbox_worker.py                      sandboxed @example executor for Pass@1
    bitllm_fast.py                         KV-Cache + Byte Head generator (~30x faster Pass@1 decoding)
    train_sft_colab.py                     this file

    %cd /content/drive/MyDrive/BitLLM
    !python train_sft_colab.py                  # train + Pass@1
    !python train_sft_colab.py --eval-only      # Pass@1 of bitllm_agent2_sft.pt only

Training contract:
    * every record is right-padded to BLOCK_BYTES = 512 by default (--block-bytes 768 for generated multi-language data)
    * loss_mask = 0 on the prompt [0, body_start) and padding [record_end, 512);
      loss_mask = 1 only on the body [body_start, record_end), which includes exactly one 0xFF stop byte
    * micro-batch 16 x grad-accum 4 (effective 64) with fp16 AMP to fit a T4
    * train records that carry @example rows are upsampled ~2x
"""

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BLOCK_BYTES = 512
EOF_BYTE = 0xFF
GEN_ROWS = 128  # rows generated together by bitllm_batch.py
EXAMPLE_MARKER = b"# @example "
MODEL_KW = dict(patch_size=16, d_global=512, d_local=192, n_global_layers=8, n_local_layers=2, n_heads=8)
AMP_DTYPE = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported() else torch.float16


# @desc Imports the BitLLM class from train_colab_v3.py found next to this script, in its parent, or in dataset/v3.
# @out bitllm_cls: type - The BitLLM nn.Module class used for pre-training
# @group Setup | Model Loading
# @color purple
def import_bitllm_class():
    candidates = [HERE / "train_colab_v3.py", HERE.parent / "train_colab_v3.py", HERE.parent / "v3" / "train_colab_v3.py"]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError("train_colab_v3.py not found next to train_sft_colab.py (copy it into the same folder)")
    spec = importlib.util.spec_from_file_location("train_colab_v3", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    bitllm_cls = mod.BitLLM
    return bitllm_cls


# @desc Reads the model hyper-parameters from the weight shapes, so 27M, 52M and 88M checkpoints all load without flags.
# @in state: dict - Model state_dict
# @out kw: dict - BitLLM constructor arguments (every config uses 64 dimensions per global head)
# @group Setup | Model Loading
# @color purple
def infer_model_kw(state):
    d_local, d_global = state["decoder.global_proj.weight"].shape
    kw = dict(patch_size=state["decoder.bit_pos.weight"].shape[0], d_global=d_global, d_local=d_local,
              n_global_layers=len({k.split(".")[1] for k in state if k.startswith("blocks.")}),
              n_local_layers=len({k.split(".")[2] for k in state if k.startswith("decoder.blocks.")}),
              n_heads=d_global // 64)
    return kw


# @desc Builds BitLLM to match a checkpoint (plain state_dict or pretrain_v4.py format) and loads it (strips torch.compile prefixes).
# @in ckpt_path: Path - Checkpoint path; if missing and allow_random is True the model stays randomly initialised
# @in allow_random: bool - Permit random init (CPU smoke tests only)
# @out model: BitLLM - Model on DEVICE
# @group Setup | Model Loading
# @color purple
def load_model(ckpt_path, allow_random=False):
    bitllm_cls = import_bitllm_class()
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu")
        state = state["model"] if "model" in state else state
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
        kw = infer_model_kw(state)
        model = bitllm_cls(max_patches=1024 * 8 // kw["patch_size"], **kw).to(DEVICE)
        model.load_state_dict(state)
        print(f"Loaded weights from {ckpt_path} | {kw}")
    elif allow_random:
        model = bitllm_cls(**MODEL_KW).to(DEVICE)
        print(f"[warn] {ckpt_path} not found -> RANDOM init (smoke test only)")
    else:
        raise FileNotFoundError(ckpt_path)
    return model


# @desc Pads every packed record to block_bytes and builds the byte-level loss mask (1 only on body + 0xFF).
# @in blob: bytes - Packed records from build_sft_dataset.py
# @in index: ndarray - (N, 3) int64 [record_start, body_start, record_end]
# @in block_bytes: int - Fixed window length in bytes (record_end - record_start must fit)
# @out padded: tuple - (data uint8 (N, block_bytes), mask float32 (N, block_bytes), has_example bool (N,))
# @example pad_records(bytes([1, 2, 3, 255]), np.array([[0, 2, 4]]), 6)[1].tolist() => [[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]]
# @group Data | Padding & Masking
# @color teal
def pad_records(blob, index, block_bytes):
    n = len(index)
    data = np.zeros((n, block_bytes), dtype=np.uint8)
    mask = np.zeros((n, block_bytes), dtype=np.float32)
    has_example = np.zeros(n, dtype=bool)
    for i, (s, b, e) in enumerate(index):
        rec = blob[s:e]
        if e - s > block_bytes:
            raise ValueError(f"record {i} is {e - s} B > block_bytes={block_bytes}; rebuild with --max-record-bytes")
        data[i, : e - s] = np.frombuffer(rec, dtype=np.uint8)
        mask[i, b - s : e - s] = 1.0
        has_example[i] = EXAMPLE_MARKER in blob[s:b]
    padded = (data, mask, has_example)
    return padded


# @desc Loads one split (sft_<name>.bin + index) and returns padded bytes, masks and @example flags.
# @in data_dir: Path - Folder holding the Phase-1 outputs
# @in name: str - "train" or "val"
# @out split: tuple - (data, mask, has_example) as returned by pad_records
# @group Data | Padding & Masking
# @color teal
def load_split(data_dir, name):
    blob = (data_dir / f"sft_{name}.bin").read_bytes()
    index = np.load(data_dir / f"sft_{name}_index.npy")
    split = pad_records(blob, index, BLOCK_BYTES)
    print(f"[data] {name}: {len(index):,} records | with @example: {int(split[2].sum()):,} | "
          f"masked body bytes: {int(split[1].sum()):,} ({split[1].mean():.1%} of padded window)")
    return split


# @desc Builds the epoch sample order: every record once, @example records repeated `upsample` times, shuffled.
# @in has_example: ndarray - Bool flag per train record
# @in upsample: int - Total multiplicity of @example records (2 = seen twice per epoch)
# @in rng: np.random.Generator - Random generator
# @out order: ndarray - Shuffled record indices for one epoch
# @group Data | Sampling
# @color teal
def epoch_order(has_example, upsample, rng):
    ex_idx = np.flatnonzero(has_example)
    order = np.concatenate([np.arange(len(has_example))] + [ex_idx] * max(0, upsample - 1))
    rng.shuffle(order)
    return order


# @desc Converts byte rows + byte masks into 0/1 bit tensors and per-bit masks on DEVICE.
# @in data: ndarray - uint8 (B, block_bytes)
# @in mask: ndarray - float32 (B, block_bytes)
# @out tensors: tuple - (bits long (B, block_bytes*8), bit_mask float (B, block_bytes*8))
# @group Data | Sampling
# @color teal
def to_bit_tensors(data, mask):
    bits = torch.from_numpy(np.unpackbits(data, axis=1).astype(np.int64)).to(DEVICE, non_blocking=True)
    bit_mask = torch.from_numpy(np.repeat(mask, 8, axis=1)).to(DEVICE, non_blocking=True)
    tensors = (bits, bit_mask)
    return tensors


# @desc Sum of per-bit BCE over masked (body) bits only; caller divides by the total mask count.
# @in model: BitLLM - Model
# @in bits: Tensor - (B, L) 0/1 bits
# @in bit_mask: Tensor - (B, L) 1.0 on body bits, 0.0 on prompt/padding
# @out masked_sum: Tensor - Scalar sum of masked BCE (fp32)
# @group Training | Masked Loss
# @color red
def masked_bce_sum(model, bits, bit_mask):
    logits = model(bits)
    bce = F.binary_cross_entropy_with_logits(logits.float(), bits.float(), reduction="none")
    masked_sum = (bce * bit_mask).sum()
    return masked_sum


@torch.no_grad()
# @desc Mean masked BCE (nats per body bit) over a whole split, in eval mode.
# @in model: BitLLM - Model
# @in split: tuple - (data, mask, has_example)
# @in batch_size: int - Eval batch size
# @out val_loss: float - Mean BCE per body bit
# @group Training | Validation
# @color red
def evaluate_loss(model, split, batch_size):
    data, mask, _ = split
    model.eval()
    total, count = 0.0, 0.0
    for i in range(0, len(data), batch_size):
        bits, bit_mask = to_bit_tensors(data[i : i + batch_size], mask[i : i + batch_size])
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=DEVICE == "cuda"):
            total += masked_bce_sum(model, bits, bit_mask).item()
        count += bit_mask.sum().item()
    model.train()
    val_loss = total / max(count, 1.0)
    return val_loss


# @desc Linear warm-up then cosine decay to min_ratio of the base LR, as a LambdaLR multiplier.
# @in step: int - Optimizer step (0-based)
# @in warmup: int - Warm-up steps
# @in total: int - Total optimizer steps
# @in min_ratio: float - Final LR as a fraction of base LR
# @out factor: float - LR multiplier
# @example lr_factor(0, 10, 100, 0.1) => 0.1
# @example lr_factor(100, 10, 100, 0.1) => 0.1
# @group Training | Schedule
# @color amber
def lr_factor(step, warmup, total, min_ratio):
    if step < warmup:
        factor = (step + 1) / warmup
    else:
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        factor = min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return factor


# @desc Prompt-masked SFT loop: micro-batch 16 x grad-accum 4, fp16 AMP, global mask-count normalisation, best-val checkpointing.
# @in model: BitLLM - Pre-trained model
# @in train: tuple - Padded train split
# @in val: tuple - Padded val split
# @in args: Namespace - CLI hyper-parameters
# @out best_path: Path - Path of the best-val checkpoint
# @group Training | SFT Loop
# @color red
def train_sft(model, train, val, args):
    data, mask, has_example = train
    rng = np.random.default_rng(args.seed)
    samples_per_epoch = len(data) + int(has_example.sum()) * (args.upsample - 1)
    eff_batch = args.batch_size * args.grad_accum
    total_steps = args.max_steps or args.epochs * (samples_per_epoch // eff_batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, args.warmup, total_steps, 0.1))
    use_amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"[train] {samples_per_epoch:,} samples/epoch (upsample x{args.upsample}) | effective batch {eff_batch} "
          f"({args.batch_size} x {args.grad_accum}) | {total_steps} optimizer steps | lr {args.lr}")

    best_val, best_path = float("inf"), Path(args.out)
    order, cursor, t0 = epoch_order(has_example, args.upsample, rng), 0, time.time()
    model.train()
    for step in range(total_steps):
        # @cell Draw grad_accum micro-batches up front so the loss is normalised by their total body-bit count
        micro = []
        for _ in range(args.grad_accum):
            if cursor + args.batch_size > len(order):
                order, cursor = epoch_order(has_example, args.upsample, rng), 0
            micro.append(order[cursor : cursor + args.batch_size])
            cursor += args.batch_size
        n_mask_bits = float(mask[np.concatenate(micro)].sum() * 8)
        # @cell Accumulate masked BCE gradients, clip, and step
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for idx in micro:
            bits, bit_mask = to_bit_tensors(data[idx], mask[idx])
            with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=use_amp):
                loss = masked_bce_sum(model, bits, bit_mask) / n_mask_bits
            scaler.scale(loss).backward()
            step_loss += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        # @if evaluation interval reached
        if step == 0 or (step + 1) % args.eval_every == 0 or step + 1 == total_steps:
            vloss = evaluate_loss(model, val, args.batch_size * 2)
            tag = ""
            if vloss < best_val:
                best_val, tag = vloss, "  * saved"
                torch.save(model.state_dict(), best_path)
            print(f"step {step + 1:5d}/{total_steps} | train body {step_loss:.4f} | val body {vloss:.4f} "
                  f"({vloss / math.log(2) * 8:.3f} bits/byte) | lr {sched.get_last_lr()[0]:.2e} | {time.time() - t0:.0f}s{tag}")
    if getattr(args, "save_last", False):
        torch.save(model.state_dict(), best_path)
        print(f"[train] saved final step {total_steps} weights -> {best_path}")
    else:
        print(f"[train] best val body loss {best_val:.4f} -> {best_path}")
    return best_path


@torch.no_grad()
# @desc Batched greedy/temperature bit-by-bit decoding of function bodies from padded prompts until 0xFF or the 512 B window ends.
# @in model: BitLLM - Model
# @in prompts: list - Prompt byte strings (header + tag + spec + def line)
# @in max_new_bytes: int - Cap on generated body bytes per prompt
# @in temperature: float - 0 for greedy decoding
# @out bodies: list - (body_bytes_without_eof, stopped_with_0xFF) per prompt
# @note Valid because logits at bit t depend only on bits < t (double right-shift), so the garbage after each row's cursor is never seen.
# @group Inference | Batched Generation
# @color green
def generate_bodies(model, prompts, max_new_bytes, temperature=0.0):
    model.eval()
    K, L = model.patch_size, BLOCK_BYTES * 8
    B = len(prompts)
    bits = torch.zeros(B, L, dtype=torch.long, device=DEVICE)
    cur = torch.zeros(B, dtype=torch.long, device=DEVICE)
    for i, p in enumerate(prompts):
        pb = np.unpackbits(np.frombuffer(p, dtype=np.uint8)).astype(np.int64)
        bits[i, : len(pb)] = torch.from_numpy(pb)
        cur[i] = len(pb)
    stop = (cur + max_new_bytes * 8).clamp(max=L)
    done = cur >= stop
    rows = torch.arange(B, device=DEVICE)
    while not bool(done.all()):
        span = int(((cur[~done].max() + 1 + K - 1) // K) * K)  # only run the model up to the furthest cursor
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=DEVICE == "cuda"):
            logits = model(bits[:, :span].contiguous())
        lg = logits[rows, cur.clamp(max=span - 1)].float()
        nxt = (lg > 0).long() if temperature <= 0 else torch.bernoulli(torch.sigmoid(lg / temperature)).long()
        active = ~done
        bits[rows[active], cur[active]] = nxt[active]
        cur = torch.where(active, cur + 1, cur)
        # @if a byte boundary was just completed, check whether it is the 0xFF stop byte
        at_byte = active & (cur % 8 == 0)
        if bool(at_byte.any()):
            idx = rows[at_byte]
            last = bits[idx.unsqueeze(1), (cur[idx].unsqueeze(1) - 8 + torch.arange(8, device=DEVICE))]
            is_eof = (last == 1).all(dim=1)
            done[idx[is_eof]] = True
        done |= cur >= stop
    bodies = []
    out = np.packbits(bits.cpu().numpy().astype(np.uint8), axis=1)
    for i, p in enumerate(prompts):
        gen = bytes(out[i, len(p) : int(cur[i]) // 8])
        stopped = gen.endswith(bytes([EOF_BYTE]))
        bodies.append((gen[:-1] if stopped else gen, stopped))
    return bodies


# @desc Imports BatchedBitGenerator (bitllm_batch.py) or, failing that, KVCacheBitGenerator (bitllm_fast.py); None if unavailable.
# @out gen_cls: type - Generator class or None
# @group Inference | Fast KV-Cache Generation
# @color green
def import_fast_generator():
    gen_cls = None
    for name, cls in (("bitllm_batch", "BatchedBitGenerator"), ("bitllm_fast", "KVCacheBitGenerator")):
        path = next((d / f"{name}.py" for d in (HERE, HERE.parent / "v3") if (d / f"{name}.py").exists()), None)
        if path is not None:
            spec = importlib.util.spec_from_file_location(name, str(path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            gen_cls = getattr(mod, cls)
            break
    return gen_cls


# @desc Generates each body with the KV-Cache + exact Byte Head generator (greedy byte argmax at temperature 0) until 0xFF or 2-byte length.
# @in gen_cls: type - KVCacheBitGenerator or BatchedBitGenerator class
# @in model: BitLLM - Model
# @in prompts: list - Prompt byte strings
# @in max_new_bytes: int - Cap on generated body bytes per prompt (also bounded by BLOCK_BYTES)
# @in temperature: float - Byte temperature (0 = greedy)
# @in top_p: float - Byte nucleus mass for sampled attempts (1.0 = off)
# @in length_prefixed: bool - If True, stop by 2-byte big-endian length header (binary/wasm mode)
# @out bodies: list - (payload_bytes, stopped_cleanly) per prompt
# @group Inference | Fast KV-Cache Generation
# @color green
def generate_bodies_fast(gen_cls, model, prompts, max_new_bytes, temperature=0.0, top_p=1.0, length_prefixed=False):
    gen = gen_cls(model)
    if gen_cls.__name__ == "BatchedBitGenerator":
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # similar lengths share a batch
        bodies = [None] * len(prompts)
        for start in range(0, len(order), GEN_ROWS):
            idx = order[start : start + GEN_ROWS]
            outs = gen.generate([prompts[i] for i in idx], max_new_bytes, temperature, top_p, BLOCK_BYTES,
                                EOF_BYTE, length_prefixed=length_prefixed)
            for i, o in zip(idx, outs):
                bodies[i] = o
        return bodies
    bodies = []
    for p in prompts:
        n_new = max(0, min(max_new_bytes, BLOCK_BYTES - len(p)))
        gen_bytes = gen.generate(p, n_new, temperature, mode="byte", max_ctx_bytes=BLOCK_BYTES,
                                 stop=None if length_prefixed else bytes([EOF_BYTE]),
                                 top_p=top_p, length_prefixed=length_prefixed)[len(p):]
        if length_prefixed:
            if len(gen_bytes) >= 2:
                exp_len = (gen_bytes[0] << 8) | gen_bytes[1]
                payload = gen_bytes[2:]
                bodies.append((payload, len(payload) == exp_len))
            else:
                bodies.append((b"", False))
        else:
            stopped = gen_bytes.endswith(bytes([EOF_BYTE]))
            bodies.append((gen_bytes[:-1] if stopped else gen_bytes, stopped))
    return bodies


# @desc spec_runner-compatible equality: dict expectations match as subsets, everything else by ==.
# @in actual: Any - Value returned by generated code
# @in expected: Any - Literal expected value
# @out ok: bool - Match verdict
# @example dict_subset_match({'a': 1, 'b': 2}, {'a': 1}) => True
# @example dict_subset_match([1, 2], [2, 1]) => False
# @group Evaluation | Pass@1
# @color green
def dict_subset_match(actual, expected):
    if isinstance(actual, dict) and isinstance(expected, dict):
        ok = all(k in actual and dict_subset_match(actual[k], v) for k, v in expected.items())
    else:
        ok = actual == expected
    return ok


# @desc Scores generated bodies by executing every @example row in sandbox_worker.py (spec_runner mode when block_ide_poc exists and no invented library is needed).
# @in eval_recs: list - sft_eval.jsonl records (prompt, func_name, examples)
# @in bodies: list - Generated body texts
# @out verdicts: list - True per record when all @example rows pass
# @group Evaluation | Pass@1
# @color green
def score_bodies(eval_recs, bodies):
    import ast  # noqa: PLC0415
    worker = next((p for p in (HERE / "sandbox_worker.py", HERE.parent / "sft_blockide" / "sandbox_worker.py") if p.exists()), None)
    if worker is None:
        raise FileNotFoundError("sandbox_worker.py must sit next to train_sft_colab.py")
    block_ide = HERE.parent.parent / "block_ide_poc" / "ide"
    mode = "verify" if block_ide.exists() and not any(r.get("libs") for r in eval_recs) else "exec"
    tasks = []
    for i, (r, body) in enumerate(zip(eval_recs, bodies)):
        sig = r["prompt"].rstrip("\n").splitlines()[-1]
        if mode == "verify":
            tasks.append({"id": i, "func_name": r["func_name"], "module_src": r["prompt"] + body})
        else:
            tasks.append({"id": i, "src": sig + "\n" + body, "calls": [e["call"] for e in r["examples"]],
                          "libs": r.get("libs")})
    with tempfile.TemporaryDirectory() as td:
        def run_one(item):  # one subprocess per sample: generated code may hang or crash
            i, task = item
            tin, tout, res = Path(td) / f"t{i}.json", Path(td) / f"o{i}.json", None
            tin.write_text(json.dumps([task]), encoding="utf-8")
            cmd = [sys.executable, "-I", str(worker), mode, str(tin), str(tout)] + ([str(block_ide)] if mode == "verify" else [])
            try:
                subprocess.run(cmd, capture_output=True, timeout=20, cwd=td)
                res = json.loads(tout.read_text(encoding="utf-8"))[str(i)] if tout.exists() else None
            except (subprocess.TimeoutExpired, json.JSONDecodeError):
                pass
            return i, res

        with ThreadPoolExecutor(max(2, os.cpu_count() or 2)) as pool:
            results = dict(pool.map(run_one, enumerate(tasks)))
    verdicts = []
    for i, r in enumerate(eval_recs):
        res = results.get(i)
        if res is None:
            ok = False
        elif mode == "verify":
            ok = res.get("status") == "pass" and res.get("total") == len(r["examples"])
        else:
            ok = all(row.get("ok") and dict_subset_match(ast.literal_eval(row["repr"]), ast.literal_eval(e["expected"]))
                     for row, e in zip(res, r["examples"]))
        verdicts.append(ok)
    print(f"[score] {len(bodies)} bodies with sandbox_worker '{mode}' mode ({'block_ide_poc spec_runner' if mode == 'verify' else 'built-in executor'})")
    return verdicts


# @desc Verifier-in-the-loop retries: re-samples only still-failing specs (attempts 2..k, temperature + top-p) and records the first passing attempt.
# @in gen_cls: type - KVCacheBitGenerator class
# @in model: BitLLM - Model
# @in recs: list - Eval records
# @in prompts: list - Prompt bytes per record
# @in first_pass: list - Attempt index of the first pass per record (None = not yet passed)
# @in passing: list - Passing body text per record (None = not yet passed)
# @in args: Namespace - samples, sample_temperature, top_p, max_new_bytes
# @out result: tuple - (first_pass, passing) updated in place
# @note Mirrors the closed loop: Agent 2 retries a leaf until spec_runner accepts it, before Agent 1 decomposes the block.
# @group Evaluation | Pass@k
# @color green
def retry_unsolved(gen_cls, model, recs, prompts, first_pass, passing, args):
    t0 = time.time()
    for attempt in range(1, args.samples):
        todo = [i for i, a in enumerate(first_pass) if a is None]
        if not todo:
            break
        gens = generate_bodies_fast(gen_cls, model, [prompts[i] for i in todo], args.max_new_bytes,
                                    args.sample_temperature, args.top_p)
        bodies = [g[0].decode("utf-8", errors="replace") for g in gens]
        verdicts = score_bodies([recs[i] for i in todo], bodies)
        for i, body, ok in zip(todo, bodies, verdicts):
            if ok:
                first_pass[i], passing[i] = attempt, body
        solved = sum(a is not None for a in first_pass)
        print(f"  [pass@{attempt + 1}] retried {len(todo)} | +{sum(verdicts)} new | solved {solved}/{len(recs)} "
              f"({solved / len(recs):.1%}) | {time.time() - t0:.0f}s", flush=True)
    result = (first_pass, passing)
    return result


# @desc Generates bodies for held-out BlockIDE leaf specs and reports Pass@1, stop-rate, syntax-valid rate and exact match.
# @in model: BitLLM - Model to evaluate
# @in eval_path: Path - sft_eval.jsonl
# @in args: Namespace - CLI options (eval_limit, eval_batch, temperature, out)
# @out report: dict - Metrics; generations are written next to the checkpoint
# @group Evaluation | Pass@1
# @color green
def evaluate_pass_at_1(model, eval_path, args):
    import ast  # noqa: PLC0415
    recs = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    recs = recs[: args.eval_limit] if args.eval_limit else recs
    manifest = eval_path.parent / "manifest.json"
    tag = json.loads(manifest.read_text(encoding="utf-8")).get("tag", "<blockide>\n") if manifest.exists() else "<blockide>\n"
    hdr = bytes([0xA9]) + tag.encode("utf-8")
    prompts = [hdr + r["prompt"].encode("utf-8") for r in recs]
    order = np.argsort([len(p) for p in prompts])  # similar lengths per batch -> less wasted span
    gens = [None] * len(recs)
    t0 = time.time()
    gen_cls = import_fast_generator() if args.gen == "fast" else None
    print(f"[generate] {gen_cls.__name__ if gen_cls else 'batched full-recompute'} decoding")
    for i in range(0, len(order), args.eval_batch):
        idx = order[i : i + args.eval_batch]
        batch_prompts = [prompts[j] for j in idx]
        max_new = min(args.max_new_bytes, BLOCK_BYTES - max(len(p) for p in batch_prompts))
        batch_gens = (generate_bodies_fast(gen_cls, model, batch_prompts, args.max_new_bytes, args.temperature) if gen_cls
                      else generate_bodies(model, batch_prompts, max_new, args.temperature))
        for j, g in zip(idx, batch_gens):
            gens[j] = g
        print(f"  [generate] {min(i + args.eval_batch, len(order))}/{len(order)} | {time.time() - t0:.0f}s", flush=True)
    bodies = [g[0].decode("utf-8", errors="replace") for g in gens]
    syntax_ok = []
    for r, body in zip(recs, bodies):
        try:
            ast.parse(r["prompt"] + body)
            syntax_ok.append(True)
        except SyntaxError:
            syntax_ok.append(False)
    verdicts = score_bodies(recs, bodies)
    n = max(1, len(recs))
    report = {
        "n": len(recs), "pass@1": sum(verdicts) / n, "stopped_with_0xFF": sum(g[1] for g in gens) / n,
        "syntax_valid": sum(syntax_ok) / n, "exact_match": sum(b == r["body"] for b, r in zip(bodies, recs)) / n,
        "temperature": args.temperature,
    }
    first_pass = [0 if ok else None for ok in verdicts]  # attempt index (0 = greedy) of the first passing body
    passing = [body if ok else None for body, ok in zip(bodies, verdicts)]
    if args.samples > 1 and gen_cls is not None:
        first_pass, passing = retry_unsolved(gen_cls, model, recs, prompts, first_pass, passing, args)
        for j in range(1, args.samples + 1):
            report[f"pass@{j}"] = sum(1 for a in first_pass if a is not None and a < j) / n
        report["sample_temperature"], report["top_p"] = args.sample_temperature, args.top_p
    suffix = "" if eval_path.name == "sft_eval.jsonl" else "." + eval_path.stem.replace("sft_eval_", "")
    out_path = Path(args.out).with_suffix(f"{suffix}.eval.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r, body, g, ok, fp, pb in zip(recs, bodies, gens, verdicts, first_pass, passing):
            f.write(json.dumps({"func_name": r["func_name"], "prompt": r["prompt"], "generated": body,
                                "reference": r["body"], "stopped": g[1], "pass": ok,
                                "first_pass_attempt": fp, "passing_body": pb}, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2))
    for r, body, ok in list(zip(recs, bodies, verdicts))[:3]:
        print(f"\n--- {'PASS' if ok else 'FAIL'} {r['func_name']} ---\n{r['prompt']}{body}")
    print(f"[pass@1] generations -> {out_path}")
    return report


# @desc Samples bodies for every spec without running them; non-Python languages are verified later by score_multilang.py.
# @in model: BitLLM - Model
# @in eval_path: Path - sft_eval_<lang>.jsonl
# @in args: Namespace - samples, sample_temperature, top_p, max_new_bytes, eval_limit, out
# @out out_path: Path - JSON lines with "samples" (the first one is greedy)
# @group Evaluation | Generate Only
# @color green
def generate_only(model, eval_path, args):
    recs = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    recs = recs[: args.eval_limit] if args.eval_limit else recs
    gen_cls, t0 = import_fast_generator(), time.time()
    is_wasm = bool(recs and "wasm_hex" in recs[0])
    out_path = Path(args.out).with_suffix(f".{eval_path.stem.replace('sft_eval_', '')}.gens.jsonl")
    if is_wasm:
        prompts = [bytes([0xAA]) + ("<blockide:wasm>\n" + r["prompt"]).encode("utf-8") for r in recs]
    else:
        tags = ["<blockide>\n" if r.get("lang", "python") == "python" else f"<blockide:{r['lang']}>\n" for r in recs]
        prompts = [bytes([0xA9]) + (tag + r["prompt"]).encode("utf-8") for tag, r in zip(tags, recs)]
    rounds = [generate_bodies_fast(gen_cls, model, prompts, args.max_new_bytes, length_prefixed=is_wasm)]
    for _ in range(args.samples - 1):
        rounds.append(generate_bodies_fast(gen_cls, model, prompts, args.max_new_bytes,
                                           args.sample_temperature, args.top_p, length_prefixed=is_wasm))
    for i, r in enumerate(recs):
        if is_wasm:
            r["samples_hex"] = [g[i][0].hex() for g in rounds]
            r["stopped"] = [bool(g[i][1]) for g in rounds]
        else:
            r["samples"], r["reference"] = [g[i][0].decode("utf-8", errors="replace") for g in rounds], r.pop("body")
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    print(f"[gen-only] {len(recs)} specs x {args.samples} samples ({'wasm hex' if is_wasm else 'utf8'}) | {time.time() - t0:.0f}s -> {out_path}", flush=True)
    return out_path


# @desc CLI entry: load pre-trained BitLLM -> prompt-masked SFT -> Pass@1 on held-out BlockIDE leaf specs.
# @entry
# @group Entry | CLI
# @color slate
def main():
    global BLOCK_BYTES
    ap = argparse.ArgumentParser(description="Prompt-masked SFT of BitLLM into BlockIDE Agent 2")
    ap.add_argument("--data-dir", default=str(HERE if (HERE / "sft_train.bin").exists() else HERE / "out"))
    ap.add_argument("--pretrained", default=str(HERE / "bitllm_omni_v3_rope.pt"))
    ap.add_argument("--out", default=str(HERE / "bitllm_agent2_sft.pt"))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0, help="Override total optimizer steps (0 = from epochs)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--upsample", type=int, default=2, help="Multiplicity of @example train records per epoch")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-limit", type=int, default=0, help="Only score the first N eval specs (0 = all)")
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--max-new-bytes", type=int, default=480)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (standard Pass@1)")
    ap.add_argument("--samples", type=int, default=1, help="k for Pass@k: greedy attempt + (k-1) sampled retries of failing specs")
    ap.add_argument("--sample-temperature", type=float, default=0.7, help="Byte temperature of the retry attempts")
    ap.add_argument("--top-p", type=float, default=0.95, help="Byte nucleus mass of the retry attempts")
    ap.add_argument("--gen", choices=["fast", "batched"], default="fast",
                    help="fast = KV-Cache + Byte Head (needs bitllm_fast.py); batched = old full-recompute bit decoding")
    ap.add_argument("--eval-file", default="sft_eval.jsonl",
                    help="Eval spec file inside --data-dir (e.g. sft_eval_gen.jsonl)")
    ap.add_argument("--eval-only", action="store_true", help="Skip training; evaluate --out (or --pretrained if --out is missing)")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--gen-only", nargs="*", default=None, metavar="EVAL_FILE",
                    help="Load --out and only sample bodies for these eval files (scored later by score_multilang.py)")
    ap.add_argument("--smoke", action="store_true", help="CPU smoke test: random init allowed, 2 steps, 4 eval specs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-bytes", type=int, default=BLOCK_BYTES,
                    help="Padded record window in bytes (even, <= 1024 = max_patches * 2); 768 keeps 94%% of generated tasks")
    ap.add_argument("--save-last", action="store_true",
                    help="Save final step weights instead of best val-loss checkpoint (useful for Self-Play / RFT)")
    args = ap.parse_args()
    if args.block_bytes % 2 or not 64 <= args.block_bytes <= 1024:
        raise SystemExit("--block-bytes must be even and within 64..1024")
    BLOCK_BYTES = args.block_bytes
    if args.smoke:
        args.max_steps, args.eval_every, args.eval_limit, args.max_new_bytes = 2, 1, 4, 4
        args.batch_size, args.grad_accum, args.eval_batch = 2, 2, 4
    torch.manual_seed(args.seed)
    data_dir = Path(args.data_dir)
    print(f"Device: {DEVICE} | data: {data_dir}")

    if args.gen_only:
        model = load_model(Path(args.out), allow_random=args.smoke)
        for name in args.gen_only:
            generate_only(model, data_dir / name, args)
        return

    if args.eval_only:
        ckpt = Path(args.out) if Path(args.out).exists() else Path(args.pretrained)
        model = load_model(ckpt, allow_random=args.smoke)
    else:
        model = load_model(Path(args.pretrained), allow_random=args.smoke)
        print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
        train, val = load_split(data_dir, "train"), load_split(data_dir, "val")
        if args.smoke:
            train = tuple(a[:64] for a in train)
            val = tuple(a[:8] for a in val)
        best = train_sft(model, train, val, args)
        model.load_state_dict(torch.load(best, map_location=DEVICE))
    if not args.skip_eval:
        evaluate_pass_at_1(model, data_dir / args.eval_file, args)


if __name__ == "__main__":
    main()
