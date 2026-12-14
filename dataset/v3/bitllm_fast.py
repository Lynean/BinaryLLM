"""Fast incremental generation for the RoPE BitLLM v3 (KV-Cache + exact Byte Head). Same weights, no retraining.

Why the old `generate_raw_bytes` is slow: for EVERY bit it re-runs the whole model (conv encoder + 8 global
RoPE layers over all patches + local decoder over all bits) on the full context.

What this module does instead (exactly the same model function, just computed incrementally):
  * Global KV-Cache   - the 8 global layers run ONCE per new 16-bit patch (one token, attending to cached K/V);
                        the causal-conv encoder keeps a 2-patch history instead of re-encoding the context.
  * Exact Byte Head   - instead of 8 sequential local-decoder calls per byte, all 256 candidate bytes are scored
                        in ONE batched local-decoder pass (128 rows x 8 bit positions); P(byte) is the exact product
                        of the 8 bit probabilities, so we can sample bytes with temperature / top-k / top-p and stop
                        cleanly on 0xFF. mode="bit" keeps the original per-bit Bernoulli sampling (cached).
  * Sliding window    - when the window is full, `slide_bytes` of oldest context are dropped (patch-aligned, never
                        mid-byte) and the window is re-prefilled from position 0, exactly like training contexts.
                        slide_bytes=2 reproduces the old one-patch-at-a-time window semantics.

CLI (CPU laptop is fine):
    python bitllm_fast.py --ckpt bitllm_omni_v3_rope.pt chat
    python bitllm_fast.py --ckpt bitllm_omni_v3_rope.pt code "Write a Python function to reverse a string."
    python bitllm_fast.py --ckpt bitllm_omni_v3_rope.pt music
    python bitllm_fast.py --ckpt bitllm_omni_v3_rope.pt image --out rgb.png
    python bitllm_fast.py --ckpt bitllm_omni_v3_rope.pt bench      # speed vs old generate_raw_bytes
    python bitllm_fast.py --ckpt bitllm_omni_v3_rope.pt check      # cached logits == full-forward logits
"""

import argparse
import codecs
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
EOF_BYTE = 0xFF
BYTE_BITS = torch.tensor([[(b >> (7 - i)) & 1 for i in range(8)] for b in range(256)], dtype=torch.long)


# @desc Precomputes RoPE cos/sin tables of shape (max_len, d_head // 2) with the exact formula used in training.
# @in max_len: int - Number of positions
# @in d_head: int - Attention head dimension (even)
# @in device: torch.device - Target device
# @out tables: tuple - (cos, sin) tensors
# @group Fast Inference | RoPE
# @color purple
def rope_tables(max_len, d_head, device):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_head, 2, device=device).float() / d_head))
    freqs = torch.outer(torch.arange(max_len, device=device).float(), inv_freq)
    tables = (freqs.cos(), freqs.sin())
    return tables


# @desc Rotates a (B, H, n, d_head) query/key tensor whose tokens sit at absolute positions [start, start + n).
# @in x: Tensor - Query or key tensor
# @in cos: Tensor - (max_len, d_head // 2) cosine table
# @in sin: Tensor - (max_len, d_head // 2) sine table
# @in start: int - Absolute position of the first token
# @out rotated: Tensor - Rotated tensor, same shape as x
# @group Fast Inference | RoPE
# @color purple
def rope_at(x, cos, sin, start):
    n = x.size(2)
    c, s = cos[start : start + n][None, None], sin[start : start + n][None, None]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
    return rotated


# @desc Turns 256 byte log-probabilities into one sampled byte (greedy when temperature <= 0, optional top-k / top-p).
# @in logp: Tensor - (256,) log-probabilities
# @in temperature: float - Sampling temperature (0 = argmax)
# @in top_k: int - Keep the k most likely bytes (0 = off)
# @in top_p: float - Nucleus mass (1.0 = off)
# @out byte: int - Chosen byte value 0..255
# @example sample_byte(torch.log(torch.tensor([0.1] * 255 + [0.9])), 0.0, 0, 1.0) => 255
# @group Fast Inference | Byte Head
# @color green
def sample_byte(logp, temperature, top_k=0, top_p=1.0):
    if temperature <= 0:
        byte = int(torch.argmax(logp))
        return byte
    logits = logp.float() / temperature
    if top_k:
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_l, idx = torch.sort(logits, descending=True)
        cum = torch.softmax(sorted_l, -1).cumsum(-1)
        drop = cum - torch.softmax(sorted_l, -1) > top_p
        logits[idx[drop]] = float("-inf")
    byte = int(torch.multinomial(torch.softmax(logits, -1), 1))
    return byte


# @desc Incremental BitLLM generator: global KV-Cache per patch + exact batched Byte Head over the local bit decoder.
# @group Fast Inference | KV-Cache Generator
# @color blue
class KVCacheBitGenerator:
    # @desc Wraps a trained BitLLM (weights are shared, nothing is copied) and precomputes RoPE tables.
    # @in model: BitLLM - Trained RoPE BitLLM v3 instance
    def __init__(self, model):
        self.model = model.eval()
        self.K = model.patch_size
        self.bpp = model.patch_size // 8  # bytes per patch
        self.device = next(model.parameters()).device
        attn0 = model.blocks[0].attn
        self.n_heads, self.d_head = attn0.n_heads, attn0.d_head
        self.cos, self.sin = rope_tables(model.max_patches + 1, self.d_head, self.device)
        self.byte_bits = BYTE_BITS.to(self.device)
        self.tree_chunks = ((0, 2), (3, 6))  # candidate-bit chunks of the Byte Head prefix tree
        self.reset_state()

    # @desc Clears the KV cache, causal-conv history and global conditioning.
    def reset_state(self):
        self.cache = [None] * len(self.model.blocks)
        self.n_cached = 0
        self.conv_hist = None
        self.g_cond = self.model.bos_patch.reshape(1, -1)
        self.g_proj = self.model.decoder.global_proj(self.g_cond)

    # @desc Runs the 8 global layers on n new patch tokens, appending their RoPE-rotated K/V to the cache.
    # @in x: Tensor - (1, n, D) encoded patch tokens
    # @out h_last: Tensor - (1, D) final-norm hidden state of the last token (conditioning for the next patch)
    def _global_forward(self, x):
        n, start = x.size(1), self.n_cached
        for li, blk in enumerate(self.model.blocks):
            attn = blk.attn
            q, k, v = attn.qkv_proj(blk.ln1(x)).chunk(3, dim=-1)
            q, k, v = (t.view(1, n, self.n_heads, self.d_head).transpose(1, 2) for t in (q, k, v))
            q, k = rope_at(q, self.cos, self.sin, start), rope_at(k, self.cos, self.sin, start)
            if self.cache[li] is not None:
                k = torch.cat([self.cache[li][0], k], dim=2)
                v = torch.cat([self.cache[li][1], v], dim=2)
            self.cache[li] = (k, v)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=(start == 0 and n > 1))
            x = x + attn.out_proj(out.transpose(1, 2).reshape(1, n, -1))
            x = x + blk.mlp(blk.ln2(x))
        self.n_cached += n
        h_last = self.model.ln_f(x[:, -1])
        return h_last

    # @desc Encodes complete patches (bit_emb -> strided patch conv -> causal conv using the 2-patch history -> LayerNorm).
    # @in patch_bits: Tensor - (1, n * K) 0/1 bits of n complete patches
    # @out tokens: Tensor - (1, n, D) patch tokens for the global stack
    def _encode(self, patch_bits):
        enc = self.model.encoder
        pre = F.gelu(enc.patch_conv(enc.bit_emb(patch_bits).transpose(1, 2)))  # (1, D, n)
        hist = self.conv_hist if self.conv_hist is not None else pre.new_zeros(1, pre.size(1), enc.local_causal.pad)
        full = torch.cat([hist, pre], dim=2)
        y = pre + enc.local_causal.conv(full)
        self.conv_hist = full[:, :, -enc.local_causal.pad :]
        tokens = enc.norm(y.transpose(1, 2))
        return tokens

    # @desc Feeds complete patches (given as bytes) through encoder + global stack and refreshes the local conditioning.
    # @in data: bytes - Whole patches (len % bytes_per_patch == 0), may be empty
    def push_patches(self, data):
        if not data:
            return
        bits = torch.from_numpy(np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8)).astype(np.int64))
        self.g_cond = self._global_forward(self._encode(bits.to(self.device).unsqueeze(0)))
        self.g_proj = self.model.decoder.global_proj(self.g_cond)

    # @desc Runs the local bit decoder on R candidate bit sequences of the current patch (shifted with BOS=2).
    # @in tokens: Tensor - (R, n) local input tokens starting with BOS=2
    # @out logits: Tensor - (R, n) next-bit logits for each position
    def _local_logits(self, tokens):
        dec = self.model.decoder
        n = tokens.size(1)
        x = dec.bit_emb(tokens) + dec.bit_pos(torch.arange(n, device=self.device)) + self.g_proj.unsqueeze(1)
        for blk in dec.blocks:
            x = blk(x)
        logits = dec.head(dec.ln_f(x)).squeeze(-1)
        return logits

    # @desc Runs the local decoder layers on R rows of n new tokens, attending to per-row cached local K/V (no RoPE locally).
    # @in x: Tensor - (R, n, d_local) embedded local tokens
    # @in past: list - Per-layer (K, V) of shape (R, H, t, d) aligned to the R rows, or None
    # @in causal: bool - Causal mask among the n new tokens (only used when past is None)
    # @out result: tuple - (logits (R, n), new per-layer (K, V) list)
    def _local_run(self, x, past, causal):
        dec = self.model.decoder
        new_past = []
        for li, blk in enumerate(dec.blocks):
            a = blk.attn
            R, n, d = x.shape
            q, k, v = a.qkv_proj(blk.ln1(x)).chunk(3, dim=-1)
            q, k, v = (t.view(R, n, a.n_heads, a.d_head).transpose(1, 2) for t in (q, k, v))
            if past is not None:
                k = torch.cat([past[li][0], k], dim=2)
                v = torch.cat([past[li][1], v], dim=2)
            new_past.append((k, v))
            if past is not None and n > 1:  # new tokens see all cached tokens + causal among themselves
                t = k.size(2) - n
                mask = torch.ones(n, t + n, dtype=torch.bool, device=x.device).tril(t)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=causal and past is None and n > 1)
            x = x + a.out_proj(out.transpose(1, 2).reshape(R, n, d))
            x = x + blk.mlp(blk.ln2(x))
        result = (dec.head(dec.ln_f(x)).squeeze(-1), new_past)
        return result

    # @desc Embeds the local prefix [BOS=2] + bits already decided in the current patch and caches its local K/V.
    # @in prefix_bits: list - Bits already decided inside the current patch
    # @out result: tuple - (logit for the next bit (1,), per-layer local (K, V) cache)
    def _local_prefix(self, prefix_bits):
        dec = self.model.decoder
        tok = torch.tensor([[2] + list(prefix_bits)], dtype=torch.long, device=self.device)
        x = dec.bit_emb(tok) + dec.bit_pos(torch.arange(tok.size(1), device=self.device)) + self.g_proj.unsqueeze(1)
        logits, past = self._local_run(x, None, True)
        result = (logits[:, -1], past)
        return result

    # @desc Embeds one new local bit token per row at local position pos.
    # @in bits: Tensor - (R,) 0/1 bits
    # @in pos: int - Local bit position of these tokens inside the patch
    # @out x: Tensor - (R, 1, d_local) embeddings
    def _local_token(self, bits, pos):
        dec = self.model.decoder
        x = (dec.bit_emb(bits) + dec.bit_pos.weight[pos] + self.g_proj).unsqueeze(1)
        return x

    # @desc Exact Byte Head: log P(byte) for all 256 next-byte values via a chunked prefix tree over the local decoder with local KV-Cache.
    # @in prefix_bits: list - Bits already decided inside the current patch (0 or 8 for 16-bit patches)
    # @out logp: Tensor - (256,) exact log-probabilities (product of the 8 conditional bit probabilities)
    # @note Chunk (a, b) feeds candidate bits c_a..c_b for all 2^(b+1) prefixes in one pass; few chunks = few kernel launches (CPU-friendly).
    def byte_logprobs(self, prefix_bits):
        dec = self.model.decoder
        p = len(prefix_bits)
        logit0, past = self._local_prefix(prefix_bits)
        levels = [logit0]  # levels[j][q] = logit of bit j given the first j bits == binary(q)
        for a, b in self.tree_chunks:
            width = b - a + 1
            r = torch.arange(2 ** (b + 1), device=self.device)
            parent = r >> width
            past = [(k[parent], v[parent]) for k, v in past]
            shifts = torch.arange(width - 1, -1, -1, device=self.device)
            bits = (r.unsqueeze(1) >> shifts) & 1  # (R, width): candidate bits c_a..c_b of each row
            x = dec.bit_emb(bits) + dec.bit_pos.weight[p + 1 + a : p + 2 + b] + self.g_proj.unsqueeze(1)
            lg, past = self._local_run(x, past, True)
            for j in range(a, b + 1):  # logit at token c_j predicts c_{j+1}; depends only on c_0..c_j
                q = torch.arange(2 ** (j + 1), device=self.device)
                levels.append(lg[q << (b - j), j - a])
        c = torch.arange(256, device=self.device)
        logp = torch.zeros(256, device=self.device)
        for i in range(8):
            li = levels[i][c >> (8 - i)].float()
            logp = logp + F.logsigmoid(torch.where(self.byte_bits[:, i] == 1, li, -li))
        return logp

    # @desc Embeds one new local bit token per row at local position pos.
    # @in bits: Tensor - (R,) 0/1 bits
    # @in pos: int - Local bit position of these tokens inside the patch
    # @out x: Tensor - (R, 1, d_local) embeddings
    def _local_token(self, bits, pos):
        dec = self.model.decoder
        x = (dec.bit_emb(bits) + dec.bit_pos.weight[pos] + self.g_proj).unsqueeze(1)
        return x

    # @desc Original bit-level sampling (one Bernoulli per bit) for one byte, using the cached global context and a local KV-Cache.
    # @in prefix_bits: list - Bits already decided inside the current patch
    # @in temperature: float - Bit temperature (same semantics as generate_raw_bytes)
    # @out byte: int - Sampled byte
    def sample_byte_bitwise(self, prefix_bits, temperature):
        p = len(prefix_bits)
        logit, past = self._local_prefix(prefix_bits)
        bits = []
        for i in range(8):
            prob = torch.sigmoid(logit / max(temperature, 1e-5))
            bits.append(int(torch.bernoulli(prob).item()))
            if i < 7:
                lg, past = self._local_run(self._local_token(torch.tensor([bits[-1]], device=self.device), p + i + 1), past, False)
                logit = lg[:, 0]
        byte = int("".join(map(str, bits)), 2)
        return byte

    # @desc (Re)builds the cache from a byte window: complete patches go through the global stack, a trailing partial patch stays local.
    # @in window: bytes - Context bytes, starting on a patch boundary
    # @out partial: bytearray - Bytes of the unfinished current patch
    def prefill(self, window):
        self.reset_state()
        n_full = len(window) - len(window) % self.bpp
        self.push_patches(window[:n_full])
        partial = bytearray(window[n_full:])
        return partial

    @torch.inference_mode()
    # @desc Generates bytes with KV-Cache + Byte Head (or cached bitwise sampling), patch-aligned sliding window and optional stop byte.
    # @in prompt: bytes - Prompt bytes (domain header + text)
    # @in n_new_bytes: int - Maximum number of bytes to generate
    # @in temperature: float - Byte temperature (mode="byte") or bit temperature (mode="bit"); 0 = greedy in byte mode
    # @in mode: str - "byte" (exact Byte Head) or "bit" (original per-bit Bernoulli sampling)
    # @in max_ctx_bytes: int - Context window in bytes (128 = pre-training window, 512 = Agent-2 SFT window)
    # @in slide_bytes: int - Oldest bytes dropped when the window is full (patch-aligned; 0 = max_ctx_bytes // 4)
    # @in stop: bytes - Stop as soon as the output ends with this sequence (e.g. b"\xff"); None = never
    # @in top_k: int - Byte top-k (byte mode)
    # @in top_p: float - Byte nucleus mass (byte mode)
    # @in on_byte: callable - Optional streaming callback called with each new byte
    # @in length_prefixed: bool - If True, first 2 generated bytes are uint16_be payload length; stop after exact length (ignores stop byte)
    # @out generated: bytes - prompt + generated bytes
    def generate(self, prompt, n_new_bytes, temperature=0.35, mode="byte", max_ctx_bytes=128, slide_bytes=0,
                 stop=None, top_k=0, top_p=1.0, on_byte=None, length_prefixed=False):
        # @cell Choose a patch-aligned initial window so the first sampled bit sees <= max_ctx_bytes of context
        bpp = self.bpp
        max_full = (max_ctx_bytes // bpp - 1) * bpp  # complete-patch bytes allowed before the current patch
        slide = max(bpp, (slide_bytes or max_ctx_bytes // 4) // bpp * bpp)
        seq = bytearray(prompt)
        prompt_len = len(seq)
        target_new = None
        n_full = len(seq) - len(seq) % bpp
        win_start = max(0, n_full - max_full)
        partial = self.prefill(bytes(seq[win_start:]))
        # @cell Sample byte by byte; push each completed patch through the cached global stack
        for _ in range(n_new_bytes):
            prefix_bits = [int(b) for b in np.unpackbits(np.frombuffer(bytes(partial), dtype=np.uint8))] if partial else []
            if mode == "bit":
                byte = self.sample_byte_bitwise(prefix_bits, temperature)
            else:
                byte = sample_byte(self.byte_logprobs(prefix_bits), temperature, top_k, top_p)
            seq.append(byte)
            partial.append(byte)
            if on_byte is not None:
                on_byte(byte)
            if length_prefixed:
                gen_len = len(seq) - prompt_len
                if gen_len == 2:
                    target_new = 2 + ((seq[prompt_len] << 8) | seq[prompt_len + 1])
                if target_new is not None and gen_len >= target_new:
                    break
            elif stop and seq.endswith(stop):
                break
            # @if the current patch is complete
            if len(partial) == bpp:
                if (len(seq) - win_start) > max_full:
                    win_start += slide
                    partial = self.prefill(bytes(seq[win_start:]))
                else:
                    self.push_patches(bytes(partial))
                    partial = bytearray()
        generated = bytes(seq)
        return generated


# @desc Imports BitLLM (and the reference slow generator) from train_colab_v3.py next to this file.
# @out mod: module - The train_colab_v3 module
# @group Fast Inference | Setup
# @color slate
def import_v3_module():
    path = HERE / "train_colab_v3.py"
    spec = importlib.util.spec_from_file_location("train_colab_v3", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("train_colab_v3", mod)
    spec.loader.exec_module(mod)
    return mod


# @desc Builds BitLLM v3 on CPU/GPU and loads a checkpoint (random init allowed for smoke tests).
# @in ckpt: str - Checkpoint path ("" = random init)
# @in device: str - "cpu" or "cuda"
# @out model: BitLLM - Model in eval mode
# @group Fast Inference | Setup
# @color slate
def load_bitllm(ckpt, device):
    mod = import_v3_module()
    model = mod.BitLLM(patch_size=16, d_global=512, d_local=192, n_global_layers=8, n_local_layers=2, n_heads=8).to(device)
    if ckpt and Path(ckpt).exists():
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in state.items()})
        print(f"Loaded {ckpt}")
    else:
        print(f"[warn] checkpoint '{ckpt}' not found -> random init (outputs will be noise)")
    model = model.eval()
    return model


@torch.inference_mode()
# @desc Checks that cached incremental logits equal full-forward logits bit-for-bit positions (max abs diff).
# @in model: BitLLM - Model
# @in data: bytes - Test byte string (fits in max_patches)
# @out max_diff: float - Max |cached - full| over every bit logit (should be ~1e-5 in fp32)
# @group Fast Inference | Verification
# @color red
def verify_cache_equivalence(model, data):
    gen = KVCacheBitGenerator(model)
    device = gen.device
    bits = torch.from_numpy(np.unpackbits(np.frombuffer(data, dtype=np.uint8)).astype(np.int64)).to(device)[None]
    L = bits.size(1) - bits.size(1) % gen.K
    full = model(bits[:, :L])[0]
    got = []
    for p in range(L // gen.K):
        patch = bits[0, p * gen.K : (p + 1) * gen.K].tolist()
        tok = torch.tensor([[2] + patch[:-1]], dtype=torch.long, device=device)
        got.append(gen._local_logits(tok)[0])
        gen.push_patches(bytes(np.packbits(np.array(patch, dtype=np.uint8))))
    max_diff = float((torch.cat(got) - full).abs().max())
    return max_diff


# @desc Times old full-recompute generate_raw_bytes vs KV-Cache (bit mode) vs KV-Cache + Byte Head on the same prompt.
# @in model: BitLLM - Model
# @in n_bytes: int - Bytes to generate per method
# @out timings: dict - Seconds per byte for each method and speed-ups
# @group Fast Inference | Verification
# @color red
def benchmark(model, n_bytes):
    mod = sys.modules["train_colab_v3"]
    prompt = bytes([0xA9]) + b"<code_qa>\nUser: Write a Python function to reverse a string.\nAssistant:\n"
    gen = KVCacheBitGenerator(model)
    timings = {}
    t0 = time.perf_counter()
    mod.generate_raw_bytes(model, prompt, n_new_bytes=n_bytes, temperature=0.35, max_ctx_bytes=128, use_cache=False)
    timings["old_full_recompute"] = (time.perf_counter() - t0) / n_bytes
    for mode in ("bit", "byte"):
        t0 = time.perf_counter()
        gen.generate(prompt, n_bytes, temperature=0.35, mode=mode, max_ctx_bytes=128)
        timings[f"kv_cache_{mode}"] = (time.perf_counter() - t0) / n_bytes
    for mode in ("bit", "byte"):
        timings[f"speedup_{mode}"] = timings["old_full_recompute"] / timings[f"kv_cache_{mode}"]
    return timings


# @desc Streams generated bytes to stdout as UTF-8 text (multi-byte characters are buffered; 0xFF stop byte is hidden).
# @group Fast Inference | CLI
# @color slate
class Utf8Streamer:
    # @desc Creates an incremental UTF-8 decoder that replaces invalid bytes.
    def __init__(self):
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    # @desc Decodes one byte and prints any completed characters immediately.
    # @in byte: int - Newly generated byte
    def __call__(self, byte):
        if byte != EOF_BYTE:
            sys.stdout.write(self.decoder.decode(bytes([byte])))
            sys.stdout.flush()


# @desc Interactive CPU chat / code / music / image demo and verification CLI for the fast generator.
# @entry
# @group Fast Inference | CLI
# @color slate
def main():
    ap = argparse.ArgumentParser(description="Fast BitLLM v3 generation (KV-Cache + Byte Head)")
    ap.add_argument("task", choices=["chat", "code", "music", "image", "bench", "check"])
    ap.add_argument("prompt", nargs="?", default="")
    ap.add_argument("--ckpt", default=str(HERE / "bitllm_omni_v3_rope.pt"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--temperature", type=float, default=0.35)
    ap.add_argument("--mode", choices=["byte", "bit"], default="byte")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-bytes", type=int, default=200)
    ap.add_argument("--out", default="generated_rgb_fast.png")
    args = ap.parse_args()
    model = load_bitllm(args.ckpt, args.device)
    gen = KVCacheBitGenerator(model)
    stream = Utf8Streamer()

    if args.task == "check":
        rng = np.random.default_rng(0)
        data = bytes([0xA9]) + b"<code_qa>\nUser: hi\n" + bytes(rng.integers(0, 256, 300, dtype=np.uint8))
        print(f"max |cached - full| logit diff: {verify_cache_equivalence(model, data):.2e}")
    elif args.task == "bench":
        for k, v in benchmark(model, args.max_bytes).items():
            print(f"{k:>22}: " + (f"{v * 1000:8.1f} ms/byte" if not k.startswith("speedup") else f"{v:8.1f}x"))
    elif args.task == "image":
        prefix = bytes([0xA6]) + b"<rgb:24x24>\n"
        t0 = time.perf_counter()
        out = gen.generate(prefix, 24 * 24 * 3, temperature=args.temperature if args.temperature != 0.35 else 0.7,
                           mode=args.mode, max_ctx_bytes=128)
        from PIL import Image  # noqa: PLC0415
        arr = np.frombuffer(out[len(prefix) : len(prefix) + 1728], dtype=np.uint8).reshape(24, 24, 3)
        Image.fromarray(arr, mode="RGB").resize((240, 240), Image.Resampling.NEAREST).save(args.out)
        print(f"Saved {args.out} in {time.perf_counter() - t0:.1f}s")
    elif args.task == "music":
        prompt = bytes([0xA5]) + b"<abc>\n" + (args.prompt or "X:1\nM:4/4\nK:G\n").encode()
        sys.stdout.write(prompt[1:].decode())
        gen.generate(prompt, args.max_bytes, args.temperature, args.mode, stop=bytes([EOF_BYTE]),
                     top_p=args.top_p, on_byte=stream)
        print()
    elif args.task == "code":
        prompt = bytes([0xA9]) + f"<code_qa>\nUser: {args.prompt or 'Write a Python function to reverse a string.'}\nAssistant:\n".encode()
        t0 = time.perf_counter()
        out = gen.generate(prompt, args.max_bytes, args.temperature, args.mode, stop=bytes([EOF_BYTE]), top_p=args.top_p)
        print(out[len(prompt):].rstrip(bytes([EOF_BYTE])).decode("utf-8", "replace"))
        print(f"[{len(out) - len(prompt)} bytes in {time.perf_counter() - t0:.2f}s]")
    else:
        print("BitLLM chat (KV-Cache + Byte Head). Empty line to quit.")
        while True:
            try:
                q = input("\nUser: ").strip()
            except EOFError:
                break
            if not q:
                break
            prompt = bytes([0xA8]) + f"<qa>\nUser: {q}\nAssistant: ".encode()
            sys.stdout.write("Assistant: ")
            gen.generate(prompt, args.max_bytes, args.temperature, args.mode, stop=bytes([EOF_BYTE]),
                         top_p=args.top_p, on_byte=stream)
            print()


if __name__ == "__main__":
    main()
