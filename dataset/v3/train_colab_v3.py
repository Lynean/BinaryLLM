"""Omni-Modal BitLLM v3 (~27M params) — RoPE + Domain-Balanced Sampling + Auto CIFAR-10 RGB.

Upload the `dataset/v3/` folder (text_qa.bin, code.bin, music.bin, images_rgb.bin, train_colab_v3.py)
to Google Drive (e.g. /content/drive/MyDrive/BitLLM_v3/) and run:
    %cd /content/drive/MyDrive/BitLLM_v3
    !python train_colab_v3.py
"""

import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

CKPT_PATH = "bitllm_omni_v3_rope.pt"
RESUME = False
USE_CIFAR10 = True
CIFAR_COUNT = 20000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# @desc Precomputes cosine and sine Rotary Positional Embedding (RoPE) tables for arbitrary sequence lengths.
# @in max_len: int - Maximum patch sequence length
# @in d_head: int - Dimension of each attention head (must be even)
# @in device: str - Torch device
# @out rope_tables: tuple - Tuple of (cos, sin) tensors each of shape (1, 1, max_len, d_head // 2)
# @group BitLLM Model | RoPE & Attention
# @color purple
def build_rope_cache(max_len, d_head, device):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_head, 2, device=device).float() / d_head))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    rope_tables = (cos, sin)
    return rope_tables


# @desc Applies Rotary Positional Embedding (RoPE) to a query or key tensor of shape (B, H, P, d_head).
# @in x: Tensor - Query or Key tensor of shape (B, H, P, d_head)
# @in cos: Tensor - Precomputed cosine table (1, 1, max_len, d_head // 2)
# @in sin: Tensor - Precomputed sine table (1, 1, max_len, d_head // 2)
# @out rotated: Tensor - Position-rotated tensor of shape (B, H, P, d_head)
# @group BitLLM Model | RoPE & Attention
# @color purple
def apply_rope(x, cos, sin):
    seq_len = x.size(2)
    c = cos[:, :, :seq_len, :]
    s = sin[:, :, :seq_len, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
    return rotated


# @desc 1D Causal Convolution using strict left-only zero padding (K-1, 0).
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color blue
class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3):
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size)

    # @desc Applies left zero-padding and 1D convolution preserving sequence length.
    # @in x: Tensor - Input feature sequence (B, C, P)
    # @out conv_out: Tensor - Causal convolved features (B, C_out, P)
    def forward(self, x):
        conv_out = self.conv(F.pad(x, (self.pad, 0)))
        return conv_out


# @desc Compresses raw bitstreams (B, L) into patch embeddings (B, P, D) via strided 1D Conv + CausalConv1d.
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color blue
class BitConvEncoder(nn.Module):
    def __init__(self, patch_size=16, d_model=512):
        super().__init__()
        self.bit_emb = nn.Embedding(2, 16)
        self.patch_conv = nn.Conv1d(16, d_model, kernel_size=patch_size, stride=patch_size)
        self.local_causal = CausalConv1d(d_model, d_model, kernel_size=3)
        self.norm = nn.LayerNorm(d_model)

    # @desc Embeds bits, downsamples by patch_size=16, and mixes local past patches causally.
    # @in bit_seq: Tensor - Raw 0/1 bit tensor (B, L)
    # @out patch_embs: Tensor - Normalized patch embeddings (B, P, D)
    def forward(self, bit_seq):
        x = self.bit_emb(bit_seq).transpose(1, 2)
        x = F.gelu(self.patch_conv(x))
        x = x + self.local_causal(x)
        patch_embs = self.norm(x.transpose(1, 2))
        return patch_embs


# @desc Multi-Head Causal Self-Attention with Rotary Positional Embeddings (RoPE) for clean length generalization.
# @group BitLLM Model | RoPE & Attention
# @color purple
class RoPECausalSelfAttention(nn.Module):
    def __init__(self, d_model=512, n_heads=8, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = dropout
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

    # @desc Computes RoPE-rotated multi-head causal attention over patch embeddings.
    # @in x: Tensor - Patch sequence (B, P, D)
    # @in cos: Tensor - Optional RoPE cosine table
    # @in sin: Tensor - Optional RoPE sine table
    # @out attn_out: Tensor - Contextualized patch sequence (B, P, D)
    def forward(self, x, cos=None, sin=None):
        # @cell Project and reshape input into multi-head Q, K, V
        B, P, D = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(B, P, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, P, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, P, self.n_heads, self.d_head).transpose(1, 2)
        # @if rotary positional tables provided
        if cos is not None and sin is not None:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        # @cell Run causal scaled dot-product attention and project output
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        attn_out = self.resid_drop(self.out_proj(out.transpose(1, 2).contiguous().view(B, P, D)))
        return attn_out


# @desc Pre-LayerNorm Transformer block with RoPE Causal Self-Attention and 4x GELU MLP.
# @group BitLLM Model | RoPE & Attention
# @color purple
class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, n_heads=8, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = RoPECausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    # @desc Runs Pre-LN RoPE Attention residual and Pre-LN MLP residual.
    # @in x: Tensor - Input hidden states (B, P, D)
    # @in cos: Tensor - Optional RoPE cosine table
    # @in sin: Tensor - Optional RoPE sine table
    # @out block_out: Tensor - Output hidden states (B, P, D)
    def forward(self, x, cos=None, sin=None):
        x = x + self.attn(self.ln1(x), cos, sin)
        block_out = x + self.mlp(self.ln2(x))
        return block_out


# @desc Local causal Transformer decoding each 16-bit patch into per-bit logits from shifted global context.
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color blue
class LocalBitDecoder(nn.Module):
    def __init__(self, d_global=512, d_local=192, patch_size=16, n_layers=2, n_heads=6, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.global_proj = nn.Linear(d_global, d_local)
        self.bit_emb = nn.Embedding(3, d_local)
        self.bit_pos = nn.Embedding(patch_size, d_local)
        self.blocks = nn.ModuleList([TransformerBlock(d_local, n_heads, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_local)
        self.head = nn.Linear(d_local, 1)

    # @desc Predicts per-bit logits (B, L) using right-shifted local bits conditioned on global_cond.
    # @in global_cond: Tensor - Right-shifted global patch states (B, P, D_global)
    # @in target_bits: Tensor - Raw 0/1 bit tensor (B, L)
    # @out logits: Tensor - Per-bit unnormalized logits (B, L)
    def forward(self, global_cond, target_bits):
        # @cell Right-shift local bits with BOS token and add global patch conditioning
        B, P, _ = global_cond.shape
        K = self.patch_size
        bp = target_bits.view(B * P, K)
        bos = torch.full((B * P, 1), 2, dtype=torch.long, device=target_bits.device)
        x = self.bit_emb(torch.cat([bos, bp[:, :-1]], dim=1))
        x = x + self.bit_pos(torch.arange(K, device=target_bits.device))
        x = x + self.global_proj(global_cond).reshape(B * P, 1, -1)
        # @cell Run local causal blocks and project to per-bit logits
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x)).squeeze(-1).view(B, P * K)
        return logits


# @desc Full ~27M-parameter RoPE Omni-Modal BitLLM supporting Text, Code, Music, and Colored RGB Images.
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color purple
class BitLLM(nn.Module):
    def __init__(self, patch_size=16, d_global=512, d_local=192, n_global_layers=8, n_local_layers=2, n_heads=8, max_patches=512, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.max_bits = max_patches * patch_size
        self.d_head = d_global // n_heads
        self.max_patches = max_patches
        self.encoder = BitConvEncoder(patch_size, d_global)
        self.blocks = nn.ModuleList([TransformerBlock(d_global, n_heads, dropout) for _ in range(n_global_layers)])
        self.ln_f = nn.LayerNorm(d_global)
        self.bos_patch = nn.Parameter(torch.zeros(1, 1, d_global))
        self.decoder = LocalBitDecoder(d_global, d_local, patch_size, n_local_layers, n_heads=6, dropout=dropout)

    # @desc Runs RoPE global Transformer and local bit decoder with Double Right-Shift causality.
    # @in bits: Tensor - Input 0/1 bit tensor (B, L) where L % 16 == 0
    # @in return_loss: bool - If True returns (logits, bce_loss), else returns logits
    # @out output: Tensor - Per-bit logits (B, L) or tuple (logits, loss)
    def forward(self, bits, return_loss=False):
        # @cell Encode bits and run RoPE global causal Transformer over patches
        B, L = bits.shape
        x = self.encoder(bits)
        cos, sin = build_rope_cache(x.size(1), self.d_head, bits.device)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        h = self.ln_f(x)
        # @cell Right-shift global states with BOS patch and decode bit logits
        g_cond = torch.cat([self.bos_patch.expand(B, 1, -1), h[:, :-1, :]], dim=1)
        logits = self.decoder(g_cond, bits)
        # @if loss computation not requested
        if not return_loss:
            return logits
        return logits, F.binary_cross_entropy_with_logits(logits, bits.float())


# @desc Loads the 4 domain shards (text_qa, code, music, images_rgb) and optionally appends 20K CIFAR-10 24x24 RGB images on Colab.
# @in use_cifar10: bool - Whether to auto-download and mix CIFAR-10 RGB images into the images_rgb shard
# @in cifar_count: int - Number of CIFAR-10 images to resize to 24x24 RGB
# @out shards: dict - Mapping from domain name to uint8 numpy array
# @group Data Pipeline | Domain-Balanced Shards
# @color teal
def load_domain_shards(use_cifar10=True, cifar_count=20000):
    shards = {}
    for name in ("text_qa", "code", "music", "images_rgb"):
        shards[name] = np.fromfile(f"{name}.bin", dtype=np.uint8)
        print(f"Loaded {name}.bin: {len(shards[name])/1e6:.2f} MB")

    # @if CIFAR-10 RGB augmentation enabled
    if use_cifar10:
        try:
            from torchvision.datasets import CIFAR10
            ds = CIFAR10(root="/tmp/cifar10", train=True, download=True)
            prefix = bytes([0xA6]) + b"<rgb:24x24>\n"
            eof = bytes([0xFF])
            buf = bytearray(shards["images_rgb"].tobytes())
            for i in range(min(cifar_count, len(ds.data))):
                im = Image.fromarray(ds.data[i], mode="RGB").resize((24, 24), Image.Resampling.BILINEAR)
                buf.extend(prefix)
                buf.extend(im.tobytes())
                buf.extend(eof)
            shards["images_rgb"] = np.frombuffer(buf, dtype=np.uint8)
            print(f"Augmented images_rgb with {cifar_count:,} CIFAR-10 images -> {len(shards['images_rgb'])/1e6:.2f} MB")
        except Exception as exc:
            print(f"Skipping CIFAR-10 augmentation: {exc}")
    return shards


# @desc Samples a domain-balanced batch (25% Text/Q&A, 30% Code, 25% RGB Images, 20% Music) and unpacks to 0/1 bits.
# @in shards: dict - Dict of domain name to uint8 numpy array
# @in is_val: bool - If True samples from last 5% of each shard, else from first 95%
# @in block_bytes: int - Window length in bytes (default 128 bytes = 1024 bits)
# @out batch_bits: Tensor - Balanced 0/1 bit tensor of shape (64, block_bytes * 8) on DEVICE
# @group Data Pipeline | Domain-Balanced Shards
# @color teal
def sample_balanced_batch(shards, is_val=False, block_bytes=128):
    quotas = [("text_qa", 16), ("code", 20), ("images_rgb", 16), ("music", 12)]
    chunks = []
    for name, count in quotas:
        arr = shards[name]
        split = int(len(arr) * 0.95)
        lo, hi = (split, len(arr) - block_bytes) if is_val else (0, split - block_bytes)
        starts = np.random.randint(lo, max(lo + 1, hi), size=count)
        for s in starts:
            chunks.append(arr[s : s + block_bytes])
    raw = np.stack(chunks)
    bits = np.unpackbits(raw, axis=1)
    batch_bits = torch.from_numpy(bits).long().to(DEVICE)
    return batch_bits


@torch.no_grad()
# @desc Autoregressively generates raw bytes bit-by-bit with safe sliding context window capped to trained block_bytes.
# @in model: BitLLM - Trained RoPE BitLLM instance
# @in prompt_bytes: bytes - Initial binary prompt with 1-byte domain header
# @in n_new_bytes: int - Number of bytes to generate
# @in temperature: float - Bit sampling temperature
# @in max_ctx_bytes: int - Sliding context cap in bytes (matches training window to prevent drift)
# @in use_cache: bool - Use the fast KV-Cache + Byte Head generator from bitllm_fast.py (~30x+ faster); False = reference full recompute
# @in mode: str - Fast path sampling: "byte" (exact Byte Head) or "bit" (original per-bit Bernoulli, cached)
# @out generated_bytes: bytes - Prompt + newly generated bytes
# @group Inference | Omni-Modal Generation
# @color green
def generate_raw_bytes(model, prompt_bytes, n_new_bytes=80, temperature=0.35, max_ctx_bytes=128, use_cache=True, mode="byte"):
    # @if fast KV-Cache generator requested and bitllm_fast.py is available next to this file
    if use_cache:
        try:
            from bitllm_fast import KVCacheBitGenerator
        except ImportError:
            KVCacheBitGenerator = None
        if KVCacheBitGenerator is not None:
            generated_bytes = KVCacheBitGenerator(model).generate(prompt_bytes, n_new_bytes, temperature, mode=mode, max_ctx_bytes=max_ctx_bytes)
            return generated_bytes
    # @cell Unpack prompt bytes into bit sequence tensor
    model.eval()
    bits = np.unpackbits(np.frombuffer(prompt_bytes, dtype=np.uint8)).tolist()
    seq = torch.tensor([bits], dtype=torch.long, device=DEVICE)
    K = model.patch_size
    max_ctx_bits = max_ctx_bytes * 8
    # @cell Autoregressively pad to patch boundary and sample one bit per step
    for _ in range(n_new_bytes * 8):
        if seq.size(1) >= max_ctx_bits:
            drop = ((seq.size(1) - max_ctx_bits) // K + 1) * K
            ctx = seq[:, drop:]
        else:
            ctx = seq
        cur = ctx.size(1)
        padded = F.pad(ctx, (0, K - (cur % K)), value=0)
        prob = torch.sigmoid(model(padded)[:, cur] / max(temperature, 1e-5))
        nxt = torch.bernoulli(prob).long().unsqueeze(1)
        seq = torch.cat([seq, nxt], dim=1)
    generated_bytes = bytes(np.packbits(seq.squeeze(0).cpu().numpy().astype(np.uint8)))
    return generated_bytes


# @desc Steers RoPE BitLLM with a domain byte header and UTF-8 prompt to generate text, code, or ABC music.
# @in model: BitLLM - Trained RoPE BitLLM
# @in domain_byte: int - 1-byte domain header (0xA5 Music, 0xA8 Chat Q&A, 0xA9 Code Q&A)
# @in prompt_text: str - Initial UTF-8 prompt
# @in n_new_bytes: int - Number of new bytes to generate
# @in temperature: float - Sampling temperature
# @out decoded_text: str - Decoded UTF-8 output string
# @group Inference | Omni-Modal Generation
# @color green
def generate_domain_text(model, domain_byte, prompt_text, n_new_bytes=96, temperature=0.35):
    out = generate_raw_bytes(model, bytes([domain_byte]) + prompt_text.encode("utf-8"), n_new_bytes, temperature)
    decoded_text = out[1:].decode("utf-8", errors="replace")
    return decoded_text


# @desc Generates a full 24x24 RGB color image bit-by-bit (1,728 bytes) using RoPE + safe sliding window and saves PNG.
# @in model: BitLLM - Trained RoPE BitLLM
# @in out_png: str - Output PNG path
# @in size: int - Image width and height (default 24)
# @in temperature: float - Bit sampling temperature
# @out saved_png: str - Path to saved upscaled 240x240 preview PNG
# @group Inference | Omni-Modal Generation
# @color green
def generate_color_image(model, out_png="generated_rgb_v3.png", size=24, temperature=0.7):
    prefix = bytes([0xA6]) + f"<rgb:{size}x{size}>\n".encode("utf-8")
    out = generate_raw_bytes(model, prefix, n_new_bytes=size * size * 3, temperature=temperature, max_ctx_bytes=128)
    pix = out[len(prefix) : len(prefix) + size * size * 3]
    arr = np.frombuffer(pix, dtype=np.uint8).reshape(size, size, 3)
    Image.fromarray(arr, mode="RGB").resize((240, 240), Image.Resampling.NEAREST).save(out_png)
    print(f"Saved full-frame 24x24 colored image to {out_png}")
    saved_png = out_png
    return saved_png


# @entry
# @desc Trains the ~27M-param RoPE Omni-Modal BitLLM v3 with Domain-Balanced Sampling (25% Text, 30% Code, 25% RGB, 20% Music) and runs 4-domain rollout previews.
# @in steps: int - Total AdamW optimization steps (default 12000)
# @in block_bytes: int - Training window in bytes (default 128 bytes = 1024 bits)
# @out checkpoint: str - Saved checkpoint path
# @note Run on Colab GPU: %cd /content/drive/MyDrive/BitLLM_v3 && !python train_colab_v3.py
# @color amber
def train(steps=12000, block_bytes=128):
    # @cell Load 4 domain shards + optional CIFAR-10 RGB images and initialize RoPE BitLLM
    shards = load_domain_shards(use_cifar10=USE_CIFAR10, cifar_count=CIFAR_COUNT)
    model = BitLLM(patch_size=16, d_global=512, d_local=192, n_global_layers=8, n_local_layers=2, n_heads=8).to(DEVICE)

    # @if resume enabled and checkpoint exists
    if RESUME and os.path.exists(CKPT_PATH):
        model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
        print(f"Resumed weights from {CKPT_PATH}")

    print(f"Device: {DEVICE} | Params: {sum(p.numel() for p in model.parameters()):,}")

    # @cell Setup AdamW optimizer, cosine LR schedule, and AMP GradScaler
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    use_amp = (DEVICE == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # @cell Run domain-balanced mixed-precision training loop with periodic validation
    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        bits = sample_balanced_batch(shards, is_val=False, block_bytes=block_bytes)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            _, loss = model(bits, return_loss=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        # @if evaluation interval reached
        if step == 1 or step % 500 == 0:
            model.eval()
            with torch.no_grad():
                vlosses = [model(sample_balanced_batch(shards, is_val=True, block_bytes=block_bytes), return_loss=True)[1].item() for _ in range(4)]
            vloss = sum(vlosses) / len(vlosses)
            model.train()
            print(f"Step {step:5d}/{steps} | Train: {loss.item():.4f} | Val: {vloss:.4f} | Val BPB: {vloss/math.log(2):.4f} | {time.time()-t0:.1f}s")

        # @if periodic checkpoint interval reached
        if step % 2000 == 0:
            torch.save(model.state_dict(), CKPT_PATH)

    # @cell Save final checkpoint and run 4-domain rollout previews (Chat, Code, Music, RGB Image)
    torch.save(model.state_dict(), CKPT_PATH)
    print(f"Saved weights to {CKPT_PATH}")
    print("\n--- [0xA8 Chat Q&A] ---")
    print(generate_domain_text(model, 0xA8, "<qa>\nUser: Explain what gravity is in one sentence.\nAssistant: ", 96, 0.35))
    print("\n--- [0xA9 Code Q&A] ---")
    print(generate_domain_text(model, 0xA9, "<code_qa>\nUser: Write a Python function to reverse a string.\nAssistant:\n", 96, 0.35))
    print("\n--- [0xA5 Music ABC] ---")
    print(generate_domain_text(model, 0xA5, "<abc>\nX:1\nM:4/4\nK:G\n", 96, 0.45))
    generate_color_image(model, "generated_rgb_v3.png", size=24, temperature=0.7)
    checkpoint = CKPT_PATH
    return checkpoint


if __name__ == "__main__":
    train()
