"""Scaled-up Omni-Modal BitLLM (~15.7M params) for shuffled 6-domain bitllm_corpus.bin (22.68 MB).

Improvements over v1:
  - Shuffled corpus: Train (95%) and Val (5%) share the exact same 6-domain distribution.
  - patch_size = 16 bits (2 bytes/patch): cleaner alignment for text/code/music & divides 1,728-byte RGB images evenly.
  - batch_size = 64, block_bytes = 128, steps = 8000 (~3.0 full epochs = 65.5 MB seen, ~7-8 min on Colab GPU).
  - Auto-resume from checkpoint (`RESUME = True`) + periodic saves every 2,000 steps.
  - Lower sampling temperature (0.35) for crisp bit-level text/code generation.
"""

import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

CORPUS_PATH = "bitllm_mega_corpus.bin"
CKPT_PATH = "bitllm_omni_27m.pt"
RESUME = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# @desc 1D Causal Convolution using strict left-only zero padding (K-1, 0) to prevent future leakage.
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color blue
class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3):
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size)

    # @desc Applies left zero-padding and 1D convolution preserving sequence length.
    # @in x: Tensor - Input feature sequence of shape (B, C, P)
    # @out conv_out: Tensor - Causal convolved features of shape (B, C_out, P)
    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


# @desc Compresses raw bitstreams (B, L) into patch embeddings (B, P, D) via strided 1D Conv + CausalConv1d.
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color blue
class BitConvEncoder(nn.Module):
    def __init__(self, patch_size=16, d_model=384):
        super().__init__()
        self.bit_emb = nn.Embedding(2, 16)
        self.patch_conv = nn.Conv1d(16, d_model, kernel_size=patch_size, stride=patch_size)
        self.local_causal = CausalConv1d(d_model, d_model, kernel_size=3)
        self.norm = nn.LayerNorm(d_model)

    # @desc Embeds bits, downsamples by patch_size=16, and mixes local past patches causally.
    # @in bit_seq: Tensor - Raw 0/1 bit tensor of shape (B, L)
    # @out patch_embs: Tensor - Normalized patch embeddings of shape (B, P, D)
    def forward(self, bit_seq):
        x = self.bit_emb(bit_seq).transpose(1, 2)
        x = F.gelu(self.patch_conv(x))
        x = x + self.local_causal(x)
        return self.norm(x.transpose(1, 2))


# @desc Multi-Head Causal Self-Attention using PyTorch scaled_dot_product_attention(is_causal=True).
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color purple
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model=384, n_heads=8, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = dropout
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

    # @desc Computes multi-head causal attention over patch embeddings.
    # @in x: Tensor - Patch sequence of shape (B, P, D)
    # @out attn_out: Tensor - Contextualized patch sequence of shape (B, P, D)
    def forward(self, x):
        # @cell Project and reshape input into multi-head Q, K, V
        B, P, D = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(B, P, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, P, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, P, self.n_heads, self.d_head).transpose(1, 2)
        # @cell Compute causal scaled dot-product attention and project output
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        return self.resid_drop(self.out_proj(out.transpose(1, 2).contiguous().view(B, P, D)))


# @desc Pre-LayerNorm Transformer block combining CausalSelfAttention and 4x GELU MLP with residuals.
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color purple
class TransformerBlock(nn.Module):
    def __init__(self, d_model=384, n_heads=8, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    # @desc Runs Pre-LN Attention residual and Pre-LN MLP residual.
    # @in x: Tensor - Input hidden states of shape (B, P, D)
    # @out block_out: Tensor - Output hidden states of shape (B, P, D)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


# @desc Local causal Transformer that decodes each 16-bit patch into per-bit logits from shifted global context.
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color blue
class LocalBitDecoder(nn.Module):
    def __init__(self, d_global=384, d_local=192, patch_size=16, n_layers=2, n_heads=6, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.global_proj = nn.Linear(d_global, d_local)
        self.bit_emb = nn.Embedding(3, d_local)
        self.bit_pos = nn.Embedding(patch_size, d_local)
        self.blocks = nn.ModuleList([TransformerBlock(d_local, n_heads, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_local)
        self.head = nn.Linear(d_local, 1)

    # @desc Predicts bit-level logits (B, L) using right-shifted local bits conditioned on global_cond.
    # @in global_cond: Tensor - Right-shifted global patch states of shape (B, P, D_global)
    # @in target_bits: Tensor - Raw 0/1 bit tensor of shape (B, L)
    # @out logits: Tensor - Per-bit unnormalized logits of shape (B, L)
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
        return self.head(self.ln_f(x)).squeeze(-1).view(B, P * K)


# @desc Full 15.7M-parameter Omni-Modal Hierarchical BitLLM (Conv Encoder + Global Transformer + Local Bit Decoder).
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color purple
class BitLLM(nn.Module):
    def __init__(self, patch_size=16, d_global=384, d_local=192, n_global_layers=8, n_local_layers=2, n_heads=8, max_patches=256, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.max_bits = max_patches * patch_size
        self.encoder = BitConvEncoder(patch_size, d_global)
        self.pos_emb = nn.Embedding(max_patches, d_global)
        self.blocks = nn.ModuleList([TransformerBlock(d_global, n_heads, dropout) for _ in range(n_global_layers)])
        self.ln_f = nn.LayerNorm(d_global)
        self.bos_patch = nn.Parameter(torch.zeros(1, 1, d_global))
        self.decoder = LocalBitDecoder(d_global, d_local, patch_size, n_local_layers, n_heads=6, dropout=dropout)

    # @desc Runs end-to-end hierarchical bit prediction and optionally computes Binary Cross-Entropy loss.
    # @in bits: Tensor - Input 0/1 bit tensor of shape (B, L) where L % 16 == 0
    # @in return_loss: bool - If True returns (logits, bce_loss), else returns logits
    # @out output: Tensor - Per-bit logits (B, L) or tuple (logits, loss)
    def forward(self, bits, return_loss=False):
        # @cell Encode bits and run global causal Transformer over patches
        B, L = bits.shape
        x = self.encoder(bits)
        x = x + self.pos_emb(torch.arange(x.size(1), device=bits.device))
        for blk in self.blocks:
            x = blk(x)
        h = self.ln_f(x)
        # @cell Right-shift global states with BOS patch and decode bit logits
        g_cond = torch.cat([self.bos_patch.expand(B, 1, -1), h[:, :-1, :]], dim=1)
        logits = self.decoder(g_cond, bits)
        # @if loss computation not requested
        if not return_loss:
            return logits
        return logits, F.binary_cross_entropy_with_logits(logits, bits.float())


# @desc Randomly slices a batch of byte windows from the memory-mapped corpus and unpacks them into 0/1 bit tensors.
# @in byte_memmap: memmap - Read-only uint8 memory-mapped corpus file
# @in split_start: int - Inclusive byte offset start for train or val split
# @in split_end: int - Exclusive byte offset end for train or val split
# @in batch_size: int - Number of independent windows per batch
# @in block_bytes: int - Window length in bytes (unpacked to 8 * block_bytes bits)
# @out batch_bits: Tensor - Unpacked 0/1 bit tensor of shape (batch_size, block_bytes * 8) on DEVICE
# @group Data Pipeline | Memory-Mapped Sampling
# @color teal
def sample_batch(byte_memmap, split_start, split_end, batch_size=64, block_bytes=128):
    starts = np.random.randint(split_start, split_end - block_bytes, size=batch_size)
    raw = np.stack([byte_memmap[s : s + block_bytes] for s in starts])
    bits = np.unpackbits(raw, axis=1)
    return torch.from_numpy(bits).long().to(DEVICE)


@torch.no_grad()
# @desc Autoregressively generates raw bytes bit-by-bit from an arbitrary binary prompt with temperature sampling.
# @in model: BitLLM - Trained BitLLM instance
# @in prompt_bytes: bytes - Raw binary prompt (typically starts with 1-byte domain header 0xA1..0xA6)
# @in n_new_bytes: int - Number of new bytes to generate (8 * n_new_bytes bit steps)
# @in temperature: float - Sampling temperature (0.35 for text/code, 0.75 for RGB images)
# @out generated_bytes: bytes - Full raw byte sequence (prompt + generated bytes)
# @group Inference | Omni-Modal Generation
# @color green
def generate_raw_bytes(model, prompt_bytes, n_new_bytes=80, temperature=0.35):
    # @cell Unpack prompt bytes into bit sequence tensor
    model.eval()
    bits = np.unpackbits(np.frombuffer(prompt_bytes, dtype=np.uint8)).tolist()
    seq = torch.tensor([bits], dtype=torch.long, device=DEVICE)
    K = model.patch_size
    # @cell Autoregressively pad to patch boundary and sample one bit per step
    max_ctx_bits = 128 * 8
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
    return bytes(np.packbits(seq.squeeze(0).cpu().numpy().astype(np.uint8)))


# @desc Steers BitLLM with a 1-byte domain header (0xA1..0xA5) and UTF-8 prompt to generate text or code.
# @in model: BitLLM - Trained BitLLM instance
# @in domain_byte: int - 1-byte domain framing header (0xA1 YouTube, 0xA2 GitHub, 0xA4 Embedded C)
# @in prompt_text: str - Initial UTF-8 text/code prompt
# @in n_new_bytes: int - Number of bytes to generate
# @in temperature: float - Bit sampling temperature
# @out decoded_text: str - UTF-8 decoded continuation (excluding leading domain header byte)
# @group Inference | Omni-Modal Generation
# @color green
def generate_domain_text(model, domain_byte, prompt_text, n_new_bytes=80, temperature=0.35):
    out = generate_raw_bytes(model, bytes([domain_byte]) + prompt_text.encode("utf-8"), n_new_bytes, temperature)
    return out[1:].decode("utf-8", errors="replace")


# @desc Steers BitLLM with header 0xA6 to generate a 24x24 RGB color image bit-by-bit and save it as PNG.
# @in model: BitLLM - Trained BitLLM instance
# @in out_png: str - Output PNG file path
# @in size: int - Image width and height in pixels (default 24)
# @in temperature: float - Bit sampling temperature
# @out saved_png: None - Saves upscaled 240x240 nearest-neighbor preview PNG to disk
# @group Inference | Omni-Modal Generation
# @color green
def generate_color_image(model, out_png="generated_rgb.png", size=24, temperature=0.75):
    prefix = bytes([0xA6]) + f"<rgb:{size}x{size}>\n".encode("utf-8")
    out = generate_raw_bytes(model, prefix, n_new_bytes=size * size * 3, temperature=temperature)
    pix = out[len(prefix) : len(prefix) + size * size * 3]
    arr = np.frombuffer(pix, dtype=np.uint8).reshape(size, size, 3)
    Image.fromarray(arr, mode="RGB").resize((240, 240), Image.Resampling.NEAREST).save(out_png)
    print(f"Saved colored bit-generated image to {out_png}")


# @entry
# @desc Main Colab GPU training loop for 27M-param Omni-Modal BitLLM on 94MB 9-domain mega corpus with mixed precision, periodic checkpointing, and multi-domain rollout sampling.
# @in steps: int - Total AdamW optimization steps (default 12000 ~ 1.1 epochs on 94MB, or set RESUME=True for more)
# @in batch_size: int - Windows per training step (default 64)
# @in block_bytes: int - Context window in bytes (default 128 bytes = 1024 bits = 64 patches)
# @out checkpoint: None - Saves trained weights to CKPT_PATH and runs Q&A, Code Q&A, Story, and RGB image samples
# @note Upload bitllm_mega_corpus.bin and train_colab.py to Google Colab GPU (or Google Drive) and run `python train_colab.py`.
# @color amber
def train(steps=12000, batch_size=64, block_bytes=128):
    # @cell Memory-map 94MB mega corpus, initialize 27M BitLLM, and optionally resume checkpoint
    data = np.memmap(CORPUS_PATH, dtype=np.uint8, mode="r")
    split = int(len(data) * 0.95)
    model = BitLLM(patch_size=16, d_global=512, d_local=192, n_global_layers=8, n_local_layers=2, n_heads=8).to(DEVICE)

    # @if resume enabled and checkpoint exists
    if RESUME and os.path.exists(CKPT_PATH):
        model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
        print(f"Resumed weights from {CKPT_PATH}")

    print(f"Device: {DEVICE} | Params: {sum(p.numel() for p in model.parameters()):,} | Corpus: {len(data)/1e6:.2f} MB")
    print(f"Total bytes to train on: {(steps * batch_size * block_bytes)/1e6:.1f} MB (~{(steps * batch_size * block_bytes)/split:.1f} epochs)")

    # @cell Setup AdamW optimizer, cosine LR schedule, and AMP GradScaler
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    use_amp = (DEVICE == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # @cell Run mixed-precision training loop with periodic validation and checkpointing
    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        bits = sample_batch(data, 0, split, batch_size=batch_size, block_bytes=block_bytes)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            _, loss = model(bits, return_loss=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        # @if evaluation logging interval reached
        if step == 1 or step % 500 == 0:
            model.eval()
            with torch.no_grad():
                vlosses = [model(sample_batch(data, split, len(data), 64, block_bytes), return_loss=True)[1].item() for _ in range(4)]
            vloss = sum(vlosses) / len(vlosses)
            model.train()
            print(f"Step {step:4d}/{steps} | Train: {loss.item():.4f} | Val: {vloss:.4f} | Val BPB: {vloss/math.log(2):.4f} | {time.time()-t0:.1f}s")

        # @if periodic checkpoint save interval reached
        if step % 2000 == 0:
            torch.save(model.state_dict(), CKPT_PATH)

    # @cell Save final checkpoint and run multi-domain generation previews
    torch.save(model.state_dict(), CKPT_PATH)
    print(f"Saved weights to {CKPT_PATH}")
    print("\n--- Sample [0xA8 Chat Q&A] (temp=0.35) ---")
    print(generate_domain_text(model, 0xA8, "<qa>\nUser: Explain what gravity is in one sentence.\nAssistant: ", n_new_bytes=96, temperature=0.35))
    print("\n--- Sample [0xA9 Code Q&A] (temp=0.35) ---")
    print(generate_domain_text(model, 0xA9, "<code_qa>\nUser: Write a Python function to reverse a string.\nAssistant: ", n_new_bytes=96, temperature=0.35))
    print("\n--- Sample [0xA7 TinyStories] (temp=0.40) ---")
    print(generate_domain_text(model, 0xA7, "<story>\nOnce upon a time, there was a little ", n_new_bytes=96, temperature=0.40))
    generate_color_image(model, "generated_rgb.png", size=24, temperature=0.75)


if __name__ == "__main__":
    train()
