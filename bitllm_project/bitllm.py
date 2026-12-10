"""Hierarchical Bit-Level LLM (BitLLM) — Simulink-style Block-Diagram IDE Project."""

from typing import Any
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SENSOR_HDR = 0xE0
ACTION_HDR = 0xF0
OP_MOVE, OP_OPEN, OP_CLOSE, OP_LIFT, OP_DONE = 0x01, 0x02, 0x03, 0x04, 0x05
WEIGHT_TO_FORCE = {1: 40, 2: 80, 3: 120}
OP_NAMES = {
    OP_MOVE: "MOVE_ARM",
    OP_OPEN: "OPEN_GRIPPER",
    OP_CLOSE: "CLOSE_GRIPPER",
    OP_LIFT: "LIFT_ARM",
    OP_DONE: "PLACE_DONE",
}

TRAIN_HISTORY: list[dict[str, float]] = []


# @desc Converts a list of byte integers (0..255) into a flat MSB-first list of 0/1 bits.
# @in raw_bytes: list[int] - Sequence of unsigned 8-bit integer values (0..255)
# @out bit_list: list[int] - Flat list of 0/1 bits of length 8 * len(raw_bytes)
# @example bytes_to_bits([0]) => [0, 0, 0, 0, 0, 0, 0, 0]
# @example bytes_to_bits([240]) => [1, 1, 1, 1, 0, 0, 0, 0]
# @example bytes_to_bits([72]) => [0, 1, 0, 0, 1, 0, 0, 0]
# @group Data Pipeline | Bit & Packet Encoding
# @color teal
def bytes_to_bits(raw_bytes: list[int]) -> list[int]:
    arr = np.array(raw_bytes, dtype=np.uint8)
    unpacked = np.unpackbits(arr)
    bit_list = [int(b) for b in unpacked]
    return bit_list


# @desc Packs a flat MSB-first list of 0/1 bits back into unsigned 8-bit integers (0..255).
# @in bit_list: list[int] - Flat list of 0/1 bits (length must be a multiple of 8)
# @out byte_list: list[int] - Decoded byte values in range 0..255
# @example bits_to_bytes([1, 1, 1, 1, 0, 0, 0, 0]) => [240]
# @example bits_to_bytes([0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1]) => [72, 105]
# @group Data Pipeline | Bit & Packet Encoding
# @color teal
def bits_to_bytes(bit_list: list[int]) -> list[int]:
    arr = np.array(bit_list, dtype=np.uint8)
    packed = np.packbits(arr)
    byte_list = [int(b) for b in packed]
    return byte_list


# @desc Encodes one 256-bit Binary VLA robotics episode (1 Sensor packet + 7 MCP Action packets).
# @in pick_angle: int - Target object pick angle in degrees (0..180)
# @in drop_angle: int - Target bin drop angle in degrees (0..180)
# @in weight: int - Object weight class (1=light/40, 2=medium/80, 3=heavy/120)
# @out episode_bits: list[int] - 256 raw 0/1 bits representing 8 consecutive 32-bit packets
# @example len(build_robot_episode_bits(60, 130, 1)) => 256
# @example bits_to_bytes(build_robot_episode_bits(60, 130, 1)[:32]) => [224, 60, 130, 1]
# @example bits_to_bytes(build_robot_episode_bits(60, 130, 1)[96:128]) => [240, 3, 60, 40]
# @group Data Pipeline | Bit & Packet Encoding
# @color teal
def build_robot_episode_bits(pick_angle: int, drop_angle: int, weight: int) -> list[int]:
    force = WEIGHT_TO_FORCE.get(weight, 80)
    raw_bytes = [
        SENSOR_HDR, pick_angle, drop_angle, weight,
        ACTION_HDR, OP_OPEN, 0, 0,
        ACTION_HDR, OP_MOVE, pick_angle, 0,
        ACTION_HDR, OP_CLOSE, pick_angle, force,
        ACTION_HDR, OP_LIFT, 30, force,
        ACTION_HDR, OP_MOVE, drop_angle, force,
        ACTION_HDR, OP_OPEN, drop_angle, 0,
        ACTION_HDR, OP_DONE, 0, 0,
    ]
    episode_bits = bytes_to_bits(raw_bytes)
    return episode_bits


# @desc Generates a batch of synthetic Binary VLA robotics episodes and an action-only loss mask.
# @in n_episodes: int - Number of 256-bit VLA episodes to generate
# @in seed: int - Random seed for reproducible episode generation
# @out dataset_bundle: dict - Dict with train_bits tensor (N, 256) and action_mask tensor (256,)
# @note First 32 bits (Sensor packet) have loss_mask = 0.0; remaining 224 action bits have loss_mask = 1.0.
# @group Data Pipeline | Bit & Packet Encoding
# @color teal
def make_bit_dataset(n_episodes: int = 128, seed: int = 42) -> dict[str, Any]:
    local_rng = random.Random(seed)
    pick_choices = [20, 40, 60, 80, 100, 120, 140]
    drop_choices = [30, 50, 70, 90, 110, 130, 150]
    rows = []
    for _ in range(n_episodes):
        p_ang = local_rng.choice(pick_choices)
        d_ang = local_rng.choice(drop_choices)
        wt = local_rng.choice([1, 2, 3])
        ep_bits = build_robot_episode_bits(p_ang, d_ang, wt)
        rows.append(ep_bits)
    train_bits = torch.tensor(rows, dtype=torch.long)
    action_mask = torch.cat([torch.zeros(32), torch.ones(224)])
    dataset_bundle = {"train_bits": train_bits, "action_mask": action_mask}
    return dataset_bundle


# @desc 1D Causal Convolution using strict left-only zero padding (K-1, 0) to prevent future leakage.
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color blue
class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)

    # @desc Applies left zero-padding and 1D convolution preserving sequence length.
    # @in x: Tensor - Input feature sequence of shape (B, C, P)
    # @out conv_out: Tensor - Causal convolved features of shape (B, C_out, P)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded = F.pad(x, (self.pad, 0))
        conv_out = self.conv(padded)
        return conv_out


# @desc Compresses raw bitstreams (B, L) into patch embeddings (B, P, D) via strided 1D Conv + CausalConv1d.
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color blue
class BitConvEncoder(nn.Module):
    def __init__(self, patch_size: int = 8, d_model: int = 64):
        super().__init__()
        self.patch_size = patch_size
        self.bit_emb = nn.Embedding(2, 16)
        self.patch_conv = nn.Conv1d(16, d_model, kernel_size=patch_size, stride=patch_size)
        self.local_causal_conv = CausalConv1d(d_model, d_model, kernel_size=3)
        self.norm = nn.LayerNorm(d_model)

    # @desc Embeds bits, downsamples by patch_size, and mixes local past patches causally.
    # @in bit_seq: Tensor - Raw 0/1 bit tensor of shape (B, L)
    # @out patch_embs: Tensor - Normalized patch embeddings of shape (B, P, D)
    def forward(self, bit_seq: torch.Tensor) -> torch.Tensor:
        embedded = self.bit_emb(bit_seq).transpose(1, 2)
        downsampled = F.gelu(self.patch_conv(embedded))
        mixed = downsampled + self.local_causal_conv(downsampled)
        patch_embs = self.norm(mixed.transpose(1, 2))
        return patch_embs


# @desc Multi-Head Causal Self-Attention using PyTorch scaled_dot_product_attention(is_causal=True).
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color purple
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = dropout
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

    # @desc Computes multi-head causal attention over patch embeddings.
    # @in x: Tensor - Patch sequence of shape (B, P, D)
    # @out attn_proj: Tensor - Contextualized patch sequence of shape (B, P, D)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # @cell Project input into multi-head Q, K, V tensors
        bsz, seq_len, dim = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        # @cell Run causal scaled dot-product attention and project output
        attn_raw = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        merged = attn_raw.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        attn_proj = self.resid_drop(self.out_proj(merged))
        return attn_proj


# @desc Pre-LayerNorm Transformer block combining CausalSelfAttention and 4x GELU MLP with residuals.
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color purple
class TransformerBlock(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, mlp_ratio: int = 4, dropout: float = 0.05):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model),
            nn.Dropout(dropout),
        )

    # @desc Runs Pre-LN Attention residual and Pre-LN MLP residual.
    # @in x: Tensor - Input hidden states of shape (B, P, D)
    # @out block_out: Tensor - Output hidden states of shape (B, P, D)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed_1 = self.ln1(x)
        after_attn = x + self.attn(normed_1)
        normed_2 = self.ln2(after_attn)
        block_out = after_attn + self.mlp(normed_2)
        return block_out


# @desc Global causal Transformer backbone over compressed patch embeddings with learned positional embeddings.
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color purple
class PatchTransformerBackbone(nn.Module):
    def __init__(self, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, max_patches: int = 128, dropout: float = 0.05):
        super().__init__()
        self.max_patches = max_patches
        self.pos_emb = nn.Embedding(max_patches, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)

    # @desc Adds positional embeddings and runs stacked TransformerBlocks.
    # @in patch_embs: Tensor - Encoded patch embeddings of shape (B, P, D)
    # @out h_global: Tensor - Global contextualized patch states of shape (B, P, D)
    def forward(self, patch_embs: torch.Tensor) -> torch.Tensor:
        _, num_patches, _ = patch_embs.shape
        assert num_patches <= self.max_patches
        positions = torch.arange(num_patches, device=patch_embs.device)
        hidden = self.drop(patch_embs + self.pos_emb(positions))
        for block in self.blocks:
            hidden = block(hidden)
        h_global = self.ln_f(hidden)
        return h_global


# @desc Local causal Transformer that decodes each patch into patch_size bit logits from shifted global context.
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color blue
class LocalBitDecoder(nn.Module):
    def __init__(self, d_global: int = 64, d_local: int = 32, patch_size: int = 8, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        self.patch_size = patch_size
        self.global_proj = nn.Linear(d_global, d_local)
        self.bit_emb = nn.Embedding(3, d_local)
        self.bit_pos_emb = nn.Embedding(patch_size, d_local)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_local, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_local)
        self.head = nn.Linear(d_local, 1)

    # @desc Predicts bit-level logits (B, L) using right-shifted local bits conditioned on global_cond.
    # @in global_cond: Tensor - Right-shifted global patch states of shape (B, P, D_global)
    # @in target_bits: Tensor - Raw 0/1 bit tensor of shape (B, L)
    # @out logits: Tensor - Per-bit unnormalized logits of shape (B, L)
    def forward(self, global_cond: torch.Tensor, target_bits: torch.Tensor) -> torch.Tensor:
        # @cell Right-shift local bits with BOS token and fuse global patch conditioning
        bsz, num_patches, _ = global_cond.shape
        k = self.patch_size
        bit_patches = target_bits.view(bsz * num_patches, k)
        bos = torch.full((bsz * num_patches, 1), 2, dtype=torch.long, device=target_bits.device)
        shifted_bits = torch.cat([bos, bit_patches[:, :-1]], dim=1)
        cond = self.global_proj(global_cond).reshape(bsz * num_patches, 1, -1)
        pos = torch.arange(k, device=target_bits.device)
        local_hidden = self.bit_emb(shifted_bits) + self.bit_pos_emb(pos) + cond
        # @cell Run local causal blocks and project to per-bit logits
        for block in self.blocks:
            local_hidden = block(local_hidden)
        flat_logits = self.head(self.ln_f(local_hidden)).squeeze(-1)
        logits = flat_logits.view(bsz, num_patches * k)
        return logits


# @desc Full Hierarchical BitLLM combining BitConvEncoder, PatchTransformerBackbone, and LocalBitDecoder.
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color purple
class BitLLM(nn.Module):
    def __init__(
        self,
        patch_size: int = 8,
        d_global: int = 64,
        d_local: int = 32,
        n_global_layers: int = 2,
        n_local_layers: int = 2,
        n_heads: int = 4,
        max_patches: int = 128,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.max_bits = max_patches * patch_size
        self.encoder = BitConvEncoder(patch_size=patch_size, d_model=d_global)
        self.backbone = PatchTransformerBackbone(
            d_model=d_global,
            n_layers=n_global_layers,
            n_heads=n_heads,
            max_patches=max_patches,
            dropout=dropout,
        )
        self.bos_patch = nn.Parameter(torch.zeros(1, 1, d_global))
        self.decoder = LocalBitDecoder(
            d_global=d_global,
            d_local=d_local,
            patch_size=patch_size,
            n_layers=n_local_layers,
            n_heads=n_heads,
            dropout=dropout,
        )

    # @desc Runs end-to-end hierarchical bit prediction with Double Right-Shift strict causality.
    # @in bits: Tensor - Input 0/1 bit tensor of shape (B, L) where L % patch_size == 0
    # @out logits: Tensor - Per-bit prediction logits of shape (B, L)
    def forward(self, bits: torch.Tensor) -> torch.Tensor:
        # @cell Encode raw bits into global contextualized patch states
        bsz, seq_len = bits.shape
        assert seq_len % self.patch_size == 0
        patch_embs = self.encoder(bits)
        h_global = self.backbone(patch_embs)
        # @cell Right-shift global states with BOS patch and decode bit logits
        bos = self.bos_patch.expand(bsz, 1, -1)
        global_cond = torch.cat([bos, h_global[:, :-1, :]], dim=1)
        logits = self.decoder(global_cond, bits)
        return logits


# @desc Instantiates a configured BitLLM model and its AdamW optimizer.
# @in d_global: int - Global Transformer embedding dimension
# @in d_local: int - Local Bit Decoder embedding dimension
# @in lr: float - AdamW learning rate
# @out model_bundle: dict - Dict containing model (BitLLM), optimizer (AdamW), and n_params (int)
# @example build_bitllm_model(32, 16, 1e-3)["n_params"] > 1000 => True
# @group BitLLM Model | Hierarchical Conv + Transformer
# @color blue
def build_bitllm_model(d_global: int = 64, d_local: int = 32, lr: float = 3e-3) -> dict[str, Any]:
    model = BitLLM(
        patch_size=8,
        d_global=d_global,
        d_local=d_local,
        n_global_layers=2,
        n_local_layers=2,
        n_heads=4,
        max_patches=128,
        dropout=0.05,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    n_params = sum(p.numel() for p in model.parameters())
    model_bundle = {"model": model, "optimizer": optimizer, "n_params": n_params}
    return model_bundle


# @desc Computes masked Binary Cross-Entropy loss and Bits-Per-Bit (BPB) metric over active action bits.
# @in logits: Tensor - Predicted per-bit logits of shape (B, L)
# @in target_bits: Tensor - Ground-truth 0/1 bits of shape (B, L)
# @in loss_mask: Tensor - Binary or weighted mask of shape (L,)
# @out loss_metrics: dict - Dict with loss (Tensor scalar) and bpb (float)
# @group Training & Loss | Masked BCE & Optimization
# @color orange
def compute_masked_bce_loss(logits: torch.Tensor, target_bits: torch.Tensor, loss_mask: torch.Tensor) -> dict[str, Any]:
    raw_bce = F.binary_cross_entropy_with_logits(logits, target_bits.float(), reduction="none")
    mask_2d = loss_mask.unsqueeze(0).to(logits.device)
    loss = (raw_bce * mask_2d).sum() / (mask_2d.sum() * logits.size(0))
    bpb = float(loss.item() / math.log(2))
    loss_metrics = {"loss": loss, "bpb": bpb}
    return loss_metrics


# @desc Executes one AdamW gradient step on a batch of bitstreams and logs metrics to TRAIN_HISTORY.
# @in model: BitLLM - Hierarchical BitLLM instance
# @in optimizer: Any - PyTorch AdamW optimizer
# @in batch_bits: Tensor - Batch of 0/1 bit sequences of shape (B, L)
# @in loss_mask: Tensor - Per-bit loss mask of shape (L,)
# @in step_idx: int - 1-based training step counter
# @out step_metrics: dict - Dict with step, loss (float), and bpb (float)
# @group Training & Loss | Masked BCE & Optimization
# @color orange
def train_bitllm_step(model: BitLLM, optimizer: Any, batch_bits: torch.Tensor, loss_mask: torch.Tensor, step_idx: int) -> dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(batch_bits)
    loss_metrics = compute_masked_bce_loss(logits, batch_bits, loss_mask)
    loss = loss_metrics["loss"]
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    step_metrics = {"step": float(step_idx), "loss": float(loss.item()), "bpb": loss_metrics["bpb"]}
    TRAIN_HISTORY.append(step_metrics)
    return step_metrics


# @desc Autoregressively generates new 0/1 bits one at a time conditioned on a bit prompt.
# @in model: BitLLM - Trained BitLLM in eval mode
# @in prompt_bits: list[int] - Initial 0/1 prompt bitstream
# @in n_new_bits: int - Number of new bits to generate
# @in temperature: float - Sampling temperature (near 0.0 for greedy decoding)
# @out generated_bits: list[int] - Full bitstream (prompt + newly generated bits)
# @group Inference & Robotics | Autoregressive Rollout & Verification
# @color green
def generate_bits(model: BitLLM, prompt_bits: list[int], n_new_bits: int = 224, temperature: float = 0.05) -> list[int]:
    # @cell Initialize bit sequence tensor in eval mode
    model.eval()
    seq = torch.tensor([prompt_bits], dtype=torch.long)
    k = model.patch_size
    # @cell Autoregressively pad, predict, and sample one bit per step
    with torch.no_grad():
        for _ in range(n_new_bits):
            ctx = seq[:, -(model.max_bits - k):] if seq.size(1) >= model.max_bits else seq
            cur_len = ctx.size(1)
            pad_len = k - (cur_len % k)
            padded = F.pad(ctx, (0, pad_len), value=0)
            logits = model(padded)
            next_logit = logits[:, cur_len] / max(temperature, 1e-5)
            prob = torch.sigmoid(next_logit)
            next_bit = (prob >= 0.5).long().unsqueeze(1) if temperature <= 0.05 else torch.bernoulli(prob).long().unsqueeze(1)
            seq = torch.cat([seq, next_bit], dim=1)
    generated_bits = [int(b) for b in seq.squeeze(0).tolist()]
    return generated_bits


# @desc Decodes a 256-bit VLA bitstream into structured Sensor and MCP Action packet dicts with validity stats.
# @in bit_list: list[int] - Flat 0/1 bitstream (multiple of 32 bits)
# @out decoded_report: dict - Dict with sensor dict, actions list, and validity_pct (float)
# @example decode_mcp_packets(build_robot_episode_bits(60, 130, 1))["validity_pct"] => 100.0
# @example decode_mcp_packets(build_robot_episode_bits(60, 130, 1))["sensor"] => {"obj_angle": 60, "bin_angle": 130, "weight": 1}
# @group Inference & Robotics | Autoregressive Rollout & Verification
# @color green
def decode_mcp_packets(bit_list: list[int]) -> dict[str, Any]:
    raw_bytes = bits_to_bytes(bit_list)
    sensor = {"obj_angle": raw_bytes[1], "bin_angle": raw_bytes[2], "weight": raw_bytes[3]}
    actions = []
    valid_count = 0
    total_actions = (len(raw_bytes) // 4) - 1
    for i in range(1, len(raw_bytes) // 4):
        hdr, op, ang, frc = raw_bytes[4 * i : 4 * i + 4]
        is_valid = (hdr == ACTION_HDR) and (op in OP_NAMES)
        valid_count += int(is_valid)
        actions.append({
            "valid": is_valid,
            "op": OP_NAMES.get(op, f"UNK(0x{op:02X})"),
            "angle": ang,
            "force": frc,
        })
    validity_pct = (valid_count / max(total_actions, 1)) * 100.0
    decoded_report = {"sensor": sensor, "actions": actions, "validity_pct": validity_pct}
    return decoded_report


# @desc Verifies strict bit-level causality by flipping bit flip_idx and checking past logits 0..flip_idx remain identical.
# @in model: BitLLM - BitLLM instance to audit
# @in sample_bits: list[int] - Single 256-bit sequence
# @in flip_idx: int - Bit index to perturb (must be < len(sample_bits))
# @out causality_ok: bool - True iff max absolute difference on logits[0..flip_idx] is 0.0
# @group Inference & Robotics | Autoregressive Rollout & Verification
# @color green
def verify_bit_causality(model: BitLLM, sample_bits: list[int], flip_idx: int = 100) -> bool:
    model.eval()
    x_orig = torch.tensor([sample_bits], dtype=torch.long)
    x_flip = x_orig.clone()
    x_flip[0, flip_idx] ^= 1
    with torch.no_grad():
        logits_orig = model(x_orig)
        logits_flip = model(x_flip)
    max_diff = float((logits_orig[:, : flip_idx + 1] - logits_flip[:, : flip_idx + 1]).abs().max().item())
    causality_ok = max_diff == 0.0
    return causality_ok


# @entry
# @desc End-to-end BitLLM Robotics Binary VLA pipeline: generate dataset, build model, verify causality, train, and run sensor-only rollout.
# @in n_episodes: int - Number of training episodes
# @in train_steps: int - Number of AdamW training steps
# @in prompt_pick: int - Unseen test pick angle (degrees)
# @in prompt_drop: int - Unseen test drop angle (degrees)
# @in prompt_weight: int - Unseen test object weight class (1..3)
# @out pipeline_report: dict - Summary dict with n_params, causality_ok, final_bpb, and decoded rollout
# @note Run directly via `python bitllm.py` or inspect live in Block-Diagram IDE (`python ide/server.py --open bitllm_project`).
# @color amber
def run_bitllm_pipeline(
    n_episodes: int = 64,
    train_steps: int = 10,
    prompt_pick: int = 60,
    prompt_drop: int = 130,
    prompt_weight: int = 1,
) -> dict[str, Any]:
    # @cell Prepare Binary VLA dataset and BitLLM model
    TRAIN_HISTORY.clear()
    dataset_bundle = make_bit_dataset(n_episodes=n_episodes, seed=42)
    train_bits = dataset_bundle["train_bits"]
    action_mask = dataset_bundle["action_mask"]

    model_bundle = build_bitllm_model(d_global=64, d_local=32, lr=3e-3)
    model = model_bundle["model"]
    optimizer = model_bundle["optimizer"]
    n_params = model_bundle["n_params"]

    # @cell Verify strict bit-level causality before training
    sample_episode = build_robot_episode_bits(prompt_pick, prompt_drop, prompt_weight)
    causality_ok = verify_bit_causality(model, sample_episode, flip_idx=100)

    # @cell Run training loop over Binary VLA dataset
    step_metrics = {"step": 0.0, "loss": 0.0, "bpb": 1.0}
    # @if training steps requested
    if train_steps > 0:
        for step_idx in range(1, train_steps + 1):
            step_metrics = train_bitllm_step(model, optimizer, train_bits, action_mask, step_idx)

    # @cell Run sensor-only autoregressive rollout and decode MCP packets
    sensor_prompt = sample_episode[:32]
    generated_bits = generate_bits(model, sensor_prompt, n_new_bits=224, temperature=0.05)
    decoded_report = decode_mcp_packets(generated_bits)

    pipeline_report = {
        "n_params": n_params,
        "causality_ok": causality_ok,
        "final_bpb": step_metrics["bpb"],
        "history_len": len(TRAIN_HISTORY),
        "validity_pct": decoded_report["validity_pct"],
        "decoded_report": decoded_report,
    }
    return pipeline_report


if __name__ == "__main__":
    result = run_bitllm_pipeline(n_episodes=32, train_steps=5)
    print(f"BitLLM Params: {result['n_params']:,} | Causality OK: {result['causality_ok']} | Final BPB: {result['final_bpb']:.4f}")
    print(f"Rollout Validity: {result['validity_pct']:.1f}% | Sensor: {result['decoded_report']['sensor']}")
