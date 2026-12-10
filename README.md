# BinaryLLM (BitLLM) — Tokenizer-Free Omni-Modal Bit-Level LLM

A from-scratch **Hierarchical Bit-Level LLM** (`Causal 1D Conv Stem → RoPE Global Patch Transformer → Local Bit Decoder`) that operates directly on raw `0` and `1` bitstreams — with **zero tokenizer** — across text, code, music, colored RGB images, and binary robotics MCP protocols.

---

## Quick Start — Open the Interactive Handbook

Double-click **`open_handbook.bat`** (Windows) to launch the interactive Vietnamese beginner-friendly handbook at `http://localhost:8000/handbook.html` (and the 8-step Google Colab Lab at `http://localhost:8000/index.html`).

Or run manually:
```bash
python -m http.server 8000
# Open http://localhost:8000/handbook.html
```

---

## Architecture

1. **`BitConvEncoder` (Causal 1D Conv Stem):** Embeds raw `0/1` bits, downsamples by `patch_size` (`8` or `16` bits), and applies left-zero-padded `CausalConv1d` to prevent future leakage.
2. **`PatchTransformerBackbone` (Global Context with RoPE):** Pre-LayerNorm Causal Transformer using Rotary Positional Embeddings (`RoPE`) and PyTorch `scaled_dot_product_attention(is_causal=True)`.
3. **`LocalBitDecoder` (Double Right-Shift):** Conditioned on right-shifted global patch states (`[BOS_patch, h_0 .. h_{P-2}]`) and right-shifted local bits (`[BOS_bit, b_0 .. b_{K-2}]`), guaranteeing **0.0 bit-level future leakage**.

---

## Verified Experiments

| Experiment | Params | Data | Key Result |
| :--- | :--- | :--- | :--- |
| **Robotics Binary MCP Protocol** | ~920K | 32-bit framed packets | **100.0%** packet validity, exact angle copy across 32 bits |
| **Binary VLA (Sensor → 7 Actions)** | ~920K | 256-bit episodes + Action Mask | **20/20 (100.0%)** unseen compositional generalization |
| **Camera `(u, v)` → 2-DOF IK** | ~920K | 4,000 2-DOF configs + MSB-Weighted Loss | **0.78°** mean joint angle error (`Δxy = 0.025` on 2.0m arm) |
| **Omni-Modal RoPE BitLLM v3** | **27.1M** | **153 MB** balanced (Text/Q&A, Code, ABC Music, 21.5K 24×24 RGB) | **Val BPB = 0.2685** (0% overfitting: `Train 0.1853` vs `Val 0.1861`), valid Python syntax, playable 4/4 G-major ABC melodies, full-frame 24×24 RGB |

---

## Repository Structure

```text
BinaryLLM/
├── open_handbook.bat           # One-click Windows launcher for the interactive handbook
├── handbook.html               # Interactive beginner-friendly handbook (Chapters 00–09)
├── index.html                  # 8-step interactive Google Colab lab
├── bitllm_project/
│   ├── bitllm.py               # Block-Diagram IDE annotated BitLLM + Robotics VLA (100% coverage)
│   └── .blockide/              # Progressive-disclosure YAML architecture skeleton
└── dataset/
    ├── build_dataset.py        # Multi-domain corpus builder (with entropy & secret filtering)
    ├── build_mega_corpus.py    # 9-domain HuggingFace + local corpus builder
    ├── build_v3_shards.py      # 4-shard domain-balanced builder (Text, Code, Music, Images)
    ├── train_colab.py          # Single-corpus Colab trainer
    └── v3/
        ├── train_colab_v3.py   # 27M RoPE Omni-Modal Domain-Balanced trainer (100% BlockIDE coverage)
        ├── manifest_v3.json    # Shard statistics
        └── .blockide/          # BlockIDE YAML skeleton
```
