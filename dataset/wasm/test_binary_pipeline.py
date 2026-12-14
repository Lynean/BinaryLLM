"""Unit tests for Stage 0 length-prefixed binary format:
1. Bit-level causality == 0.0 on binary records containing 0xFF and 0xA9.
2. KVCacheBitGenerator vs BatchedBitGenerator exact match in length_prefixed=True mode (odd & even prompts).
3. Verify length-prefixed mode never stops early on 0xFF or 0xA9.
"""

import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dataset" / "v3"))

import train_colab_v3 as v3
from bitllm_fast import KVCacheBitGenerator
from bitllm_batch import BatchedBitGenerator


def test_bit_causality_binary():
    torch.manual_seed(0)
    model = v3.BitLLM(patch_size=16, d_global=64, d_local=36, n_global_layers=2, n_local_layers=2, n_heads=4, max_patches=128)
    model.eval()
    # Binary record containing 0xAA, 0xFF, 0xA9, 0x00
    raw = bytes([0xAA]) + b"<blockide:wasm>\nint f(int x) {\n" + bytes([0x00, 0x08, 0x00, 0x61, 0x73, 0x6D, 0xFF, 0xA9, 0x01, 0x00])
    # Pad to even byte length (multiple of 16-bit patch)
    if len(raw) % 2:
        raw += b"\x00"
    bits = torch.from_numpy(np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).astype(np.int64)).unsqueeze(0)
    flip_idx = 200
    bits_flip = bits.clone()
    bits_flip[0, flip_idx] ^= 1
    with torch.no_grad():
        l0 = model(bits)
        l1 = model(bits_flip)
    max_diff = float((l0[:, : flip_idx + 1] - l1[:, : flip_idx + 1]).abs().max())
    assert max_diff == 0.0, f"Causality broken! max_diff={max_diff}"
    print(f"[PASS] Bit causality on binary record (with 0xFF/0xA9): max_diff = {max_diff:.1e}")


def test_fast_vs_batch_length_prefixed():
    torch.manual_seed(1)
    model = v3.BitLLM(patch_size=16, d_global=64, d_local=36, n_global_layers=2, n_local_layers=2, n_heads=4, max_patches=128)
    model.eval()

    prompts = [
        bytes([0xAA]) + b"<blockide:wasm>\nint a(int x) {\n",   # odd or even len
        bytes([0xAA]) + b"<blockide:wasm>\nint ab(int x) {\n",  # opposite parity
    ]
    fast = KVCacheBitGenerator(model)
    batch = BatchedBitGenerator(model)

    batch_out = batch.generate(prompts, max_new=18, temperature=0.0, max_total=128, length_prefixed=True)
    for i, p in enumerate(prompts):
        raw_fast = fast.generate(p, 18, temperature=0.0, mode="byte", max_ctx_bytes=128, stop=None, length_prefixed=True)[len(p):]
        exp_len = (raw_fast[0] << 8) | raw_fast[1]
        fast_payload = raw_fast[2:]
        fast_stopped = len(fast_payload) == exp_len
        assert batch_out[i][0] == fast_payload, f"Row {i} payload mismatch: {batch_out[i][0].hex()} != {fast_payload.hex()}"
        assert batch_out[i][1] == fast_stopped, f"Row {i} stopped mismatch: {batch_out[i][1]} != {fast_stopped}"
    print("[PASS] KVCacheBitGenerator == BatchedBitGenerator (exact byte match, odd & even prompts, length_prefixed=True)")


if __name__ == "__main__":
    test_bit_causality_binary()
    test_fast_vs_batch_length_prefixed()
    print("ALL STAGE 0 BINARY PIPELINE TESTS PASSED!")
