"""Batched byte generation for BitLLM: many prompts at once, same model function as bitllm_fast.KVCacheBitGenerator.

Rows with different prompt lengths share one pre-allocated global KV-cache (per-row write position + attention mask).
All rows move in lockstep inside a patch, finished rows are removed from the batch, and the exact Byte Head scores
all 256 next bytes of every row.
"""

import numpy as np
import torch
import torch.nn.functional as F

BYTE_BITS = torch.tensor([[(b >> (7 - i)) & 1 for i in range(8)] for b in range(256)], dtype=torch.long)
TREE_CHUNKS = ((0, 2), (3, 6))


# @desc Rotates queries/keys with one absolute position per row and token.
# @in x: Tensor - (B, H, n, d_head)
# @in cos: Tensor - (max_len, d_head // 2) table
# @in sin: Tensor - (max_len, d_head // 2) table
# @in pos: Tensor - (B, n) absolute positions
# @out rotated: Tensor - Same shape as x
# @group Batched Inference | RoPE
# @color purple
def rope_rows(x, cos, sin, pos):
    c, s = cos[pos].unsqueeze(1).to(x.dtype), sin[pos].unsqueeze(1).to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
    return rotated


# @desc Chooses one byte per row: greedy at temperature 0, otherwise temperature + nucleus sampling.
# @in logp: Tensor - (B, 256) log-probabilities
# @in temperature: float - 0 = argmax
# @in top_p: float - Nucleus mass (1.0 = off)
# @out chosen: Tensor - (B,) byte values
# @group Batched Inference | Byte Head
# @color green
def sample_bytes(logp, temperature, top_p):
    if temperature <= 0:
        chosen = logp.argmax(-1)
    else:
        probs, idx = torch.softmax(logp.float() / temperature, -1).sort(-1, descending=True)
        if top_p < 1.0:
            probs = probs.masked_fill(probs.cumsum(-1) - probs > top_p, 0.0)
        chosen = idx.gather(1, torch.multinomial(probs, 1)).squeeze(1)
    return chosen


# @desc Batched incremental generator for a trained BitLLM with 16-bit patches.
# @group Batched Inference | Generator
# @color blue
class BatchedBitGenerator:
    # @desc Wraps the model and precomputes RoPE tables.
    # @in model: BitLLM - Trained model (weights are shared)
    def __init__(self, model):
        if model.patch_size != 16:
            raise ValueError("BatchedBitGenerator supports 16-bit patches only")
        self.model, self.device = model.eval(), next(model.parameters()).device
        attn = model.blocks[0].attn
        self.n_heads, self.d_head = attn.n_heads, attn.d_head
        inv = 1.0 / (10000.0 ** (torch.arange(0, self.d_head, 2, device=self.device).float() / self.d_head))
        ang = torch.outer(torch.arange(model.max_patches + 1, device=self.device).float(), inv)
        self.cos, self.sin = ang.cos(), ang.sin()
        self.byte_bits = BYTE_BITS.to(self.device)

    # @desc Runs the global stack on n new tokens per row, writing K/V at each row's own positions.
    # @in x: Tensor - (B, n, D) patch tokens
    # @in pos: Tensor - (B, n) absolute patch positions
    # @in prefill: bool - True for the first call (plain causal attention over the new tokens)
    # @out h: Tensor - (B, n, D) final-norm states
    def _global(self, x, pos, prefill):
        B, n, D = x.shape
        rows = torch.arange(B, device=self.device)
        mask = None
        if not prefill:
            width = int(pos.max()) + 1
            mask = (torch.arange(width, device=self.device)[None] <= pos)[:, None, None, :]
        for li, blk in enumerate(self.model.blocks):
            q, k, v = (t.view(B, n, self.n_heads, self.d_head).transpose(1, 2)
                       for t in blk.attn.qkv_proj(blk.ln1(x)).chunk(3, dim=-1))
            q, k = rope_rows(q, self.cos, self.sin, pos), rope_rows(k, self.cos, self.sin, pos)
            ck, cv = self.cache[li]
            if prefill:
                ck[:, :, :n], cv[:, :, :n] = k.to(ck.dtype), v.to(cv.dtype)
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                ck[rows, :, pos[:, 0]], cv[rows, :, pos[:, 0]] = k[:, :, 0].to(ck.dtype), v[:, :, 0].to(cv.dtype)
                out = F.scaled_dot_product_attention(q, ck[:, :, :width].to(q.dtype), cv[:, :, :width].to(q.dtype), attn_mask=mask)
            x = x + blk.attn.out_proj(out.transpose(1, 2).reshape(B, n, D))
            x = x + blk.mlp(blk.ln2(x))
        h = self.model.ln_f(x)
        return h

    # @desc Bits -> patch convolution output, before the causal convolution.
    # @in bits: Tensor - (B, n * 16) 0/1 bits
    # @out pre: Tensor - (B, D, n)
    def _pre(self, bits):
        enc = self.model.encoder
        pre = F.gelu(enc.patch_conv(enc.bit_emb(bits).transpose(1, 2)))
        return pre

    # @desc Encodes and caches the whole patches of every prompt; right padding is harmless because attention is causal.
    # @in prompts: list - Prompt byte strings
    # @in total_patches: int - Cache length
    def _prefill(self, prompts, total_patches):
        B, enc = len(prompts), self.model.encoder
        n_full = [len(p) // 2 for p in prompts]
        P = max(1, max(n_full))
        data = np.zeros((B, P * 2), dtype=np.uint8)
        for i, p in enumerate(prompts):
            data[i, : n_full[i] * 2] = np.frombuffer(p[: n_full[i] * 2], dtype=np.uint8)
        pre = self._pre(torch.from_numpy(np.unpackbits(data, axis=1).astype(np.int64)).to(self.device))
        pad = enc.local_causal.pad
        full = F.pad(pre, (pad, 0))
        tokens = enc.norm((pre + enc.local_causal.conv(full)).transpose(1, 2))
        shape = (B, self.n_heads, total_patches, self.d_head)
        dtype = tokens.dtype if not torch.is_autocast_enabled() else torch.get_autocast_dtype(self.device.type)
        self.cache = [(torch.zeros(shape, device=self.device, dtype=dtype), torch.zeros(shape, device=self.device, dtype=dtype))
                      for _ in self.model.blocks]
        h = self._global(tokens, torch.arange(P, device=self.device).expand(B, P), True)
        self.n = torch.tensor(n_full, device=self.device)
        rows = torch.arange(B, device=self.device)
        bos = self.model.bos_patch.reshape(1, -1).expand(B, -1).to(h.dtype)
        self.cond = torch.where((self.n > 0)[:, None], h[rows, (self.n - 1).clamp(min=0)], bos)
        take = self.n[:, None] + torch.arange(pad, device=self.device)  # last `pad` patches in left-padded coordinates
        self.hist = full.gather(2, take[:, None, :].expand(-1, full.size(1), -1))

    # @desc Pushes one finished patch per row through the encoder and the global stack.
    # @in patch: Tensor - (B, 2) byte values
    def _push(self, patch):
        enc = self.model.encoder
        pre = self._pre(self.byte_bits[patch].flatten(1))
        full = torch.cat([self.hist.to(pre.dtype), pre], dim=2)
        token = enc.norm((pre + enc.local_causal.conv(full)).transpose(1, 2))
        self.hist = full[:, :, 1:]
        self.cond = self._global(token, self.n[:, None], False)[:, 0]
        self.n = self.n + 1

    # @desc Runs the local bit decoder on new tokens with a per-row local cache.
    # @in x: Tensor - (R, n, d_local)
    # @in past: list - Per-layer (K, V) or None
    # @out result: tuple - (logits (R, n), new cache)
    def _local(self, x, past):
        dec, new = self.model.decoder, []
        R, n, d = x.shape
        for li, blk in enumerate(dec.blocks):
            a = blk.attn
            q, k, v = (t.view(R, n, a.n_heads, a.d_head).transpose(1, 2) for t in a.qkv_proj(blk.ln1(x)).chunk(3, dim=-1))
            t = 0
            if past is not None:
                t = past[li][0].size(2)
                k, v = torch.cat([past[li][0], k], 2), torch.cat([past[li][1], v], 2)
            new.append((k, v))
            mask = torch.ones(n, t + n, dtype=torch.bool, device=x.device).tril(t)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + a.out_proj(out.transpose(1, 2).reshape(R, n, d))
            x = x + blk.mlp(blk.ln2(x))
        result = (dec.head(dec.ln_f(x)).squeeze(-1), new)
        return result

    # @desc Exact log-probabilities of all 256 next bytes for every row.
    # @in first: Tensor - (B,) first byte of the current patch, or None when predicting the first byte
    # @out logp: Tensor - (B, 256)
    def _byte_logprobs(self, first):
        dec, B = self.model.decoder, self.cond.size(0)
        g = dec.global_proj(self.cond)
        tok = torch.full((B, 1), 2, dtype=torch.long, device=self.device)
        if first is not None:
            tok = torch.cat([tok, self.byte_bits[first]], dim=1)
        p = tok.size(1) - 1
        logits, past = self._local(dec.bit_emb(tok) + dec.bit_pos.weight[: p + 1] + g[:, None], None)
        levels, width_prev = [logits[:, -1:]], 1
        for a, b in TREE_CHUNKS:
            w, count = b - a + 1, 2 ** (b + 1)
            r = torch.arange(count, device=self.device)
            parent = (torch.arange(B, device=self.device)[:, None] * width_prev + (r >> w)[None]).flatten()
            past = [(k[parent], v[parent]) for k, v in past]
            bits = ((r[:, None] >> torch.arange(w - 1, -1, -1, device=self.device)) & 1).repeat(B, 1)
            x = dec.bit_emb(bits) + dec.bit_pos.weight[p + 1 + a : p + 2 + b] + g.repeat_interleave(count, 0)[:, None]
            lg, past = self._local(x, past)
            lg = lg.view(B, count, w)
            for j in range(a, b + 1):
                levels.append(lg[:, torch.arange(2 ** (j + 1), device=self.device) << (b - j), j - a])
            width_prev = count
        c = torch.arange(256, device=self.device)
        logp = torch.zeros(B, 256, device=self.device)
        for i in range(8):
            li = levels[i][:, c >> (8 - i)].float()
            logp += F.logsigmoid(torch.where(self.byte_bits[:, i] == 1, li, -li))
        return logp

    # @desc Drops finished rows from every per-row tensor.
    # @in keep: Tensor - Indices of the rows that continue
    def _select(self, keep):
        self.cache = [(k[keep], v[keep]) for k, v in self.cache]
        self.n, self.cond, self.hist = self.n[keep], self.cond[keep], self.hist[keep]

    @torch.inference_mode()
    # @desc Generates one continuation per prompt until the stop byte, max_new bytes, or the context limit.
    # @in prompts: list - Prompt byte strings
    # @in max_new: int - Maximum new bytes per prompt
    # @in temperature: float - 0 = greedy
    # @in top_p: float - Nucleus mass
    # @in max_total: int - Context limit in bytes (prompt + new bytes)
    # @in stop: int - Stop byte (ignored when length_prefixed is True)
    # @in length_prefixed: bool - If True, first 2 generated bytes are uint16_be payload length; returns payload without the 2-byte header
    # @out outputs: list - (new bytes without stop/length header, stopped) per prompt
    def generate(self, prompts, max_new, temperature=0.0, top_p=1.0, max_total=1024, stop=0xFF, length_prefixed=False):
        limit = [max(0, min(max_new, max_total - len(p))) for p in prompts]
        out, stopped = [bytearray() for _ in prompts], [False] * len(prompts)
        target = [None] * len(prompts)
        ids = [i for i in range(len(prompts)) if limit[i] > 0]
        if ids:
            self._prefill([prompts[i] for i in ids], max(len(prompts[i]) + limit[i] for i in ids) // 2 + 2)
            forced = torch.tensor([prompts[i][-1] if len(prompts[i]) % 2 else -1 for i in ids], device=self.device)
        while ids:
            first = sample_bytes(self._byte_logprobs(None), temperature, top_p)
            first = torch.where(forced >= 0, forced, first)
            second = sample_bytes(self._byte_logprobs(first), temperature, top_p)
            patch = torch.stack([first, second], 1)
            keep = []
            for row, (pair, was_forced) in enumerate(zip(patch.tolist(), (forced >= 0).tolist())):
                i = ids[row]
                for byte in pair[1:] if was_forced else pair:
                    if not length_prefixed and byte == stop:
                        stopped[i] = True
                        break
                    out[i].append(byte)
                    if length_prefixed:
                        if len(out[i]) == 2:
                            target[i] = 2 + ((out[i][0] << 8) | out[i][1])
                        if target[i] is not None and len(out[i]) >= target[i]:
                            stopped[i] = True
                            break
                    if len(out[i]) >= limit[i]:
                        break
                if not stopped[i] and len(out[i]) < limit[i]:
                    keep.append(row)
            if not keep:
                break
            if len(keep) < len(ids):
                index = torch.tensor(keep, device=self.device)
                self._select(index)
                patch, ids = patch[index], [ids[r] for r in keep]
            self._push(patch)
            forced = torch.full((len(ids),), -1, device=self.device)
        if length_prefixed:
            outputs = [(bytes(o[2:]) if len(o) >= 2 else b"", s) for o, s in zip(out, stopped)]
        else:
            outputs = [(bytes(o), s) for o, s in zip(out, stopped)]
        return outputs
