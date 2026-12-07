# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wai Chung
"""Packed trit rows for the Qwen4Exp PLE n-gram table: one row = D weights (D % 32 == 0; Qwen3.8-Flash-Next 160, Qwen4-35B-A3B 128) =
D/32 groups of 32, one fp16 key per group (max-anchored), codes q in [-L, L], L = (N-1)/2, N = 3 / 9 / 27 (1 / 2 / 3 trits).
Mixed-radix words of 5 digits (digit 0 most significant), NWR = ceil(D / 5) words per row: value j of the row -> word j % NWR,
digit j // NWR (for D = 160: word w carries the 5 values (group k, position w), the original layout). Unused digits (D < 5 * NWR) are 0.
x = ceil(v * 2^W / N^5), v = sum_i u_i N^(4-i), u = q + L; decode 5x: t *= N; u = t >> W; t &= mask.
Row bytes: keys (D/32) x fp16 | lo NWR words (uint8 for N=3, uint16 LE for N=9/27) | hi NWR x uint8 (N=27 only).
  D=160: N=3 42 B, N=9 74 B, N=27 106 B per row.   D=128: N=3 34 B, N=9 60 B, N=27 86 B per row."""
import torch

GR = 32
WBITS = {3: 8, 9: 16, 27: 24}


def _dims(D):
    assert D % GR == 0, D
    return D // GR, -(-D // 5)                                      # groups per row, words per row


def row_bytes(N, D=160):
    NGR, NWR = _dims(D)
    return 2 * NGR + (NWR if N == 3 else 2 * NWR) + (NWR if N == 27 else 0)


def quant_rows(w, N):
    """w [R, D] (bf16/fp32) -> (q [R, D] int32, s [R, D/32] fp16) with g = 32 (key fp16, zero key -> 1)."""
    L = (N - 1) // 2; D = w.shape[-1]; NGR, _ = _dims(D)
    x = w.float().reshape(-1, NGR, GR)
    s = (x.abs().amax(-1) / L).half()
    sf = s.float(); sf = torch.where(sf == 0, torch.ones_like(sf), sf)
    q = (x / sf[..., None]).round().clamp(-L, L).to(torch.int32)
    s = torch.where(s == 0, torch.ones_like(s), s)          # the key actually used (an all-zero group uses key 1)
    return q.reshape(w.shape[0], D), s


def pack_rows(q, s, N):
    """q [R, D] int, s [R, D/32] fp16 -> uint8 [R, row_bytes(N, D)]."""
    W = WBITS[N]; L = (N - 1) // 2; R, D = q.shape; NGR, NWR = _dims(D)
    u = torch.zeros(R, 5 * NWR, dtype=torch.int64, device=q.device)
    u[:, :D] = q.to(torch.int64) + L
    u = u.reshape(R, 5, NWR)                                        # [R, digit, word]
    v = torch.zeros(R, NWR, dtype=torch.int64, device=q.device)
    for i in range(5): v = v * N + u[:, i, :]
    num = v << W; N5 = N ** 5
    x = num // N5 + (num % N5 != 0).to(torch.int64)
    assert int(x.max()) < (1 << W)
    parts = [s.to(torch.float16).contiguous().view(torch.uint8).reshape(R, 2 * NGR)]
    if N == 3:
        parts.append(x.to(torch.uint8))
    else:
        parts.append((x & 0xFFFF).to(torch.int32).to(torch.int16).contiguous().view(torch.uint8).reshape(R, 2 * NWR))
        if N == 27: parts.append(((x >> 16) & 0xFF).to(torch.uint8))
    return torch.cat(parts, 1).contiguous()


def _words(b, N, NGR, NWR):
    if N == 3:
        return b[..., 2 * NGR: 2 * NGR + NWR].to(torch.int32)
    x = b[..., 2 * NGR: 2 * NGR + 2 * NWR].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    if N == 27:
        x = x | (b[..., 2 * NGR + 2 * NWR: 2 * NGR + 3 * NWR].to(torch.int32) << 16)
    return x


def decode_rows(b, N, out_dtype=torch.bfloat16, D=160):
    """b uint8 [..., row_bytes(N, D)] -> values [..., D] = (q * key) in fp32, cast to out_dtype (graph-capturable torch ops)."""
    W = WBITS[N]; L = (N - 1) // 2; mask = (1 << W) - 1; NGR, NWR = _dims(D)
    lead = b.shape[:-1]
    key = b[..., : 2 * NGR].contiguous().view(torch.float16).float()                       # [..., NGR]
    x = _words(b, N, NGR, NWR)
    digs = []
    for _ in range(5):
        x = x * N; digs.append(((x >> W) - L).float()); x = x & mask
    q = torch.stack(digs, -2).reshape(*lead, 5 * NWR)[..., :D].reshape(*lead, NGR, GR)    # value j = digit j // NWR of word j % NWR
    return (q * key[..., None]).reshape(*lead, D).to(out_dtype)


def unpack_rows(b, N, D=160):
    """exact inverse for the gates: -> (q [R, D] int32, s [R, D/32] fp16)."""
    W = WBITS[N]; L = (N - 1) // 2; mask = (1 << W) - 1; NGR, NWR = _dims(D)
    s = b[:, : 2 * NGR].contiguous().view(torch.float16)
    x = _words(b, N, NGR, NWR).to(torch.int64)
    digs = []
    for _ in range(5):
        x = x * N; digs.append((x >> W) - L); x = x & mask
    return torch.stack(digs, 1).reshape(b.shape[0], 5 * NWR)[:, :D].to(torch.int32), s
