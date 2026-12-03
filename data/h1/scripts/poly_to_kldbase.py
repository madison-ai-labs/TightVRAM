#!/usr/bin/env python3
"""poly_to_kldbase.py - poly_logits_dump f32 logits -> llama.cpp-compatible kld-base file.

Input : DIR/cNNN/prompt_logits.f32 (1 row, position n_ctx/2) and DIR/cNNN/decode_logits.f32 (n_ctx-2-first rows),
        made from kld_tokens.py's cNNN/prompt.txt / decode.txt. Raw little-endian float32, row width = engine n_vocab
        (or --vocab N); the width is derived from the file size and only the first n_vocab values are used.
Header: magic, n_ctx, n_vocab, n_chunk and the tokens are copied from --base (an existing llama kld-base file),
        so llama-perplexity --kl-divergence sees the identical token stream.
Rows  : exactly llama.cpp's log_softmax() (perplexity.cpp:79): u16 row of nv = 2*((V+1)//2)+4 entries:
        [float32 scale][float32 min_log_prob] then V u16 q-values (+1 zero pad if V odd);
        logprob_i ~= scale*q_i + min_log_prob; q=0 for logits <= max(min_logit, max_logit-16).
llama stores log-softmax in this quantised form, NOT raw logits. Streamed row by row, RAM ~ a few MB.

usage: poly_to_kldbase.py --base REF.kld --dumps DIR --out OUT.kld [--n-chunk N] [--vocab N]
"""
import argparse, os, struct, sys
import numpy as np


def quantize_row(lg, V):
    """lg: float32[>=V] logits -> (uint16[V+V%2+4]) llama kld row. float32 maths as the C++ code."""
    lg = np.ascontiguousarray(lg[:V], dtype=np.float32)
    mx = lg.max()
    mn = lg.min()
    mn = np.float32(max(mn, np.float32(mx - np.float32(16))))
    se = np.exp(lg - mx, dtype=np.float32).sum(dtype=np.float64)   # expf in float, sum in double
    lse = np.float32(np.log(se))
    min_lp = np.float32(np.float32(mn - mx) - lse)
    scale = np.float32((mx - mn) / np.float32(65535.0))
    out = np.zeros(V + (V & 1) + 4, dtype="<u2")
    out[:4] = np.array([scale, min_lp], dtype="<f4").view("<u2")
    if scale != 0:
        inv = np.float32(1) / scale
        q = np.rint(inv * (lg - mn))                      # nearest_int(): round half to even
        out[4 : 4 + V] = np.where(lg > mn, np.clip(q, 0, 65535), 0).astype("<u2")
    return out


def read_header(path):
    with open(path, "rb") as f:
        if f.read(8) != b"_logits_":
            sys.exit(f"{path}: no '_logits_' magic")
        n_ctx, = struct.unpack("<I", f.read(4))
        n_vocab, n_chunk = struct.unpack("<ii", f.read(8))
        tok = np.fromfile(f, dtype="<i4", count=n_ctx * n_chunk)
    if tok.size != n_ctx * n_chunk:
        sys.exit(f"{path}: truncated token block")
    return n_ctx, n_vocab, n_chunk, tok


def f32_rows(path, rows_expected, V):
    size = os.path.getsize(path)
    if size % (4 * rows_expected):
        sys.exit(f"{path}: {size} bytes is not {rows_expected} rows of float32")
    w = size // 4 // rows_expected
    if w < V:
        sys.exit(f"{path}: row width {w} < n_vocab {V}")
    return np.memmap(path, dtype="<f4", mode="r", shape=(rows_expected, w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-chunk", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=0, help="override n_vocab (default: the header's)")
    a = ap.parse_args()
    n_ctx, V, n_chunk, tok = read_header(a.base)
    if a.vocab:
        V = a.vocab
    first = n_ctx // 2
    n_dec = n_ctx - 2 - first
    n = min(n_chunk, a.n_chunk) if a.n_chunk else n_chunk
    with open(a.out, "wb") as o:
        o.write(b"_logits_")
        o.write(struct.pack("<I", n_ctx))
        o.write(struct.pack("<ii", V, n))
        o.write(tok[: n * n_ctx].astype("<i4").tobytes())
        for c in range(n):
            d = os.path.join(a.dumps, f"c{c:03d}")
            p = f32_rows(os.path.join(d, "prompt_logits.f32"), 1, V)
            q = f32_rows(os.path.join(d, "decode_logits.f32"), n_dec, V)
            for r in range(1 + n_dec):
                row = p[0] if r == 0 else q[r - 1]
                if not np.isfinite(row[:V]).all():
                    sys.exit(f"chunk {c} row {r}: non-finite logits")
                o.write(quantize_row(row, V).tobytes())
            print(f"chunk {c + 1}/{n}", end="\r", file=sys.stderr)
    print(f"\nwrote {a.out}: n_ctx={n_ctx} n_vocab={V} n_chunk={n} rows/chunk={1 + n_dec}", file=sys.stderr)


if __name__ == "__main__":
    main()
