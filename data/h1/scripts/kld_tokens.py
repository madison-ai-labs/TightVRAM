#!/usr/bin/env python3
"""kld_tokens.py - token chunks out of a llama.cpp kld-base file, in poly_logits_dump's input format.

llama-perplexity writes (perplexity.cpp, perplexity() / kl_divergence()):
    "_logits_" (8 bytes) | u32 n_ctx | i32 n_vocab | i32 n_chunk | i32 tokens[n_chunk*n_ctx] | rows...
The tokens are the ORIGINAL tokenisation (a BOS that llama-perplexity puts in position 0 of a chunk at eval time
is NOT stored; --bos-id re-applies it).  Qwen3.x has add_bos=false, so by default nothing is replaced.

Per chunk c (llama scores positions first..n_ctx-2 with first = n_ctx//2, the target of position p is tokens[p+1]):
    cNNN/prompt.txt   tokens[0 .. first]          (first+1 ids; poly reads all but the last one without logits,
                                                   the last one with logits -> row for position `first`)
    cNNN/decode.txt   tokens[first+1 .. n_ctx-2]  (n_ctx-2-first ids; one logits row each, positions first+1..n_ctx-2)
Rows total: 1 + (n_ctx-2-first) = n_ctx-1-first, the same count llama writes per chunk. tokens[n_ctx-1] is only a target.

usage: kld_tokens.py BASE.kld OUTDIR [--n-chunk N] [--bos-id ID]
"""
import argparse, os, struct, sys
import numpy as np


def read_header(path):
    with open(path, "rb") as f:
        if f.read(8) != b"_logits_":
            sys.exit(f"{path}: no '_logits_' magic")
        n_ctx, = struct.unpack("<I", f.read(4))
        n_vocab, n_chunk = struct.unpack("<ii", f.read(8))
        tokens = np.fromfile(f, dtype="<i4", count=n_ctx * n_chunk)
    if tokens.size != n_ctx * n_chunk:
        sys.exit(f"{path}: truncated token block")
    return n_ctx, n_vocab, n_chunk, tokens.reshape(n_chunk, n_ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("outdir")
    ap.add_argument("--n-chunk", type=int, default=0, help="only the first N chunks (default all)")
    ap.add_argument("--bos-id", type=int, default=None, help="put this id at position 0 of every chunk (models with add_bos)")
    a = ap.parse_args()
    n_ctx, n_vocab, n_chunk, tok = read_header(a.base)
    if a.n_chunk:
        n_chunk = min(n_chunk, a.n_chunk)
    first = n_ctx // 2
    os.makedirs(a.outdir, exist_ok=True)
    for c in range(n_chunk):
        t = tok[c].copy()
        if a.bos_id is not None:
            t[0] = a.bos_id
        d = os.path.join(a.outdir, f"c{c:03d}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "prompt.txt"), "w") as f:
            f.write(",".join(map(str, t[: first + 1])) + "\n")
        with open(os.path.join(d, "decode.txt"), "w") as f:
            f.write(",".join(map(str, t[first + 1 : n_ctx - 1])) + "\n")
    print(f"{n_chunk} chunks, n_ctx={n_ctx}, n_vocab={n_vocab}, first={first}: "
          f"prompt {first + 1} ids, decode {n_ctx - 2 - first} ids, rows/chunk {n_ctx - 1 - first} -> {a.outdir}/cNNN/")


if __name__ == "__main__":
    main()
