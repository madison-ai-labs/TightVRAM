#!/usr/bin/env python3
"""kld_compare.py - compare two llama-format kld-base files (A = reference, B = test).

KL is KL(A||B) per scored token as llama-perplexity computes it: sum over vocab entries with logp_A > -16 of
p_A*(logp_A - logp_B). Here B is ALSO 16-bit-quantised log-softmax (llama uses B's exact logits), so B's tail entries sit at
its floor (min_log_prob); expect a tiny positive bias vs llama's own number (quantisation step ~ (max-min)/65535 <= 2.4e-4 nats).
Top-1: argmax A == argmax B (first max on ties, as llama). Top-5: mean |top5(A) & top5(B)|/5, and fraction where A's top-1
is in B's top-5. PPL: exp(mean NLL of the true next token), NLL from each file's quantised log-prob (tokens below the
-16 floor get the floor value in both files, as in llama's base).
Header (n_ctx, n_vocab, n_chunk, tokens) of both files must match.

usage: kld_compare.py A.kld B.kld [--n-chunk N] [--json]
"""
import argparse, json, struct, sys
import numpy as np


class Kld:
    def __init__(self, path):
        self.f = open(path, "rb")
        if self.f.read(8) != b"_logits_":
            sys.exit(f"{path}: no '_logits_' magic")
        self.n_ctx, = struct.unpack("<I", self.f.read(4))
        self.V, self.n_chunk = struct.unpack("<ii", self.f.read(8))
        self.tok = np.fromfile(self.f, dtype="<i4", count=self.n_ctx * self.n_chunk).reshape(self.n_chunk, self.n_ctx)
        self.nv = 2 * ((self.V + 1) // 2) + 4
        self.first = self.n_ctx // 2
        self.rows = self.n_ctx - 1 - self.first
        self.off = 8 + 12 + 4 * self.n_ctx * self.n_chunk
        import os
        have = (os.path.getsize(path) - self.off) // (2 * self.nv * self.rows)
        self.chunks_present = min(self.n_chunk, have)

    def chunk(self, c, lo=0, hi=None):
        """returns (scale[r], minlp[r], q[r,V]) for rows lo:hi of chunk c"""
        hi = self.rows if hi is None else hi
        pos = self.off + (c * self.rows + lo) * self.nv * 2
        a = np.fromfile(self.f.name, dtype="<u2", count=(hi - lo) * self.nv, offset=pos)
        a = a.reshape(hi - lo, self.nv)
        hdr = np.ascontiguousarray(a[:, :4]).view("<f4")
        return hdr[:, 0], hdr[:, 1], a[:, 4 : 4 + self.V]


def logp(s, m, q):
    return q.astype(np.float32) * s[:, None] + m[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--n-chunk", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    ar = ap.parse_args()
    A, B = Kld(ar.a), Kld(ar.b)
    if (A.n_ctx, A.V, A.n_chunk) != (B.n_ctx, B.V, B.n_chunk) or not np.array_equal(A.tok, B.tok):
        sys.exit("headers differ (n_ctx / n_vocab / n_chunk / tokens): files are not comparable")
    n = min(A.chunks_present, B.chunks_present)
    if ar.n_chunk:
        n = min(n, ar.n_chunk)
    kl, nllA, nllB, t1, t5, t1in5 = [], [], [], [], [], []
    step = 32
    for c in range(n):
        tgt = A.tok[c, A.first + 1 : A.n_ctx]          # target of row r is tokens[first+r+1]
        for lo in range(0, A.rows, step):
            hi = min(A.rows, lo + step)
            sa, ma, qa = A.chunk(c, lo, hi)
            sb, mb, qb = B.chunk(c, lo, hi)
            la, lb = logp(sa, ma, qa), logp(sb, mb, qb)
            pa = np.exp(la)
            term = np.where(la > -16.0, pa * (la - lb), 0.0)
            kl.append(term.sum(axis=1, dtype=np.float64))
            tg = tgt[lo:hi]
            idx = np.arange(hi - lo)
            nllA.append(-la[idx, tg].astype(np.float64))
            nllB.append(-lb[idx, tg].astype(np.float64))
            ia, ib = qa.argmax(axis=1), qb.argmax(axis=1)
            t1.append(ia == ib)
            ta = np.argpartition(-qa.astype(np.int32), 5, axis=1)[:, :5]
            tb = np.argpartition(-qb.astype(np.int32), 5, axis=1)[:, :5]
            t5.append(np.array([len(set(x) & set(y)) / 5 for x, y in zip(ta, tb)]))
            t1in5.append(np.array([i in set(y) for i, y in zip(ia, tb)]))
        print(f"chunk {c + 1}/{n}", end="\r", file=sys.stderr)
    kl, nllA, nllB = np.concatenate(kl), np.concatenate(nllA), np.concatenate(nllB)
    r = dict(
        chunks=n, tokens=int(kl.size),
        kl_mean=float(kl.mean()), kl_p50=float(np.percentile(kl, 50)), kl_p95=float(np.percentile(kl, 95)),
        kl_p99=float(np.percentile(kl, 99)), kl_max=float(kl.max()),
        kl_sem=float(kl.std(ddof=1) / np.sqrt(kl.size)) if kl.size > 1 else 0.0,
        top1_agree=float(np.concatenate(t1).mean()), top5_overlap=float(np.concatenate(t5).mean()),
        a_top1_in_b_top5=float(np.concatenate(t1in5).mean()),
        ppl_a=float(np.exp(nllA.mean())), ppl_b=float(np.exp(nllB.mean())),
        ln_ppl_b_over_a=float(nllB.mean() - nllA.mean()),
    )
    if ar.json:
        print(json.dumps(r, indent=1))
    else:
        for k, v in r.items():
            print(f"{k:18s} {v:.6g}" if isinstance(v, float) else f"{k:18s} {v}")


if __name__ == "__main__":
    main()
