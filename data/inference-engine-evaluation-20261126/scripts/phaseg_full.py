#!/usr/bin/env python3
# Phase G: Auswertung Modus full (Driver/Runtime-API, Syncs, Kopien) je Decode-Token. Nur Analyse.
#   phaseg_full.py ENGINE TRACE [--skip 3]
import sys, re, glob, bisect, argparse
from collections import defaultdict
INC = glob.glob('~/.cache/uv/archive-v0/*/nvidia/cuda_cupti/include')[0]
def cbids(fn, pre):
    d = {}
    for l in open(f"{INC}/{fn}"):
        m = re.match(rf"\s*{pre}(\w+)\s*=\s*(\d+)", l)
        if m: d[int(m.group(2))] = m.group(1)
    return d
DRV = cbids("cupti_driver_cbid.h", "CUPTI_DRIVER_TRACE_CBID_"); RT = cbids("cupti_runtime_cbid.h", "CUPTI_RUNTIME_TRACE_CBID_")
TOKEN_END = {"rs": "argmax_rows", "poly": "likeliest_kernel"}
ap = argparse.ArgumentParser(); ap.add_argument("engine"); ap.add_argument("trace"); ap.add_argument("--skip", type=int, default=3)
a = ap.parse_args()
K, M, S, A = [], [], [], []
for l in open(a.trace):
    f = l.rstrip("\n").split("\t")
    if f[0] == "K": K.append((int(f[1]), int(f[2]), f[8]))
    elif f[0] == "M": M.append((int(f[1]), int(f[2]), int(f[3]), int(f[4]), int(f[5]), int(f[8])))
    elif f[0] == "S": S.append((int(f[1]), int(f[2]), int(f[3])))
    elif f[0] in "RD": A.append((int(f[1]), int(f[2]), f[0], int(f[3]), int(f[4]), int(f[5])))
for L in (K, M, S, A): L.sort()
corrname = {}
for s, e, k, tid, cb, corr in A:
    corrname[corr] = (DRV if k == "D" else RT).get(cb, f"{k}{cb}")
ends = [e for s, e, n in K if TOKEN_END[a.engine] in n]
Ms, Ss, As = [x[0] for x in M], [x[0] for x in S], [x[0] for x in A]
api = defaultdict(lambda: [0, 0.0]); thr = defaultdict(lambda: [0, 0.0]); cp = defaultdict(lambda: [0, 0, 0.0]); sy = defaultdict(lambda: [0, 0.0])
walls = []; n = 0; blk = 0.0
for i in range(a.skip, len(ends) - 1):
    t0, t1 = ends[i], ends[i + 1]
    if t1 - t0 > 200e6: continue
    n += 1; walls.append(t1 - t0)
    for s, e, k, tid, cb, corr in A[bisect.bisect_left(As, t0):bisect.bisect_left(As, t1)]:
        nm = (DRV if k == "D" else RT).get(cb, f"{k}{cb}"); d = (e - s) / 1e3
        api[(k, nm)][0] += 1; api[(k, nm)][1] += d
        thr[(k, tid)][0] += 1; thr[(k, tid)][1] += d
        #[tid][1] += d
        if k == "D" and ("Synchronize" in nm or (("Memcpy" in nm) and "Async" not in nm)): blk += d
    for s, e, b, kind, src, corr in M[bisect.bisect_left(Ms, t0):bisect.bisect_left(Ms, t1)]:
        nm = corrname.get(corr, "?"); key = ({1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}.get(kind, kind), {1: "pageable", 2: "pinned", 3: "device"}.get(src, src), "async" if "Async" in nm else nm)
        cp[key][0] += 1; cp[key][1] += b; cp[key][2] += (e - s) / 1e3
    for s, e, t in S[bisect.bisect_left(Ss, t0):bisect.bisect_left(Ss, t1)]:
        k = {1: "event", 2: "stream-wait", 3: "stream", 4: "ctx"}.get(t, t); sy[k][0] += 1; sy[k][1] += (e - s) / 1e3
walls.sort()
print(f"{a.trace.split('/')[-1]} tokens={n} wall median {walls[len(walls)//2]/1e3:.0f} us mean {sum(walls)/n/1e3:.0f} us")
print(f"host-blockierende Driver-Aufrufe (Synchronize, sync Memcpy): {blk/n:.0f} us/Token")
print("Kopien je Token: Art Quelle Aufruf | Anzahl | Bytes | GPU-us")
for k, v in sorted(cp.items(), key=lambda x: -x[1][1]): print(f"  {k[0]} {k[1]} {k[2]} | {v[0]/n:.1f} | {v[1]/n/1e3:.1f} kB | {v[2]/n:.0f}")
print("Syncs je Token (CUPTI Synchronization): Typ | Anzahl | us")
for k, v in sorted(sy.items(), key=lambda x: -x[1][1]): print(f"  {k} | {v[0]/n:.1f} | {v[1]/n:.0f}")
print("API je Token (Top 14 nach Zeit): Art Name | Anzahl | us")
for k, v in sorted(api.items(), key=lambda x: -x[1][1])[:14]: print(f"  {k[0]} {k[1]} | {v[0]/n:.1f} | {v[1]/n:.0f}")
print("Driver-Aufrufe je Thread: tid | Anzahl | us")
for k, v in sorted(thr.items(), key=lambda x: -x[1][1])[:6]: print(f"  {k} | {v[0]/n:.1f} | {v[1]/n:.0f}")
