#!/usr/bin/env python3
"""Phase F3: Kostenmodell T = s0 + s1·p + k·m an RS-Kalibrierblöcken (chat, code, json × Kontexte × Reps). calib_fit.py RAWDIR"""
import json, sys, os, numpy as np
rows = []
for l in open(os.path.join(sys.argv[1], "rs-runs.jsonl")):
    r = json.loads(l); s = r["summary"]; ab = r["ab"]; n = s["completion_tokens"]
    rows.append((r["arm"], r["block"], r["id"], s["prompt_tokens"], ab["dec_misses"] / (n - 1), 1000 / s["decode_tps_wall"]))
def fit(sel, label):
    X = np.array([[1, p, m] for (_, _, _, p, m, _) in sel]); y = np.array([t for *_, t in sel])
    b, *_ = np.linalg.lstsq(X, y, rcond=None); pr = X @ b; res = y - pr
    print(f"{label}: n={len(sel)} s0={b[0]:.3f} ms  s1={b[1]*1000:.4f} µs/Prompt-Token  k={b[2]*1000:.1f} µs/Miss  "
          f"RMS={np.sqrt((res**2).mean()):.3f} ms  max|res|={abs(res).max():.3f} ms ({abs(res/y).max()*100:.1f} %)")
    for (a, bl, w, p, m, t), q in zip(sel, pr):
        if abs(t - q) / t > 0.03: print(f"   Ausreißer {a} r{bl} {w}: gemessen {t:.2f} ms, Fit {q:.2f} ms")
    return b
b_all = fit(rows, "alle Blöcke (vorab festgelegt)")
b_x = fit([r for r in rows if not (r[0] == "c4096" and r[1] == 1)], "ohne 4K-r1 (Kaltstart, nur Robustheit)")
json.dump({"s0_ms": b_all[0], "s1_ms_per_tok": b_all[1], "k_ms": b_all[2], "fit": "alle RS-Kalibrierblöcke Phase F1",
           "robust_ohne_4k_r1": {"s0_ms": b_x[0], "s1_ms_per_tok": b_x[1], "k_ms": b_x[2]}}, open("raw/phaseF-sim/calib-fit.json", "w"), indent=1)
