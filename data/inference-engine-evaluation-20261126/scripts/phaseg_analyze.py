#!/usr/bin/env python3
"""Phase G: Zerlegung der Decode-Token-Zeit aus einem CUPTI-Trace (cupti_trace.c) in Komponenten, kritischer Pfad per Sweep-Line.
   phaseg_analyze.py ENGINE(rs|poly) TRACE.tsv [--skip 3] [--json out.json]
Je Token (Grenze = Ende des Token-Abschlusskernels) wird die Wandzeit in disjunkte Intervalle geteilt:
  - läuft mindestens ein Rechenkernel: Zeit anteilig auf die aktiven Rechenkomponenten
  - läuft nur ein Warte-Kernel (RS moe_combine pollt auf die CPU): 'wait_cpu_experts'
  - läuft nur eine Kopie: 'transfer_only'; sonst: 'gpu_idle' (GPU wartet auf Host: Launch, Sync, CPU-Arbeit)
Summe = Wandzeit (geschlossen). Zusätzlich: reine Kernelzeit je Komponente (nicht exklusiv), Kopien je Token."""
import sys, json, argparse, statistics as st
from collections import defaultdict

def load(path):
    K, M, W = [], [], []
    for l in open(path):
        a = l.rstrip("\n").split("\t")
        if a[0] == "K": K.append((int(a[1]), int(a[2]), int(a[5]), a[8]))
        elif a[0] == "M": M.append((int(a[1]), int(a[2]), int(a[3]), int(a[4]), int(a[5])))
        elif a[0] == "W": W.append((a[1], int(a[2])))
    K.sort(); M.sort()
    return K, M, W

# ---------------- Zuordnung RustingStrata (Position im Layer, aus der Kernelfolge; siehe phase-g-profiling.md) -------------
RS_GDN = {"conv_silu", "deltanet_seq", "norm_gate", "conv_state", "ssm_gates", "l2_norm", "conv_seq"}
RS_ATT = {"rms_norm_rope", "attn_decode_256", "attn_merge", "kv_store", "rope_neox"}
def classify_rs(tok):
    """tok: Kernel eines Tokens in Startreihenfolge. Layer enden mit moe_combine."""
    out = []; layer = []
    def flush(layer, final=False):
        if final:
            for k in layer:
                out.append((k, "head" if k[3] in ("gemv_q8_0", "argmax_part", "argmax_rows") else "norm_other"))
            return
        # Router = letzter gemv_f32 vor moe_route; davor: Mixer (Attention oder GDN), danach Shared/Experten
        names = [k[3] for k in layer]
        is_att = any(n in RS_ATT for n in names)
        mixer = "attention" if is_att else "gdn"
        try: r = names.index("moe_route")
        except ValueError: r = len(names)
        g = max([i for i in range(r) if names[i] == "gemv_f32"], default=-1)
        shared_streams = set()
        for i, k in enumerate(layer):
            n = k[3]
            if n == "moe_combine": c = "wait_cpu_experts"
            elif n == "moe_route" or i == g: c = "router"
            elif n.startswith("moe_gemv"): c = "routed_gpu"
            elif i < g:
                c = "norm_other" if n == "rms_norm" else mixer
            elif n == "gemv_q8_0": c = "shared"; shared_streams.add(k[2])
            elif n == "swiglu_q": c = None
            elif n == "rms_norm": c = "norm_other"
            else: c = "norm_other"
            out.append((k, c))
        # swiglu_q: auf dem Stream des Shared Experts → shared, sonst routed
        for j in range(len(out) - len(layer), len(out)):
            k, c = out[j]
            if c is None: out[j] = (k, "shared" if k[2] in shared_streams else "routed_gpu")
    for k in tok:
        layer.append(k)
        if k[3] == "moe_combine": flush(layer); layer = []
    flush(layer, final=True)
    return out

# ---------------- Zuordnung PolyStrata (Namen demangled per c++filt; Phasenfolge je Layer, siehe research/phase-g-poly-decode-path.md) ----
_DM = {}
def short(n):
    if n not in _DM:
        import subprocess, re
        s = subprocess.run(["c++filt", n], capture_output=True, text=True).stdout.strip()
        s = re.sub(r"\(anonymous namespace\)::", "", s).split("(")[0]
        s = re.sub(r"^void ", "", s).replace("strata::", "")
        _DM[n] = s
    return _DM[n]
POLY_ATT = ("head_norm_rope", "store_f16_at", "attn_", "fdec_", "flash_attn", "kv_max", "dequant_ker")
POLY_ROUTED = ("mmvq_slots", "q4_k_mmvq", "q5_k_mmvq", "q6_k_mmvq", "swiglu_clamp_rows", "add_scaled")
def classify_poly(tok):
    """Je Layer: norm → Mixer (bis zur 2. add_rms_norm) → norm → gemv_pair+copy3 (Router, inkl. Router der Folgeschicht und
       Kopie zum Host) → Shared (Graph) → routed GPU (direkt) → axpy (CPU-Summe aus gepinntem Speicher addieren)."""
    out = []; ph = "embed"; nnorm = 0; layer = []
    def close(layer):
        is_att = any(any(a in short(k[3]) for a in POLY_ATT) for k, c in layer)
        for k, c in layer: out.append((k, ("attention" if is_att else "gdn") if c == "mixer" else c))
    for k in tok:
        n = short(k[3])
        if "likeliest" in n or (n.startswith("poly::rms_norm") and ph in ("cpu_add", "routed_gpu")):
            close(layer); layer = []; ph = "head"
        if ph == "head": out.append((k, "head")); continue
        if "add_rms_norm" in n:
            if ph in ("embed", "cpu_add", "routed_gpu", "shared"):
                if layer: close(layer); layer = []
                nnorm = 0
            nnorm += 1; ph = "mixer" if nnorm == 1 else "router"
            layer.append((k, "norm_other")); continue
        if ph == "embed": out.append((k, "embed")); continue
        if "axpy" in n: ph = "cpu_add"; layer.append((k, "cpu_add")); continue
        if any(r in n for r in POLY_ROUTED): ph = "routed_gpu"
        elif ph == "router" and "copy3" in n: layer.append((k, "router")); ph = "shared"; continue
        layer.append((k, ph))
    close(layer)
    return out
def gap_poly(prev_c, next_c):
    if next_c == "cpu_add": return "wait_cpu_experts"   # GPU leer, bis die CPU-Experten fertig sind und axpy startet
    if prev_c == "router": return "host_route"          # Router-Ergebnis zum Host, TopK, Launch Shared/routed
    return "gpu_idle"
def gap_default(prev_c, next_c): return "gpu_idle"

TOKEN_END = {"rs": "argmax_rows", "poly": "likeliest_kernel"}
CLASSIFY = {"rs": classify_rs, "poly": classify_poly}
GAP = {"rs": gap_default, "poly": gap_poly}
WAIT = {"wait_cpu_experts"}

def analyze(eng, K, M, skip=3, token_end=None, classify=None):
    token_end = token_end or TOKEN_END[eng]; classify = classify or CLASSIFY[eng]
    gap = GAP[eng]
    ends = [e for s, e, stm, n in K if token_end in n]
    rows = []
    import bisect
    ks = [k[0] for k in K]; ms = [m[0] for m in M]
    for i in range(skip, len(ends) - 1):
        t0, t1 = ends[i], ends[i + 1]
        if t1 - t0 > 200e6: continue  # Fenstergrenze/Pause zwischen Requests
        tok = K[bisect.bisect_left(ks, t0):bisect.bisect_left(ks, t1)]
        cl = classify(tok)
        ev = []
        for (s, e, stm, n), c in cl: ev.append((max(s, t0), min(e, t1), c))
        cps = [m for m in M[max(0, bisect.bisect_left(ms, t0) - 50):bisect.bisect_left(ms, t1)] if m[1] > t0]
        for m in cps: ev.append((max(m[0], t0), min(m[1], t1), "_copy"))
        acc = defaultdict(float)
        bnd = []
        for a_, b_, c in ev:
            if b_ > a_: bnd.append((a_, 1, c)); bnd.append((b_, -1, c))
        bnd.sort(key=lambda x: (x[0], x[1]))
        cnt = defaultdict(int); prev = t0
        kst = sorted((max(s, t0), min(e, t1), c) for (s, e, stm, n), c in cl)
        import bisect
        starts = [x[0] for x in kst]
        def gaplabel(a_, b_):
            j = bisect.bisect_left(starts, b_)
            nxt = kst[j][2] if j < len(kst) else None
            prv = kst[j - 1][2] if j > 0 else None
            return gap(prv, nxt)
        def account(a_, b_):
            if b_ <= a_: return
            d = (b_ - a_) / 1e3
            comp = [c for c, n in cnt.items() if n > 0 and c not in WAIT and c != "_copy"]
            if comp:
                w = sum(cnt[c] for c in comp)
                for c in comp: acc[c] += d * cnt[c] / w
            elif any(cnt[c] > 0 for c in WAIT): acc["wait_cpu_experts"] += d
            elif cnt["_copy"] > 0: acc["transfer_only"] += d
            else: acc[gaplabel(a_, b_)] += d
        for t, delta, c in bnd:
            account(prev, t); prev = max(prev, t); cnt[c] += delta
        account(prev, t1)
        raw = defaultdict(float)
        for (s, e, stm, n), c in cl: raw[c] += (e - s) / 1e3
        h2d = sum(m[2] for m in cps if m[3] == 1); d2h = sum(m[2] for m in cps if m[3] == 2)
        rows.append({"wall_us": (t1 - t0) / 1e3, "crit": dict(acc), "kernel_us": dict(raw), "n_kernels": len(tok),
                     "n_copies": len(cps), "h2d_bytes": h2d, "d2h_bytes": d2h,
                     "copy_us": sum((min(m[1], t1) - max(m[0], t0)) / 1e3 for m in cps)})
    return rows

def summarize(rows):
    keys = sorted({k for r in rows for k in r["crit"]} | {k for r in rows for k in r["kernel_us"]})
    S = {"tokens": len(rows), "wall_us_median": st.median(r["wall_us"] for r in rows),
         "wall_us_mean": st.mean(r["wall_us"] for r in rows)}
    S["crit_us_mean"] = {k: st.mean(r["crit"].get(k, 0) for r in rows) for k in keys}
    S["kernel_us_mean"] = {k: st.mean(r["kernel_us"].get(k, 0) for r in rows) for k in keys}
    S["closure"] = sum(S["crit_us_mean"].values()) / S["wall_us_mean"]
    for k in ("n_kernels", "n_copies", "h2d_bytes", "d2h_bytes", "copy_us"):
        S[k + "_mean"] = st.mean(r[k] for r in rows)
    return S

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("engine"); ap.add_argument("traces", nargs="+")
    ap.add_argument("--skip", type=int, default=3); ap.add_argument("--json", default="")
    a = ap.parse_args()
    allrows = []
    for t in a.traces:
        K, M, W = load(t); allrows += analyze(a.engine, K, M, a.skip)
    S = summarize(allrows)
    print(f"tokens={S['tokens']} wall median {S['wall_us_median']:.0f} us, mean {S['wall_us_mean']:.0f} us, closure {S['closure']:.3f}")
    print(f"{'Komponente':20s} {'krit. Pfad us':>14s} {'Anteil':>7s} {'Kernelzeit us':>14s}")
    for k in sorted(S["crit_us_mean"], key=lambda k: -S["crit_us_mean"][k]):
        print(f"{k:20s} {S['crit_us_mean'][k]:14.0f} {S['crit_us_mean'][k]/S['wall_us_mean']*100:6.1f}% {S['kernel_us_mean'].get(k,0):14.0f}")
    print(f"Kernel/Token {S['n_kernels_mean']:.0f}, Kopien/Token {S['n_copies_mean']:.1f}, H2D {S['h2d_bytes_mean']/1e6:.2f} MB, "
          f"D2H {S['d2h_bytes_mean']/1e3:.1f} kB, Kopierzeit {S['copy_us_mean']:.0f} us")
    if a.json: json.dump({"summary": S, "rows": allrows}, open(a.json, "w"))

if __name__ == "__main__":
    main()
