#!/usr/bin/env python3
# Phase G σ-Auswertung (S1–S3) aus raw/phaseG/sig. Nur Analyse.
import json, glob, os, re, statistics as st
import numpy as np
D = os.path.expanduser("~/src/iee/raw/phaseG/sig"); K_US = 53.0; EXP_B = 1.92e6
def runs(tag):
    out = []
    for l in open(f"{D}/{tag}-runs.jsonl"):
        r = json.loads(l)
        if r["kind"] != "rep": continue
        tm = r["timings"]; cpu = 0
        for tid, v in r["threads1"].items():
            v0 = r["threads0"].get(tid, [v[0], 0, 0])
            if v[0].startswith("strata-experts") or v[0] == "strata-cpu-expe": cpu += (v[1] + v[2]) - (v0[1] + v0[2])
        out.append((tm["predicted_ms"] / tm["predicted_n"], cpu / tm["predicted_n"]))
    return out
def met(tag):
    g = lambda f: {l.split()[0]: float(l.split()[1]) for l in open(f) if l.strip()}
    a, b = g(f"{D}/{tag}-m0.txt"), g(f"{D}/{tag}-m1.txt")
    n = b["strata_completion_tokens_total"] - a["strata_completion_tokens_total"]
    d = {k: (b[k] - a[k]) / n for k in b if k in a}
    return d
def imc(f):
    v = {}
    for l in open(f):
        p = l.strip().split(",")
        if len(p) < 4 or not p[0][:1].isdigit(): continue
        t = float(p[0]); 
        if 1.0 <= t <= 8.6: v.setdefault(p[3].split("/")[1], []).append(float(p[1]) * 1.048576e6 / 0.2 / 1e9)
    return {k: st.mean(x) for k, x in v.items()}
conds = sorted({re.sub(r"-p[12]-runs.jsonl$", "", os.path.basename(f)) for f in glob.glob(f"{D}/*-p?-runs.jsonl")})
R = {}
for c in conds:
    rr, mm, ii, cc = [], [], [], []
    for p in (1, 2):
        t = f"{c}-p{p}"
        if not os.path.exists(f"{D}/{t}-runs.jsonl"): continue
        rr += runs(t); mm.append(met(t)); ii.append(imc(f"{D}/{t}-imc.csv"))
        if os.path.exists(f"{D}/{t}-contend.json"): cc.append(json.load(open(f"{D}/{t}-contend.json")))
    R[c] = {"ms": st.mean(x[0] for x in rr), "ms_sd": st.stdev(x[0] for x in rr) if len(rr) > 1 else 0, "n": len(rr),
            "workerjiff": st.mean(x[1] for x in rr),
            "miss": st.mean(m.get("strata_expert_misses_total", 0) for m in mm),
            "hit": st.mean(m.get("strata_expert_hits_total", 0) for m in mm),
            "imc": {k: st.mean(i[k] for i in ii) for k in ii[0]},
            "h2d": st.mean(x["h2d_gbs"] for x in cc) if cc else 0, "lat50": st.mean(x["lat_ms_p50"] for x in cc) if cc else 0,
            "cpu_gbs": st.mean(x["cpu_read_gbs"] for x in cc) if cc else 0}
base = st.mean(R[c]["ms"] for c in R if c.startswith("base")); bsd = st.pstdev([R[c]["ms"] for c in R if c.startswith("base")])
print(f"Basis {base:.3f} ms/Token (Streuung der 4 Basisblöcke {bsd:.3f}); k = {K_US} us")
print(f"{'Bed.':7s} {'ms/Tok':>7s} {'dT us':>6s} {'H2D GB/s':>8s} {'lat50':>6s} {'Upl/Tok':>7s} {'Miss/Tok':>8s} {'IMC rd':>6s} {'wr':>5s} {'io':>5s} {'cpuGB/s':>7s}")
for c in sorted(R, key=lambda c: (c[:3] != "bas", c)):
    r = R[c]; dT = (r["ms"] - base) * 1e3; up = r["h2d"] * 1e9 / EXP_B * r["ms"] * 1e-3
    r["dT_us"] = dT; r["uploads_per_tok"] = up
    print(f"{c:7s} {r['ms']:7.3f} {dT:6.0f} {r['h2d']:8.2f} {r['lat50']:6.3f} {up:7.1f} {r['miss']:8.1f} {r['imc'].get('data_reads',0):6.2f} {r['imc'].get('data_writes',0):5.2f} {r['imc'].get('io_requests',0):5.2f} {r['cpu_gbs']:7.2f}")
# σ je Rate und linearer Fit
print("\nσ je Rate: σ_DRAM = (dT_L - dT_S)/(Upl·k), σ_PCIe = dT_S/(Upl·k), σ_ges = dT_L/(Upl·k)")
xs, yL, yS = [], [], []
for r_ in ("1", "2", "4", "6", "8", "max"):
    L, S = R.get(f"r{r_}L"), R.get(f"r{r_}S")
    if not L or not S: continue
    up = (L["uploads_per_tok"] + S["uploads_per_tok"]) / 2
    print(f"  r{r_:3s} Upl/Tok {up:5.1f}  σ_ges {L['dT_us']/(up*K_US):6.3f}  σ_PCIe {S['dT_us']/(up*K_US):6.3f}  σ_DRAM {(L['dT_us']-S['dT_us'])/(up*K_US):6.3f}")
    xs.append(up); yL.append(L["dT_us"]); yS.append(S["dT_us"])
def lin(x, y):
    x, y = np.array(x), np.array(y); A = np.vstack([x, np.ones_like(x)]).T; (m, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = 1 - ((y - (m * x + b)) ** 2).sum() / ((y - y.mean()) ** 2).sum(); return m, b, r2
for nm, y in (("groß (DRAM)", yL), ("klein (L3)", yS), ("Differenz", list(np.array(yL) - np.array(yS)))):
    m, b, r2 = lin(xs, y); print(f"  Fit {nm:12s}: dT = {m:6.2f} us/Upload + {b:6.0f} us, R² = {r2:.3f}  -> σ = {m/K_US:.3f}")
print("\nS2 Lastgenerator allein vs. während Decode (GB/s, lat p50 ms):")
for f in sorted(glob.glob(f"{D}/alone-*-contend.json")):
    n = os.path.basename(f)[6:-13]; a = json.load(open(f)); i = imc(f.replace("contend.json", "imc.csv")) if os.path.exists(f.replace("contend.json", "imc.csv")) else {}
    d = R.get(n, {})
    print(f"  {n:6s} allein {a['h2d_gbs']:6.2f} / {a['lat_ms_p50']:.3f}  Decode {d.get('h2d',0):6.2f} / {d.get('lat50',0):.3f}  IMC allein rd {i.get('data_reads',0):.2f} io {i.get('io_requests',0):.2f}")
i = imc(f"{D}/idle-imc.csv"); print(f"  idle IMC rd {i.get('data_reads',0):.2f} wr {i.get('data_writes',0):.2f} io {i.get('io_requests',0):.2f}")
json.dump({"base_ms": base, "base_sd": bsd, "conds": R}, open(f"{D}/../g-sigma-analysis.json", "w"), indent=1)
