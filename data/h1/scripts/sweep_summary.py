#!/usr/bin/env python3
"""Phase F1: Auswertung Kontext-Sweep. sweep_summary.py RAWDIR [--json out.json]
RS: rs-runs.jsonl (ab_adapt-Format) + <tag>-server.log (plan/resident/hit/busy/swaps).
Poly: poly-runs.jsonl (iee_bench-Format) + <tag>-server.log ([strata] done: … hit) + <tag>-engine.log (Cache-Größe).
"""
import json, re, sys, os, glob, statistics as st
from collections import defaultdict

D = sys.argv[1]
med = lambda xs: st.median(xs) if xs else None

def rs():
    rows = defaultdict(list)
    for l in open(os.path.join(D, "rs-runs.jsonl")):
        r = json.loads(l)
        ctx = int(r["arm"][1:]); s = r["summary"]; ab = r["ab"]
        n = s["completion_tokens"]
        rows[(ctx, r["id"])].append({"rep": r["block"], "dec": s["decode_tps_wall"], "pre": s["prefill_tps_wall"],
            "p50": s.get("itl_p50_ms"), "p99": s.get("itl_p99_ms"), "hit": ab["dec_hit_rate"],
            "miss_tok": ab["dec_misses"] / (n - 1), "p": s["prompt_tokens"], "n": n})
    blk = {}
    for f in glob.glob(os.path.join(D, "rs-c*-server.log")):
        t = open(f).read(); tag = os.path.basename(f)[:-11]
        m = re.search(r"plan: weights\+state\+scratch (\d+) MB \(KV (\d+) MB .*prefill (\d+) MB\), expert slots (\d+) MB, resident experts (\d+)", t)
        h = re.search(r"expert hit rate ([\d.]+)% \((\d+) misses\), cache swaps (\d+)", t)
        b = re.search(r"worker busy ([\d.]+)", t)
        blk[tag] = {"wss": int(m[1]), "kv": int(m[2]), "prefill": int(m[3]), "slots_mb": int(m[4]), "slots": int(m[5]),
                    "hit_all": float(h[1]) if h else None, "swaps": int(h[3]) if h else None, "busy_us": float(b[1]) if b else None}
    return rows, blk

def poly():
    p = os.path.join(D, "poly-runs.jsonl")
    if not os.path.exists(p): return {}, {}
    rows = defaultdict(list)
    for l in open(p):
        r = json.loads(l)
        if r["kind"] != "rep": continue
        ctx, rep = re.match(r"f-c(\d+)-r(\d+)", r["config"]).groups(); s = r["summary"]
        rows[(int(ctx), r["id"])].append({"rep": int(rep), "dec": s["decode_tps_wall"], "pre": s["prefill_tps_wall"],
            "p50": s.get("itl_p50_ms"), "p99": s.get("itl_p99_ms"), "p": s["prompt_tokens"], "n": s["completion_tokens"], "hit": None})
    blk = {}
    for f in glob.glob(os.path.join(D, "poly-c*-server.log")):
        tag = os.path.basename(f)[:-11]
        hits = [float(x) for x in re.findall(r"expert cache ([\d.]+)% hit", open(f).read())]
        e = os.path.join(D, tag + "-engine.log")
        et = open(e).read() if os.path.exists(e) else ""
        ld = re.search(r"(\d+) of 10240 routed experts in VRAM \(([\d.]+) GiB\)", et)
        cache = [int(x) for x in re.findall(r"the expert cache \d+ -> (\d+) experts", et)]
        blk[tag] = {"hits": hits, "slots_load": int(ld[1]) if ld else None, "cache_after": cache}
        # Requests je Block: warmup chat, code, dann rep chat, code, json → letzte 3 Hit-Zeilen den reps zuordnen
        ctx, rep = re.match(r"poly-c(\d+)-r(\d+)", tag).groups()
        for wid, h in zip(["chat", "code", "json"], hits[-3:]):
            for x in rows.get((int(ctx), wid), []):
                if x["rep"] == int(rep): x["hit"] = h / 100
        for wid, c in zip(["chat", "code", "json"], cache[-3:]):
            for x in rows.get((int(ctx), wid), []):
                if x["rep"] == int(rep): x["slots"] = c
    return rows, blk

def table(name, rows, slots_of):
    print(f"\n## {name}\n")
    print("| Kontext | Workload | Slots | Decode t/s (Werte) | Treffer % | Misses/Token | Prefill t/s | ITL p50/p99 ms |")
    print("|--:|---|--:|--:|--:|--:|--:|--:|")
    for (ctx, wid) in sorted(rows):
        xs = rows[(ctx, wid)]
        f = lambda k: med([x[k] for x in xs if x.get(k) is not None])
        vals = "/".join(f"{x['dec']:.1f}" for x in sorted(xs, key=lambda x: x["rep"]))
        hit = f("hit"); mt = f("miss_tok")
        print(f"| {ctx//1024}K | {wid} | {slots_of(ctx, xs)} | {f('dec'):.1f} ({vals}) | {hit*100 if hit is not None else float('nan'):.1f} | "
              f"{mt if mt is not None else float('nan'):.1f} | {f('pre'):.0f} | {f('p50'):.1f} / {f('p99'):.1f} |")

r_rows, r_blk = rs()
table("RustingStrata", r_rows, lambda ctx, xs: "/".join(sorted({str(v["slots"]) for k, v in r_blk.items() if k.startswith(f"rs-c{ctx}-")})))
print("\nRS je Block:")
for k in sorted(r_blk, key=lambda k: (int(re.search(r"c(\d+)", k)[1]), k)): print(" ", k, r_blk[k])
p_rows, p_blk = poly()
if p_rows:
    table("PolyStrata", p_rows, lambda ctx, xs: "/".join(sorted({str(x.get("slots")) for x in xs})))
    print("\nPoly je Block:")
    for k in sorted(p_blk, key=lambda k: (int(re.search(r"c(\d+)", k)[1]), k)): print(" ", k, p_blk[k])
if "--json" in sys.argv:
    out = {"rs": {f"{c}:{w}": v for (c, w), v in r_rows.items()}, "rs_blocks": r_blk,
           "poly": {f"{c}:{w}": v for (c, w), v in p_rows.items()}, "poly_blocks": p_blk}
    json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
