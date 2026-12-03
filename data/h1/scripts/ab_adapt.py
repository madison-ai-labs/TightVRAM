#!/usr/bin/env python3
"""Phase E A/B: ein Block gegen einen laufenden RustingStrata-Server.
Je Workload: /metrics → Probe (max_tokens=1, eigene Nonce) → /metrics → Request → /metrics.
  ab_adapt.py --url http://127.0.0.1:8092 --arm A --block 1 --pid PID --out raw/phaseE-ab/runs.jsonl
"""
import argparse, json, time, sys, os, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iee_bench import one_request, summarize, Sampler

def metrics(url):
    out = {}
    for line in urllib.request.urlopen(url + "/metrics", timeout=30).read().decode().splitlines():
        if line.startswith("strata_"):
            k, v = line.split()[:2]; out[k] = float(v)
    return out

def delta(a, b):
    return {k: b[k] - a.get(k, 0) for k in b if k.endswith("_total")}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--arm", required=True); ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--workload", default="bench/workload-a.jsonl"); ap.add_argument("--ids", default="chat,code,json,ctx16k")
    ap.add_argument("--pid", type=int, default=0); ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=256); ap.add_argument("--model", default="m")
    a = ap.parse_args()
    # Felder, die one_request erwartet
    a.extra = None; a.insecure = False
    reqs = {r["id"]: r for r in (json.loads(l) for l in open(a.workload) if l.strip())}
    smp = Sampler(a.pid, a.out + ".sampler.jsonl", 0.5); smp.start()
    with open(a.out, "a") as f:
        for wid in a.ids.split(","):
            base = reqs[wid]
            def with_nonce(tag):
                rr = json.loads(json.dumps(base))
                rr["messages"][0]["content"] = f"Lauf-ID rs{a.arm}-{wid}-{a.block}-{tag}-{int(time.time()*1000)%100000}\n" + rr["messages"][0]["content"]
                return rr
            m0 = metrics(a.url)
            smp.mark = f"{a.arm}{a.block}:{wid}:probe"
            pr = dict(with_nonce("probe")); pr["max_tokens"] = 1
            po = one_request(a, pr, "")
            m1 = metrics(a.url)
            smp.mark = f"{a.arm}{a.block}:{wid}:rep"
            o = one_request(a, with_nonce("rep"), "")
            m2 = metrics(a.url)
            smp.mark = ""
            s, ps = summarize(o), summarize(po)
            dp, dr = delta(m0, m1), delta(m1, m2)
            hp, mp = dp.get("strata_expert_hits_total", 0), dp.get("strata_expert_misses_total", 0)
            hr, mr = dr.get("strata_expert_hits_total", 0), dr.get("strata_expert_misses_total", 0)
            dh, dm = hr - hp, mr - mp
            n, p = s.get("completion_tokens") or 0, s.get("prompt_tokens") or 0
            ab = {"probe_hits": hp, "probe_misses": mp, "req_hits": hr, "req_misses": mr,
                  "dec_hits": dh, "dec_misses": dm, "dec_hit_rate": dh / (dh + dm) if dh + dm > 0 else None,
                  "req_hit_rate": hr / (hr + mr) if hr + mr else None, "probe_hit_rate": hp / (hp + mp) if hp + mp else None,
                  "dec_lookups_per_tok": (dh + dm) / (n - 1) if n > 1 else None,
                  "probe_lookups_per_tok": (hp + mp) / (ps.get("prompt_tokens") or 1),
                  "probe_prompt_tokens": ps.get("prompt_tokens"), "probe_ttft_s": ps.get("ttft_s"),
                  "delta_probe": dp, "delta_req": dr}
            rec = {"engine": "rs", "arm": a.arm, "block": a.block, "id": wid, "kind": "rep", "summary": s, "ab": ab,
                   "probe": {"status": po["status"], "usage": po.get("usage"), "error": po.get("error")}, **o}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(f"{a.arm}{a.block} {wid} st={o['status']}/{po['status']} p={p} n={n} pre={s.get('prefill_tps_wall') or 0:.0f} "
                  f"dec={s.get('decode_tps_wall') or 0:.2f} dechit={(ab['dec_hit_rate'] or 0)*100:.1f}% "
                  f"reqhit={(ab['req_hit_rate'] or 0)*100:.1f}% lk/tok dec={ab['dec_lookups_per_tok'] or 0:.1f} "
                  f"probe={ab['probe_lookups_per_tok']:.1f} fin={o.get('finish_reason')} {o.get('error', '')[:200]}", flush=True)
    smp.stop.set(); smp.join(2)

if __name__ == "__main__":
    main()
