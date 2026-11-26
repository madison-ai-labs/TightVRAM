#!/usr/bin/env python3
"""Phase G: Requests mit CUPTI-Fenster je Request (Steuerdatei an/aus) und Thread-CPU-Zeiten des Engine-Prozesses.
   phaseg_req.py --url U --engine E --tag T --workload W --ids chat,code --reps N --warmup 1 --max-tokens 256
                 [--ctl /tmp/cupti-on] [--pid ENGINEPID] --out runs.jsonl
Ohne --ctl wird nichts instrumentiert (Kontrolllauf). Nonce vorn im System-Prompt wie iee_bench --nonce."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iee_bench import one_request, summarize

def threads(pid):
    if not pid: return {}
    out = {}
    base = f"/proc/{pid}/task"
    try:
        for t in os.listdir(base):
            try:
                comm = open(f"{base}/{t}/comm").read().strip()
                st = open(f"{base}/{t}/stat").read().rsplit(")", 1)[1].split()
                out[t] = [comm, int(st[11]), int(st[12])]  # utime, stime in Ticks (100/s)
            except OSError: pass
    except OSError: pass
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--engine", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--workload", required=True); ap.add_argument("--ids", required=True)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=256); ap.add_argument("--ctl", default="")
    ap.add_argument("--pid", type=int, default=0); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="m")
    a = ap.parse_args()
    a.insecure = False; a.extra = None
    reqs = {json.loads(l)["id"]: json.loads(l) for l in open(a.workload)}
    with open(a.out, "a") as f:
        for rid in a.ids.split(","):
            for i in range(a.warmup + a.reps):
                kind = "warmup" if i < a.warmup else "rep"
                rr = json.loads(json.dumps(reqs[rid])); rr["max_tokens"] = a.max_tokens
                rr["messages"][0]["content"] = f"Lauf-ID {a.engine}-{rid}-{i}-{int(time.time()*1000)%100000}\n" + rr["messages"][0]["content"]
                th0 = threads(a.pid)
                win = bool(a.ctl) and kind == "rep"
                if win: open(a.ctl, "w").close(); time.sleep(0.03)
                t_rt0 = time.time_ns(); t_mono0 = time.monotonic_ns()
                o = one_request(a, rr, None)
                t_rt1 = time.time_ns()
                if win: os.unlink(a.ctl); time.sleep(0.2)
                th1 = threads(a.pid)
                s = summarize(o)
                rec = {"engine": a.engine, "tag": a.tag, "id": rid, "kind": kind, "i": i, "instrumented": win,
                       "rt_ns": [t_rt0, t_rt1], "mono0_ns": t_mono0, "threads0": th0, "threads1": th1, "summary": s, **o}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                print(f"{a.engine} {a.tag} {rid} {kind}{i} st={o['status']} p={s.get('prompt_tokens')} n={s.get('completion_tokens')} "
                      f"dec={s.get('decode_tps_wall') or 0:.2f} itl50={s.get('itl_p50_ms') or 0:.2f}", flush=True)

if __name__ == "__main__":
    main()
