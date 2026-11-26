#!/usr/bin/env python3
"""Engine-übergreifender Benchmark über /v1/chat/completions (Streaming).

Nur Standardbibliothek. Läuft auf der Testmaschine gegen localhost, misst Wall-Clock je Chunk.
- Requests aus einer JSONL-Workload (je Zeile {"id","messages","max_tokens", optional "tools","response_format"})
- temperature 0, top_k 1 (greedy), Thinking aus (chat_template_kwargs), stream_options.include_usage
- Sampler-Thread: nvidia-smi + /proc des Server-PIDs + /proc/vmstat (Swap, Major Faults)
Ausgabe: JSONL, eine Zeile pro Request (inkl. Chunk-Zeitstempel) plus eine Sampler-Datei.
"""
import argparse, json, time, threading, subprocess, ssl, http.client, urllib.parse, os, sys, statistics

def read_proc(pid):
    d = {}
    try:
        for line in open(f"/proc/{pid}/status"):
            k, _, v = line.partition(":")
            if k in ("VmRSS", "VmLck", "VmPin", "VmSwap", "VmHWM", "RssAnon", "RssFile", "RssShmem"):
                d[k] = int(v.split()[0])  # kB
        st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        d["majflt"] = int(st[9]); d["utime"] = int(st[11]); d["stime"] = int(st[12])
    except Exception as e:
        d["err"] = str(e)
    return d

def read_vmstat():
    d = {}
    for line in open("/proc/vmstat"):
        k, v = line.split()
        if k in ("pswpin", "pswpout", "pgmajfault"):
            d[k] = int(v)
    for line in open("/proc/meminfo"):
        k, _, v = line.partition(":")
        if k in ("MemAvailable", "Cached", "Mlocked", "SwapFree"):
            d[k] = int(v.split()[0])
    return d

class Sampler(threading.Thread):
    Q = "memory.used,utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current"
    def __init__(self, pid, path, interval):
        super().__init__(daemon=True); self.pid, self.path, self.iv = pid, path, interval
        self.stop = threading.Event(); self.mark = ""
    def run(self):
        with open(self.path, "a") as f:
            while not self.stop.is_set():
                t = time.time()
                try:
                    g = subprocess.run(["nvidia-smi", f"--query-gpu={self.Q}", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, timeout=5).stdout.strip().split(", ")
                except Exception:
                    g = []
                rec = {"t": t, "mark": self.mark, "gpu": g, "vm": read_vmstat()}
                if self.pid: rec["proc"] = read_proc(self.pid)
                try: rec["load"] = open("/proc/loadavg").read().split()[0]
                except Exception: pass
                f.write(json.dumps(rec) + "\n"); f.flush()
                self.stop.wait(self.iv)

def conn_for(url, insecure):
    u = urllib.parse.urlparse(url)
    if u.scheme == "https":
        ctx = ssl.create_default_context();
        if insecure: ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
        return http.client.HTTPSConnection(u.hostname, u.port, context=ctx, timeout=3600), u.path.rstrip("/")
    return http.client.HTTPConnection(u.hostname, u.port, timeout=3600), u.path.rstrip("/")

def one_request(args, req, key):
    body = {"model": args.model, "messages": req["messages"], "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": req.get("max_tokens", args.max_tokens),
            "temperature": 0, "top_p": 1.0, "top_k": 1, "seed": 42,
            "chat_template_kwargs": {"enable_thinking": bool(req.get("think", False))}}
    for k in ("tools", "response_format", "tool_choice"):
        if k in req: body[k] = req[k]
    body.update(args.extra or {})
    data = json.dumps(body).encode()
    c, base = conn_for(args.url, args.insecure)
    hdr = {"Content-Type": "application/json"}
    if key: hdr["Authorization"] = "Bearer " + key
    t0 = time.time()
    c.request("POST", base + "/v1/chat/completions", body=data, headers=hdr)
    r = c.getresponse()
    out = {"status": r.status, "t_send": t0, "chunks": [], "text": "", "reasoning": "", "tool_calls": [], "usage": None,
           "timings": None, "finish_reason": None}
    if r.status != 200:
        out["error"] = r.read().decode(errors="replace")[:2000]; return out
    buf = b""
    while True:
        line = r.readline()
        if not line: break
        line = line.strip()
        if not line.startswith(b"data:"): continue
        payload = line[5:].strip()
        if payload == b"[DONE]": break
        t = time.time()
        try: ev = json.loads(payload)
        except Exception: continue
        if ev.get("usage"): out["usage"] = ev["usage"]
        if ev.get("timings"): out["timings"] = ev["timings"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            piece = (d.get("content") or "")
            rp = d.get("reasoning_content") or d.get("reasoning") or ""
            if piece or rp or d.get("tool_calls"):
                out["chunks"].append([round(t - t0, 6), len(piece) + len(rp)])
            out["text"] += piece; out["reasoning"] += rp
            if d.get("tool_calls"): out["tool_calls"].append(d["tool_calls"])
            if ch.get("finish_reason"): out["finish_reason"] = ch["finish_reason"]
    out["t_end"] = time.time()
    c.close()
    return out

def summarize(o):
    ch = o["chunks"]
    if not ch: return {}
    ttft = ch[0][0]; tl = ch[-1][0]
    u = o.get("usage") or {}
    n = u.get("completion_tokens") or len(ch)
    p = u.get("prompt_tokens")
    itl = [b[0] - a[0] for a, b in zip(ch, ch[1:])]
    s = {"ttft_s": ttft, "ttlt_s": tl, "total_s": o["t_end"] - o["t_send"], "prompt_tokens": p, "completion_tokens": n,
         "n_chunks": len(ch),
         "decode_tps_wall": (n - 1) / (tl - ttft) if tl > ttft and n > 1 else None,
         "prefill_tps_wall": p / ttft if p and ttft > 0 else None}
    if itl:
        q = sorted(itl)
        s.update(itl_p50_ms=1000 * q[len(q) // 2], itl_p95_ms=1000 * q[int(len(q) * .95)], itl_p99_ms=1000 * q[min(len(q) - 1, int(len(q) * .99))])
    return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--engine", required=True)
    ap.add_argument("--config", default="", help="Label der Konfiguration")
    ap.add_argument("--workload", required=True); ap.add_argument("--ids", default="", help="Komma-Liste, leer = alle")
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=256); ap.add_argument("--model", default="m")
    ap.add_argument("--pid", type=int, default=0); ap.add_argument("--out", required=True)
    ap.add_argument("--key-file", default=""); ap.add_argument("--insecure", action="store_true")
    ap.add_argument("--extra", type=json.loads, default=None, help="JSON, wird in den Request-Body gemischt")
    ap.add_argument("--sample-interval", type=float, default=0.5)
    ap.add_argument("--interleave", action="store_true")
    ap.add_argument("--nonce", action="store_true")
    a = ap.parse_args()
    key = open(a.key_file).read().split()[0] if a.key_file else os.environ.get("IEE_API_KEY", "")
    reqs = [json.loads(l) for l in open(a.workload) if l.strip()]
    if a.ids: want = a.ids.split(","); reqs = [r for r in reqs if r["id"] in want]
    smp = Sampler(a.pid, a.out + ".sampler.jsonl", a.sample_interval); smp.start()
    if a.interleave:  # Runde für Runde über alle ids: kein Request folgt auf sich selbst (kein Prefix-Hit, Expertenplatzierung nicht auf genau diesen Prompt trainiert)
        plan = [(r, i) for i in range(a.warmup + a.reps) for r in reqs]
    else:
        plan = [(r, i) for r in reqs for i in range(a.warmup + a.reps)]
    with open(a.out, "a") as f:
        for r, i in plan:
            if True:
                kind = "warmup" if i < a.warmup else "rep"
                smp.mark = f"{r['id']}#{i}"
                rr = r
                if a.nonce:  # eindeutiges Präfix ganz vorn → kein Prefix-/Prompt-Cache-Treffer, jeder Lauf ist ein kalter Prompt
                    rr = json.loads(json.dumps(r))
                    rr["messages"][0]["content"] = f"Lauf-ID {a.engine}-{r['id']}-{i}-{int(time.time()*1000)%100000}\n" + rr["messages"][0]["content"]
                o = one_request(a, rr, key)
                s = summarize(o)
                rec = {"engine": a.engine, "config": a.config, "id": r["id"], "kind": kind, "i": i, "summary": s, **o}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                print(f"{a.engine} {r['id']} {kind}{i} st={o['status']} p={s.get('prompt_tokens')} n={s.get('completion_tokens')} "
                      f"ttft={s.get('ttft_s', 0):.2f}s pre={s.get('prefill_tps_wall') or 0:.0f} dec={s.get('decode_tps_wall') or 0:.2f} "
                      f"p95={s.get('itl_p95_ms', 0):.1f}ms fin={o.get('finish_reason')} {o.get('error', '')[:200]}", flush=True)
                smp.mark = ""
    smp.stop.set(); smp.join(2)

if __name__ == "__main__":
    main()
