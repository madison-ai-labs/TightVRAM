#!/usr/bin/env python3
"""Reclaim-Serie: je Instanz RssShmem bei „bereit“, Swap-Out nach Ladeende, PSI, TTFT im ersten Request, Ladezeit, Experten-Puffer.
Burst = Swap-Out nach Ladeende > 16 MiB oder TTFT im ersten Request > 1,5 s.
usage: reclaim-auswertung.py <label-dir>"""
import csv, glob, json, os, re, statistics as st, sys

R = sys.argv[1]
ev = open(f"{R}/ereignisse.txt").read().splitlines()


def feld(zeile, k):
    m = re.search(rf"\b{k}=(\S+)", zeile)
    return m[1] if m else None


rows = []
for js in sorted(glob.glob(f"{R}/*-verlauf.csv"), key=lambda p: int(os.path.basename(p).split("-")[0])):
    run = os.path.basename(js)[:-len("-verlauf.csv")]
    var = run.split("-", 1)[1]
    zeilen = [x for x in ev if f" {run} " in x]
    start = next((x for x in zeilen if " start " in x), "")
    bereit = next((x for x in zeilen if " bereit nach " in x), "")
    ab = next((x for x in zeilen if "ABBRUCH" in x or "beendet beim Laden" in x), "")
    d = {"run": run, "var": var, "cat": feld(start, "cat"), "gguf_start": feld(start, "gguf_cache"), "swap_start": feld(start, "swap"), "abbruch": ab.split(run, 1)[1].strip() if ab else ""}
    m = re.search(r"bereit nach ([\d.]+) s", bereit)
    d["laden"] = float(m[1]) if m else None
    d["shm_bereit"] = int(feld(bereit, "rssshmem") or -1)
    d["gguf_bereit"] = feld(bereit, "gguf_cache")
    d["free_bereit"] = feld(bereit, "free")
    po0 = int(feld(bereit, "pswpout") or -1)
    v = list(csv.DictReader(open(js)))
    nach = [r for r in v if r["step"] != "laden"]
    if po0 >= 0 and nach:
        po = [int(r["pswpout"]) for r in nach if r["pswpout"].isdigit()]
        d["so_nach"] = (max(po) - po0) / 256 if po else None
        pf = [int(r["psi_full_us"]) for r in nach if r["psi_full_us"].isdigit()]
        d["psi_full"] = (pf[-1] - pf[0]) / 1000 if pf else None
        lad = [int(r["pswpout"]) for r in v if r["step"] == "laden" and r["pswpout"].isdigit()]
        d["so_laden"] = (po0 - lad[0]) / 256 if lad else None
        d["avail_min"] = min(int(r["avail"]) for r in nach if r["avail"].isdigit())
        d["swap_ende"] = int(nach[-1]["swap"]) if nach[-1]["swap"].isdigit() else None
        vr = [int(r["vram"]) for r in nach if r["vram"].isdigit()]
        d["vram"] = max(vr) if vr else None
    j = f"{R}/{run}.jsonl"
    if os.path.exists(j):
        q = [json.loads(x) for x in open(j)]
        reqs = [r for r in q if not r.get("summary")]
        if reqs:
            d["ttft1"] = reqs[0]["ttft"]
            d["wall1"] = reqs[0]["wall"]
            d["ttft_i"] = st.median([r["ttft"] for r in reqs[1:5] if r.get("ttft")] or [0])
        ag = [r["total_s"] for r in q if r.get("summary") and r.get("scenario") == "agent"]
        d["agent"] = ag[0] if ag else None
        d["fehler"] = sum(1 for r in reqs if r.get("error"))
    sm = f"{R}/{run}-smaps.txt"
    if os.path.exists(sm):
        t = open(sm).read()
        m = re.search(r"## bereit\n.*?dev-zero\s+size\s+(\d+) rss\s+(\d+) swap\s+(\d+)", t, re.S)
        d["devzero"] = (int(m[1]), int(m[2]), int(m[3])) if m else None
        b = t.split("## bereit\n", 1)[1] if "## bereit\n" in t else ""
        k = re.search(r"gguf-page-cache (\d+) MiB, MemFree: (\d+) kB (?:Active\(file\): (\d+) kB )?Inactive\(file\): (\d+) kB", b)
        if k:
            d["afile"], d["ifile"] = int(k[3] or 0) // 1024, int(k[4]) // 1024
    lg = f"{R}/{run}-server.log"
    if os.path.exists(lg):
        t = open(lg, errors="replace").read()
        m = re.findall(r"CUDA_Host[^\n]*?([\d.]+) MiB", t)
        d["host_buf"] = "CUDA_Host" in t
        d["cpu_mapped"] = "CPU_Mapped" in t
        d["dio_warn"] = sum("direct" in x.lower() and ("fail" in x.lower() or "fallback" in x.lower() or "not " in x.lower()) for x in t.splitlines())
    d["burst"] = bool(d.get("so_nach") and d["so_nach"] > 16) or bool(d.get("ttft1") and d["ttft1"] > 1.5)
    rows.append(d)


def f(x, n=1):
    return "-" if x is None else f"{x:.{n}f}"


print("run                       cat gguf_st gguf_ber free_ber laden shm_ber so_lad so_nach psi_full ttft1 agent  avail_min dz_rss/sw  host cpu_map afile ifile abbruch")
for d in rows:
    dz = d.get("devzero")
    print(f"{d['run']:25} {d['cat'] or '-':3} {d['gguf_start'] or '-':>7} {d['gguf_bereit'] or '-':>8} {d['free_bereit'] or '-':>8} {f(d['laden']):>5} {d['shm_bereit']:>7} {f(d.get('so_laden')):>6} {f(d.get('so_nach')):>7} {f(d.get('psi_full'), 0):>8} {f(d.get('ttft1'), 2):>5} {f(d.get('agent')):>5} {d.get('avail_min', '-'):>10} "
          f"{(str(dz[1]) + '/' + str(dz[2])) if dz else '-':>9} {'j' if d.get('host_buf') else 'n':>4} {'j' if d.get('cpu_mapped') else 'n':>7} {d.get('afile', '-'):>5} {d.get('ifile', '-'):>5} {'BURST ' if d['burst'] else ''}{d['abbruch']}")

print("\nvariante          n bursts abbr  laden med [spanne]   shm_ber min   so_nach max/med  psi_full max  ttft1 med/max    agent med [spanne]   avail_min")
for var in sorted({d["var"] for d in rows}):
    g = [d for d in rows if d["var"] == var]
    val = lambda k: [d[k] for d in g if d.get(k) is not None]
    sp = lambda v: f"{min(v):.1f}–{max(v):.1f}" if v else "-"
    med = lambda v: st.median(v) if v else float("nan")
    print(f"{var:17} {len(g):2} {sum(d['burst'] for d in g):3} {sum(bool(d['abbruch']) for d in g):4}   {med(val('laden')):5.1f} [{sp(val('laden'))}]  {min([s for s in val('shm_bereit')] or [0]):8}  "
          f"{max(val('so_nach') or [0]):6.1f}/{med(val('so_nach')):5.1f}  {max(val('psi_full') or [0]):8.0f}   {med(val('ttft1')):.2f}/{max(val('ttft1') or [0]):.2f}   {med(val('agent')):5.1f} [{sp(val('agent'))}]  {min(val('avail_min') or [0])}")
