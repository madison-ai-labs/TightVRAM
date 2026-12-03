#!/usr/bin/env python3
"""Phase H0: Expert-Union über Batchgröße aus den moe-trace-Aufzeichnungen (nur Prefill-Token, Phase 0).

Kein Inferenzcode, nur Zählen. Alle Zeiten sind gerechnet ([R]): Bytes / H2D-Rate, ohne Latenz, ohne Überlappung,
ohne Rechenzeit – eine Untergrenze für den reinen Transfer, keine Messung.

Je Workload, Layer und Batchgröße n (nicht überlappende Fenster aufeinanderfolgender Prompt-Token):
  dist    verschiedene Experten im Fenster / 256
  reuse   Aktivierungen je verschiedenem Experten = n*k / verschiedene
  B/tok   idealisierte Gewichtsbytes je Token, wenn genau die Union übertragen wird
Residenz-Annahmen (Transferbytes je Batch und Layer):
  tensor  ganzer Experten-Tensor je Batch (so lädt llama.cpp ab 32 Token je Batch)
  union   nur die Union, nichts resident (Pro-Experte-Transfer)
  hotB    statischer Hot-Set mit B MiB gesamt, gleich viele Slots je Layer, Satz aus den *anderen* Workloads
  lruB    dynamischer LRU-Cache mit B MiB, über die Batches desselben Workloads hinweg

usage: h0_union.py TRACEDIR GGUF OUTDIR
"""
import glob, json, os, sys
from collections import OrderedDict
import numpy as np

sys.path.insert(0, os.path.expanduser("~/bench/moe-trace"))
sys.path.insert(0, os.path.expanduser("~/src/llama.cpp/gguf-py"))
from auswertung import lade          # gleicher Parser wie die bisherige Auswertung
import gguf

NS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
BUDGETS = [800, 2600]               # MiB: frei bei 128K / 64K (BENCHMARKS.md, auswertung.py)
H2D = 12.4e9                        # B/s gepinnt, gemessen (BENCHMARKS.md)
N_EXP = 256


def expert_bytes(path):
    """Bytes je Experte (gate+up+down) je Layer aus der GGUF."""
    r = gguf.GGUFReader(path)
    per = {}
    for t in r.tensors:
        p = t.name.split(".")
        if len(p) >= 3 and p[0] == "blk" and p[2] in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps"):
            per[int(p[1])] = per.get(int(p[1]), 0) + int(t.n_bytes)
    return {l: b / N_EXP for l, b in per.items()}


def hot_sets(counts_other, slots):
    return [set(np.argsort(-c)[:slots].tolist()) for c in counts_other]


def main():
    tdir, gpath, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    eb = expert_bytes(gpath)
    data = {}
    for f in sorted(glob.glob(os.path.join(tdir, "*.bin"))):
        d = lade(f)
        K = d["K"][d["phase"] == 0]          # nur Prefill
        data[os.path.basename(f)[:-4]] = K
    L = next(iter(data.values())).shape[1]
    layers = list(range(L))                   # Index in K; Trace-Layer = Modell-Layer 0..L-1 (letzter verworfen)
    size = np.array([eb[l] for l in layers])
    mean_mib = size.mean() / 2**20
    counts = {w: np.stack([np.bincount(K[:, l].ravel(), minlength=N_EXP) for l in layers]) for w, K in data.items()}

    rows = []
    for w, K in data.items():
        T = K.shape[0]
        other = sum(c for v, c in counts.items() if v != w)
        hots = {B: hot_sets(other, int(B / mean_mib / L)) for B in BUDGETS}
        for n in NS:
            nb = T // n
            if nb == 0:
                continue
            lru = {B: [OrderedDict() for _ in layers] for B in BUDGETS}
            cap = {B: int(B / mean_mib / L) for B in BUDGETS}
            acc = {k: np.zeros(L) for k in ["dist", "union_b", "tensor_b"] + [f"hot{B}_b" for B in BUDGETS] + [f"lru{B}_b" for B in BUDGETS]}
            for b in range(nb):
                win = K[b * n:(b + 1) * n]
                for l in layers:
                    u = set(np.unique(win[:, l]).tolist())
                    acc["dist"][l] += len(u)
                    acc["union_b"][l] += len(u) * size[l]
                    acc["tensor_b"][l] += N_EXP * size[l]
                    for B in BUDGETS:
                        acc[f"hot{B}_b"][l] += len(u - hots[B][l]) * size[l]
                        c = lru[B][l]
                        miss = 0
                        for e in u:
                            if e in c:
                                c.move_to_end(e)
                            else:
                                miss += 1
                                c[e] = True
                                if len(c) > cap[B]:
                                    c.popitem(last=False)
                        acc[f"lru{B}_b"][l] += miss * size[l]
            k = K.shape[2]
            for l in layers:
                dist = acc["dist"][l] / nb
                r = {"workload": w, "n": n, "batches": nb, "layer": l, "dist_frac": dist / N_EXP,
                     "reuse": n * k / dist, "union_bytes_per_tok": acc["union_b"][l] / (nb * n)}
                for key in ["union", "tensor"] + [f"hot{B}" for B in BUDGETS] + [f"lru{B}" for B in BUDGETS]:
                    r[f"{key}_bytes_per_batch"] = acc[f"{key}_b"][l] / nb
                rows.append(r)

    with open(os.path.join(out, "h0-union-per-layer.json"), "w") as fh:
        json.dump({"ns": NS, "budgets_mib": BUDGETS, "h2d_Bps": H2D, "expert_bytes_per_layer": [float(x) for x in size],
                   "prefill_tokens": {w: int(K.shape[0]) for w, K in data.items()}, "rows": rows}, fh)

    # Zusammenfassung: je Workload und n über Layer aggregiert (Mittel, Min, Max des Anteils; Bytes summiert)
    lines = ["# H0 – Expert-Union über Batchgröße (Prefill, gerechnet aus Traces)", "",
             f"Traces: {', '.join(f'{w} ({int(K.shape[0])} Prompt-Token)' for w, K in data.items())}. "
             f"Modell der Bytes: `{os.path.basename(gpath)}`, Experte im Mittel {mean_mib:.3f} MiB, {L} Layer ausgewertet. "
             f"Zeiten [R] = Bytes / {H2D/1e9:.1f} GB/s, Untergrenze ohne Latenz/Überlappung/Rechnen – **keine Messung**.", "",
             "| Workload | n | Batches | Anteil Experten je Layer: Mittel (min–max) | Reuse | Union MiB/Token | Transfer je Batch [R] ms: tensor / union / hot800 / hot2600 / lru800 / lru2600 | union ms/Token [R] |",
             "|---|---|---|---|---|---|---|---|"]
    by = {}
    for r in rows:
        by.setdefault((r["workload"], r["n"]), []).append(r)
    for (w, n), rs in by.items():
        fr = np.array([r["dist_frac"] for r in rs])
        tot = lambda key: sum(r[key] for r in rs)
        ms = lambda key: tot(key) / H2D * 1e3
        lines.append(f"| {w} | {n} | {rs[0]['batches']} | {fr.mean()*100:.1f} % ({fr.min()*100:.0f}–{fr.max()*100:.0f}) | "
                     f"{np.mean([r['reuse'] for r in rs]):.2f} | {tot('union_bytes_per_tok')/2**20:.1f} | "
                     f"{ms('tensor_bytes_per_batch'):.0f} / {ms('union_bytes_per_batch'):.0f} / {ms('hot800_bytes_per_batch'):.0f} / "
                     f"{ms('hot2600_bytes_per_batch'):.0f} / {ms('lru800_bytes_per_batch'):.0f} / {ms('lru2600_bytes_per_batch'):.0f} | "
                     f"{ms('union_bytes_per_batch')/n:.2f} |")
    # Layer-Profil: Anteil je Layer bei n = 128 und 512, Mittel über die großen Workloads
    big = [w for w, K in data.items() if K.shape[0] >= 4096]
    lines += ["", f"## Anteil verschiedener Experten je Layer (Mittel über {', '.join(big)})", "",
              "| Layer | " + " | ".join(f"n={n}" for n in [16, 64, 128, 512, 2048]) + " |", "|---" * 6 + "|"]
    for l in layers:
        cells = []
        for n in [16, 64, 128, 512, 2048]:
            v = [r["dist_frac"] for r in rows if r["layer"] == l and r["n"] == n and r["workload"] in big]
            cells.append(f"{np.mean(v)*100:.0f} %" if v else "–")
        lines.append(f"| {l} | " + " | ".join(cells) + " |")
    with open(os.path.join(out, "h0-union.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[:len(by) + 8]))


if __name__ == "__main__":
    main()
