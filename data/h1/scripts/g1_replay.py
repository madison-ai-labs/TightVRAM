#!/usr/bin/env python3
"""Messblock G1: H1-Simulation gegen einen echten llama-server prüfen.

Spielt Session s1 Anfrage für Anfrage als Token-Folge über /completion ab (dieselben Token wie h1_prefix_sim.py):
  A  prompt = P_i, n_predict 0      → misst Wiederverwendung und Prefill dieser Anfrage (TTFT ≈ Wandzeit von A)
  B  prompt = P_i + G_i, n_predict 0 → legt die geskriptete Antwort in den Cache (Ersatz für Decode, getrennt ausgewiesen)
Danach ist der Server-Cache genau P_i + G_i, wie in der Simulation.

Je Anfrage: Kontextlänge, neu angehängte Token (Template-Render der neuen Nachrichten), LCP gegen den Cache,
cache_n (wiederverwendet, gemessen), prompt_n (verarbeitet, gemessen), Template-Invalidierung = (len−LCP) − angehängt,
Checkpoint-Verlust = LCP − cache_n, Checkpoint-Restore/-Anlage aus dem Server-Log (-lv 4), prompt_ms, Wandzeit, VRAM.
Vorhersage der Simulation (LlamaCpp-Nachbau mit -b/-ub wie der Server) steht daneben.

Varianten: default (Thinking an, Client schickt Reasoning zurück), noreason (Client schickt es nicht zurück – so
arbeitet unser Client), think_off, preserve (preserve_thinking=true + Reasoning zurück), append (technische Referenz:
nie neu gerendert, nur angehängt). Am Ende jeder Variante eine Decode-Probe (64 Token) am längsten Kontext.

usage: g1_replay.py SESSION GGUF TOKENIZE --url http://127.0.0.1:8090 --log SERVER.log --out OUT.jsonl
                    [--variants default,noreason,think_off,preserve,append] [--ub 4096]
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h1_prefix_sim import Tok, load_template, lcp, user_starts, build_requests, append_only, LlamaCpp

VARIANTS = {"default": (True, True, False), "noreason": (True, False, False), "think_off": (False, False, False),
            "preserve": (True, True, True), "preserve_noreason": (True, False, True), "append": (True, True, False)}
LOG_RE = re.compile(r"checkpoint|forcing|prompt cache|n_past|cache_ram|restor", re.I)
NUM = lambda key, s: (lambda m: float(m.group(1)) if m else None)(re.search(key + r" = ([0-9.]+)", s))


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return out, time.time() - t0


def vram():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=10).stdout.split()[0])
    except Exception:
        return None


class Log:
    def __init__(self, path):
        self.path, self.pos = path, os.path.getsize(path) if path and os.path.exists(path) else 0

    def take(self):
        if not self.path:
            return []
        with open(self.path, errors="replace") as f:
            f.seek(self.pos)
            s = f.read()
            self.pos = f.tell()
        return [l.strip()[-300:] for l in s.splitlines() if LOG_RE.search(l)]


def parse_ckpt(lines):
    rest = [l for l in lines if "restored context checkpoint" in l]
    made = [l for l in lines if "created context checkpoint" in l]
    return {"restored_n_past": [NUM("n_past", l) for l in rest], "restored_pos_max": [NUM("pos_max", l) for l in rest],
            "restore_mib": sum(NUM("size", l) or 0 for l in rest),
            "created": len(made), "created_mib": sum(NUM("size", l) or 0 for l in made),
            "created_pos_max": [NUM("pos_max", l) for l in made],
            "forcing": sum("forcing" in l for l in lines)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session"); ap.add_argument("gguf"); ap.add_argument("tokenize")
    ap.add_argument("--url", default="http://127.0.0.1:8090"); ap.add_argument("--log", default="")
    ap.add_argument("--out", required=True); ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--ub", type=int, default=4096)
    a = ap.parse_args()
    sess = json.load(open(a.session)); tmpl = load_template(a.gguf); tok = Tok(a.tokenize, a.gguf)
    im_start, user_id = tok("<|im_start|>")[0], tok("<|im_start|>user")[1]
    log = Log(a.log)
    out = open(a.out, "a")
    server_cache = []                     # was der Server zuletzt im Slot hat (falls Löschen scheitert)
    for vname in a.variants.split(","):
        think, cr, pres = VARIANTS[vname]
        reqs, _ = build_requests(sess, tmpl, tok, think, cr, pres)
        if vname == "append":
            reqs = append_only(reqs, tok)
        # kalter Start je Variante
        try:
            post(a.url + "/slots/0?action=erase", {}); erased = True; server_cache = []
        except Exception as e:
            erased = False; print("erase failed:", e, file=sys.stderr)
        log.take()
        sim = LlamaCpp(8192, 32, a.ub, a.ub)
        prev = None
        for i, r in enumerate(reqs):
            P, G = r["P"], r["G"]
            L = lcp(P, server_cache)
            us = user_starts(P, im_start, user_id)
            if prev is None:
                appended = len(P)
            else:
                starts = [j for j, t in enumerate(P) if t == im_start]
                appended = len(P) - starts[prev["n_hist"] + 1] + 1
            s_start, _, _ = sim.request(P, G, us)
            resA, wallA = post(a.url + "/completion", {"prompt": P, "n_predict": 0, "cache_prompt": True, "temperature": 0})
            vA = vram(); linesA = log.take()
            resB, wallB = post(a.url + "/completion", {"prompt": P + G, "n_predict": 0, "cache_prompt": True, "temperature": 0})
            linesB = log.take()
            tA, tB = resA.get("timings", {}), resB.get("timings", {})
            row = {"variant": vname, "i": i, "step": r["step"], "after": r["after"], "erased": erased,
                   "ctx": len(P), "gen": len(G), "appended": appended, "lcp": L,
                   "template_inval": max(0, len(P) - L - appended),
                   "cache_n": tA.get("cache_n"), "prompt_n": tA.get("prompt_n"), "prompt_ms": tA.get("prompt_ms"),
                   "ckpt_loss": (L - tA["cache_n"]) if tA.get("cache_n") is not None else None,
                   "wall_s": round(wallA, 3), "vram_mib": vA,
                   "sim_processed": len(P) - s_start, "sim_ckpt_loss": max(0, min(L, len(P)) - s_start),
                   "ckpt": parse_ckpt(linesA), "log": linesA,
                   "B": {"cache_n": tB.get("cache_n"), "prompt_n": tB.get("prompt_n"), "prompt_ms": tB.get("prompt_ms"),
                         "wall_s": round(wallB, 3), "ckpt": parse_ckpt(linesB)}}
            out.write(json.dumps(row) + "\n"); out.flush()
            print(f"{vname} {i:2d} ctx {len(P):6d} new {len(P) - L:6d} app {appended:5d} cache_n {row['cache_n']} "
                  f"prompt_n {row['prompt_n']} sim {row['sim_processed']} {row['prompt_ms']} ms", file=sys.stderr)
            server_cache = P + G
            prev = r
        # Decode-Probe am längsten Kontext (Zeit je Token für das Latenzmodell)
        resD, wallD = post(a.url + "/completion", {"prompt": server_cache, "n_predict": 64, "cache_prompt": True,
                                                   "temperature": 0, "ignore_eos": True})
        out.write(json.dumps({"variant": vname, "decode_probe": resD.get("timings"), "ctx": len(server_cache),
                              "vram_mib": vram(), "wall_s": round(wallD, 3)}) + "\n"); out.flush()
        log.take()


if __name__ == "__main__":
    main()
