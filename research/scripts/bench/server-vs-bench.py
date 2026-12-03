#!/usr/bin/env python3
"""Server gegen llama-bench: echter Text oder Zufallstoken (wie llama-bench) am selben /completion-Pfad.
llama-bench füttert Zufallstoken (tools/llama-bench/llama-bench.cpp:2183) und dekodiert bei tg ohne Sampling.
Bleibt der Server auch mit Zufallstoken unter dem Bench-Wert, liegt der Abstand nicht am Text.
Isoliert nur Text gegen Rest; Sampling, HTTP und n_ctx bleiben Server-Pfad.
usage: server-vs-bench.py <out.jsonl> [runden]      LLAMA_URL wie replay.py, Server ohne Key"""
import json, os, random, sys, time, urllib.request, uuid, glob

URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8081")
SRC = os.path.expanduser("~/src/llama.cpp")
OUT = sys.argv[1]; ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
LONG, SHORT, GEN = 16384, 32, 128


def post(path, body):
    r = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=900))


def text_tokens(n, nonce):
    parts = [f"[{nonce}]\n"]; chars = 0
    for f in sorted(glob.glob(os.path.join(SRC, "**/*.md"), recursive=True)):
        s = open(f, errors="replace").read(); parts.append(s); chars += len(s)
        if chars > n * 6: break
    toks = post("/tokenize", {"content": "".join(parts)})["tokens"]
    if len(toks) < n: raise SystemExit(f"Korpus zu kurz: {len(toks)} < {n}")
    return toks[:n]


meta = json.load(urllib.request.urlopen(URL + "/v1/models"))["data"][0]["meta"]
n_vocab = meta["n_vocab"]
rng = random.Random(1)
with open(OUT, "a") as out:
    for r in range(ROUNDS):
        cases = [("text", LONG), ("zufall", LONG), ("text", SHORT), ("zufall", SHORT)]
        if r % 2: cases = [cases[1], cases[0], cases[3], cases[2]]  # Reihenfolge wechseln
        for kind, n in cases:
            nonce = uuid.uuid4().hex
            toks = text_tokens(n, nonce) if kind == "text" else [rng.randrange(n_vocab) for _ in range(n)]
            t0 = time.time()
            d = post("/completion", {"prompt": toks, "n_predict": GEN, "cache_prompt": False, "temperature": 0,
                                     "seed": 1, "ignore_eos": True, "stream": False})
            t = d["timings"]
            row = {"runde": r, "art": kind, "n": n, "wall": time.time() - t0, "prompt_n": t["prompt_n"],
                   "cache_n": t.get("cache_n"), "pp_tps": t["prompt_per_second"], "predicted_n": t["predicted_n"],
                   "tg_tps": t["predicted_per_second"], "n_vocab": n_vocab}
            out.write(json.dumps(row) + "\n"); out.flush()
            print(kind, n, f"pp {row['pp_tps']:.0f}  tg {row['tg_tps']:.1f}  prompt_n {row['prompt_n']} cache_n {row['cache_n']}", flush=True)
