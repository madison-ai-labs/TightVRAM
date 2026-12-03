#!/usr/bin/env python3
# KV-Quant-Sweep Bonsai (Messung, aendert keine Profile). Laeuft im GPU-Fenster.
import json, os, random, subprocess, sys, threading, time, urllib.request, re

D = os.path.expanduser("~/bench/bonsai-kv-quant-20261130")
BIN = "/opt/llama.cpp/prism-43f31f400/llama-server"
M = os.path.expanduser("~/models")
MMP = f"--mmproj {M}/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf --no-mmproj-offload"
PORT = 8091
URL = f"http://127.0.0.1:{PORT}"
BASE = dict(
    b27=dict(model="Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", alias="ternary-bonsai-2.5-27b", ub=512, extra=""),
    mtp=dict(model="Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", alias="ternary-bonsai-2.5-27b-mtp", ub=128, extra="--spec-type draft-mtp"),
)
RES = os.path.join(D, "results.jsonl")
HEADROOM = 300


def smi():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.split(",")
    return int(o[0]), int(o[1])


USED0, FREE0 = smi()
TOTAL = USED0 + FREE0
print("baseline used", USED0, "free", FREE0, "usable total", TOTAL, flush=True)


def post(path, body, timeout=1800):
    r = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def ntok(text):
    return len(post("/tokenize", {"content": text})["tokens"])


# ---- Fuelltext
NOUN = "river bridge engine garden window market ladder harbor signal mirror copper valley lantern anchor orchard compass thread glacier station kettle pillar meadow furnace tunnel canvas beacon quarry saddle cable harvest ribbon tower pebble forest letter engine bottle statue mirror plank village shadow rocket prairie temple wagon puzzle cellar island ledger".split()
ADJ = "quiet heavy bright narrow ancient frozen hollow golden rusty gentle distant crooked silent broad fragile steady hidden crowded narrow patient wooden scarlet humble".split()
VERB = "crossed lifted watched carried measured followed repaired shifted covered opened circled marked lowered gathered traced answered stored painted counted".split()


def filler(chars, seed):
    rng = random.Random(seed)
    paras, n, k = [], 0, 1
    while n < chars:
        s = []
        for _ in range(rng.randint(4, 8)):
            s.append(f"The {rng.choice(ADJ)} {rng.choice(NOUN)} {rng.choice(VERB)} the {rng.choice(ADJ)} {rng.choice(NOUN)} near the {rng.choice(NOUN)} number {rng.randint(1, 999)}.")
        p = f"Section {k}. " + " ".join(s)
        paras.append(p)
        n += len(p) + 2
        k += 1
    return paras


def assemble(chars, seed, depth, needle, tail):
    paras = filler(chars, seed)
    if needle:
        paras.insert(int(len(paras) * depth), needle)
    return "\n\n".join(paras) + "\n\n" + tail


def make_prompt(target, seed, depth, needle, tail):
    chars = target * 4
    for _ in range(4):
        t = assemble(chars, seed, depth, needle, tail)
        n = ntok(t)
        if abs(n - target) < target * 0.01 and n <= target:
            break
        chars = int(chars * target / n * 0.995)
    return t, n


# ---- Server
class Srv:
    def __init__(self, tag, kind, ctx, ctk, ngl=99):
        b = BASE[kind]
        self.tag = tag
        args = (f"-m {M}/{b['model']} --alias {b['alias']} -ngl {ngl} -fa on -t 10 -b 2048 -ub {b['ub']} -c {ctx} -np 1 "
                f"--fit off --cache-ram 4096 {MMP} {b['extra']} -ctk {ctk} -ctv {ctk} --host 127.0.0.1 --port {PORT} --no-webui")
        self.args = args
        self.log = os.path.join(D, f"server-{tag}.log")
        self.p = subprocess.Popen([BIN] + args.split(), stdout=open(self.log, "w"), stderr=subprocess.STDOUT)
        self.peak = 0
        self.run = True
        threading.Thread(target=self._samp, daemon=True).start()

    def _samp(self):
        while self.run:
            u, _ = smi()
            self.peak = max(self.peak, u)
            time.sleep(0.3)

    def wait(self):
        for _ in range(400):
            if self.p.poll() is not None:
                return False
            try:
                urllib.request.urlopen(URL + "/health", timeout=2)
                return True
            except Exception:
                time.sleep(1)
        return False

    def logsum(self):
        t = open(self.log, errors="replace").read()
        keep = [l for l in t.splitlines() if re.search(r"KV buffer|flash|n_ctx_seq|type_k|type_v|error|out of memory|fallback|not supported|warn", l, re.I)]
        return keep[:14]

    def stop(self):
        self.run = False
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(30)
            except Exception:
                self.p.kill()
        for _ in range(60):
            if smi()[0] <= USED0 + 150:
                break
            time.sleep(1)


def save(r):
    with open(RES, "a") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("RESULT", json.dumps(r, ensure_ascii=False), flush=True)


def chat(prompt, max_tokens, think=False, temp=0):
    return post("/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                                          "temperature": temp, "cache_prompt": False, "stream": False,
                                          "chat_template_kwargs": {"enable_thinking": think}})


def perf(ctx):
    tail = "Write a detailed explanation, about 200 words, of how a hash map works."
    t, n = make_prompt(ctx - 600, 1, 0.5, None, tail)
    d = chat(t, 200, temp=0.3)
    tm = d.get("timings", {})
    return dict(prompt_n=tm.get("prompt_n"), pp=round(tm.get("prompt_per_second", 0), 1), pred_n=tm.get("predicted_n"),
                tg=round(tm.get("predicted_per_second", 0), 2), draft_n=tm.get("draft_n"), draft_acc=tm.get("draft_n_accepted"))


def needle(ctx):
    out = []
    words = ["AMBER", "HARBOR", "COPPER", "LANTERN", "GLACIER", "QUARRY", "MEADOW", "BEACON"]
    for i, depth in enumerate([0.1, 0.5, 0.9]):
        for j in range(2):
            rng = random.Random(100 * i + j + 7)
            code = f"{rng.choice(words)}-{rng.randint(1000, 9999)}-{rng.choice(words)}"
            nd = f"Note: the access code for locker 17 is {code}."
            tail = "Question: According to the text above, what is the access code for locker 17? Answer with the code only."
            t, n = make_prompt(ctx - 400, 50 + 10 * i + j, depth, nd, tail)
            t0 = time.time()
            d = chat(t, 40)
            a = d["choices"][0]["message"]["content"]
            out.append(dict(depth=depth, code=code, answer=a.strip()[:80], ok=code in a, prompt_n=n, s=round(time.time() - t0, 1)))
            print("  needle", out[-1], flush=True)
    return out


def tools(tag):
    res = []
    for seed in (42, 43, 44):
        o = os.path.join(D, f"tools-{tag}-s{seed}.jsonl")
        if os.path.exists(o):
            os.remove(o)
        p = subprocess.run(["python3", "-I", os.path.expanduser("~/bench/kontrolle-tools/tool-test.py"), "--url", URL, "--label", tag,
                            "--seed", str(seed), "--out", o], capture_output=True, text=True, timeout=3000)
        open(os.path.join(D, f"tools-{tag}-s{seed}.out"), "w").write(p.stdout + p.stderr)
        res.append(o)
    p = subprocess.run(["python3", "-I", os.path.expanduser("~/bench/kontrolle-tools/tool-test.py"), "--auswerten"] + res, capture_output=True, text=True)
    open(os.path.join(D, f"tools-{tag}-auswertung.txt"), "w").write(p.stdout + p.stderr)
    return p.stdout[-1500:]


def cfg(tag, kind, ctx, ctk, quality=False, ngl=99, skip_perf=False):
    s = Srv(tag, kind, ctx, ctk, ngl)
    r = dict(tag=tag, kind=kind, ctx=ctx, ctk=ctk, ngl=ngl, args=s.args, quality=quality)
    t0 = time.time()
    ok = s.wait()
    r["load_s"] = round(time.time() - t0)
    if not ok:
        r["fit"] = False
        r["fail"] = s.logsum()
        s.stop()
        save(r)
        return r
    r["log"] = s.logsum()
    try:
        r["vram_after_load"] = smi()[0]
        r["perf"] = perf(ctx)
        if quality:
            r["needle"] = needle(ctx)
            r["needle_ok"] = f"{sum(x['ok'] for x in r['needle'])}/{len(r['needle'])}"
            if quality == "tools":
                r["tools"] = tools(tag)
    except Exception as e:
        r["error"] = repr(e)
    time.sleep(1)
    r["peak"] = s.peak
    r["headroom"] = TOTAL - s.peak
    r["fit"] = ("error" not in r) and r["headroom"] >= HEADROOM and s.p.poll() is None
    s.stop()
    save(r)
    return r


def ladder(name, kind, ctk, ctxs, qual):
    best = None
    for c in ctxs:
        r = cfg(f"{name}-{ctk}-{c//1024}k", kind, c, ctk)
        if not r["fit"]:
            break
        best = c
    if best and qual:
        cfg(f"{name}-{ctk}-{best//1024}k-Q", kind, best, ctk, quality=qual)
    return best


K = 1024
if __name__ == "__main__":
    # Schritt 0: akzeptiert das Build -ctk/-ctv q8_0 mit -fa on?
    s = Srv("smoke", "b27", 16 * K, "q8_0")
    ok = s.wait()
    info = s.logsum()
    if ok:
        d = chat("Say hi.", 16)
        info.append("antwort: " + d["choices"][0]["message"]["content"][:60])
    s.stop()
    save(dict(tag="smoke", ok=ok, log=info))
    if not ok:
        print("SMOKE FAILED"); sys.exit(3)
    only = sys.argv[1:] 
    # Baseline f16
    cfg("b27-f16-16k-Q", "b27", 16 * K, "f16", quality="needle")
    b8 = ladder("b27", "b27", "q8_0", [24 * K, 32 * K, 40 * K], "tools")
    b4 = ladder("b27", "b27", "q4_0", [48 * K, 64 * K, 80 * K], "tools")
    m8 = ladder("mtp", "mtp", "q8_0", [16 * K, 24 * K], "tools")
    if m8 == 16 * K:
        pass
    elif m8 is None:
        pass
    # mtp 20k, falls 24k nicht passt und 16k passt
    if m8 == 16 * K:
        r = cfg("mtp-q8_0-20k", "mtp", 20 * K, "q8_0")
        if r["fit"]:
            cfg("mtp-q8_0-20k-Q", "mtp", 20 * K, "q8_0", quality="tools")
    # mtp q4_0 am gleichen Punkt, falls q8 an der Grenze
    # Schritt 3: -ngl 63
    cfg("b27-f16-16k-ngl63", "b27", 16 * K, "f16", ngl=63)
    print("FERTIG", flush=True)
