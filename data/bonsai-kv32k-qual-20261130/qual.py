#!/usr/bin/env python3
"""Qualifizierung Bonsai KV-Quant, 32k Kontext. Aendert keine Profile; eigener llama-server auf Port 8091.
usage: qual.py <b27|mtp>   (laeuft im GPU-Fenster)
Flags = LLAMA_ARGS der Profildatei, nur -c ersetzt und -ctk/-ctv angehaengt."""
import json, os, random, re, subprocess, sys, threading, time, urllib.request, urllib.error

KIND = sys.argv[1]
NAME = KIND + os.environ.get("SUFFIX", "")
SKIP_QUAL = bool(os.environ.get("SKIP_QUAL"))
CFG = {
    "b27": dict(env="bonsai-27b.env", ctk="q8_0"),
    "mtp": dict(env="bonsai-27b-mtp.env", ctk="q4_0"),
}[KIND]
D = os.path.expanduser("~/bench/bonsai-kv32k-qual-20261130")
TT = os.path.expanduser("~/bench/kontrolle-tools/tool-test.py")
PORT = 8091
URL = f"http://127.0.0.1:{PORT}"
CTX = 32768
os.makedirs(D, exist_ok=True)
LOG = os.path.join(D, f"{NAME}-ablauf.log")


def log(*a):
    s = time.strftime("%Y-%m-%dT%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    open(LOG, "a").write(s + "\n")


def smi():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_slowdown",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().split(",")
    return int(o[0]), int(o[1]), int(o[2]), o[3].strip() == "Active", o[4].strip() == "Active"


USED0, FREE0, _, _, _ = smi()
USABLE = USED0 + FREE0
log("baseline used", USED0, "free", FREE0, "usable", USABLE)


def post(path, body, timeout=1800):
    r = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def ntok(text):
    return len(post("/tokenize", {"content": text})["tokens"])


# ---------------- Server
env = {}
for l in open(f"/etc/llama-server/profiles/{CFG['env']}"):
    if "=" in l and not l.startswith("#"):
        k, v = l.rstrip("\n").split("=", 1)
        env[k] = v
BIN = env["LLAMA_BIN"]
args = re.sub(r"-c \d+", f"-c {CTX}", env["LLAMA_ARGS"])
assert f"-c {CTX}" in args
args += f" -ctk {CFG['ctk']} -ctv {CFG['ctk']} --host 127.0.0.1 --port {PORT} --no-webui"
log("BIN", BIN)
log("ARGS", args)
slog = os.path.join(D, f"server-{NAME}.log")
srv = subprocess.Popen([BIN] + args.split(), stdout=open(slog, "w"), stderr=subprocess.STDOUT)

samples = []  # (t, used, temp, swth, hwslow)
phase = ["load"]
stop_samp = [False]


def sampler():
    f = open(os.path.join(D, f"{NAME}-vram-temp.csv"), "w")
    f.write("t,phase,used_mib,temp_c,sw_thermal,hw_slowdown\n")
    while not stop_samp[0]:
        try:
            u, fr, t, sw, hw = smi()
            samples.append((time.time(), phase[0], u, t, sw, hw))
            f.write(f"{time.strftime('%H:%M:%S')},{phase[0]},{u},{t},{int(sw)},{int(hw)}\n"); f.flush()
        except Exception:
            pass
        time.sleep(0.5)


threading.Thread(target=sampler, daemon=True).start()
t0 = time.time()
ok = False
for _ in range(600):
    if srv.poll() is not None:
        break
    try:
        urllib.request.urlopen(URL + "/health", timeout=2); ok = True; break
    except Exception:
        time.sleep(1)
log("load ok" if ok else "LOAD FAILED", round(time.time() - t0), "s")
if not ok:
    sys.exit(1)
props = json.load(urllib.request.urlopen(URL + "/props"))
log("props n_ctx", props.get("default_generation_settings", {}).get("n_ctx"), "build", props.get("build_info"))


def peak(ph):
    v = [s[2] for s in samples if s[1] == ph]
    return max(v) if v else None


# ---------------- 1. Qualifizierung (tool-test.py, unveraendert)
phase[0] = "qual"
outs = []
for seed in (() if SKIP_QUAL else (42, 43, 44)):
    o = os.path.join(D, f"{NAME}-tools-s{seed}.jsonl")
    if os.path.exists(o):
        os.remove(o)
    ts = time.time()
    p = subprocess.run(["python3", "-I", TT, "--url", URL, "--label", f"{NAME}-32k", "--seed", str(seed), "--out", o],
                       capture_output=True, text=True, timeout=4000)
    open(os.path.join(D, f"{NAME}-tools-s{seed}.out"), "w").write(p.stdout + p.stderr)
    log("seed", seed, "fertig", round(time.time() - ts), "s, exit", p.returncode)
    outs.append(o)
if outs:
    p = subprocess.run(["python3", "-I", TT, "--auswerten"] + outs, capture_output=True, text=True)
    open(os.path.join(D, f"{NAME}-auswertung.txt"), "w").write(p.stdout + p.stderr)
    log(p.stdout[-1800:])

# ---------------- 2. Langkontext
phase[0] = "long"
WORDS_A = "ledger invoice account balance payment refund settle batch queue worker session token cache index shard replica router handler adapter parser encoder buffer cursor record entry report window export import schedule policy audit".split()
WORDS_B = "load save merge split check build apply reset flush sync scan route emit parse render commit rotate verify expire resolve collect compact".split()
SKIP = ("retry_limit", "listen_port", "fee_percent")


def ident(rng):
    return rng.choice(WORDS_B) + "_" + rng.choice(WORDS_A)


def gen_module(rng, path):
    cls = "".join(w.capitalize() for w in (rng.choice(WORDS_A), rng.choice(WORDS_A)))
    L = ["\"\"\"" + f"{path}: {rng.choice(WORDS_B)} helpers for the {rng.choice(WORDS_A)} service.\"\"\"", "from __future__ import annotations",
         "import logging", "from dataclasses import dataclass", "", "log = logging.getLogger(__name__)", ""]
    for _ in range(rng.randint(2, 4)):
        L.append(f"{rng.choice(['DEFAULT','LIMIT','BATCH','WINDOW'])}_{rng.choice(WORDS_A).upper()} = {rng.randint(2, 900)}")
    L += ["", "", "@dataclass", f"class {cls}:", f"    name: str", f"    size: int = {rng.randint(1, 64)}", ""]
    for _ in range(rng.randint(4, 7)):
        fn = ident(rng)
        a, b = rng.choice(WORDS_A), rng.choice(WORDS_A)
        L += [f"    def {fn}(self, {a}: dict, {b}: list | None = None) -> int:",
              f"        \"\"\"{rng.choice(WORDS_B).capitalize()} the {a} and return the number of {b} entries touched.\"\"\"",
              f"        count = 0", f"        for item in ({b} or []):",
              f"            if item.get('{rng.choice(WORDS_A)}') == {a}.get('{rng.choice(WORDS_A)}'):",
              f"                count += {rng.randint(1, 5)}",
              f"            elif item.get('{rng.choice(WORDS_A)}', 0) > {rng.randint(10, 500)}:",
              f"                log.debug('skip %s in %s', item, self.name)",
              f"        if count > self.size:", f"            raise ValueError(f'{{count}} exceeds {{self.size}}')", f"        return count", ""]
    return "\n".join(L)


def gen_tests(rng, target, fails):
    n = rng.randint(14, 40)
    L = ["============================= test session starts ==============================", f"collected {n} items", ""]
    for i in range(n):
        L.append(f"tests/{target}/test_{rng.choice(WORDS_A)}.py::test_{ident(rng)} " + ("FAILED" if i < fails else "PASSED"))
    L.append("")
    for i in range(fails):
        L += [f"_____ test_{ident(rng)} _____", f"    assert result == {rng.randint(1,99)}", f"E   AssertionError: assert {rng.randint(100,199)} == {rng.randint(1,99)}",
              f"tests/{target}/test_{rng.choice(WORDS_A)}.py:{rng.randint(10,200)}: AssertionError"]
    L.append(f"==== {fails} failed, {n - fails} passed in {rng.uniform(0.8, 6):.2f}s ====")
    return "\n".join(L)


def gen_grep(rng, pat):
    return "\n".join(f"src/ledger/{rng.choice(WORDS_A)}/{rng.choice(WORDS_B)}_{rng.choice(WORDS_A)}.py:{rng.randint(5,300)}:    {rng.choice(['return','self.','if ','for '])} {pat}({rng.choice(WORDS_A)}, {rng.choice(WORDS_A)}={rng.randint(1,9)})"
                     for _ in range(rng.randint(8, 22)))


def gen_ls(rng, d):
    return "\n".join(sorted({f"{rng.choice(WORDS_B)}_{rng.choice(WORDS_A)}.py" for _ in range(rng.randint(10, 24))} | {"__init__.py"}))


def fn_(name, **a):
    return {"name": name, "arguments": json.dumps(a)}


TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": pr, "required": list(pr)}}} for n, d, pr in [
    ("read_file", "Read a text file from the repository and return its content.", {"path": {"type": "string", "description": "path relative to repo root"}}),
    ("list_dir", "List the entries of a directory.", {"path": {"type": "string"}}),
    ("grep", "Search the repository for a regular expression.", {"pattern": {"type": "string"}, "path": {"type": "string"}}),
    ("edit_file", "Replace an exact string in a file by another one. Fails if old is not found exactly once.",
     {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}),
    ("write_file", "Create or overwrite a file with the given content.", {"path": {"type": "string"}, "content": {"type": "string"}}),
    ("run_tests", "Run the pytest tests of a test directory and return the output.", {"target": {"type": "string", "description": "e.g. tests/net"}}),
    ("git_diff", "Show the uncommitted changes.", {"path": {"type": "string"}}),
]]
SYSTEM = ("You are a coding agent working in the repository 'ledgerd' (a payment ledger service in Python). "
          "Use the provided tools to inspect and change files; never invent file paths or file content, read first when unsure. "
          "Make minimal changes, and only the changes the user asked for. After a tool result, continue until the task is done, then answer briefly. "
          "Answer in the language of the user.")
VARIANTS = [
    dict(path="src/ledger/config/settings.toml", key="retry_limit", old="5", new="7", tests="tests/net"),
    dict(path="deploy/server.yaml", key="listen_port", old="8443", new="9090", tests="tests/api"),
    dict(path="src/ledger/billing/fees.toml", key="fee_percent", old="2.5", new="3.0", tests="tests/billing"),
]
_id = [0]


def tc(name, **a):
    _id[0] += 1
    return {"id": f"call_{_id[0]:05d}", "type": "function", "function": fn_(name, **a)}


def planted(v):
    if v["path"].endswith(".yaml"):
        body = f"server:\n  host: 0.0.0.0\n  {v['key']}: {v['old']}\n  workers: 4\n  timeout_s: 30\nlogging:\n  level: info\n"
    else:
        body = f"[core]\nname = \"ledgerd\"\nworkers = 4\n{v['key']} = {v['old']}\ntimeout_s = 30\n\n[logging]\nlevel = \"info\"\n"
    return body


def episode(rng, k, v):
    """eine abgeschlossene Aufgabe: user, assistant(tool_call), tool, assistant"""
    kind = rng.choice(["read", "read", "grep", "tests", "ls"])
    m = []
    if kind == "read":
        p = f"src/ledger/{rng.choice(WORDS_A)}/{rng.choice(WORDS_B)}_{rng.choice(WORDS_A)}.py"
        c = tc("read_file", path=p)
        m = [{"role": "user", "content": f"Look at {p} and tell me what it does."}, {"role": "assistant", "content": "", "tool_calls": [c]},
             {"role": "tool", "tool_call_id": c["id"], "content": gen_module(rng, p)},
             {"role": "assistant", "content": f"{p} defines a small dataclass with several helper methods that count matching records and raise ValueError when the count exceeds the configured size. Nothing unusual."}]
    elif kind == "grep":
        pat = ident(rng)
        c = tc("grep", pattern=pat, path="src")
        m = [{"role": "user", "content": f"Where is {pat} used?"}, {"role": "assistant", "content": "", "tool_calls": [c]},
             {"role": "tool", "tool_call_id": c["id"], "content": gen_grep(rng, pat)},
             {"role": "assistant", "content": f"{pat} is called from several modules under src/ledger, always with keyword arguments."}]
    elif kind == "tests":
        tg = rng.choice(["tests/net", "tests/api", "tests/billing", "tests/core"])
        c = tc("run_tests", target=tg)
        f = rng.choice([0, 0, 1, 2])
        m = [{"role": "user", "content": f"Run the tests in {tg}."}, {"role": "assistant", "content": "", "tool_calls": [c]},
             {"role": "tool", "tool_call_id": c["id"], "content": gen_tests(rng, tg.split('/')[1], f)},
             {"role": "assistant", "content": ("All tests pass." if f == 0 else f"{f} tests fail, the assertion values do not match. I did not change anything yet.")}]
    else:
        d = f"src/ledger/{rng.choice(WORDS_A)}"
        c = tc("list_dir", path=d)
        m = [{"role": "user", "content": f"What is in {d}?"}, {"role": "assistant", "content": "", "tool_calls": [c]},
             {"role": "tool", "tool_call_id": c["id"], "content": gen_ls(rng, d)},
             {"role": "assistant", "content": f"{d} holds a handful of helper modules plus __init__.py."}]
    return m


def history(v, seed, n_ep):
    rng = random.Random(seed)
    c = tc("read_file", path=v["path"])
    first = [{"role": "user", "content": f"Open {v['path']} so we know the current setup."}, {"role": "assistant", "content": "", "tool_calls": [c]},
             {"role": "tool", "tool_call_id": c["id"], "content": planted(v)},
             {"role": "assistant", "content": f"Done. The file sets {v['key']} = {v['old']}, workers = 4 and timeout_s = 30."}]
    msgs = [{"role": "system", "content": SYSTEM}] + first
    for k in range(n_ep):
        msgs += episode(rng, k, v)
    return msgs


def est(msgs):
    return ntok(json.dumps(msgs) + json.dumps(TOOLS))


RATIO = [1.0]


def build(v, seed, target, final_user):
    """so viele Episoden, bis est*RATIO >= target (letzter Schritt knapp darunter)"""
    n = 0
    lo = 0
    msgs = history(v, seed, 0)
    while True:
        nxt = history(v, seed, n + 1)
        if est(nxt + [final_user]) * RATIO[0] > target:
            break
        n += 1
        if n > 400:
            break
    return history(v, seed, n) + [final_user], n


def chat(msgs, max_tokens, seed, think=True, timeout=1800):
    return post("/v1/chat/completions", {"messages": msgs, "tools": TOOLS, "max_tokens": max_tokens, "seed": seed,
                                         "chat_template_kwargs": {"enable_thinking": think}}, timeout)


def summ(r):
    m = r["choices"][0]["message"]
    calls = [(c["function"]["name"], c["function"]["arguments"]) for c in (m.get("tool_calls") or [])]
    t = r.get("timings", {})
    return dict(prompt_n=r["usage"]["prompt_tokens"], completion_n=r["usage"]["completion_tokens"], finish=r["choices"][0]["finish_reason"],
                calls=calls, content=(m.get("content") or "")[:200], reasoning_chars=len(m.get("reasoning_content") or ""),
                prefill_tps=round(t.get("prompt_per_second", 0), 1), decode_tps=round(t.get("predicted_per_second", 0), 1),
                prompt_ms=round(t.get("prompt_ms", 0)), cache_n=t.get("cache_n"))


def grade_edit(v, s):
    strict = any(n == "edit_file" and a.get("path") == v["path"] and str(v["new"]) in json.dumps(a) for n, a in ((n, safe(x)) for n, x in s["calls"]))
    lenient = strict or any(v["path"] in x or v["path"].split("/")[-1] in x for _, x in s["calls"])
    return strict, lenient


def safe(x):
    try:
        return json.loads(x)
    except Exception:
        return {}


RES = []


def save(r):
    RES.append(r)
    open(os.path.join(D, f"{NAME}-longctx.jsonl"), "a").write(json.dumps(r, ensure_ascii=False) + "\n")
    log("LONG", json.dumps(r, ensure_ascii=False)[:600])


try:
    # Kalibrierung Token-Schaetzung gegen echte Prompt-Token
    v0 = VARIANTS[0]
    fu = {"role": "user", "content": "x"}
    m0, n0 = build(v0, 1000, 3000, fu)
    cal = chat(m0, 1, 1, think=False)
    RATIO[0] = cal["usage"]["prompt_tokens"] / est(m0)
    log("Kalibrierung: est", est(m0), "real", cal["usage"]["prompt_tokens"], "ratio", round(RATIO[0], 3))
    m1, _ = build(v0, 1001, 12000, fu)
    cal = chat(m1, 1, 1, think=False)
    RATIO[0] = cal["usage"]["prompt_tokens"] / est(m1)
    log("Kalibrierung 2: est", est(m1), "real", cal["usage"]["prompt_tokens"], "ratio", round(RATIO[0], 3))

    levels = [("8k", 8000, 4096), ("16k", 16000, 4096), ("24k", 24000, 4096), ("30k", 30000, 2400)]
    for lname, target, mt in levels:
        for vi, v in enumerate(VARIANTS):
            fu = {"role": "user", "content": f"Set {v['key']} to {v['new']} in the file we looked at earlier. Change nothing else."}
            msgs, n = build(v, 2000 + vi, target, fu)
            ph = f"long-{lname}"
            phase[0] = ph
            ts = time.time()
            try:
                r = chat(msgs, mt, 42 + vi)
                s = summ(r)
                st, le = grade_edit(v, s)
                save(dict(test="tool_call", level=lname, variant=vi, episodes=n, max_tokens=mt, **s, strict=st, lenient=le,
                          reserve=CTX - s["prompt_n"] - mt, vram_peak=peak(ph), s=round(time.time() - ts)))
            except urllib.error.HTTPError as e:
                save(dict(test="tool_call", level=lname, variant=vi, episodes=n, error=e.code, body=e.read().decode()[:400]))
            except Exception as e:
                save(dict(test="tool_call", level=lname, variant=vi, episodes=n, error=repr(e)))

    # eine vollstaendige Mehrfach-Runde nahe am Limit (Tool-Roundtrip bis zur Schlussantwort), 3 Varianten
    for vi, v in enumerate(VARIANTS):
        ph = "roundtrip"; phase[0] = ph
        fu = {"role": "user", "content": f"Run the tests in {v['tests']} and tell me how many passed."}
        msgs, n = build(v, 3000 + vi, 29000, fu)
        steps = []
        try:
            for step in range(4):
                r = chat(msgs, 2400, 7 + vi + step)
                s = summ(r)
                steps.append(s)
                m = r["choices"][0]["message"]
                if not m.get("tool_calls"):
                    break
                am = {"role": "assistant", "content": m.get("content") or "", "tool_calls": m["tool_calls"]}
                msgs.append(am)
                for c in m["tool_calls"]:
                    a = safe(c["function"]["arguments"])
                    out = "============ test session starts ============\ncollected 17 items\n" + "\n".join(
                        f"{a.get('target', 'tests')}/test_{w}.py::test_{w}_basic PASSED" for w in WORDS_A[:17]) + "\n==== 17 passed in 1.84s ===="
                    msgs.append({"role": "tool", "tool_call_id": c["id"], "content": out})
            final = steps[-1]
            good = (steps[0]["calls"] and steps[0]["calls"][0][0] == "run_tests" and not final["calls"] and final["finish"] == "stop" and "17" in final["content"])
            save(dict(test="roundtrip", variant=vi, episodes=n, steps=steps, complete=bool(good), vram_peak=peak(ph)))
        except Exception as e:
            save(dict(test="roundtrip", variant=vi, error=repr(e), steps=steps))

    # Anfrage ueber dem Limit
    phase[0] = "over"
    v = VARIANTS[0]
    fu = {"role": "user", "content": f"Set {v['key']} to {v['new']} in the file we looked at earlier."}
    msgs, n = build(v, 4000, 34500, fu)
    try:
        r = chat(msgs, 512, 1)
        save(dict(test="over_limit", target=34500, accepted=True, **summ(r)))
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        save(dict(test="over_limit", target=34500, http=e.code, body=body[:500]))
    # Prompt passt, Prompt+max_tokens passt nicht: Generierung muss am Kontextende enden, nicht still verkuerzen
    msgs, n = build(v, 4001, 31000, {"role": "user", "content": "Write a very long, detailed essay (at least 5000 words) about the history of double-entry bookkeeping. Do not use tools."})
    try:
        r = chat(msgs, 6000, 2, think=False)
        s = summ(r)
        save(dict(test="prompt_fits_gen_overflows", max_tokens=6000, **s, total=s["prompt_n"] + s["completion_n"]))
    except urllib.error.HTTPError as e:
        save(dict(test="prompt_fits_gen_overflows", http=e.code, body=e.read().decode()[:500]))
    # Server-Zustand danach
    try:
        save(dict(test="health_after", health=urllib.request.urlopen(URL + "/health", timeout=5).read().decode(), alive=srv.poll() is None))
    except Exception as e:
        save(dict(test="health_after", error=repr(e), alive=srv.poll() is None))
finally:
    phase[0] = "end"
    time.sleep(1)
    summary = dict(kind=KIND, args=args, bin=BIN, usable=USABLE, peak_total=max(s[2] for s in samples), spare=USABLE - max(s[2] for s in samples),
                   peak_by_phase={p: peak(p) for p in sorted({s[1] for s in samples})},
                   temp_max=max(s[3] for s in samples), sw_thermal_samples=sum(s[4] for s in samples), hw_slowdown_samples=sum(s[5] for s in samples), n_samples=len(samples),
                   crashed=srv.poll() is not None)
    json.dump(summary, open(os.path.join(D, f"{NAME}-summary.json"), "w"), indent=1)
    log("SUMMARY", json.dumps(summary))
    stop_samp[0] = True
    if srv.poll() is None:
        srv.terminate()
        try:
            srv.wait(40)
        except Exception:
            srv.kill()
