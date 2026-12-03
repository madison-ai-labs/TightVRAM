#!/usr/bin/env python3
"""Phase H1 (offline): wie viele Token einer Agenten-Session werden erneut verarbeitet, und warum?

Rendert eine Session (h5_session_gen.py) Anfrage für Anfrage mit dem Chat-Template aus der GGUF (jinja2, wie
mache-prompts.py), tokenisiert mit llama-tokenize (nur Vokabular) und spielt die Cache-Politik der Engines nach:

  llama.cpp   Nachbau von server-context.cpp (upstream a866b4ade): Batch-Brüche an User-Message-Starts
              (letzte User-Message, keine Checkpoints, oder > min_step nach dem letzten), 4+n_ubatch und 4 Token vor
              Prompt-Ende; Checkpoint vor dem Batch, wenn er an einem User-Start beginnt oder nahe am Ende liegt;
              max. 32, Ausdünnen wie create_checkpoint(); Wiederaufnahme am jüngsten Checkpoint ≤ LCP, sonst 0.
  poly        conversations.hpp: Checkpoint alle 2048 Positionen, am Start des letzten Turns (Assistant-Header),
              vor dem letzten Prompt-Token; max. 6, Ausdünnen (engste Nachbarn, die letzten zwei bleiben).
  rs          ein Zustand nach der History (Prompt ohne Assistant-Header); Fortsetzung nur, wenn der neue Prompt
              mit dieser History beginnt, sonst System-Prompt-Stash, sonst 0. Generierte Token immer neu gelesen.

Cache nach einer Anfrage = Prompt + generierte Token. Generiert = das, was das Template für diese Assistant-Nachricht
mit erhaltenem Reasoning rendert, hinter dem Generation-Prompt (Annahme: das Modell gibt genau den geskripteten Text aus).

Kategorien je Anfrage (Token):
  new        len(Prompt) - LCP(Prompt, Cache): nicht im Cache, muss jede Engine rechnen
  ckpt_loss  LCP - Wiederaufnahmepunkt: lag im Cache, kein passender Checkpoint
  processed  new + ckpt_loss
Die Untergrenze („notwendig“) ist new in der Variante preserve_thinking + Client schickt Reasoning zurück: dort
wird nur angehängt. Alles darüber ist vermeidbar – durch das Template (Reasoning entfernt) oder durch Checkpoints.

Alles ist gerechnet [R] aus gemessenen Token-Folgen; keine Zeiten. Tokenisierung der Teilstrings ist bis auf
wenige Token an den Nahtstellen genau (BPE über die Grenze Prompt/Generierung).

usage: h1_prefix_sim.py SESSION.json GGUF TOKENIZE_BIN OUT_DIR [--n-batch 2048 --n-ubatch 2048]
"""
import argparse, copy, hashlib, json, os, subprocess, sys, tempfile

sys.path.insert(0, os.path.expanduser("~/src/llama.cpp/gguf-py"))
import gguf, jinja2

_tok_cache = {}


class Tok:
    def __init__(self, binary, gguf_path):
        self.bin, self.m = binary, gguf_path

    def __call__(self, s):
        h = hashlib.sha1(s.encode()).hexdigest()
        if h in _tok_cache:
            return _tok_cache[h]
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt") as f:
            f.write(s)
        p = subprocess.run([self.bin, "-m", self.m, "-f", f.name, "--ids", "--log-disable"],
                           capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        os.unlink(f.name)
        line = [l for l in p.stdout.splitlines() if l.startswith("[")]
        if p.returncode or not line:
            raise RuntimeError(f"llama-tokenize: {p.stderr[-500:]}")
        ids = json.loads(line[-1])
        _tok_cache[h] = ids
        return ids


def load_template(gguf_path):
    r = gguf.GGUFReader(gguf_path)
    f = r.fields["tokenizer.chat_template"]
    src = bytes(f.parts[f.data[0]]).decode()
    env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(RuntimeError(m))
    return env.from_string(src)


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def user_starts(ids, im_start, user_id):
    return [i for i in range(len(ids) - 1) if ids[i] == im_start and ids[i + 1] == user_id]


class LlamaCpp:
    def __init__(self, cms=8192, n_ckpt=32, n_batch=2048, n_ubatch=2048):
        self.cms, self.max, self.nb, self.nub = cms, n_ckpt, n_batch, n_ubatch
        self.cache, self.ck = [], []          # ck: list of (n_tokens, task)
        self.task = 0

    def _create(self, at):
        if len(self.ck) + 1 >= self.max:
            out, last = [], -1
            for n, t in self.ck:
                if t != self.task and last >= 0 and n <= last + self.cms:
                    continue
                out.append((n, t)); last = n
            self.ck = out
        while len(self.ck) >= self.max:
            self.ck.pop(0)
        self.ck.append((at, self.task))

    def request(self, P, gen, ustarts):
        self.task += 1
        N = len(P)
        L = lcp(P, self.cache)
        if L == len(self.cache) and L < N:
            start = L
        else:
            L = min(L, N - 1)
            cands = [n for n, _ in self.ck if n <= L]
            start = max(cands) if cands else 0
        self.ck = [(n, t) for n, t in self.ck if n <= start]
        us = set(ustarts)
        last_user = ustarts[-1] if ustarts else -1
        s, nbatches = start, 0
        while s < N:
            ends = [min(s + self.nb, N)]
            for off in (4 + self.nub, 4):
                e = N - min(self.nb, off)
                if e > s:
                    ends.append(e)
            for u in ustarts:
                if s < u < ends[0] and (u == last_user or not self.ck or u > self.ck[-1][0] + self.cms):
                    ends.append(u); break
            e = min(ends)
            near_end = N < e + self.nub
            do = True if e == N else (s in us or near_end)
            do = do and s > 0 and (not self.ck or s == last_user or near_end or s > self.ck[-1][0] + self.cms)
            if do:
                self._create(s)
            s, nbatches = e, nbatches + 1
        self.cache = P + gen
        return start, nbatches, len(self.ck)


class Poly:
    def __init__(self, every=2048, n_ckpt=6):
        self.every, self.max = every, n_ckpt
        self.cache, self.ck = [], []

    def _add(self, at):
        if at in self.ck:
            return
        self.ck = sorted(self.ck + [at])
        while len(self.ck) > self.max:
            best, bi = None, None
            for i in range(1, len(self.ck) - 2):        # die letzten zwei bleiben
                gap = self.ck[i + 1] - self.ck[i - 1]
                if best is None or gap < best:
                    best, bi = gap, i
            self.ck.pop(bi if bi is not None else 0)

    def request(self, P, gen, turn_at):
        N = len(P)
        L = lcp(P, self.cache)
        if L == len(self.cache) and L < N:
            start = L
        else:
            L = min(L, N - 1)
            c = [x for x in self.ck if x <= L]
            start = max(c) if c else 0
        self.ck = [x for x in self.ck if x <= start]
        for p in range((start // self.every + 1) * self.every, N, self.every):
            self._add(p)
        if start < turn_at < N:
            self._add(turn_at)
        if N - 1 > start:
            self._add(N - 1)
        self.cache = P + gen
        return start, None, len(self.ck)


class RS:
    def __init__(self, sys_len):
        self.sys_len, self.hist = sys_len, None

    def request(self, P, gen, keep):
        if self.hist is not None and len(P) > len(self.hist) and P[:len(self.hist)] == self.hist:
            start = len(self.hist)
        elif self.sys_len and len(P) > self.sys_len:
            start = self.sys_len
        else:
            start = 0
        self.hist = P[:keep]
        return start, None, 1


def build_requests(sess, tmpl, tok, think, client_reasoning, preserve):
    """Token-Folgen je Anfrage: P (Prompt), G (generierte Antwort), Metadaten. Auch von g1_replay.py benutzt."""
    msgs = sess["messages"]
    tools = sess["tools"]
    im_start = tok("<|im_start|>")[0]
    user_id = tok("<|im_start|>user")[1]
    kw = {"enable_thinking": think, "preserve_thinking": preserve}

    def strip(m, keep_reasoning):
        m = {k: v for k, v in m.items() if not k.startswith("h_")}
        if m["role"] == "assistant" and (not think or not keep_reasoning):
            m.pop("reasoning_content", None)
        return m

    def render(ms, gen):
        return tmpl.render(messages=ms, tools=tools, add_generation_prompt=gen, **kw)

    # Länge des System-Teils: gemeinsamer Präfix zweier Mini-Unterhaltungen (manche Templates verlangen eine User-Query)
    s0 = strip(msgs[0], True)
    sys_len = lcp(tok(render([s0, {"role": "user", "content": "a"}], False)), tok(render([s0, {"role": "user", "content": "b"}], False)))
    reqs = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        hist = [strip(x, client_reasoning) for x in msgs[:i]]
        prompt_s = render(hist, True)
        # Generierter Text: Antwort hinter dem Generation-Prompt, gerendert in einer Mini-Unterhaltung (die Antwort steht
        # dort hinter der letzten User-Query, ihr Reasoning bleibt also erhalten).
        probe = [strip(msgs[0], True), {"role": "user", "content": "x"}]
        base_s = render(probe, True)
        full_s = tmpl.render(messages=probe + [strip(m, True)], tools=tools, add_generation_prompt=False,
                             enable_thinking=think, preserve_thinking=True)
        if not full_s.startswith(base_s):
            raise RuntimeError(f"step {m['h_step']}: generation prompt is not a prefix of the rendered reply")
        gen_s = full_s[len(base_s):]
        P = tok(prompt_s)
        G = tok(prompt_s + gen_s.rstrip("\n"))[len(P):]
        hdr = tok("<|im_start|>assistant\n<think>\n" + ("" if think else "\n</think>\n\n"))
        reqs.append({"step": m["h_step"], "after": msgs[i - 1]["h_kind"], "P": P, "G": G, "n_hist": len(hist),
                     "keep": max(0, len(P) - len(hdr)), "us": user_starts(P, im_start, user_id)})
    return reqs, sys_len


def append_only(reqs, tok):
    """Technische Referenz: nie neu rendern. Prompt i+1 = Prompt i + Antwort i + die seit Antwort i neuen Nachrichten,
    so wie das Template sie in Anfrage i+1 rendert (Block ab dem <|im_start|> hinter Antwort i)."""
    im_start = tok("<|im_start|>")[0]
    nl = tok("\n")
    out, prev = [], None
    for r in reqs:
        if prev is None:
            A = list(r["P"])
        else:
            starts = [j for j, t in enumerate(r["P"]) if t == im_start]
            A = prev["P"] + prev["G"] + nl + r["P"][starts[prev["n_hist"] + 1]:]
        q = dict(r, P=A)
        out.append(q)
        prev = q
    return out


def run_variant(sess, tmpl, tok, think, client_reasoning, preserve, policies, nb, nub):
    reqs, sys_len = build_requests(sess, tmpl, tok, think, client_reasoning, preserve)
    engines = {name: (cls(sys_len) if name == "rs" else cls()) for name, cls in policies.items()}
    rows, cache = [], []
    for r in reqs:
        P, G = r["P"], r["G"]
        L = lcp(P, cache)              # Cache-Inhalt ist für alle Engines gleich, nur der Wiederaufnahmepunkt nicht
        row = {"step": r["step"], "after": r["after"], "prompt": len(P), "gen": len(G), "lcp": L}
        for name, eng in engines.items():
            arg = r["us"] if name.startswith("llama") else (r["keep"] if name in ("poly", "rs") else None)
            start, nbat, nck = eng.request(P, G, arg)
            row[name] = {"start": start, "new": len(P) - L, "ckpt_loss": max(0, L - start),
                         "processed": len(P) - start, "batches": nbat, "checkpoints": nck}
        rows.append(row)
        cache = P + G
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session"); ap.add_argument("gguf"); ap.add_argument("tokenize"); ap.add_argument("out")
    ap.add_argument("--n-batch", type=int, default=2048); ap.add_argument("--n-ubatch", type=int, default=2048)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sess = json.load(open(a.session))
    tmpl = load_template(a.gguf)
    tok = Tok(a.tokenize, a.gguf)
    nb, nub = a.n_batch, a.n_ubatch
    policies = {
        "llama_cms8192": lambda: LlamaCpp(8192, 32, nb, nub),
        "llama_cms2048": lambda: LlamaCpp(2048, 32, nb, nub),
        "poly": lambda: Poly(),
        "rs": RS,
    }
    variants = [
        ("think_on-client_reasoning_no-preserve_no", True, False, False),
        ("think_on-client_reasoning_yes-preserve_no", True, True, False),
        ("think_on-client_reasoning_yes-preserve_yes", True, True, True),
        ("think_on-client_reasoning_no-preserve_yes", True, False, True),
        ("think_off", False, False, False),
    ]
    result = {"meta": {**sess["meta"], "n_batch": nb, "n_ubatch": nub, "gguf": os.path.basename(a.gguf)}, "variants": {}}
    for name, think, cr, pres in variants:
        rows = run_variant(sess, tmpl, tok, think, cr, pres, policies, nb, nub)
        result["variants"][name] = rows
        print(name, "done", file=sys.stderr)
    json.dump(result, open(os.path.join(a.out, "h1-prefix-sim.json"), "w"), indent=1)

    # Zusammenfassung
    lines = ["# H1 – Neuverarbeitung je Variante (gerechnet, Token)", "",
             f"Session: {sess['meta']['source_repo']} @ {sess['meta']['commit'][:9]}, seed {sess['meta']['seed']}, "
             f"{sess['meta']['n_messages']} Nachrichten, {sess['meta']['n_user']} User-Nachrichten. Template aus `{os.path.basename(a.gguf)}`. "
             f"n_batch {nb}, n_ubatch {nub}.", ""]
    floor = sum(r["llama_cms8192"]["new"] for r in result["variants"]["think_on-client_reasoning_yes-preserve_yes"])
    lines += [f"Untergrenze (nur Anhängen, Thinking an): **{floor}** neue Token über die Session.", "",
              "| Variante | Engine | verarbeitet gesamt | davon neu | davon Checkpoint-Verlust | nach User-Nachricht | nach Tool-Ergebnis | max. Prompt | × Untergrenze |",
              "|---|---|---|---|---|---|---|---|---|"]
    for vname, rows in result["variants"].items():
        for eng in policies:
            tot = sum(r[eng]["processed"] for r in rows)
            new = sum(r[eng]["new"] for r in rows)
            ck = sum(r[eng]["ckpt_loss"] for r in rows)
            au = sum(r[eng]["processed"] for r in rows if r["after"] == "user")
            at = sum(r[eng]["processed"] for r in rows if r["after"] == "tool")
            mx = max(r["prompt"] for r in rows)
            lines.append(f"| {vname} | {eng} | {tot} | {new} | {ck} | {au} | {at} | {mx} | {tot / floor:.2f} |")
    open(os.path.join(a.out, "h1-prefix-sim.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
