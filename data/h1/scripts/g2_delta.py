#!/usr/bin/env python3
"""Messblock G2/G2b: Kosten eines notwendigen Deltas auf gefülltem Kontext, engine-übergreifend (OpenAI-Chat-API).

Je Basis (16K/64K/120K Token, Text aus einem llama.cpp-Checkout, MIT) ein kalter Request, danach Deltas als
Tool-Ergebnisse im selben Tool-Loop: [system, user: Dokument] + (assistant tool_call, tool: Chunk)*. Im Tool-Loop
ohne neue User-Nachricht rendert das Qwen3.6-Template präfixstabil (H1.1), also hängt jede Anfrage nur an – kein
Checkpoint nötig, gemessen wird die notwendige Verarbeitung. Deltas 128/512/2048 Token, je 3 Wiederholungen,
Kontext wächst dabei um ≈ 8K (120K + 8K < 131072). Thinking aus, max_tokens 1, Temperatur 0.

Je Request: TTFT (Wandzeit bis zum ersten Stream-Chunk), Gesamtzeit, usage, timings (llama.cpp: prompt_n, cache_n,
prompt_ms), Delta-Token gezählt mit llama-tokenize. Der Warm-Treffer wird belegt (llama.cpp: cache_n), nicht
angenommen; bei Engines ohne timings zeigt die TTFT gegen den kalten Request, ob der Präfix getroffen wurde.

usage: g2_delta.py --url http://127.0.0.1:8090 --engine up --repo REPO --gguf GGUF --tokenize BIN --out OUT.jsonl
                   [--bases 16384,65536,122880] [--deltas 128,512,2048] [--reps 3] [--tag TEXT]
"""
import argparse, http.client, json, os, subprocess, sys, time, urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h1_prefix_sim import Tok
from h3_tasks_gen import haystack_files, build_text

SYSTEM = "You are a coding agent. Read the document and the file chunks returned by the tool. Reply briefly."
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a chunk of a repository file.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "part": {"type": "integer"}},
                         "required": ["path", "part"]}}}]


def chat(url, messages, extra):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=1800)
    body = {"model": "m", "messages": messages, "tools": TOOLS, "stream": True, "stream_options": {"include_usage": True},
            "max_tokens": 1, "temperature": 0, "top_k": 1, "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False}, **extra}
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    out = {"status": r.status, "ttft_s": None, "usage": None, "timings": None}
    if r.status != 200:
        out["error"] = r.read().decode(errors="replace")[:1000]; return out
    while True:
        line = r.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        p = line[5:].strip()
        if p == b"[DONE]":
            break
        if out["ttft_s"] is None:
            out["ttft_s"] = round(time.time() - t0, 4)
        try:
            ev = json.loads(p)
        except Exception:
            continue
        out["usage"] = ev.get("usage") or out["usage"]
        out["timings"] = ev.get("timings") or out["timings"]
    out["total_s"] = round(time.time() - t0, 4)
    return out


def sized_text(repo, files, tok, n_tokens, skip):
    ratio = 3.2
    for _ in range(4):
        t = build_text(repo, files, int(n_tokens * ratio), skip)
        n = len(tok(t))
        if abs(n - n_tokens) <= max(4, n_tokens * 0.02):
            break
        ratio *= n_tokens / n
    return t, n


def vram():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=10).stdout.split()[0])
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--engine", required=True); ap.add_argument("--tag", default="")
    ap.add_argument("--repo", required=True); ap.add_argument("--gguf", required=True); ap.add_argument("--tokenize", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bases", default="16384,65536,122880"); ap.add_argument("--deltas", default="128,512,2048")
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--extra", default="{}")
    a = ap.parse_args()
    tok = Tok(a.tokenize, a.gguf)
    files = haystack_files(a.repo)
    extra = json.loads(a.extra)
    out = open(a.out, "a")
    for base in [int(x) for x in a.bases.split(",")]:
        doc, n_doc = sized_text(a.repo, files, tok, base, skip=base % len(files))
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": doc + "\n\nI will now read more files with the tool."}]
        r = chat(a.url, msgs, extra)
        row = {"engine": a.engine, "tag": a.tag, "base": base, "doc_tokens": n_doc, "kind": "cold", "delta": None,
               "vram_mib": vram(), **r}
        out.write(json.dumps(row) + "\n"); out.flush()
        print(a.engine, base, "cold", r.get("ttft_s"), r.get("timings") and r["timings"].get("prompt_n"), file=sys.stderr)
        k = 0
        for d in [int(x) for x in a.deltas.split(",")]:
            for rep in range(a.reps):
                k += 1
                chunk, n_chunk = sized_text(a.repo, files, tok, d, skip=(base + 7919 * k) % len(files))
                cid = f"call_{k}"
                msgs = msgs + [{"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function",
                                "function": {"name": "read_file", "arguments": json.dumps({"path": f"chunk{k}", "part": k})}}]},
                               {"role": "tool", "tool_call_id": cid, "content": chunk}]
                r = chat(a.url, msgs, extra)
                row = {"engine": a.engine, "tag": a.tag, "base": base, "doc_tokens": n_doc, "kind": "delta", "delta": d,
                       "delta_tokens": n_chunk, "rep": rep, "k": k, "vram_mib": vram(), **r}
                out.write(json.dumps(row) + "\n"); out.flush()
                t = r.get("timings") or {}
                print(a.engine, base, d, rep, r.get("ttft_s"), t.get("prompt_n"), t.get("cache_n"), file=sys.stderr)


if __name__ == "__main__":
    main()
