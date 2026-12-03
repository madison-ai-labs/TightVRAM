#!/usr/bin/env python3
"""Smoke-Test für llama-server auf the-box (auf der Kiste ausführen: liest den Key aus /etc/llama-server/api-keys).
Zwei Requests mit identischem ~10k-Token-Präfix und Tool-Definition: prüft Tool-Calls und Prefix-Cache (cache_n)."""
import json, time, urllib.request
key = open("/etc/llama-server/api-keys").readline().strip()

def call(body):
    r = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    t = time.time(); o = json.load(urllib.request.urlopen(r, timeout=600)); return o, time.time() - t

sysmsg = "Du bist ein Coding-Agent. " + open("~/src/llama.cpp/tools/server/README.md").read()[:40000]
tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
for q in ["Lies die Datei src/main.rs.", "Lies die Datei Cargo.toml."]:
    o, dt = call({"model": "x", "messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": q}],
                  "tools": tools, "max_tokens": 800})
    ch = o["choices"][0]; m = ch["message"]; t = o.get("timings", {})
    calls = [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []]
    print(f"{dt:.1f}s finish={ch['finish_reason']} tool_calls={calls} prompt_n={t.get('prompt_n')} "
          f"cache_n={t.get('cache_n')} pp={t.get('prompt_per_second', 0):.0f} t/s tg={t.get('predicted_per_second', 0):.1f} t/s gen={t.get('predicted_n')}")
