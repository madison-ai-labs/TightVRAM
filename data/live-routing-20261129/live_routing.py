#!/usr/bin/env python3
"""Live-Routing-Test gegen <internal-server> auf <pi> (2026-11-29).

Laeuft unter EINEM Aufruf `python3 -I live_routing.py OUT GO` (Keys aus einem lokalen Secret-Store gelesen)
(ein Fingerabdruck). Keys nur aus der Umgebung, nie ausgegeben. Profilwechsel macht die Session ueber
llama_dienst (ohne force) und legt danach GO/go-<profil> an; das Skript wartet darauf, prueft per
/v1/route/explain, dass das Ziel geladen ist (result == route, kein Switch), und faehrt dann den
Tool-Roundtrip. Ergebnis: OUT/ergebnis.jsonl, je Pruefung eine Zeile.
"""
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request

BASE = "https://<pi>.local:4780"
HERE = os.path.dirname(os.path.abspath(__file__))
CA = os.environ.get("<internal-project>_CA_FILE", "/tmp/lr/ca.crt")
CLIENT = "example-client"
FREI = ["qwen3.6-35b-q4km", "coding-fast", "bonsai-27b", "bonsai-27b-mtp"]
GESPERRT = "qwen3-4b-abl"
TOOLS = json.load(open(os.path.join(HERE, "tools.json")))
CTX = ssl.create_default_context(cafile=CA)
OUT, GO = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "ergebnis.jsonl"), "a")


def post(path, body, key, headers=None, timeout=600):
    h = {"Authorization": f"Bearer {os.environ[key]}", "Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=h, method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=timeout) as r:
            return r.status, json.loads(r.read()), dict(r.headers), round(time.monotonic() - t0, 2)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            body = json.loads(raw)
        except ValueError:
            body = {"raw": raw[:500].decode(errors="replace")}
        return e.code, body, dict(e.headers), round(time.monotonic() - t0, 2)


def log(rec):
    rec["zeit"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    LOG.write(json.dumps(rec, ensure_ascii=False) + "\n")
    LOG.flush()
    print(json.dumps({k: rec[k] for k in ("pruefung", "profil", "ok") if k in rec}, ensure_ascii=False), flush=True)


def explain(model, task="agent_tools", tools=True):
    req = {"model": model, "messages": [{"role": "user", "content": "x"}]}
    if tools:
        req["tools"] = TOOLS
    st, b, _, _ = post("/v1/route/explain", {"client": CLIENT, "task": task, "request": req}, "ROUTER_ADMIN_KEY")
    return st, b


def kurz(b):
    keep = ("result", "http_status", "type", "message", "chosen", "reason", "loaded", "switch_needed",
            "rejected", "eliminated", "task", "uses_tools", "profiles_hash", "policy_hash")
    return {k: b.get(k) for k in keep if k in b}


SYSTEM = "Du bist ein Agent mit Werkzeugen. Nutze die Werkzeuge, wenn die Aufgabe es verlangt."
FRAGE = "Lies mit dem Werkzeug read die Datei README.md und antworte danach nur mit ihrer ersten Zeile."
TOOL_ERGEBNIS = "# <internal-project> Live-Routing-Test\nZweite Zeile."


def chat(model, messages, task="agent_tools", tools=True):
    body = {"model": model, "messages": messages, "max_tokens": 4096}
    if tools:
        body["tools"] = TOOLS
    return post("/v1/chat/completions", body, "ROUTER_CHAT_KEY", {"X-<internal-project>-Task": task})


def trennung(msg):
    """Thinking und Tool-Calls getrennt? Keine Denk- oder Tool-Markup-Reste im content."""
    c = msg.get("content") or ""
    marker = [m for m in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>", "\"name\": \"read\"")
              if m in c]
    return {"content_len": len(c), "reasoning_len": len(msg.get("reasoning_content") or ""),
            "tool_calls": len(msg.get("tool_calls") or []), "marker_im_content": marker}


def phase_explain():
    for m in FREI + [GESPERRT, ""]:
        st, b = explain(m)
        ok = (st == 200 and b.get("result") in ("route", "switch") and b.get("chosen") == m) if m in FREI else None
        if m == GESPERRT:
            gruende = json.dumps(b.get("rejected") or []) + json.dumps(b.get("eliminated") or [])
            ok = b.get("result") == "rejected" and ("task_denied_by_limit" in gruende or "tools_denied_by_limit" in gruende)
        log({"pruefung": "explain agent_tools", "profil": m or "(kein Wunsch)", "http": st, "ok": ok, "antwort": kurz(b)})
    st, b = explain(GESPERRT, task="chat", tools=True)
    gruende = json.dumps(b.get("rejected") or []) + json.dumps(b.get("eliminated") or [])
    log({"pruefung": "explain chat+tools", "profil": GESPERRT, "http": st,
         "ok": b.get("result") == "rejected" and "tools_denied_by_limit" in gruende, "antwort": kurz(b)})
    st, b = explain(GESPERRT, task="chat", tools=False)
    log({"pruefung": "explain chat ohne tools (Gegenprobe)", "profil": GESPERRT, "http": st,
         "ok": b.get("result") in ("route", "switch") and b.get("chosen") == GESPERRT, "antwort": kurz(b)})


def phase_ablehnung():
    """Echter Chat: qwen3-4b-abl mit agent_tools muss serverseitig scheitern, ohne Ersatzprofil."""
    st, b, h, dt = chat(GESPERRT, [{"role": "user", "content": FRAGE}])
    err = b.get("error") or {}
    log({"pruefung": "chat agent_tools abgelehnt", "profil": GESPERRT, "http": st, "dauer_s": dt,
         "ok": st in (403, 422) and "choices" not in b, "fehler": err if err else {k: b.get(k) for k in list(b)[:6]},
         "model_in_antwort": b.get("model")})


def roundtrip(profil):
    st, b = explain(profil)
    log({"pruefung": "explain vor roundtrip", "profil": profil, "http": st, "ok": b.get("result") == "route"
         and b.get("chosen") == profil and not b.get("switch_needed"), "antwort": kurz(b)})
    if b.get("result") != "route" or b.get("chosen") != profil:
        log({"pruefung": "roundtrip uebersprungen (nicht geladen, kein Switch durch <internal-project>)", "profil": profil, "ok": False})
        return
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": FRAGE}]
    st, b, h, dt = chat(profil, msgs)
    m1 = ((b.get("choices") or [{}])[0]).get("message") or {}
    calls = m1.get("tool_calls") or []
    rec = {"pruefung": "roundtrip 1 tool_call", "profil": profil, "http": st, "dauer_s": dt,
           "model_in_antwort": b.get("model"), "finish_reason": ((b.get("choices") or [{}])[0]).get("finish_reason"),
           "usage": b.get("usage"), "trennung": trennung(m1),
           "calls": [{"name": c.get("function", {}).get("name"), "arguments": c.get("function", {}).get("arguments")}
                     for c in calls], "fehler": b.get("error")}
    rec["ok"] = st == 200 and len(calls) >= 1 and calls[0]["function"]["name"] == "read" \
        and not rec["trennung"]["marker_im_content"]
    log(rec)
    if not rec["ok"]:
        return
    asst = {"role": "assistant", "content": m1.get("content") or "", "tool_calls": calls}
    if m1.get("reasoning_content"):
        asst["reasoning_content"] = m1["reasoning_content"]
    msgs += [asst] + [{"role": "tool", "tool_call_id": c["id"], "content": TOOL_ERGEBNIS} for c in calls]
    st, b, h, dt = chat(profil, msgs)
    m2 = ((b.get("choices") or [{}])[0]).get("message") or {}
    rec = {"pruefung": "roundtrip 2 tool_result -> antwort", "profil": profil, "http": st, "dauer_s": dt,
           "model_in_antwort": b.get("model"), "finish_reason": ((b.get("choices") or [{}])[0]).get("finish_reason"),
           "usage": b.get("usage"), "trennung": trennung(m2), "content": (m2.get("content") or "")[:300],
           "fehler": b.get("error")}
    rec["ok"] = st == 200 and "<internal-project> Live-Routing-Test" in (m2.get("content") or "") \
        and not m2.get("tool_calls") and not rec["trennung"]["marker_im_content"]
    log(rec)


phase_explain()
phase_ablehnung()
for p in FREI:
    print(f"warte auf {GO}/go-{p}", flush=True)
    while not os.path.exists(os.path.join(GO, f"go-{p}")):
        time.sleep(3)
    roundtrip(p)
    open(os.path.join(GO, f"done-{p}"), "w").close()
print("fertig", flush=True)
