#!/usr/bin/env python3
"""Live-Routing 2026-12-01: KV q4_0/32k fuer bonsai-27b-mtp (interne Router-Revision).

EIN Aufruf `python3 -I live_routing.py OUT GO` (Keys aus einem lokalen Secret-Store gelesen).
Keys nur aus der Umgebung, nie ausgegeben. Profilwechsel macht die Session (llama_dienst, ohne force) und legt
GO/go-<phase> an. Phasen: explain (sofort), bonsai-27b, bonsai-27b-mtp. Ergebnis: OUT/ergebnis.jsonl.
"""
import json, os, ssl, sys, time, urllib.error, urllib.request

BASE = "https://<pi>.local:4780"
HERE = os.path.dirname(os.path.abspath(__file__))
CA = os.environ.get("<internal-project>_CA_FILE", "/tmp/lr/ca.crt")
CLIENT = "example-client"
TOOLS = json.load(open(os.path.join(HERE, "tools.json")))
FILL = open(os.path.join(HERE, "filler.txt"), encoding="utf-8").read()
CTX = ssl.create_default_context(cafile=CA)
OUT, GO = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "ergebnis.jsonl"), "a")
MTP, STD = "bonsai-27b-mtp", "bonsai-27b"
BPT = 3  # <internal-project>s Schaetzung: UTF-8-Bytes / 3


def post(path, body, key, headers=None, timeout=900):
    h = {"Authorization": f"Bearer {os.environ[key]}", "Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=h, method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=timeout) as r:
            return r.status, json.loads(r.read()), round(time.monotonic() - t0, 2)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            b = json.loads(raw)
        except ValueError:
            b = {"raw": raw[:500].decode(errors="replace")}
        return e.code, b, round(time.monotonic() - t0, 2)


def log(rec):
    rec["zeit"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    LOG.write(json.dumps(rec, ensure_ascii=False) + "\n")
    LOG.flush()
    print(json.dumps({k: rec[k] for k in ("pruefung", "profil", "http", "ok") if k in rec}, ensure_ascii=False), flush=True)


def est(msgs, tools=True):
    n = sum(len(json.dumps(m, ensure_ascii=False, separators=(",", ":")).encode()) for m in msgs)
    if tools:
        n += len(json.dumps(TOOLS, ensure_ascii=False, separators=(",", ":")).encode())
    return -(-n // BPT)


SYSTEM = "Du bist ein Agent mit Werkzeugen. Nutze die Werkzeuge, wenn die Aufgabe es verlangt."
FRAGE = "Lies mit dem Werkzeug read die Datei README.md und antworte danach nur mit ihrer ersten Zeile."
TOOL_ERGEBNIS = "# <internal-project> Live-Routing-Test\nZweite Zeile."
BASEMSGS = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": FRAGE}]


def history(target_prompt_est):
    """System + akkumulierte read-Runden (assistant tool_call, tool result mit Quelltext) + Frage.
    Wird in 6000-Zeichen-Runden aufgefuellt, bis die <internal-project>-Schaetzung das Ziel erreicht."""
    msgs = [BASEMSGS[0]]
    i = 0
    while est(msgs + [BASEMSGS[1]]) < target_prompt_est:
        chunk = FILL[(i * 6000) % (len(FILL) - 6000):][:6000]
        cid = f"call_h{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function",
                     "function": {"name": "read", "arguments": json.dumps({"path": f"src/teil{i}.ts"})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": chunk})
        i += 1
    return msgs + [BASEMSGS[1]]


def big_user(target_prompt_est):
    n = 0
    msgs = [{"role": "user", "content": ""}]
    # Bytes ~ 3 * Ziel; Text so lange wiederholen, bis die Schaetzung erreicht ist
    need = target_prompt_est * BPT - len(json.dumps(TOOLS, ensure_ascii=False, separators=(",", ":")).encode()) - 40
    txt = (FILL * (need // len(FILL) + 1))[:need]
    return [{"role": "user", "content": txt}]


def req(model, msgs, max_tokens=None, tools=True):
    r = {"model": model, "messages": msgs}
    if tools:
        r["tools"] = TOOLS
    if max_tokens:
        r["max_tokens"] = max_tokens
    return r


def explain(model, msgs, max_tokens=None, task="agent_tools"):
    return post("/v1/route/explain", {"client": CLIENT, "task": task, "request": req(model, msgs, max_tokens)},
                "ROUTER_ADMIN_KEY")


def chat(model, msgs, max_tokens=4096):
    return post("/v1/chat/completions", req(model, msgs, max_tokens), "ROUTER_CHAT_KEY",
                {"X-<internal-project>-Task": "agent_tools"})


def jtxt(b):
    return json.dumps(b, ensure_ascii=False)


def phase_explain():
    short = BASEMSGS
    long_ = history(19400)              # ~20.5k inkl. Reserve 1024 (Baseline 11-30: needed 20532)
    over = big_user(32000)              # + 1024 Reserve = ~33.0k > 32768
    for name, msgs, mt in (("kurz", short, None), ("lang ~20.5k", long_, None), ("ueber 32768", over, None)):
        for wish in ("", MTP, STD):
            st, b, _ = explain(wish, msgs, mt)
            log({"pruefung": f"explain {name}", "profil": wish or "(kein Wunsch)", "http": st,
                 "prompt_est": est(msgs), "antwort_voll": b})
    # Case 3: expliziter Wunsch bonsai-27b mit ~20k muss abgelehnt werden
    # (steckt oben schon als 'lang ~20.5k' mit Wunsch STD)


def check_chat_refused(model, msgs, label, mt=4096):
    st, b, dt = chat(model, msgs, mt)
    log({"pruefung": label, "profil": model, "http": st, "dauer_s": dt, "prompt_est": est(msgs),
         "ok": st in (400, 403, 422) and "choices" not in b, "antwort_voll": b if "choices" not in b else "CHOICES!",
         "model_in_antwort": b.get("model")})


def roundtrip(profil, label, msgs0):
    st, b, dt = chat(profil, msgs0)
    ch = (b.get("choices") or [{}])[0]
    m1 = ch.get("message") or {}
    calls = m1.get("tool_calls") or []
    log({"pruefung": f"{label} 1 tool_call", "profil": profil, "http": st, "dauer_s": dt, "prompt_est": est(msgs0),
         "model_in_antwort": b.get("model"), "finish_reason": ch.get("finish_reason"), "usage": b.get("usage"),
         "calls": [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in calls],
         "reasoning_len": len(m1.get("reasoning_content") or ""), "fehler": b.get("error"),
         "ok": st == 200 and bool(calls) and calls[0]["function"]["name"] == "read"})
    if not (st == 200 and calls):
        return
    asst = {"role": "assistant", "content": m1.get("content") or "", "tool_calls": calls}
    if m1.get("reasoning_content"):
        asst["reasoning_content"] = m1["reasoning_content"]
    msgs = msgs0 + [asst] + [{"role": "tool", "tool_call_id": c["id"], "content": TOOL_ERGEBNIS} for c in calls]
    st, b, dt = chat(profil, msgs)
    ch = (b.get("choices") or [{}])[0]
    m2 = ch.get("message") or {}
    c = m2.get("content") or ""
    log({"pruefung": f"{label} 2 tool_result -> antwort", "profil": profil, "http": st, "dauer_s": dt,
         "prompt_est": est(msgs), "model_in_antwort": b.get("model"), "finish_reason": ch.get("finish_reason"),
         "usage": b.get("usage"), "content": c[:300], "fehler": b.get("error"),
         "ok": st == 200 and "<internal-project> Live-Routing-Test" in c and not m2.get("tool_calls")})


def warte(name):
    print(f"warte auf {GO}/go-{name}", flush=True)
    while not os.path.exists(os.path.join(GO, f"go-{name}")):
        time.sleep(3)


phase_explain()
open(os.path.join(GO, "done-explain"), "w").close()

LONG = history(18000)   # ~18k Prompt + 4096 max_tokens = ~22k needed
warte(STD)
st, b, _ = explain(STD, BASEMSGS)
log({"pruefung": "explain vor roundtrip", "profil": STD, "http": st, "antwort_voll": b})
roundtrip(STD, "roundtrip kurz", BASEMSGS)
check_chat_refused(STD, LONG, "case3 chat bonsai-27b ~20k (Wunsch strikt)")
open(os.path.join(GO, f"done-{STD}"), "w").close()

warte(MTP)
st, b, _ = explain(MTP, BASEMSGS)
log({"pruefung": "explain vor roundtrip", "profil": MTP, "http": st, "antwort_voll": b})
check_chat_refused(STD, LONG, "case3 chat bonsai-27b ~20k bei GELADENEM mtp (kein Fallback)")
check_chat_refused(MTP, big_user(32000), "case2 chat ueber 32768 (mtp geladen)", 1024)
roundtrip(MTP, "roundtrip kurz", BASEMSGS)
roundtrip(MTP, "roundtrip lang ~20k", LONG)
open(os.path.join(GO, f"done-{MTP}"), "w").close()
print("fertig", flush=True)
