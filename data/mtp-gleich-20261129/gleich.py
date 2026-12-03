#!/usr/bin/env python3
"""MTP-Gleichheit (decisions.md Messschritt 2): PolyStrata window 8 (MTP) gegen window 1, dieselbe MTP-GGUF,
dieselben Greedy-Prompts. Arme w1, w8, w1b (w1b = Eigenrauschen ohne MTP). Läuft im GPU-Fenster auf the-box.
Startet server.py selbst auf 127.0.0.1:8095 (eigener Key), je Arm eine Config, schreibt <out>/<arm>.jsonl,
die Engine-Logs und am Ende diff.md. Aufruf: venv-poly/bin/python gleich.py <out>"""
import json, os, secrets, subprocess, sys, time, urllib.request, difflib

POLY = "/opt/polystrata/current"
PY = "~/src/iee/venv-poly/bin/python"
BASE = "/etc/llama-server/poly/coding-mtp.json"
START_PROFILE = "~/src/iee/poly/profile-mtp.txt"
PORT = 8095
OUT = sys.argv[1]
KEY = secrets.token_hex(16)

PROMPTS = [
    ("py-lru", False, "Schreibe in Python eine LRU-Cache-Klasse mit get/put in O(1), ohne functools. Nur Code."),
    ("rust-err", False, "Erkläre in fünf Sätzen den Unterschied zwischen anyhow und thiserror in Rust."),
    ("sql", False, "Gib eine SQL-Abfrage, die pro Kunde den Monat mit dem höchsten Umsatz liefert. Tabelle orders(kunde_id, datum, betrag)."),
    ("bash", False, "Ein Bash-Einzeiler, der alle .log-Dateien älter als 7 Tage unter /var/log/app komprimiert. Mit kurzer Erklärung."),
    ("mathe", False, "Wie viele positive Teiler hat 360? Rechne schrittweise."),
    ("json", False, "Gib ein JSON-Objekt für einen Kalendereintrag: Titel, Start, Ende (ISO 8601), Teilnehmer (Liste), Ort. Nur JSON."),
    ("review", False, "Finde den Fehler: def mittel(xs): return sum(xs) / len(xs) if xs else sum(xs) / 1. Was passiert bei []?"),
    ("en-long", False, "Describe how a write-ahead log gives durability in a database, step by step, in about 250 words."),
    ("think-algo", True, "Gegeben ein Array von Ganzzahlen, finde die längste streng steigende Teilfolge. Algorithmus in O(n log n) mit Begründung."),
    ("think-puzzle", True, "Drei Schalter unten, drei Lampen oben, du darfst einmal nach oben gehen. Wie findest du die Zuordnung?"),
]


def cfg_for(arm):
    c = json.load(open(BASE))
    prof = f"{OUT}/profile-{arm}.txt"
    subprocess.run(["cp", START_PROFILE, prof], check=True)
    a = c["args"]
    a[a.index("--expert-profile") + 1] = prof
    c["log"] = f"{OUT}/engine-{arm}.log"
    c["port"] = PORT
    if arm.startswith("w1"):
        a[a.index("--window") + 1] = "1"
        a.append("--no-draft")
        c["mtp"] = False
    p = f"{OUT}/cfg-{arm}.json"
    json.dump(c, open(p, "w"), indent=1)
    return p


def post(body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    return json.load(urllib.request.urlopen(r, timeout=900))


def healthy():
    try:
        return json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)).get("status") == "ok"
    except Exception:
        return False


def vram():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])


def arm(name):
    env = {**os.environ, "STRATA_API_KEY": KEY}
    env.pop("STRATA_FREEZE_EXPERTS", None)
    srv = subprocess.Popen([PY, "-I", f"{POLY}/terminal/serve/server.py", "--engine", "strata", "--config", cfg_for(name),
                            "--host", "127.0.0.1", "--port", str(PORT)], cwd=f"{POLY}/terminal", env=env,
                           stdout=open(f"{OUT}/server-{name}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while not healthy():
        if srv.poll() is not None or time.time() - t0 > 600:
            raise SystemExit(f"{name}: server kam nicht hoch (exit {srv.poll()})")
        time.sleep(2)
    print(f"{name}: bereit nach {time.time()-t0:.0f} s, VRAM {vram()} MiB", flush=True)
    peak = 0
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for pid, think, text in PROMPTS:
            body = {"model": "qwen3.6-35b-a3b", "messages": [{"role": "user", "content": text}], "temperature": 0,
                    "max_tokens": 1536 if think else 400, "chat_template_kwargs": {"enable_thinking": think}}
            t = time.time()
            r = post(body)
            peak = max(peak, vram())
            m = r["choices"][0]["message"]
            row = {"arm": name, "id": pid, "think": think, "content": m.get("content") or "",
                   "reasoning": m.get("reasoning_content") or "", "finish": r["choices"][0].get("finish_reason"),
                   "tokens": r.get("usage", {}).get("completion_tokens"), "s": round(time.time() - t, 2)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  {pid}: {row['tokens']} tok in {row['s']} s", flush=True)
        if name == "w8":   # laufen die Drafts unter T0,6 (Sampling-Block)? Akzeptanz steht im Engine-Log
            for i in range(2):
                r = post({"model": "qwen3.6-35b-a3b", "messages": [{"role": "user", "content": PROMPTS[0][2]}],
                          "max_tokens": 400, "seed": 42 + i, "chat_template_kwargs": {"enable_thinking": False}})
                print(f"  t06-{i}: {r.get('usage', {}).get('completion_tokens')} tok (Sampling aus Config)", flush=True)
    print(f"{name}: VRAM-Spitze {peak} MiB", flush=True)
    os.killpg(srv.pid, 15)
    try:
        srv.wait(60)
    except subprocess.TimeoutExpired:
        os.killpg(srv.pid, 9)
    time.sleep(5)


def first_diff(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return n if (n < len(a) or n < len(b)) else None


def report():
    rows = {}
    for a in ("w1", "w8", "w1b"):
        for line in open(f"{OUT}/{a}.jsonl"):
            r = json.loads(line)
            rows[(a, r["id"])] = r
    out = ["# MTP-Gleichheit: Text-Diff je Prompt", "",
           "Erste abweichende Zeichenposition in reasoning+content (— = identisch), Länge in Zeichen.", "",
           "| Prompt | think | len w1 | w1 vs w1b | w1 vs w8 | Ähnlichkeit w1/w8 |", "|---|---|---|---|---|---|"]
    for pid, think, _ in PROMPTS:
        t = {a: rows[(a, pid)]["reasoning"] + "\n---\n" + rows[(a, pid)]["content"] for a in ("w1", "w8", "w1b")}
        d_noise, d_mtp = first_diff(t["w1"], t["w1b"]), first_diff(t["w1"], t["w8"])
        sim = difflib.SequenceMatcher(None, t["w1"], t["w8"]).ratio()
        out.append(f"| {pid} | {think} | {len(t['w1'])} | {d_noise if d_noise is not None else '—'} | "
                   f"{d_mtp if d_mtp is not None else '—'} | {sim:.3f} |")
        if d_mtp is not None:
            k = max(0, d_mtp - 80)
            out += ["", f"<details><summary>{pid}: Stelle {d_mtp}</summary>", "", "```",
                    "w1: " + t["w1"][k:d_mtp + 120].replace("\n", "⏎"), "w8: " + t["w8"][k:d_mtp + 120].replace("\n", "⏎"),
                    "```", "</details>"]
    open(f"{OUT}/diff.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out[:16]))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if len(sys.argv) > 2 and sys.argv[2] == "report":
        report()
        raise SystemExit
    for a in ("w1", "w8", "w1b"):
        arm(a)
    report()
    print("FERTIG", flush=True)
