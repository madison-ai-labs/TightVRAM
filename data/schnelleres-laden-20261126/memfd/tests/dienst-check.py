#!/usr/bin/env python3
"""Nach jedem Schritt am echten Dienst (llama-server.service): Store, Speicher, memfd-Log seit dem letzten Start,
Zeit Start->/health aus dem Journal, Antwort bei Temperatur 0. Key aus /etc/llama-server/api-keys (nie ausgeben).
    python3 ~/bench/laden/dienst-check.py <schritt>   -> ~/bench/laden/memfd-dienst/<schritt>.json + Kurzzeile"""
import json, ssl, subprocess, sys, time, urllib.request
from pathlib import Path

D = Path.home() / "bench/laden/memfd-dienst"
D.mkdir(parents=True, exist_ok=True)
U = "llama-server"


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


def mem():
    m = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in open("/proc/meminfo")}
    return {k: round(m[k] / 1e9, 2) for k in ("MemAvailable", "Shmem")}


def store():
    out = sh(f"sudo -n systemd-analyze fdstore {U} --json=short")
    try:
        return [(e.get("fdname"), e.get("inode")) for e in json.loads(out or "[]")]
    except Exception:
        return []


show = dict(l.split("=", 1) for l in sh(f"systemctl show {U} -p ActiveState -p MainPID -p NRestarts "
                                        "-p ExecMainStartTimestampMonotonic -p NFileDescriptorStore").splitlines())
pid = show["MainPID"]
# Zeit Start -> "server is listening" bzw. erste erfolgreiche /health ist im Journal nicht direkt; nimm den
# Startzeitpunkt der Unit und die Journalzeile "main: server is listening" (beide monotonic nicht verfuegbar ->
# Realzeit aus dem Journal mit Mikrosekunden)
j = sh(f"journalctl -u {U} _PID={pid} -o short-unix --no-pager")
lines = j.splitlines()
t_start = float(lines[0].split()[0]) if lines else None
t_ready = next((float(l.split()[0]) for l in lines if "server is listening" in l or "all slots are idle" in l), None)
memfd_log = [l.split(" ", 2)[-1] for l in lines if "llama-memfd" in l]
# vorangehende Stopp-/Start-Zeilen des Units (systemd selbst, ohne _PID)
start_ts = sh(f"systemctl show {U} -p ExecMainStartTimestamp --value")

key = open("/etc/llama-server/api-keys").readline().strip()
ctx = ssl.create_default_context(cafile="/etc/llama-server/tls/ca.crt")
body = json.dumps({"prompt": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n", "n_predict": 48,
                   "temperature": 0, "top_k": 1, "cache_prompt": False, "seed": 1}).encode()
req = urllib.request.Request("https://server.local:8080/completion", body,
                             {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
t0 = time.time()
try:
    with urllib.request.urlopen(req, context=ctx, timeout=120) as r:
        res = json.loads(r.read())
    antwort, tps = res["content"], res.get("timings", {}).get("predicted_per_second")
except Exception as e:
    antwort, tps = f"FEHLER {e}", None
health = sh("curl -s --cacert /etc/llama-server/tls/ca.crt https://server.local:8080/health")
ref = (Path.home() / "bench/laden/memfd-negativ/ref.txt").read_text()
e = {"schritt": sys.argv[1], "unit": show, "start": start_ts, "bis_bereit_s": round(t_ready - t_start, 2) if t_ready and t_start else None,
     "store": store(), "mem": mem(), "health": health, "antwort_gleich_ref": antwort == ref, "decode_tps": tps,
     "antwort": antwort, "memfd_log": memfd_log, "profil": sh("grep -m1 -o 'Qwen[^ ]*gguf' /etc/llama-server/active.env")}
(D / f"{sys.argv[1]}.json").write_text(json.dumps(e, indent=1, ensure_ascii=False))
print(json.dumps({k: e[k] for k in ("schritt", "bis_bereit_s", "store", "mem", "health", "antwort_gleich_ref", "decode_tps", "profil")},
                 ensure_ascii=False))
for l in memfd_log:
    print("  |", l[:200])
