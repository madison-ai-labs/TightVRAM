#!/usr/bin/env python3
"""memfd-Experten (Idee 1, 4K-memfd): Lifecycle- und Leistungstest. Laeuft als Job bei gestopptem Dienst:
    python3 -u ~/bench/laden/lifecycle.py [phase ...]
Transiente Unit llama-memfd-test (FileDescriptorStoreMax=1, NotifyAccess=main, Restart=on-failure,
FileDescriptorStorePreserve Default = restart), 127.0.0.1:8082, ohne TLS/Key. Der echte Dienst bleibt wie er ist.
Profil = EnvironmentFile ~/bench/laden/memfd-active.env, umgeschrieben + restart wie bei unserer Dienststeuerung.
Ergebnisse: ~/bench/laden/memfd-roh/<phase>.json, Gesamtlog stdout."""
import json, os, random, shlex, subprocess, sys, threading, time, urllib.request
from pathlib import Path

H = Path.home()
D = H / "bench/laden/memfd-roh"
D.mkdir(parents=True, exist_ok=True)
ENVF = H / "bench/laden/memfd-active.env"
UNIT = "llama-memfd-test"
PORT = 8082
URL = f"http://127.0.0.1:{PORT}"
NEU = str(H / "src/llama.cpp-memfd/build/bin/llama-server")
ALT = "/opt/llama.cpp/b12156-45b6604b2-pf/llama-server"


def profil(name):
    env = {}
    for line in open(f"/etc/llama-server/profiles/{name}.env"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k] = v
    return env


def schreibe_env(name, binary, memfd, dio=None):
    env = profil(name)
    args = env["LLAMA_ARGS"]
    if dio and "--load-mode" not in args:
        args += " --load-mode dio"
    env["LLAMA_ARGS"] = args
    env["LLAMA_BIN"] = binary
    if memfd:
        env["LLAMA_EXPERT_MEMFD"] = "1"
    ENVF.write_text("".join(f"{k}={v}\n" for k, v in env.items()))
    return env


def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise SystemExit(f"FAIL {cmd}: {r.stdout} {r.stderr}")
    return r.stdout.strip()


def meminfo():
    m = {}
    for l in open("/proc/meminfo"):
        k, v = l.split(":")
        m[k] = int(v.split()[0]) * 1024
    return m


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_ev = threading.Event()
        self.min_avail = 1 << 62
        self.max_shmem = 0
        self.max_cache_ohne_shmem = 0
        self.max_used = 0

    def run(self):
        while not self.stop_ev.is_set():
            m = meminfo()
            self.min_avail = min(self.min_avail, m["MemAvailable"])
            self.max_shmem = max(self.max_shmem, m["Shmem"])
            self.max_cache_ohne_shmem = max(self.max_cache_ohne_shmem, m["Cached"] - m["Shmem"])
            self.max_used = max(self.max_used, m["MemTotal"] - m["MemFree"] - m["Buffers"] - m["Cached"] + m["Shmem"])
            time.sleep(0.1)

    def ergebnis(self):
        self.stop_ev.set()
        self.join()
        g = lambda x: round(x / 1e9, 2)
        return {"min_MemAvailable_GB": g(self.min_avail), "max_Shmem_GB": g(self.max_shmem),
                "max_Cached_ohne_Shmem_GB": g(self.max_cache_ohne_shmem), "max_belegt_GB": g(self.max_used)}


def health():
    try:
        with urllib.request.urlopen(URL + "/health", timeout=2) as f:
            return f.status == 200
    except Exception:
        return False


def warte_health(t0, timeout=300):
    while time.time() - t0 < timeout:
        if health():
            return round(time.time() - t0, 2)
        time.sleep(0.05)
    return None


def unit_show():
    out = sh(f"systemctl show {UNIT} -p ActiveState -p MainPID -p NFileDescriptorStore -p NRestarts", check=False)
    return dict(l.split("=", 1) for l in out.splitlines() if "=" in l)


def journal(since):
    out = sh(f"journalctl -u {UNIT} --since @{since:.0f} -o cat --no-pager", check=False)
    return [l for l in out.splitlines() if "llama-memfd" in l or "host_buffer_from_ptr" in l or "error" in l.lower()][-30:]


def mem_kurz():
    m = meminfo()
    return {k: round(m[k] / 1e9, 2) for k in ("MemAvailable", "MemFree", "Cached", "Shmem")}


def starte_unit():
    sh(f"sudo -n systemctl reset-failed {UNIT}", check=False)
    sh(f"sudo -n systemd-run --unit={UNIT} --uid=$USER --gid=$USER --expand-environment=no "
       f"-p FileDescriptorStoreMax=1 -p NotifyAccess=main -p Restart=on-failure -p RestartSec=2 -p LimitCORE=0 "
       f"-p EnvironmentFile={ENVF} "
       f"/bin/bash -c 'exec $LLAMA_BIN $LLAMA_ARGS --host 127.0.0.1 --port {PORT} --no-webui'")


def schritt(name, aktion, erwartung=""):
    """aktion: 'start' | 'restart' | 'kill' | 'stop'"""
    vor = mem_kurz()
    s = Sampler()
    s.start()
    t0 = time.time()
    if aktion == "start":
        starte_unit()
    elif aktion == "restart":
        sh(f"sudo -n systemctl restart {UNIT}")
    elif aktion == "kill":
        pid = unit_show()["MainPID"]
        sh(f"sudo -n kill -KILL {pid}")
    elif aktion == "stop":
        sh(f"sudo -n systemctl stop {UNIT}")
    if aktion == "stop":
        t_h = None
        time.sleep(3)
    else:
        time.sleep(0.3)
        t_h = warte_health(t0)
        time.sleep(1.0)
    r = {"schritt": name, "aktion": aktion, "erwartung": erwartung, "bis_health_s": t_h, "mem_vor": vor,
         "speicher_waehrend": s.ergebnis(), "mem_nach": mem_kurz(), "unit": unit_show(), "journal": journal(t0 - 1)}
    (D / f"{name}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(json.dumps({k: r[k] for k in ("schritt", "bis_health_s", "speicher_waehrend", "mem_nach")}, ensure_ascii=False))
    print("  unit:", r["unit"])
    for l in r["journal"]:
        print("  |", l[:220])
    return r


WORTE = ("alpha beta gamma delta epsilon zeta theta kappa lambda sigma omega river stone cloud forest number "
         "signal vector matrix kernel buffer memory thread queue packet socket parser token expert router").split()


def bench(name, reps=3):
    """Prefill ~8K Token und Decode 256 Token, jeder Lauf mit eigenem Text (kein Prompt-Cache-Treffer)."""
    res = []
    for i in range(reps):
        rnd = random.Random(1000 + i)
        text = f"Lauf {name} {i} {time.time()}\n" + " ".join(rnd.choice(WORTE) for _ in range(7000))
        body = {"prompt": text + "\nFasse zusammen:", "n_predict": 256, "temperature": 0, "ignore_eos": True,
                "cache_prompt": False}
        r = urllib.request.Request(URL + "/completion", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=600) as f:
            t = json.load(f)["timings"]
        res.append({"prompt_n": t["prompt_n"], "pp_tps": round(t["prompt_per_second"], 1),
                    "predicted_n": t["predicted_n"], "tg_tps": round(t["predicted_per_second"], 2)})
        print(f"  bench {name} {i}: {res[-1]}")
    (D / f"bench-{name}.json").write_text(json.dumps(res, indent=1))
    return res


PHASEN = {}


def phase(f):
    PHASEN[f.__name__] = f
    return f


@phase
def p0_alt():
    """Referenz: bisheriger Dienst-Build (pf), coding-pf, gleiche Unit-Bedingungen."""
    schreibe_env("coding-pf", ALT, memfd=False)
    schritt("p0-alt-start", "start", "wie heute ~14 s")
    bench("alt")
    schritt("p0-alt-stop", "stop")


@phase
def p1_erster_start():
    sh("sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null")
    schreibe_env("coding-pf", NEU, memfd=True)
    schritt("p1-erster-start", "start", "neuer memfd, fallocate+register, dio-Read, FDSTORE")
    bench("neu-frisch")


@phase
def p2_warm():
    schritt("p2-warmer-neustart", "restart", "wiederhergestellt, kein Read")
    bench("neu-wiederhergestellt")
    schritt("p2-warmer-neustart-2", "restart", "wiederhergestellt")


@phase
def p3_profilwechsel():
    schreibe_env("coding-fast", NEU, memfd=True)
    schritt("p3-profil-coding-fast", "restart", "gleiches Modell, ub 8192/ctx 64k: wiederhergestellt")
    schreibe_env("coding-pf", NEU, memfd=True)
    schritt("p3-profil-zurueck-coding-pf", "restart", "wiederhergestellt")


@phase
def p5_absturz():
    schritt("p5-absturz-sigkill", "kill", "Restart=on-failure, Store bleibt, wiederhergestellt")


@phase
def p4_modellwechsel():
    schreibe_env("heretic", NEU, memfd=True, dio=True)
    schritt("p4-modell-heretic-dio", "restart", "Modellidentitaet weicht ab -> FDSTOREREMOVE, neuer memfd, kein doppelter RAM")
    schritt("p4-heretic-dio-neustart", "restart", "heretic wiederhergestellt")
    schreibe_env("heretic", NEU, memfd=False)
    schritt("p4-modell-heretic-auto", "restart", "kein memfd in diesem Modus -> FDSTOREREMOVE, Shmem frei")
    schreibe_env("coding-pf", NEU, memfd=True)
    schritt("p4-zurueck-coding-pf", "restart", "Store leer -> neuer memfd")


@phase
def p6_stopp():
    schritt("p6-stopp", "stop", "Unit weg, Store geschlossen, Shmem/MemAvailable wie vor p1")


def main():
    namen = sys.argv[1:] or ["p0_alt", "p1_erster_start", "p2_warm", "p3_profilwechsel", "p5_absturz",
                             "p4_modellwechsel", "p6_stopp"]
    print("Basis:", mem_kurz())
    try:
        for n in namen:
            print(f"=== {n}: {PHASEN[n].__doc__ or ''}")
            PHASEN[n]()
    finally:
        sh(f"sudo -n systemctl stop {UNIT}", check=False)
        time.sleep(2)
        print("Ende:", mem_kurz(), unit_show())


if __name__ == "__main__":
    main()
