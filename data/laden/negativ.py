#!/usr/bin/env python3
"""memfd-Experten: Negativtests vor dem Deployment. Laeuft als gpu_fenster-Job auf the-box:
    python3 -u ~/bench/laden/negativ.py
Gleiche transiente Unit wie lifecycle.py (llama-memfd-test, 127.0.0.1:8082), aber ExecStart ueber memfd-inject:
das verändert vor dem exec des Servers genau ein Feld/Byte im gespeicherten memfd (gleiche Groesse).
Pro Fall: Grund im Log, alter memfd freigegeben (punch hole, st_blocks 0) und von systemd entfernt (Barrier),
neuer memfd aus der GGUF befuellt (neue Inode im Store), Shmem nie 2 x 20 GB, Antwort bei Temperatur 0 gleich
der Referenz. Ergebnisse: ~/bench/laden/memfd-negativ/<schritt>.json + zusammenfassung.json, Gesamtlog stdout."""
import json, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path.home() / "bench/laden"))
import lifecycle as L  # noqa: E402

L.D = Path.home() / "bench/laden/memfd-negativ"
L.D.mkdir(parents=True, exist_ok=True)
INJ = str(Path.home() / "bench/laden/memfd-inject")
ERG = []


def starte_unit():
    L.sh(f"sudo -n systemctl reset-failed {L.UNIT}", check=False)
    L.sh(f"sudo -n systemd-run --unit={L.UNIT} --uid=<user> --gid=<user> --expand-environment=no "
         f"-p FileDescriptorStoreMax=1 -p NotifyAccess=main -p Restart=on-failure -p RestartSec=2 -p LimitCORE=0 "
         f"-p EnvironmentFile={L.ENVF} "
         f"/bin/bash -c 'exec {INJ} $LLAMA_BIN $LLAMA_ARGS --host 127.0.0.1 --port {L.PORT} --no-webui'")


L.starte_unit = starte_unit


def journal(since):
    out = L.sh(f"journalctl -u {L.UNIT} --since @{since:.0f} -o cat --no-pager", check=False)
    return [l for l in out.splitlines() if "llama-memfd" in l or "memfd-inject" in l or "host_buffer_from_ptr" in l
            or "error" in l.lower()][-40:]


L.journal = journal


def env(inject="", verify="", memfd=True):
    L.schreibe_env("coding-pf", L.NEU, memfd=memfd)
    with open(L.ENVF, "a") as f:
        f.write(f"MFD_INJECT={inject}\nLLAMA_EXPERT_MEMFD_VERIFY={verify}\n")


def store():
    """[(name, inode)] aus systemd-analyze fdstore"""
    r = L.subprocess.run(f"sudo -n systemd-analyze fdstore {L.UNIT} --json=short", shell=True, capture_output=True, text=True)
    if r.returncode != 0:  # unit gone (after stop) -> no store
        return []
    try:
        return [(e.get("fdname"), e.get("inode")) for e in json.loads(r.stdout or "[]")]
    except Exception:
        return [("?", r.stdout[-200:])]


def antwort():
    body = json.dumps({"prompt": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
                       "n_predict": 48, "temperature": 0, "top_k": 1, "cache_prompt": False, "seed": 1}).encode()
    req = urllib.request.Request(f"{L.URL}/completion", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["content"]


REF = {}


def fall(name, inject="", verify="", memfd=True, erwartet_im_log=(), erwartet_store=1, neue_inode=True, aktion="restart"):
    vor = store()
    env(inject, verify, memfd)
    r = L.schritt(name, aktion, f"inject={inject} verify={verify} memfd={memfd}")
    nach = store()
    text = antwort() if r["bis_health_s"] else None
    stopp = aktion == "stop"
    if "ref" not in REF and text is not None:
        REF["ref"] = text
        (L.D / "ref.txt").write_text(text)
    log = "\n".join(r["journal"])
    pruef = {
        "log": {m: (m in log) for m in erwartet_im_log},
        "store_anzahl": len(nach) == erwartet_store,
        "inode_neu": (vor != nach) if neue_inode else (vor == nach),
        "antwort_gleich_ref": stopp or text == REF.get("ref"),
        "shmem_max_unter_23gb": r["speicher_waehrend"]["max_Shmem_GB"] < 23.0,
    }
    ok = all(pruef["log"].values()) and all(v for k, v in pruef.items() if k != "log")
    e = {"fall": name, "ok": ok, "bis_health_s": r["bis_health_s"], "store_vor": vor, "store_nach": nach,
         "pruef": pruef, "antwort": text, "speicher": r["speicher_waehrend"], "mem_nach": r["mem_nach"]}
    ERG.append(e)
    (L.D / f"{name}.json").write_text(json.dumps({**r, **e}, indent=1, ensure_ascii=False))
    print(("OK  " if ok else "FAIL"), name, json.dumps(pruef, ensure_ascii=False), "store", vor, "->", nach)
    return e


def kill_beim_befuellen():
    """SIGKILL waehrend des ersten Befuellens: Store leer, nichts veroeffentlicht, RAM zurueck, Neustart legt neu an."""
    L.sh(f"sudo -n systemctl stop {L.UNIT}", check=False)
    time.sleep(2)
    env()
    basis = L.mem_kurz()
    t0 = time.time()
    starte_unit()
    # warten bis der neue memfd angelegt ist und der dio-Read laeuft
    while time.time() - t0 < 120:
        if any("neu angelegt" in l for l in L.journal(t0 - 1)):
            break
        time.sleep(0.2)
    time.sleep(1.5)
    pid = L.unit_show()["MainPID"]
    mem_kill = L.mem_kurz()
    L.sh(f"sudo -n kill -KILL {pid}")
    tk = time.time()
    # Freigabe: Store sofort leer (nichts veroeffentlicht); Shmem faellt, sobald der Kernel den toten Prozess
    # abgeraeumt hat (20 GB gepinnt + memfd). Pollen bis Shmem < 1,5 GB, Timeout 15 s.
    st_tot = store()
    unit_tot = L.unit_show()
    t_frei = None
    while time.time() - tk < 15:
        if L.mem_kurz()["Shmem"] < 1.5:
            t_frei = round(time.time() - tk, 2)
            break
        time.sleep(0.05)
    mem_tot = L.mem_kurz()
    th = L.warte_health(tk)
    time.sleep(1.0)
    log = L.journal(t0 - 1)
    st_neu = store()
    n_neu = sum("neu angelegt" in l for l in log)
    pruef = {
        "store_leer_nach_kill": len(st_tot) == 0,
        "shmem_frei_nach_kill": t_frei is not None,
        "zweimal_neu_angelegt": n_neu == 2,
        "nichts_wiederhergestellt": not any("wiederhergestellt" in l for l in log),
        "veroeffentlicht": any("veroeffentlicht (FDSTORE=1)" in l for l in log),
        "store_1_nach_neustart": len(st_neu) == 1,
        "antwort_gleich_ref": antwort() == REF.get("ref"),
    }
    ok = all(pruef.values())
    e = {"fall": "kill-beim-befuellen", "ok": ok, "pruef": pruef, "mem_basis": basis, "mem_beim_kill": mem_kill,
         "mem_nach_freigabe": mem_tot, "shmem_frei_ab_kill_s": t_frei, "unit_direkt_nach_kill": unit_tot, "store_direkt_nach_kill": st_tot,
         "bis_health_ab_kill_s": th, "store_nach": st_neu, "journal": log}
    ERG.append(e)
    (L.D / "kill-beim-befuellen.json").write_text(json.dumps(e, indent=1, ensure_ascii=False))
    print(("OK  " if ok else "FAIL"), "kill-beim-befuellen", json.dumps(pruef), "Shmem frei nach", t_frei, "s", mem_kill, "->", mem_tot)


VERWORFEN = "Seiten freigegeben (punch hole, st_blocks 0); FDSTOREREMOVE gesendet, von systemd bestaetigt"


def main():
    print("Basis:", L.mem_kurz())
    if (L.D / "ref.txt").exists():
        REF["ref"] = (L.D / "ref.txt").read_text()
    if sys.argv[1:] == ["kill"]:
        try:
            kill_beim_befuellen()
        finally:
            L.sh(f"sudo -n systemctl stop {L.UNIT}", check=False)
            (L.D / "zusammenfassung-kill.json").write_text(json.dumps(ERG, indent=1, ensure_ascii=False))
            print("GESAMT:", "GRUEN" if ERG and all(e["ok"] for e in ERG) else "NICHT GRUEN")
        return
    try:
        L.sh(f"sudo -n systemctl stop {L.UNIT}", check=False)
        env()
        fall("n0-start", erwartet_im_log=("neu angelegt", "veroeffentlicht (FDSTORE=1)"), aktion="start")
        fall("n1-restart-gueltig", erwartet_im_log=("wiederhergestellt",), neue_inode=False)
        for inj, grund in (("version", "ungueltig: Formatversion"), ("complete", "ungueltig: nicht vollstaendig"),
                           ("identity", "ungueltig: Modellidentitaet"), ("layout", "ungueltig: Tensorlayout"),
                           ("content-in", "ungueltig: Inhalt weicht von der GGUF ab")):
            fall(f"n2-{inj}", inject=inj, erwartet_im_log=(f"memfd-inject: {inj}", grund, VERWORFEN,
                                                           "neu angelegt", "veroeffentlicht (FDSTORE=1)"))
        # Grenze der Stichprobe: ein Byte ausserhalb wird nicht erkannt
        fall("n3-content-out-stichprobe", inject="content-out", erwartet_im_log=("memfd-inject: content-out", "wiederhergestellt"),
             neue_inode=False)
        # Diagnosemodus findet es
        fall("n4-content-out-vollpruefung", verify="full",
             erwartet_im_log=("Vollpruefung: Abweichung", "ungueltig: Inhalt weicht von der GGUF ab (Vollpruefung)", VERWORFEN,
                              "neu angelegt"))
        fall("n5-vollpruefung-sauber", verify="full", erwartet_im_log=("Vollpruefung:", "gleich", "wiederhergestellt"),
             neue_inode=False)
        # Start ohne memfd (Env aus): begin() verwirft am Anfang, Store leer, bisheriger Pfad
        fall("n6-ohne-env", memfd=False, erwartet_im_log=("dieser Start nutzt keinen memfd", VERWORFEN), erwartet_store=0)
        kill_beim_befuellen()
        fall("n7-stopp", erwartet_store=0, aktion="stop")
    finally:
        L.sh(f"sudo -n systemctl stop {L.UNIT}", check=False)
        time.sleep(2)
        (L.D / "zusammenfassung.json").write_text(json.dumps(ERG, indent=1, ensure_ascii=False))
        print("Ende:", L.mem_kurz(), L.unit_show())
        print("GESAMT:", "GRUEN" if ERG and all(e["ok"] for e in ERG) else "NICHT GRUEN",
              [(e["fall"], e["ok"]) for e in ERG])


if __name__ == "__main__":
    main()
