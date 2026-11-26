"""Gemeinsame Helfer fuer die Bild-Latenz-Messreihe auf der Testmaschine.

Liest den API-Key aus /etc/llama-server/api-keys (nie ausgeben, nie speichern).
Jede Anfrage wird komplett als JSONL-Zeile abgelegt.
"""
import base64, json, os, random, re, subprocess, struct, time, zlib, datetime
import requests

URL = "https://localhost:8080"
BILDER = os.path.expanduser("~/bench/bild-latenz/bilder")
RAW = os.path.expanduser("~/bench/vision-sampling-2026-11-26/raw")

with open("/etc/llama-server/api-keys") as f:
    _KEY = f.readline().strip()
HDR = {"Authorization": "Bearer " + _KEY, "Content-Type": "application/json"}

MANIFEST = json.load(open(os.path.join(BILDER, "manifest.json")))
BY_FILE = {i["file"]: i for i in MANIFEST["images"]}


def now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")


def uniq_bytes(fname, tag=None):
    """Datei-Bytes mit eindeutigem Anhang, Pixel unveraendert.
    JPEG: Zufallsbytes hinter EOI. PNG: tEXt-Chunk vor IEND."""
    data = open(os.path.join(BILDER, fname), "rb").read()
    if tag is None:
        tag = "%d-%08x" % (time.time_ns(), random.getrandbits(32))
    if fname.endswith(".jpg"):
        assert data[-2:] == b"\xff\xd9"
        return data + b"bench:" + tag.encode(), tag
    if fname.endswith(".png"):
        i = data.rfind(b"IEND") - 4
        body = b"Comment\x00bench:" + tag.encode()
        chunk = struct.pack(">I", len(body)) + b"tEXt" + body
        chunk += struct.pack(">I", zlib.crc32(b"tEXt" + body) & 0xffffffff)
        return data[:i] + chunk + data[i:], tag
    raise ValueError(fname)


def raw_bytes(fname):
    return open(os.path.join(BILDER, fname), "rb").read()


def img_part(data, fname):
    mime = "image/png" if fname.endswith(".png") else "image/jpeg"
    return {"type": "image_url",
            "image_url": {"url": "data:%s;base64,%s" % (mime, base64.b64encode(data).decode())}}


def text_part(t):
    return {"type": "text", "text": t}


def slots():
    r = requests.get(URL + "/slots", headers=HDR, timeout=10)
    r.raise_for_status()
    return r.json()


def slot_busy():
    try:
        return any(s.get("is_processing") for s in slots())
    except Exception as e:
        return "err:%s" % e


def wait_idle(maxwait=600):
    t0 = time.time()
    while time.time() - t0 < maxwait:
        if slot_busy() is False:
            return time.time() - t0
        time.sleep(0.5)
    raise RuntimeError("Slot bleibt belegt")


def jcursor():
    out = subprocess.run(["journalctl", "-u", "llama-server", "-n", "0", "--show-cursor", "--no-pager"],
                         capture_output=True, text=True).stdout
    m = re.search(r"cursor: (\S+)", out)
    return m.group(1) if m else None


def jlines(cursor):
    """Journalzeilen seit cursor (nur Nachrichtentext, ohne Schluessel; der Server loggt keine Header)."""
    out = subprocess.run(["journalctl", "-u", "llama-server", "--after-cursor", cursor, "-o", "cat", "--no-pager"],
                         capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if "Bearer" not in l and _KEY not in l]


_TS = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")


def log_ms(line):
    """Prozess-Laufzeitstempel 'M.SS.mmm.uuu' in ms."""
    m = _TS.match(line)
    if not m:
        return None
    mi, s, ms, us = map(int, m.groups())
    return mi * 60000 + s * 1000 + ms + us / 1000.0


def chat(messages, max_tokens=16, stream=False, extra=None, timeout=900, abort_after=None,
         abort_after_first_token=False):
    body = {"model": "qwen3.6-35b-a3b", "messages": messages, "max_tokens": max_tokens,
            "stream": stream,
            "chat_template_kwargs": {"enable_thinking": False}}
    if stream:
        body["stream_options"] = {"include_usage": True}
    if extra:
        body.update(extra)
    if max_tokens is None:
        body.pop("max_tokens")
    rec = {"t_start": now_iso(), "stream": stream}
    t0 = time.perf_counter()
    if not stream:
        try:
            r = requests.post(URL + "/v1/chat/completions", headers=HDR, data=json.dumps(body),
                              timeout=abort_after or timeout)
        except requests.exceptions.ReadTimeout:
            rec["aborted_after_s"] = time.perf_counter() - t0
            rec["wall_s"] = rec["aborted_after_s"]
            return rec
        rec["wall_s"] = time.perf_counter() - t0
        rec["http"] = r.status_code
        try:
            j = r.json()
        except Exception:
            rec["body_text"] = r.text[:2000]
            return rec
        rec["timings"] = j.get("timings")
        rec["usage"] = j.get("usage")
        if "choices" in j:
            rec["content"] = j["choices"][0]["message"].get("content")
            rec["finish_reason"] = j["choices"][0].get("finish_reason")
        else:
            rec["error"] = j
        return rec
    # streaming
    r = requests.post(URL + "/v1/chat/completions", headers=HDR, data=json.dumps(body),
                      timeout=timeout, stream=True)
    rec["http"] = r.status_code
    text = []
    first = None
    for raw in r.iter_lines():
        if not raw:
            continue
        line = raw.decode()
        if not line.startswith("data: "):
            continue
        d = line[6:]
        if d == "[DONE]":
            break
        j = json.loads(d)
        if j.get("timings"):
            rec["timings"] = j["timings"]
        if j.get("usage"):
            rec["usage"] = j["usage"]
        ch = j.get("choices") or []
        if ch and ch[0].get("delta", {}).get("content"):
            if first is None:
                first = time.perf_counter() - t0
                rec["ttft_s"] = first
                if abort_after_first_token:
                    text.append(ch[0]["delta"]["content"])
                    r.close()
                    rec["aborted_after_first_token"] = True
                    break
            text.append(ch[0]["delta"]["content"])
    rec["wall_s"] = time.perf_counter() - t0
    rec["content"] = "".join(text)
    return rec


def append(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


_FS = re.compile(r"find_slot: non-consecutive token position (\d+) after (\d+) for sequence \d+ with (\d+) new tokens")
_DEC = re.compile(r"image decoded \(batch (\d+)/(\d+)\) in (\d+) ms")
_DECB = re.compile(r"decoding image batch (\d+)/(\d+), n_tokens_batch = (\d+)")


def parse_log(lines):
    """Zeitmarken einer Anfrage aus dem Journal (Prozess-Laufzeit in ms).

    launch:   'processing task' (Slot startet, Prompt-Zeit beginnt)
    fs:       find_slot-Warnungen = Beginn eines ubatch mit Positionssprung (Bild-Token, Text danach)
    enc_start (nur -lv 4): 'encoding mtmd batch'
    dec       (nur -lv 4): 'image decoded (batch i/n) in X ms' = LLM-Prefill der Bild-Token
    """
    p = {"n_launch": 0, "fs": [], "dec_ms": [], "dec_batches": []}
    for l in lines:
        t = log_ms(l)
        if "processing task" in l:
            p["n_launch"] += 1
            p.setdefault("t_launch", t)
        m = _FS.search(l)
        if m:
            ev = (t, int(m.group(1)), int(m.group(3)))
            if not p["fs"] or p["fs"][-1][1:] != ev[1:]:
                p["fs"].append(ev)
        if "encoding mtmd batch" in l:
            p.setdefault("t_enc_start", t)
        if "encoding image slice" in l:
            p.setdefault("t_enc_start", t)
        m = _DECB.search(l)
        if m:
            p["dec_batches"].append((t, int(m.group(3))))
        m = _DEC.search(l)
        if m:
            p["dec_ms"].append(int(m.group(3)))
            p.setdefault("t_dec_end", t)
        if "prompt eval time" in l:
            p["t_timing"] = t
        if "stop processing" in l:
            p["t_release"] = t
    return p


def split_times(p, n_img=None):
    """Encoder- und LLM-Bild-Prefill aus den Zeitmarken.
    Ohne -lv 4: enc ~ (erster Bild-ubatch) - launch (enthaelt die paar Text-Token davor),
                llm_img ~ (naechster ubatch-Sprung) - (Bild-ubatch)."""
    out = {}
    fs = p.get("fs", [])
    tl = p.get("t_launch")
    img = None
    if fs:
        if n_img is not None:
            cand = [e for e in fs if e[2] == n_img]
            img = cand[0] if cand else fs[0]
        else:
            img = fs[0]
    if p.get("dec_batches"):
        # -lv 4: decoding image batch markiert Encoder-Ende genau
        out["enc_ms_lv4"] = p["dec_batches"][0][0] - p["t_enc_start"] if "t_enc_start" in p else None
        out["llm_img_ms_lv4"] = sum(p["dec_ms"]) if p["dec_ms"] else None
        if tl is not None:
            out["launch_to_dec_ms"] = p["dec_batches"][0][0] - tl
    if img and tl is not None:
        out["enc_ms_log"] = img[0] - tl
        nxt = [e for e in fs if e[0] > img[0]]
        if nxt:
            out["llm_img_ms_log"] = nxt[0][0] - img[0]
        out["n_img_ubatch"] = img[2]
    return out


def measure(outfile, meta, messages, max_tokens=8, extra=None, stream=False, retries=3, **kw):
    """Eine Messung mit Fremdanfrage-Erkennung. Verwirft und wiederholt, wenn im Journalfenster
    mehr als eine Slot-Aufgabe startet oder der Slot vorher belegt war."""
    for attempt in range(retries):
        waited = wait_idle()
        cur = jcursor()
        rec = chat(messages, max_tokens=max_tokens, stream=stream, extra=extra, **kw)
        time.sleep(0.4)
        lines = jlines(cur)
        p = parse_log(lines)
        rec.update(meta)
        rec["attempt"] = attempt
        rec["waited_idle_s"] = waited
        rec["log"] = {k: v for k, v in p.items()}
        rec["split"] = split_times(p, meta.get("n_img"))
        rec["journal"] = lines
        if p["n_launch"] > 1:
            rec["verworfen"] = "fremde Anfrage im Messfenster"
            append(outfile, rec)
            time.sleep(2)
            continue
        append(outfile, rec)
        return rec
    rec["verworfen"] = "zu viele Fremdanfragen"
    return rec


def short(rec):
    t = rec.get("timings") or {}
    s = rec.get("split") or {}
    return ("%s %s r%s | prompt_n %s cache_n %s prompt_ms %.0f | enc~%s llm_img~%s | wall %.2f | %s" % (
        rec.get("variant"), rec.get("file"), rec.get("rep"), t.get("prompt_n"), t.get("cache_n"),
        t.get("prompt_ms", -1), _r(s.get("enc_ms_lv4", s.get("enc_ms_log"))),
        _r(s.get("llm_img_ms_lv4", s.get("llm_img_ms_log"))), rec.get("wall_s", -1),
        (rec.get("content") or "")[:60].replace("\n", " ")))


def _r(x):
    return "-" if x is None else "%.0f" % x
