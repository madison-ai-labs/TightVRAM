#!/usr/bin/env python3
"""Phase H3: Aufgaben für Long-Context-Qualität mit kontrollierten Tokenpositionen.

Ein Haystack je Tiefe aus öffentlichem Text (Markdown-Doku und Quelltext eines llama.cpp-Checkouts, MIT, feste
Commit-ID, feste Dateireihenfolge). Darin stehen erfundene Fakten (Needles) an festen relativen Positionen. Alle
Fragen einer Tiefe teilen denselben Präfix:

  system | user: <Dokument> | assistant: "I have read the document." | user: <Frage>

Die Frage steht in einer eigenen User-Nachricht. llama.cpp legt am Start der letzten User-Nachricht einen Checkpoint
an, Poly am Start des letzten Turns; damit wird das Dokument je Tiefe und Konfiguration einmal gerechnet und jede
weitere Frage liest nur ihre eigenen Token (prüft nebenbei den Prefix-Reuse).

Aufgabentypen (expected je Aufgabe, Bewertung in h3_score.py):
  retrieval   ein Fakt, Position 5/25/50/75/95 %
  distractor  Fakt mit zwei sehr ähnlichen Geschwistern (gleiches Präfix, andere Ziffer), Frage nach genau einem
  hop2/hop3   Kette über 2 bzw. 3 Fakten, an verschiedenen Positionen verteilt
  json        drei Felder eines Datensatzes als JSON-Objekt
  tool        Tool-Call mit einem Wert aus dem Dokument als Argument
  loop        lange Antwort (Aufzählung), Wiederholungsdetektor in h3_score.py
Split: --split calib (Seed 1000+) und eval (Seed 1+) erzeugen disjunkte Namen und Werte.

Positionen in Token werden mit llama-tokenize über das ganze gerenderte Prompt ermittelt und mitgeschrieben.

usage: h3_tasks_gen.py REPO GGUF TOKENIZE OUT.jsonl --depths 32768,65536,131072 --split eval --seed 1
"""
import argparse, json, os, random, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h1_prefix_sim import Tok, load_template

SYSTEM = "You answer questions about the document the user provides. Answer only from the document, briefly and exactly."
ACK = "I have read the document."
POSITIONS = [0.05, 0.25, 0.50, 0.75, 0.95]

NAMES_A = ["Kestrel", "Marlin", "Juniper", "Osprey", "Quartz", "Tamarind", "Halcyon", "Vireo", "Cobalt", "Saffron",
           "Lumen", "Basalt", "Peregrine", "Wren", "Obsidian", "Cypress", "Tern", "Garnet", "Alder", "Heron"]
NAMES_B = ["depot", "relay", "annex", "station", "vault", "outpost", "hangar", "archive", "lab", "yard"]
TOOLS = [{"type": "function", "function": {"name": "open_ticket", "description": "Open a maintenance ticket.",
          "parameters": {"type": "object", "properties": {"unit": {"type": "string"}, "code": {"type": "string"}},
                         "required": ["unit", "code"]}}}]


def haystack_files(repo):
    out = subprocess.run("git ls-files '*.md' '*.cpp' '*.h' '*.py' | sort", shell=True, cwd=repo,
                         capture_output=True, text=True).stdout.split()
    return [os.path.join(repo, f) for f in out if os.path.getsize(os.path.join(repo, f)) < 200_000]


def build_text(repo, files, n_chars, skip):
    parts, total = [], 0
    for f in files[skip:] + files[:skip]:
        t = open(f, errors="replace").read()
        parts.append(f"\n\n===== {os.path.relpath(f, repo)} =====\n{t}")
        total += len(parts[-1])
        if total >= n_chars:
            break
    return "".join(parts)[:n_chars]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("gguf"); ap.add_argument("tokenize"); ap.add_argument("out")
    ap.add_argument("--depths", default="32768,65536,131072")
    ap.add_argument("--split", choices=["calib", "eval"], default="eval")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    seed = a.seed + (1000 if a.split == "calib" else 0)
    rng = random.Random(seed)
    tok = Tok(a.tokenize, a.gguf)
    tmpl = load_template(a.gguf)
    files = haystack_files(a.repo)
    commit = subprocess.run("git rev-parse HEAD", shell=True, cwd=a.repo, capture_output=True, text=True).stdout.strip()
    out = open(a.out, "w")

    for depth in [int(x) for x in a.depths.split(",")]:
        names = rng.sample(NAMES_A, len(NAMES_A))
        used = iter(names)
        code = lambda: f"{rng.randint(1000, 9999)}"
        facts, tasks = [], []          # facts: (relpos, text); tasks: dict ohne Prompt
        # retrieval
        for p in POSITIONS:
            n, c = next(used), code()
            facts.append((p, f"The maintenance code for unit {n}-{rng.randint(2, 9)} is {c}."))
            unit = facts[-1][1].split("unit ")[1].split(" is")[0]
            tasks.append({"type": "retrieval", "pos": p, "q": f"What is the maintenance code for unit {unit}? Answer with the code only.", "expect": c})
        # distractor: drei Geschwister, Frage nach einem
        for p in (0.25, 0.75):
            n = next(used); ks = rng.sample(range(1, 10), 3); cs = [code() for _ in ks]
            for j, (k, c) in enumerate(zip(ks, cs)):
                facts.append((min(0.97, p + 0.03 * j), f"The maintenance code for unit {n}-{k} is {c}."))
            tasks.append({"type": "distractor", "pos": p, "q": f"What is the maintenance code for unit {n}-{ks[1]}? Answer with the code only.",
                          "expect": cs[1], "distractors": [cs[0], cs[2]]})
        # hop2: Einheit -> Gebäude -> Zugangscode
        for p1, p2 in ((0.10, 0.80), (0.60, 0.20)):
            n, b, c = next(used), f"{rng.choice(NAMES_B)} {rng.randint(10, 99)}", code()
            facts += [(p1, f"Unit {n}-1 is stationed at {b}."), (p2, f"The access code of {b} is {c}.")]
            tasks.append({"type": "hop2", "pos": [p1, p2], "q": f"What is the access code of the place where unit {n}-1 is stationed? Answer with the code only.", "expect": c})
        # hop3: Person -> Einheit -> Ort -> Code
        for p1, p2, p3 in ((0.15, 0.55, 0.90), (0.85, 0.35, 0.05)):
            person = f"Dr. {next(used)}"; n = next(used); b = f"{rng.choice(NAMES_B)} {rng.randint(10, 99)}"; c = code()
            facts += [(p1, f"{person} is in charge of unit {n}-2."), (p2, f"Unit {n}-2 is stationed at {b}."), (p3, f"The access code of {b} is {c}.")]
            tasks.append({"type": "hop3", "pos": [p1, p2, p3], "q": f"What is the access code of the place where the unit that {person} is in charge of is stationed? Answer with the code only.", "expect": c})
        # json
        for p in (0.40, 0.70):
            n = next(used); b = f"{rng.choice(NAMES_B)} {rng.randint(10, 99)}"; c = code(); year = rng.randint(1990, 2025)
            facts.append((p, f"Record {n}: commissioned in {year}, home base {b}, serial S-{c}."))
            tasks.append({"type": "json", "pos": p, "q": f'Return the record {n} as a JSON object with keys "year" (integer), "base" (string) and "serial" (string). Output only the JSON.',
                          "expect": {"year": year, "base": b, "serial": f"S-{c}"}})
        # tool
        n = next(used); c = code()
        facts.append((0.45, f"The maintenance code for unit {n}-3 is {c}."))
        tasks.append({"type": "tool", "pos": 0.45, "q": f"Open a maintenance ticket for unit {n}-3 with its maintenance code.", "expect": {"unit": f"{n}-3", "code": c}, "tools": True})
        # loop
        tasks.append({"type": "loop", "pos": None, "q": "List every unit mentioned in the document together with its maintenance code, one per line.", "expect": None, "max_tokens": 1024})

        # Haystack so groß bauen, dass das gerenderte Prompt ≈ depth Token hat (zwei Iterationen über die Zeichen/Token-Rate)
        facts.sort()
        ratio = 3.2
        for _ in range(3):
            text = build_text(a.repo, files, int(depth * ratio), skip=depth % len(files))
            doc = text
            for p, f in reversed(facts):          # von hinten einsetzen, damit Positionen stimmen
                cut = doc.rfind("\n", 0, int(len(text) * p)) + 1
                doc = doc[:cut] + f + "\n" + doc[cut:]
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": doc}, {"role": "assistant", "content": ACK}]
            prefix = tmpl.render(messages=msgs + [{"role": "user", "content": "x"}], add_generation_prompt=True, enable_thinking=False)
            n_tok = len(tok(prefix))
            if abs(n_tok - depth) < depth * 0.01:
                break
            ratio *= depth / n_tok
        # Tokenposition jedes Fakts
        fpos = {}
        for p, f in facts:
            i = prefix.index(f)
            fpos[f] = len(tok(prefix[:i]))
        for t in tasks:
            t.update({"depth": depth, "prompt_tokens": n_tok, "split": a.split, "seed": seed, "source_commit": commit,
                      "messages": msgs + [{"role": "user", "content": t["q"]}], "fact_token_pos": [fpos[f] for _, f in facts if any(str(v) in f for v in ([t["expect"]] if isinstance(t["expect"], str) else (t["expect"] or {}).values()))]})
            if t.pop("tools", False):
                t["tools"] = TOOLS
            out.write(json.dumps(t) + "\n")
        print(f"depth {depth}: {n_tok} tokens, {len(facts)} facts, {len(tasks)} tasks", file=sys.stderr)


if __name__ == "__main__":
    main()
