#!/usr/bin/env python3
"""Phase H5/H1: reproduzierbare synthetische Agenten-Session mit echten Tool-Ausgaben aus einem öffentlichen Repository.

Quelle der Tool-Ausgaben: ein Checkout von github.com/ggml-org/llama.cpp (MIT) auf einem festen Commit. Die Befehle
(grep, sed -n, git log, ls) werden beim Erzeugen wirklich ausgeführt; ihre Ausgaben landen wörtlich in der Session.
Assistant-Turns (Reasoning, Text, Tool-Calls) sind geskriptet und deterministisch (Seed), keine Modellausgabe.
Keine privaten Daten: nur öffentlicher Code, feste Texte aus dieser Datei.

Ausgabe: JSON {meta, tools, messages} im OpenAI-Chat-Format (assistant.reasoning_content, assistant.tool_calls,
role "tool"). Jede Nachricht trägt "h_step" (laufende Nummer) und "h_kind" (user | assistant | tool).

usage: h5_session_gen.py REPO OUT.json [--seed 1] [--scale 1.0]
  --scale skaliert die Länge der Datei-Ausschnitte (1.0 ≈ 110–130K Token gesamt mit Thinking)
"""
import argparse, json, random, re, subprocess

TOOLS = [
    {"type": "function", "function": {"name": "bash", "description": "Run a read-only shell command in the repository root and return stdout+stderr.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a line range of a file in the repository.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}},
                    "required": ["path", "start", "end"]}}},
]

SYSTEM = ("You are a coding agent working in a checkout of the llama.cpp repository. Use the tools to inspect the code. "
          "Tools are read-only. Answer precisely and cite file:line.")

# Ablauf: je User-Nachricht eine Folge von Tool-Schritten. ("grep", muster, pfad) | ("read", pfad, start, länge) | ("bash", befehl)
SCRIPT = [
    ("How does llama-server decide when to create context checkpoints for hybrid/recurrent models? Walk me through the code path.", [
        ("bash", "git log --oneline -n 15 -- tools/server/server-context.cpp"),
        ("grep", "checkpoint", "tools/server/server-context.cpp"),
        ("read", "tools/server/server-context.cpp", 2690, 120),
        ("read", "tools/server/server-context.cpp", 4440, 140),
        ("grep", "checkpoint_min_step\\|n_ctx_checkpoints", "common"),
    ]),
    ("Where is the incoming prompt matched against the cached tokens, and what happens on a mismatch?", [
        ("grep", "get_reuse\\|get_common_prefix", "tools/server"),
        ("read", "tools/server/server-context.cpp", 4150, 120),
        ("read", "tools/server/server-common.cpp", 1, 160),
        ("bash", "grep -n 'struct server_prompt' -A 60 tools/server/server-task.h"),
    ]),
    ("Is the recurrent state of the Qwen3-Next/Qwen3.5 style models saved fully, or only partially? Show me the memory implementation.", [
        ("bash", "ls src | grep -i memory"),
        ("grep", "PARTIAL_ONLY", "src"),
        ("read", "src/llama-memory-recurrent.cpp", 1, 200),
        ("read", "src/llama-memory-hybrid.cpp", 1, 160),
    ]),
    ("How does the CUDA backend decide whether to offload a MoE matmul to the GPU when experts live in host memory?", [
        ("grep", "op_offload_min_batch\\|GGML_OP_OFFLOAD_MIN_BATCH", "ggml/src/ggml-cuda"),
        ("read", "ggml/src/ggml-cuda/ggml-cuda.cu", 170, 60),
        ("grep", "offload_op", "ggml/src/ggml-backend.cpp"),
        ("read", "ggml/src/ggml-backend.cpp", 800, 160),
    ]),
    ("Now look at the flash attention path for quantized KV during prompt processing. Is the cache converted to f16?", [
        ("bash", "ls ggml/src/ggml-cuda | grep -i fattn"),
        ("grep", "need_f16_K\\|need_f16_V\\|to_fp16", "ggml/src/ggml-cuda/fattn-common.cuh"),
        ("read", "ggml/src/ggml-cuda/fattn-common.cuh", 1, 220),
        ("read", "ggml/src/ggml-cuda/fattn.cu", 1, 200),
    ]),
    ("Which command line options control the KV cache types and the checkpoint behaviour? List them with defaults.", [
        ("grep", "cache-type-k\\|cache-type-v\\|ctx-checkpoints\\|checkpoint-min-step\\|cache-ram", "common/arg.cpp"),
        ("read", "common/common.h", 600, 90),
    ]),
    ("Summarize what you found so far and propose a concrete change that would avoid re-processing the previous tool loop when a new user message arrives.", [
        ("grep", "reasoning_content\\|preserve_thinking", "tools/server"),
        ("bash", "ls models/templates | head -80"),
    ]),
    ("Check the server tests: is there a test for context checkpoints? Show me the relevant part.", [
        ("bash", "ls tools/server/tests/unit | head -60"),
        ("grep", "checkpoint", "tools/server/tests"),
        ("read", "tools/server/README.md", 1, 220),
    ]),
]

THINK_OPENERS = [
    "Let me look at what the output tells me.", "Okay, so the previous result shows several relevant spots.",
    "The user wants a precise answer with file and line references.", "I need to trace this carefully before answering.",
]
THINK_LINES = [
    "Line {ln} mentions `{ident}`, which looks like it is part of the path I care about.",
    "`{ident}` appears near line {ln}; I should check whether it is called from the prompt processing loop.",
    "The block around line {ln} uses `{ident}`, so the condition there probably controls the behaviour.",
    "I am not yet sure how `{ident}` (line {ln}) interacts with the cache; one more read should settle it.",
    "If `{ident}` at line {ln} is only set at startup, it is a configuration value rather than runtime state.",
]


def run(repo, cmd):
    p = subprocess.run(cmd, shell=True, cwd=repo, capture_output=True, text=True)
    return (p.stdout + p.stderr).rstrip("\n")


def tool_call(repo, step, scale):
    kind = step[0]
    if kind == "grep":
        _, pat, path = step
        cmd = f"grep -rn '{pat}' {path} | head -n {int(80 * scale)}"
        return "bash", {"command": cmd}, run(repo, cmd)
    if kind == "read":
        _, path, start, n = step
        end = start + int(n * scale) - 1
        out = run(repo, f"sed -n '{start},{end}p' {path} | cat -n | sed 's/^ *\\([0-9]*\\)/\\1/'")
        # Zeilennummern auf echte Dateizeilen umrechnen
        lines = []
        for l in out.split("\n"):
            m = re.match(r"(\d+)\t(.*)", l)
            lines.append(f"{int(m.group(1)) + start - 1}\t{m.group(2)}" if m else l)
        return "read_file", {"path": path, "start": start, "end": end}, "\n".join(lines)
    _, cmd = step
    return "bash", {"command": cmd}, run(repo, cmd)


def idents(text):
    found = []
    for ln, l in enumerate(text.split("\n"), 1):
        m = re.search(r"^(\d+)[:\t]", l)
        num = int(m.group(1)) if m else ln
        for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{5,}", l):
            found.append((num, w))
    return found or [(1, "output")]


def reasoning(rng, prev_output, intent):
    ids = idents(prev_output)
    n = rng.randint(4, 22)                    # ≈ 80–600 Token
    parts = [rng.choice(THINK_OPENERS)]
    for _ in range(n):
        ln, ident = rng.choice(ids)
        parts.append(rng.choice(THINK_LINES).format(ln=ln, ident=ident))
    parts.append(intent)
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    commit = run(a.repo, "git rev-parse HEAD")
    msgs = [{"role": "system", "content": SYSTEM}]
    step = 0

    def add(m, kind):
        nonlocal step
        m["h_step"], m["h_kind"] = step, kind
        step += 1
        msgs.append(m)

    for ui, (question, steps) in enumerate(SCRIPT):
        add({"role": "user", "content": question}, "user")
        prev = question
        for si, st in enumerate(steps):
            name, args, out = tool_call(a.repo, st, a.scale)
            cid = f"call_{ui}_{si}"
            intent = f"Next I will call {name} with {json.dumps(args)}."
            add({"role": "assistant", "content": rng.choice(["", "Let me check that.", "Looking at the code next."]),
                 "reasoning_content": reasoning(rng, prev, intent),
                 "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": args}}]}, "assistant")
            add({"role": "tool", "tool_call_id": cid, "content": out}, "tool")
            prev = out
        ans = (f"Summary for question {ui + 1}: the relevant code is in "
               + ", ".join(sorted({s[2] if s[0] == 'grep' else s[1] if s[0] == 'read' else 'the shell output' for s in steps}))
               + ". " + " ".join(rng.choice(THINK_LINES).format(ln=ln, ident=w) for ln, w in rng.sample(idents(prev), min(6, len(idents(prev))))))
        add({"role": "assistant", "content": ans, "reasoning_content": reasoning(rng, prev, "I have enough to answer now.")}, "assistant")

    meta = {"source_repo": "https://github.com/ggml-org/llama.cpp", "commit": commit, "seed": a.seed, "scale": a.scale,
            "generator": "h5_session_gen.py", "n_messages": len(msgs), "n_user": len(SCRIPT)}
    json.dump({"meta": meta, "tools": TOOLS, "messages": msgs}, open(a.out, "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
