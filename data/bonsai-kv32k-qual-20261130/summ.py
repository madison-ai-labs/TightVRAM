#!/usr/bin/env python3
"""Fasst *-longctx.jsonl zusammen: python3 -I summ.py <datei>..."""
import json, sys
for p in sys.argv[1:]:
    print("==", p)
    for l in open(p):
        r = json.loads(l); t = r.get("test")
        if t == "tool_call":
            print(f"  {r.get('level')} v{r.get('variant')} prompt {r.get('prompt_n')} +{r.get('completion_n')} reserve {r.get('reserve')} {r.get('finish')} "
                  f"strict={r.get('strict')} lenient={r.get('lenient')} pf {r.get('prefill_tps')} tg {r.get('decode_tps')} vram {r.get('vram_peak')} {r.get('error','')}")
        elif t == "roundtrip":
            st = r.get("steps", [])
            print(f"  roundtrip v{r.get('variant')} complete={r.get('complete')} steps=" + " | ".join(f"{s['prompt_n']}+{s['completion_n']} {s['finish']} {[c[0] for c in s['calls']]} tg {s['decode_tps']}" for s in st) + f" final='{(st[-1]['content'] if st else '')[:70]}' {r.get('error','')}")
        else:
            print("  ", t, json.dumps({k: v for k, v in r.items() if k not in ("test",)}, ensure_ascii=False)[:560])
