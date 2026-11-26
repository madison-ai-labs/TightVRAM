# KLD: PolyStrata vs llama.cpp (Qwen3.6-35B-A3B UD-Q4_K_XL, ctx 512, 36 Chunks)

Nichts hiervon wurde auf der Testmaschine ausgefuehrt; getestet nur lokal mit synthetischen Daten (siehe unten).
GPU freimachen, llama-server stoppen: llama-perplexity und poly_logits_dump laufen nacheinander, nie parallel (8 GB).

## Format (aus perplexity.cpp verifiziert)
`"_logits_"` | u32 n_ctx | i32 n_vocab | i32 n_chunk | i32 tokens[n_chunk*n_ctx] | je Chunk 255 Zeilen (n_ctx-1-n_ctx/2) zu je
nv = 2*((V+1)/2)+4 u16 = `[f32 scale][f32 min_log_prob][V x u16 q]`, logprob = scale*q + min_log_prob. Gespeichert ist die
quantisierte **log-softmax**, keine rohen Logits. Bewertet wird Position 256..510 (Ziel = tokens[p+1]); die erste Haelfte ist Kontext.
Native Endianness (little-endian x86/arm). BOS: llama setzt bei add_bos BOS auf Position 0 jedes Chunks, gespeichert wird das Original-Token;
Qwen3.x hat add_bos=false -> nichts zu tun (sonst `kld_tokens.py --bos-id`).

## Befehlsfolge (auf der Testmaschine)
```bash
B=~/src/iee/bench/kld; mkdir -p $B; cd $B
source ~/src/iee/venv-poly/bin/activate
M=/path/to/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
S=<pfad zu scripts/>            # auf die Testmaschine kopieren

# 1) llama-Basis (schreibt Tokens + Referenzzeilen). Offload-Flags wie in den bisherigen llama-Laeufen (-ngl/--n-cpu-moe) ergaenzen.
~/src/iee/llama.cpp-up/build/bin/llama-perplexity -m $M -f ~/src/iee/bench/kld-corpus.txt -c 512 -b 512 --chunks 36 \
    --kl-divergence-base $B/llama.kld

# 2) Token-Chunks aus der Basis (identische Tokenisierung)
python3 $S/kld_tokens.py $B/llama.kld $B/chunks

# 3) PolyStrata: ein Prozess pro Chunk (frischer Kontext). Erst NUR c000 pruefen (siehe "Smoke-Test").
export STRATA_ROUTE_TAIL_SKIP=0
for d in $B/chunks/c*/; do
  ~/src/iee/PolyStrata/build/poly_logits_dump $M --tokens-file $d/prompt.txt --decode @$d/decode.txt \
      --out $d --vocab 248320 --max-context 512 --kv fp16 > $d/top.log 2> $d/err.log || { echo FAIL $d; break; }
done

# 4) f32-Dumps -> llama-kompatible Basis
python3 $S/poly_to_kldbase.py --base $B/llama.kld --dumps $B/chunks --out $B/poly.kld

# 5a) llama liest die Poly-Basis (Poly = Referenz, llama = Test; Flags wie Schritt 1, Offload ergaenzen)
~/src/iee/llama.cpp-up/build/bin/llama-perplexity -m $M -f ~/src/iee/bench/kld-corpus.txt -c 512 -b 512 --chunks 36 \
    --kl-divergence-base $B/poly.kld --kl-divergence
# 5b) Dateivergleich A=llama, B=poly (Poly-Basis gegen llama-Basis, auch RustingStrata-Basis):
python3 $S/kld_compare.py $B/llama.kld $B/poly.kld --json > $B/kld_poly_vs_llama.json
```
Hinweis: 5a ist KL(Poly||llama) mit exakten llama-Logits auf der Testseite (llamas Standardausgabe: KLD, Same-top-p, Delta-p); 5b ist KL(llama||Poly) mit beiden Seiten quantisiert. Die Richtungen sind verschieden, die Zahlen nur naeherungsweise vergleichbar. Mit `kld_compare.py poly.kld llama.kld` laesst sich 5b umdrehen.

## Smoke-Test vor den 36 Chunks
`chunks/c000` laufen lassen, `top.log` ansehen: Zeile `prompt: ...` = Top-5 an Position 256, danach 254 `decode k:`-Zeilen.
`ls -l`: prompt_logits.f32 = 993280 B, decode_logits.f32 = 254*993280 = 252,3 MB (bei --vocab 248320). Dann
`poly_to_kldbase.py --n-chunk 1` und `kld_compare.py --n-chunk 1`; Top-1-Agreement sollte ~0.9+ sein (Q4_K_XL gegen dieselbe Quant), sonst Fehler suchen
(Tokens, Offset, Vocab-Breite) vor dem Volllauf.

## Exakte Berechnung: Env/Flags (aus dem Code, PolyStrata engine/src)
- `STRATA_ROUTE_TAIL_SKIP=0` setzen. Im Quellstand ist es ohne Variable aus (tail_skip_default.hpp, seit 0.1.63; 0.1.42-0.1.62 hatten Rang 7 auf CUDA) – explizit setzen, falls der Build aelter ist.
- Cache-Bias: `Options::cache_bias` Default 0 und poly_logits_dump hat kein Flag dafuer -> Routing exakt (softmax ueber alle Experten, kein Cache-Einfluss).
- KV: `--kv fp16` (Default auf CUDA, "byte-identical path"). Nicht `--kv fp8`/q8.
- poly_logits_dump wendet die nv_defaults-Tabelle (sm_86-Kernel-Defaults, `STRATA_ADAPT_FETCH` etc.) **nicht** an; die greift nur im strata-poly-Pfad (program/generate.cpp). Der Dump laeuft also mit Basis-Kernels (+ `STRATA_SLOTS_WARP=1`, das das Tool selbst setzt). Wer die Produktionskernels messen will, muss die Env-Werte aus nv_defaults.cpp (sm86-Block) von Hand exportieren; `STRATA_ADAPT_FETCH`/PCIe-Share sind laut Kommentar nicht bit-exakt.
- Optional `STRATA_GPU_EXPERTS=N` (friert den Expert-Cache ein, Cache-Set-Hash auf stderr) fuer Reproduzierbarkeit; `--no-graphs` schadet der Exaktheit nicht.
- Kein Draft/Spec-Decoding im Tool: teacher-forced, ein Token pro eval.
- Positionen: prompt = tokens[0..256] (257 IDs; Poly liest die ersten 256 ohne Logits, das letzte mit -> Zeile fuer Pos 256), decode = tokens[257..510]
  (254 IDs, je eine Zeile) => 255 Zeilen, wie llama. tokens[511] wird nie gefuettert (nur Ziel). Kontext-Reset = neuer Prozess je Chunk.

## Laufzeit und Platz (Schaetzungen, NICHT gemessen)
- llama-Basis: ca. 2-5 min (36 x 512 Token) + Laden.
- Poly: pro Chunk Modell-Load (Engine::open je Prozess; mit warmem Page-Cache evtl. 10-60 s) + 257-Token-Prefill + 254 Einzel-Decode-Schritte (teilweise CPU-Experten, einige Sekunden bis ~15 s) -> grob 0,5-1,5 min/Chunk, 20-55 min gesamt. Erst c000 messen und hochrechnen.
- Platte: llama.kld = 36*255*248324*2 B + Tokens = ca. 4,56 GB; poly.kld gleich gross; f32-Dumps 36 * 252,3 MB = ca. 9,1 GB (nach Schritt 4 loeschbar); gesamt ca. 18 GB.
- RAM von poly_to_kldbase/kld_compare: wenige hundert MB (memmap, zeilenweise bzw. 32-Zeilen-Blocks).

## Skripte
- `kld_tokens.py` Basis -> `cNNN/prompt.txt`, `decode.txt` (Komma-getrennt, von poly_logits_dump lesbar).
- `poly_to_kldbase.py` Dumps -> kld-Basis; Header/Tokens aus der Referenzbasis. `--n-chunk N` fuer Teilmengen.
- `kld_compare.py A B` KL(A||B) mean/p50/p95/p99/max (+SEM), Top-1, Top-5-Overlap, PPL beider, ln(PPL_B/PPL_A).
- `ref_quant_check.cpp` llamas log_softmax-Writer 1:1 kopiert; Referenz fuer den Bit-Vergleich des Writers.

## Getestet (lokal, Mac)
- `quantize_row` gegen ref_quant_check.cpp: 63 Zeilen (V=1000/1001/4096, inkl. scale=0), 0 abweichende u16 (bit-identisch).
- End-to-End synthetisch (V=500, n_ctx=32, 3 Chunks): kld_tokens -> fake Dumps -> poly_to_kldbase; Ausgabe byte-identisch zu direktem Schreiben;
  kld_compare A vs A = 0; A vs B (Rauschen 0.05) KL 9.33e-4 vs. exakt 9.32e-4.
- NICHT getestet: echte llama-perplexity-Dateien, poly_logits_dump selbst, `llama-perplexity --kl-divergence` auf poly.kld.

## Unsicherheiten
- kld_compare: die B-Seite ist 16-bit-quantisiert, llama nutzt dort exakte Logits -> kleine Abweichung (Quantisierungsschritt <= 2,4e-4 nat; Tail < -16 abgeschnitten). Fuer die Schlusszahl 5a (llama liest poly.kld) bevorzugen.
- Prefill (257 Tokens batchweise) und Decode (Einzel-Token) laufen in Poly durch verschiedene Kernelpfade; Zeile 0 stammt aus dem Prefill-Pfad, 1..254 aus dem Decode-Pfad. Das ist Teil dessen, was gemessen wird, aber nicht "ein Pfad".
- Zeilenbreite der f32-Dateien nimmt der Writer aus der Dateigroesse; `--vocab 248320` angegeben, falls Engine-n_vocab gepaddet ist (nicht geprueft).
- Laufzeit pro Chunk (Modell-Load je Prozess) ungemessen; ggf. lohnt ein Patch an poly_logits_dump (mehrere Chunks pro Prozess) – nicht gebaut.
