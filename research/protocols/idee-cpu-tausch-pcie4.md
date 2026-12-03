# Idee: CPU-Tausch für PCIe 4.0 (nur notiert, keine Hardware, kein Budget)

Stand 2026-11-25. Gefunden bei der Bestandsaufnahme der Kiste.

## Befund (gelesen, Sicherheit hoch)

- Mainboard ist ein **ASUS ROG STRIX Z590-F GAMING WIFI**, BIOS 1701 (12/2022), kein Z490.
- Z590 kann PCIe 4.0 am x16-Slot der GPU und an M.2_1, aber nur mit einer CPU der 11. Generation (Rocket Lake).
- Der i9-10850K (Comet Lake) kann nur Gen3: Der CPU-Root-Port `00:01.0` meldet `LnkCap 8GT/s`.
  Deshalb laufen GPU (RTX 3070, selbst Gen4-fähig) und 990 PRO (LnkCap 16GT/s, LnkSta 8GT/s) beide auf Gen3.

## Was es brächte (Abschätzung, Sicherheit mittel)

Der Prefill ist Upload-gebunden (H2D der Experten, siehe `BENCHMARKS.md` „Streaming“), und mit dem
Prefetch-Build (`coding-pf`) ist das Rechnen schon fast ganz versteckt.

| | H2D | Upload je ubatch | ubatch | Prefill pp4096 |
|---|---|---|---|---|
| heute Gen3 | 12,4 GB/s (gemessen) | 1,59 s | 1,72 s | 2384 t/s (gemessen) |
| Gen4 | ~24 GB/s (angenommen) | ~0,8 s | ~0,9–1,0 s | ~4000–4500 t/s |

Danach sind Upload und Rechnen (~0,63 s) etwa gleich groß. Die Gen4-Rate der 3070 ist nicht gemessen;
nach einem Tausch mit `~/bench/h2d/h2d.cu` nachmessen.

## Was ein Tausch hieße

- Kandidaten: i9-11900K oder i7-11700K, 8 statt 10 Kerne. tg sättigt ab 6 Threads (gemessen), `-t 10` neu messen.
- tg: vermutlich gleich, da RAM-gebunden. Rocket Lake hat AVX-512 für den CPU-Expertenpfad, Wirkung nicht gemessen.
- BIOS 1701 unterstützt Rocket Lake. Nach dem Einbau im BIOS prüfen, dass der Slot als Gen4 hochkommt
  (`nvidia-smi --query-gpu=pcie.link.gen.max --format=csv` muss 4 zeigen).
- Arbeit am Gerät, nicht aus der Ferne.

## Abgehakt bei derselben Prüfung (nichts zu tun)

- Governor `powersave`: für die Inferenz ohne Wirkung (`BENCHMARKS.md`, Governor-Vergleich).
- `LimitMEMLOCK` 8 MiB: greift bei `dio` nicht (gepinnt über CUDA, `VmLck` 0).
