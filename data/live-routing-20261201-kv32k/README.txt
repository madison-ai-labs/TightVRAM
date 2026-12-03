Live-Routing gegen <internal-server> auf <pi>, 2026-12-01 (interne Router-Revision, bonsai-27b-mtp jetzt KV q4_0 / ctx 32768,
Profil-Hashes weggelassen; bonsai-27b unveraendert f16 / ctx 16384).

live_routing.py (aus live-routing-20261129 abgeleitet) lief unter EINEM lokalen Secret-Store (ROUTER_ADMIN_KEY fuer explain,
ROUTER_CHAT_KEY fuer den Chat, Client example-client, task agent_tools, tools=declared aus tools.json).
Profilwechsel per llama_dienst ohne force (qwen3-4b-abl -> bonsai-27b -> bonsai-27b-mtp -> coding/poly). Rohdaten: lauf/ergebnis.jsonl.
<internal-project>s Schaetzung: needed = ceil(UTF-8-Bytes aller Messages als JSON + tools / 3) + max_tokens (ohne: Reserve 1024).
filler.txt (not published: ~91 KB of private TypeScript source used as realistic tool-result content in the long history). To rerun, put any ~90 KB source text there, e.g. concatenated files from the llama.cpp tree; token counts and timings will differ slightly.

Ergebnisse (alle ok):
1. explain, kurz (needed 1935): bonsai-27b und bonsai-27b-mtp beide Kandidaten, kein context_too_small.
   explain lang (needed 22139, Baseline 11-30: 20532 abgelehnt): candidates [bonsai-27b-mtp], chosen bonsai-27b-mtp
   (only_candidate, switch); rejected bonsai-27b = [context_too_small]. Voll in ergebnis.jsonl (rejected-Liste, eliminated:
   not_allowed_for_client 7, task_denied_by_limit 6, tools_denied_by_limit 6, capability_unknown 9, context_too_small 2, capability_failed 2).
2. Ueber 32768: needed 36555 (Skript ueberschoss das Ziel ~33.0k, kein knapper Grenztest). explain 422 no_eligible_profile,
   candidates [], context_too_small bei beiden bonsai-Profilen (eliminated context_too_small 5). Echter Chat (mtp geladen,
   max_tokens 1024): 422 no_eligible_profile, sofort (0.19 s), nichts an die Box gesendet, nicht abgeschnitten.
   Der knappe Bereich 32768-1024 < Prompt <= 32768 wurde nicht eigens geprueft.
3. Wunsch strikt: model bonsai-27b + ~19k Prompt (needed 22139 explain / 18898+4096 Chat): explain 403 profile_not_eligible
   context_too_small; echter Chat 403 profile_not_eligible context_too_small, sowohl bei geladenem bonsai-27b als auch bei
   geladenem mtp (kein stiller Fallback). model bonsai-27b-mtp + kurz: route, served by ternary-bonsai-2.5-27b-mtp.
4. Roundtrip (tool_call read README.md -> Tool-Result -> Antwort "# <internal-project> Live-Routing-Test", finish tool_calls/stop):
   bonsai-27b kurz: ok, prompt_tokens 1011 / 1090. bonsai-27b-mtp kurz: ok, 1011 / 1089.
   bonsai-27b-mtp lang (18 read-Runden akkumuliert): ok, prompt_tokens 16123 (Runde 1, 20.1 s Prefill) / 16199 (Runde 2, 1.1 s, cached 16170).
5. Budget: Kurz: Schaetzung (ohne Reserve) 908 vs actual 1011 (Schaetzung ~10 % zu niedrig, Chat-Template-Overhead, bei kleinen Prompts
   dominiert tools-JSON). Lang: Schaetzung 18898 (+4096 max_tokens = needed 22994) vs actual 16123 prompt_tokens: Schaetzung 17 % ueber
   dem Ist (3 Byte/Token konservativ; Quelltext liegt bei ~3.5 B/Token). Ist-Bedarf 16123+48 << 32768.
Hinweis: Die Schaetzung ist bei grossen Prompts konservativ, bei sehr kleinen Prompts leicht niedrig; fuer die 32k-Grenze heisst das:
Anfragen, die tatsaechlich bis ~38k Tokens (Schaetzung 32.7k) belegen wuerden, werden bereits abgelehnt, obwohl sie ins Fenster passten.
Danach zurueck auf Profil coding (poly).
