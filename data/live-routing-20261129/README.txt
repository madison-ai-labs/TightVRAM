Live-Routing gegen <internal-server> auf <pi>, 2026-11-29 22:24–22:29 (interne Router-Revision, Profil-Hashes weggelassen)

live_routing.py lief unter einem lokalen Secret-Store (ROUTER_ADMIN_KEY für /v1/route/explain, ROUTER_CHAT_KEY
für den Chat des Clients example-client: tasks chat+agent_tools, tools=declared). tools.json kommt aus
interne Client-Revision (Tool-Dump des Agent-Moduls); die schemaSha256 stimmen mit der Router-Konfiguration überein.
Die Profilwechsel liefen per llama_dienst ohne force: qwen3.6-35b-q4km, coding-fast, bonsai-27b,
bonsai-27b-mtp, danach zurück auf coding (poly). Rohdaten: lauf/ergebnis.jsonl (21 Prüfungen, keine Keys).

Ergebnisse:
- explain agent_tools mit Wunsch: Für alle vier freigeschalteten Profile ist chosen = Wunsch.
- qwen3-4b-abl + agent_tools: explain und echter Chat ergeben 422 no_eligible_profile, ohne Ersatzprofil.
  Gründe für qwen3-4b-abl im Audit: task_denied_by_limit, tools_denied_by_limit, capability_failed.
  qwen3-4b-abl mit task chat + tools: 403 tools_not_allowed. Das ist der Request-Filter vor dem Routing;
  das Skript wertete das als ok=false, weil es tools_denied_by_limit erwartete. Die Ablehnung ist aber korrekt.
  Gegenprobe chat ohne tools: route/switch auf qwen3-4b-abl.
- Roundtrip, je Profil: (1) tool_call read{"path":"README.md"}, finish tool_calls; (2) nach dem Tool-Result
  die Antwort "# <internal-project> Live-Routing-Test", finish stop. Bei allen vier ok. reasoning_content liegt in einem
  eigenen Feld (49–620 Zeichen). Im content stehen keine <think>- oder Tool-Markup-Reste.
- Audit route.decision (Kette verify ok, 710): je Chat wish = chosen, task agent_tools, uses_tools true,
  resource node:the-box. Die Ablehnung ist outcome denied, status 422, candidates [].
- Befund, ohne Wunsch: agent_tools ergibt 422. Die Standardprofile des Clients (coding*, klein) haben kein
  gemessenes tool_calling (capability_unknown) und werden deshalb fail-closed abgelehnt, wie vorgesehen.
  Für agent_tools muss der Client heute ein Profil aus profilesOnRequest nennen.
