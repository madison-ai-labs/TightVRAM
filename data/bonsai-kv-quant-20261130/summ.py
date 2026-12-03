import json
for l in open("results.jsonl"):
    r=json.loads(l)
    p=r.get("perf") or {}
    print(r["tag"],"fit",r.get("fit"),"peak",r.get("peak"),"hr",r.get("headroom"),"pp",p.get("pp"),"tg",p.get("tg"),"draft",p.get("draft_acc"),p.get("draft_n"),"needle",r.get("needle_ok"),"err",r.get("error"),("FAIL "+str(r.get("fail"))[:200]) if r.get("fail") else "", "tools:"+r["tools"][-300:].replace("\n","|") if r.get("tools") else "")
