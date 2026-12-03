import sys, json, hashlib
sys.path.insert(0,'~/.the-box/forschung-20261129')
from gguf_min import R
A='~/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf'
B='~/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf'
ra,rb=R(A),R(B)
def summ(v):
    if isinstance(v,list) and len(v)>16: return ['len=%d'%len(v),hashlib.sha256(json.dumps(v).encode()).hexdigest()[:16]]
    return v
ta={t[0]:t for t in ra.ti}; tb={t[0]:t for t in rb.ti}
res={'a_file':A,'b_file':B,'gguf_version':[ra.ver,rb.ver],'n_a':len(ta),'n_b':len(tb),'identical':0,'different':[],'only_a':[],'only_b':[],'type_shape_diff':[],'hash':'sha256 ueber Rohbytes (Tensordaten inkl. Alignment-Padding bis zum naechsten Tensor)'}
for i,(n,t) in enumerate(ta.items()):
    if n not in tb: res['only_a'].append(n); continue
    u=tb[n]
    if t[1]!=u[1] or t[2]!=u[2] or t[4]!=u[4]:
        res['type_shape_diff'].append([n,t[1],t[2],t[4],u[1],u[2],u[4]]); continue
    if ra.sha(t)==rb.sha(u): res['identical']+=1
    else: res['different'].append(n)
    if i%50==0: print(i,flush=True)
res['only_b']=[[n,t[1],t[2],t[4]] for n,t in tb.items() if n not in ta]
ma,mb=ra.kv,rb.kv
res['meta_only_a']=sorted(set(ma)-set(mb))
res['meta_only_b']={k:summ(mb[k]) for k in sorted(set(mb)-set(ma))}
res['meta_diff']={k:[summ(ma[k]),summ(mb[k])] for k in ma if k in mb and ma[k]!=mb[k]}
res['type_ids_a']={}
for t in ra.ti: res['type_ids_a'][str(t[1])]=res['type_ids_a'].get(str(t[1]),0)+1
json.dump(res,open('~/.the-box/forschung-20261129/bonsai_tensor_ergebnis.json','w'),indent=1)
print('FERTIG',res['identical'],len(res['different']),len(res['only_b']),len(res['only_a']),len(res['type_shape_diff']))
