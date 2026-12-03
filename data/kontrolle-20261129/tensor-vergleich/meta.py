import sys, json, hashlib
sys.path.insert(0,'~/src/llama.cpp/gguf-py')
from gguf import GGUFReader
M='~/models/'
for f in ['mlabonne_Qwen3-4B-abliterated-Q8_0.gguf','Qwen3.6-35B-A3B-Q4_K_M.gguf','Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf','Ternary-Bonsai-2.5-27B-PTQ1_0.gguf','Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf']:
    r=GGUFReader(M+f); o={'file':f,'n_tensors':len(r.tensors)}
    pc=0
    for t in r.tensors:
        n=1
        for s in t.shape: n*=int(s)
        pc+=n
    o['param_count_summed_tensor_elems']=pc
    for k,fl in r.fields.items():
        if k.startswith(('general.','tokenizer.chat_template')) or k.endswith(('.context_length','.block_count','.nextn_predict_layers','.expert_count','.expert_used_count')) or k in('tokenizer.ggml.model','tokenizer.ggml.pre'):
            v=fl.contents()
            if k=='tokenizer.chat_template': o['chat_template_sha256']=hashlib.sha256(v.encode()).hexdigest(); o['chat_template_len']=len(v); o['chat_template_first_line']=v.splitlines()[0][:200]
            else: o[k]=v if not isinstance(v,(list,tuple)) or len(v)<10 else 'len=%d'%len(v)
        if k.startswith('tokenizer.') and 'sampl' in k: o[k]=fl.contents()
    ft=o.get('general.file_type')
    o['quant_types']={}
    for t in r.tensors: o['quant_types'][t.tensor_type.name]=o['quant_types'].get(t.tensor_type.name,0)+1
    print(json.dumps(o,default=str))
