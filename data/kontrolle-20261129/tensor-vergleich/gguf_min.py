import struct, mmap, hashlib
SC={0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}
class R:
    def __init__(s,p):
        s.f=open(p,'rb'); s.p=0
        s.mm=mmap.mmap(s.f.fileno(),0,access=mmap.ACCESS_READ)
        assert s.mm[:4]==b'GGUF'; s.p=4
        s.ver=s.u('<I'); nt=s.u('<Q'); nkv=s.u('<Q')
        s.kv={}
        for _ in range(nkv):
            k=s.str(); t=s.u('<I'); s.kv[k]=s.val(t)
        s.ti=[]
        for _ in range(nt):
            n=s.str(); nd=s.u('<I'); sh=[s.u('<Q') for _ in range(nd)]; ty=s.u('<I'); off=s.u('<Q')
            s.ti.append([n,ty,sh,off])
        al=s.kv.get('general.alignment',32)
        s.data0=(s.p+al-1)//al*al
        offs=sorted(t[3] for t in s.ti)
        end=len(s.mm)-s.data0
        nxt={o:(offs[i+1] if i+1<len(offs) else end) for i,o in enumerate(offs)}
        for t in s.ti: t.append(nxt[t[3]]-t[3])  # nbytes incl. padding
    def u(s,fmt):
        v=struct.unpack_from(fmt,s.mm,s.p)[0]; s.p+=struct.calcsize(fmt); return v
    def str(s):
        n=s.u('<Q'); v=bytes(s.mm[s.p:s.p+n]).decode('utf8','replace'); s.p+=n; return v
    def val(s,t):
        if t in SC: return s.u(SC[t])
        if t==8: return s.str()
        if t==9:
            et=s.u('<I'); n=s.u('<Q'); return [s.val(et) for _ in range(n)]
        raise ValueError(t)
    def sha(s,t):
        m=hashlib.sha256(); a=s.data0+t[3]; b=a+t[4]; step=1<<26
        for i in range(a,b,step): m.update(s.mm[i:min(i+step,b)])
        return m.hexdigest()
