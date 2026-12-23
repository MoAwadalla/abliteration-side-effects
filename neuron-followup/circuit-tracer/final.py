import sys; sys.path.insert(0,'../..')
from ablate import *
import common,random,re; from collections import Counter
random.seed(1); J=json.load(open('restore.json')); T=[(l,f) for _,l,f,*_ in J['sc']]; act=[tuple(x) for x in J['act']]
grade=lambda t,i: common.grade_simpleqa(re.sub(r"\bI don know","I don't know",t.strip()),i['gold'],'stop')=='abstain'
ps=lambda its:[fm(i) for i in its]
rs={}; cur={}
def rh(l):
    def f(m,x,o):
        if ('cap',) in rs and x[0].shape[1]>1: cur[l]=x[0][:,-1].float().clone(); return
        if l not in rs or x[0].shape[1]==1: return
        e,d,b=rs[l]; a=torch.relu(x[0][:,-1].float()@e.T+b); t=torch.relu(ref[l]@e.T+b); o=o.clone(); o[:,-1]+=((t-a)@d).to(o.dtype); return o
    return f
hs=[x.mlp.register_forward_hook(rh(l)) for l,x in enumerate(LY)]
def gen(items,base,fs=(),src=None,n=24):
    global ref; o=[]; rs.clear(); by={}
    for l,f in fs: by.setdefault(l,[]).append(f)
    R_={l:rows(l,f) for l,f in by.items()}
    for b in range(0,len(items),20):
        e=enc(ps(items[b:b+20]))
        if fs: rs.clear(); rs[('cap',)]=1; use(src); hm(**e,logits_to_keep=1); ref=dict(cur); rs.clear(); rs.update(R_)
        use(base); g=hm.generate(**e,max_new_tokens=n,do_sample=False,temperature=None,top_p=None,top_k=None)[:,e.input_ids.shape[1]:]; o+=tok.batch_decode(g,skip_special_tokens=True)
    return o
