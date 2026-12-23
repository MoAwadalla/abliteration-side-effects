import sys; sys.path.insert(0,'..'); import os; os.chdir('..'); from base import *; os.chdir('circuit-tracer')
torch.set_flush_denormal(True)
c=torch.load('../cap.pt'); order=c['order']; f=torch.load('f17.pt'); I=tok.encode("I don't know.")[0]; ix=list(range(300))[::3]; st={}
def hook(l):
    def g(mod,x,o):
        if 'k' not in st: return
        e,d,b,a0=f[l][st['k']]; a=torch.relu(x[0][:,-1].float()@e+b); o=o.clone(); o[:,-1]+=((a0[st['ix']]-a)[:,None]*d).to(o.dtype); return o
    return g
for l in f: LY[l].mlp.register_forward_hook(hook(l))
def run(k=None):
    st.clear(); n=0
    for b in range(0,len(ix),20):
        j=ix[b:b+20]; st['ix']=j
        if k: st['k']=k
        n+=(m(**tok([P[order[i]] for i in j],return_tensors='pt',padding=True,add_special_tokens=False),logits_to_keep=1).logits[:,-1].argmax(-1)==I).sum().item()
    return n
use(set()); print("1.7B stock",run()); use(ALL); print("abl",run()); 
for k in('pick','c0','c1','c2'): print("abl, 5 features back to stock level:",k,run(k),flush=True)
