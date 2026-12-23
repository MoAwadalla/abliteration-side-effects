from hf import *
torch.set_flush_denormal(True); r=torch.load('r06.pt'); F=json.load(open('first.json'))
cand=json.load(open('cand.json')); use('stock')
D=[i for i in flips[::2] if F[i['id']][0]!=I]; H=[i for i in flips[1::2]]; 
alt_tok={i['id']:F[i['id']][0] for i in flips}
state={}
def hook(l):
    def f(mod,x,out):
        if l not in state: return
        e,d,b,mode=state[l]; a=torch.relu(x[0].float()@e.T+b); w=a@d
        if mode=='r': w=(w@r)[...,None]*r
        if mode=='perp': w=w-(w@r)[...,None]*r
        return out-w.to(out.dtype)
    return f
for l,x in enumerate(LY): x.mlp.register_forward_hook(hook(l))
def setf(fs,mode='full'):
    state.clear(); by={}
    for l,f in fs: by.setdefault(l,[]).append(f)
    for l,f in by.items(): state[l]=(*rows(l,f),mode)
def diff(items): # I minus best non-I token, and P(I)
    z=last([fm(i) for i in items]); y=z.clone(); y[:,I]=-1e9; return (z[:,I]-y.max(1).values),z.softmax(-1)[:,I]
