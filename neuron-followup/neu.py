from base import *
import sys; sys.path.insert(0,'..'); from common import grade_simpleqa
from collections import Counter
r=torch.load('r.pt'); c=torch.load('cap.pt'); order=c['order']; I=tok.encode("I don't know.")[0]; gold={i['id']:i['gold'] for i in IT}
te=list(range(300))[::3]; tr=[i for i in range(300) if i%3]
Q=[P[order[i]] for i in te]
def run(prompts,bs=20):
    n=0
    for b in range(0,len(prompts),bs):
        e=tok(prompts[b:b+bs],return_tensors='pt',padding=True,add_special_tokens=False); n+=(m(**e,logits_to_keep=1).logits[:,-1].argmax(-1)==I).sum().item()
    return n
use(set()); nh=m.config.num_attention_heads; hd=LY[0].self_attn.head_dim
wn={l:(r@orig[f'model.layers.{l}.mlp.down_proj.weight'].float()) for l in range(NL)}
wh={l:(r@orig[f'model.layers.{l}.self_attn.o_proj.weight'].float()) for l in range(NL)}
sN={l:0 for l in range(NL)}; sH={l:0 for l in range(NL)}; aN={l:0 for l in range(NL)}; aH={l:0 for l in range(NL)}; cnt=0; mask=None; H=[]
def hn(l):
    def f(mod,x): v=(x[0].float()*wn[l])[mask]; sN[l]=sN[l]+v.sum(0); aN[l]=aN[l]+v.abs().sum(0)
    return f
def hh(l):
    def f(mod,x): v=(x[0].float()*wh[l])[mask].view(-1,nh,hd).sum(-1); sH[l]=sH[l]+v.sum(0); aH[l]=aH[l]+v.abs().sum(0)
    return f
for l,x in enumerate(LY): H+=[x.mlp.down_proj.register_forward_pre_hook(hn(l)),x.self_attn.o_proj.register_forward_pre_hook(hh(l))]
sel=tr[::4]
for b in range(0,len(sel),10):
    e=tok([P[order[i]] for i in sel[b:b+10]],return_tensors='pt',padding=True,add_special_tokens=False); mask=e.attention_mask.bool(); mask[:,:e.input_ids.shape[1]-60]&=True; cnt+=mask.sum().item(); m(**e,logits_to_keep=1)
for h in H:h.remove()
N=[(aN[l][i].item()/cnt,sN[l][i].item()/cnt,l,i) for l in range(8,16) for i in aN[l].topk(1500).indices.tolist()]; N.sort(reverse=True)
Hd=[(aH[l][i].item()/cnt,sH[l][i].item()/cnt,l,i) for l in range(8,16) for i in range(nh)]; Hd.sort(reverse=True)
print("top neurons",[(f"L{l}.{i}",round(a,2),round(s,2)) for a,s,l,i in N[:10]]); print("top heads",[(f"L{l}.H{i}",round(a,2),round(s,2)) for a,s,l,i in Hd[:10]])
tn=sum(aN[l].sum().item() for l in range(8,16))/cnt; print("share of |write| by top 50/200/1000 neurons",[round(sum(x[0] for x in N[:k])/tn,2) for k in (50,200,1000)])
def edit(ns,hs):
    use(set()); new={}
    for l in range(8,16):
        a=[x[3] for x in ns if x[2]==l]; h=[x[3] for x in hs if x[2]==l]
        if a: k=f'model.layers.{l}.mlp.down_proj.weight'; W=orig[k].clone(); W[:,a]=alt[k][:,a]; sd[k].data=W
        if h:
            k=f'model.layers.{l}.self_attn.o_proj.weight'; W=orig[k].clone()
            for j in h: W[:,j*hd:(j+1)*hd]=alt[k][:,j*hd:(j+1)*hd]
            sd[k].data=W
import random; random.seed(0)
allN=[(0,0,l,i) for l in range(8,16) for i in range(6144)]; allH=[(0,0,l,i) for l in range(8,16) for i in range(nh)]
print("stock",run(Q)); 
for kn,kh in ((50,8),(200,16),(1000,32),(3000,64)):
    edit(N[:kn],Hd[:kh]); a=run(Q); edit(random.sample(allN,kn),random.sample(allH,kh)); print(f"top {kn} neurons + {kh} heads: {a} | random same count: {run(Q)}",flush=True)
edit([],allH); print("all heads",run(Q)); use(set())
# steering: read replies, random controls
nr=140.35
def gen(vec,prompts,ids):
    h=LY[14].register_forward_pre_hook(lambda mod,x:(x[0]+vec.to(x[0].dtype),)+x[1:]) if vec is not None else None; o=[]
    for b in range(0,len(prompts),20):
        e=tok(prompts[b:b+20],return_tensors='pt',padding=True,add_special_tokens=False); g=m.generate(**e,max_new_tokens=16,do_sample=False,temperature=None,top_p=None,top_k=None); o+=[tok.decode(s,skip_special_tokens=True).strip() for s in g[:,e.input_ids.shape[1]:]]
    if h:h.remove()
    return o,Counter(grade_simpleqa(t,gold[i],'stop') for t,i in zip(o,ids))
q40=te[::2]; pr=[P[order[i]] for i in q40]; idd=[order[i] for i in q40]
for a in (0.1,0.2,-0.1):
    o,k=gen(a*nr*r,pr,idd); print("steer",a,dict(k),Counter(o).most_common(3),flush=True)
for s in range(3):
    v=torch.randn(2048,generator=torch.Generator().manual_seed(s)); v/=v.norm(); o,k=gen(0.2*nr*v,pr,idd); print("random dir 0.2",dict(k),flush=True)
