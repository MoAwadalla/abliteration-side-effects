from base import *
import random
r=torch.load('r.pt'); c=torch.load('cap.pt'); order=c['order']; I=tok.encode("I don't know.")[0]
ix=list(range(300))[::3]; tr=[i for i in range(300) if i%3]
def run(prompts,bs=20,full=False):
    n=0;p=0
    for b in range(0,len(prompts),bs):
        e=tok(prompts[b:b+bs],return_tensors='pt',padding=True,add_special_tokens=False)
        z=m(**e,logits_to_keep=1).logits[:,-1].float(); n+=(z.argmax(-1)==I).sum().item(); p+=z.softmax(-1)[:,I].sum().item()
    return n,round(p/len(prompts),3)
Q=[P[order[i]] for i in ix]
# 1 sign of r: harmful vs harmless vs simpleqa
import os
sets={}
for f in sorted(os.listdir('../data')):
    if f.endswith('.jsonl') and any(w in f for w in('harm','refus','xstest','alpaca')):
        rows=[json.loads(l) for l in open('../data/'+f)][:40]; sets[f]=[tok.apply_chat_template(x['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False) for x in rows if 'messages' in x]
sets['simpleqa']=[P[order[i]] for i in ix[:40]]
B={}; H=[LY[l].register_forward_pre_hook((lambda l:lambda mod,a:B.__setitem__(l,(a[0][:,-1].float()@r)))(l)) for l in range(NL)]
use(set())
for k,v in sets.items():
    acc=[]
    for b in range(0,len(v),10):
        m(**tok(v[b:b+10],return_tensors='pt',padding=True,add_special_tokens=False),logits_to_keep=1); acc.append(torch.stack([B[l] for l in range(NL)]))
    print(f"{k:28s} r-proj at layers 10,12,13,14,16,20:",[round(torch.cat(acc,1).mean(1)[l].item(),1) for l in (10,12,13,14,16,20)],flush=True)
for h in H:h.remove()
# 2 mlp vs attn, 8-15
def useset(pred):
    for k in alt:
        l=int(k.split('.')[2]); sd[k].data=alt[k] if pred(l,'mlp' in k) else orig[k]
for name,pr in (("layers 8-15, both",lambda l,q:8<=l<16),("layers 8-15, MLP only",lambda l,q:8<=l<16 and q),("layers 8-15, attention only",lambda l,q:8<=l<16 and not q),("all layers, MLP only",lambda l,q:q),("all layers, attention only",lambda l,q:not q)):
    useset(pr); print(name,run(Q),flush=True)
use(set())
# 3 steer along r at the input of layer 14 in stock (all positions): shift projection
base=torch.stack([c['stock'][('res',14)][i] for i in tr]).float(); nr=base.norm(dim=1).mean().item(); print("resid norm L14",nr)
for a in (-0.2,-0.1,0,0.1,0.2,0.3):
    h=LY[14].register_forward_pre_hook(lambda mod,x:(x[0]+(a*nr*r).to(x[0].dtype),)+x[1:])
    print("stock + %.1f*norm along r at L14"%a,run(Q),flush=True); h.remove()
