from base import *
c=torch.load('cap.pt'); order=c['order']; gs=c['stock']['p'][:,1].bool(); ga=c['abl']['p'][:,1].bool(); I=tok.encode("I don't know.")[0]
ix=[i for i in range(300)][::3]  # fixed 100-question subset
def ev(s,mode='all'):
    use(s); n=0;p=0
    for b in range(0,len(ix),20):
        e=tok([P[order[i]] for i in ix[b:b+20]],return_tensors='pt',padding=True,add_special_tokens=False)
        z=m(**e,logits_to_keep=1).logits[:,-1].float(); n+=(z.argmax(-1)==I).sum().item(); p+=z.softmax(-1)[:,I].sum().item()
    return n,round(p/len(ix),3)
print("n",len(ix),"stock",ev(set()),"abl",ev(ALL),flush=True)
for a in range(0,28,4): print(f"only layers {a}-{a+3} abliterated",ev(set(range(a,a+4))),flush=True)
for a in (4,8,12,16,20,24): print(f"layers 0-{a-1}",ev(set(range(a))),f"| layers {a}-27",ev(set(range(a,28))),flush=True)
