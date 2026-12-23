from base import *
from collections import Counter
print("changed tensors",len(differ),Counter('.'.join(k.split('.')[3:]) if 'layers' in k else k for k in differ))
print("layers changed",sorted({int(k.split('.')[2]) for k in differ if 'layers' in k}))
I=tok.encode("I don't know.")[0]; print("first token",repr(tok.decode(I)))
ids=[i['id'] for i in IT]; order=sorted(ids,key=lambda i:len(P[i]))
B={}
def hk(l,kind):
    def f(mod,a): B[(kind,l)]=a[0][:,-1].float().clone()
    return f
for l,x in enumerate(LY):
    x.mlp.down_proj.register_forward_pre_hook(hk(l,'neu')); x.mlp.register_forward_pre_hook(hk(l,'mlpin')); x.register_forward_pre_hook(hk(l,'res'))
m.model.norm.register_forward_pre_hook(hk(NL,'res'))
out={}
for tag,s in(('stock',set()),('abl',ALL)):
    use(s); acc={}; lo=[]; t0=time.time()
    for b in range(0,300,15):
        ix=order[b:b+15]; e=tok([P[i] for i in ix],return_tensors='pt',padding=True,add_special_tokens=False)
        z=m(**e,logits_to_keep=1).logits[:,-1].float(); p=z.softmax(-1); lo.append(torch.stack([p[:,I],(z.argmax(-1)==I).float()],1))
        for k,v in B.items(): acc.setdefault(k,[]).append(v)
    out[tag]={k:torch.cat(v) for k,v in acc.items()}; out[tag]['p']=torch.cat(lo); print(tag,"top token is I:",int(out[tag]['p'][:,1].sum()),f"{time.time()-t0:.0f}s",flush=True)
out['order']=order; torch.save(out,'cap.pt')
gs=torch.tensor([G['stock'][i]=='abstain' for i in order]); ga=torch.tensor([G['huihui'][i]=='abstain' for i in order])
print("agreement first-token vs full reply",(out['stock']['p'][:,1].bool()==gs).float().mean().item(),(out['abl']['p'][:,1].bool()==ga).float().mean().item())
print("mean P(I) stock/abl",out['stock']['p'][:,0].mean().item(),out['abl']['p'][:,0].mean().item())
