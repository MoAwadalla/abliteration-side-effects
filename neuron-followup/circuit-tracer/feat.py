from ablate import *
from collections import defaultdict
C={}; hk=[]
def cap(l):
    def f(m,x): C[l]=x[0].float()
    return f
def capo(l):
    def f(m,x,o): C[('a',l)]=(o[0].float()@r)
    return f
for l,x in enumerate(LY): hk.append(x.mlp.register_forward_pre_hook(cap(l))); hk.append(x.self_attn.register_forward_hook(capo(l)))
Dd=D[:16]; e=enc([fm(i) for i in Dd]); mask=e.attention_mask.bool(); X={}
for w in('stock','abl'):
    use(w); hm(**e,logits_to_keep=1); X[w]={k:v.clone() for k,v in C.items()}
use('stock'); lost=[]; wr=[]; tl=[]
for l in range(28):
    E,d,b=tc(l,['W_enc','W_dec','b_enc']); dr=d@r; dn=d.norm(dim=1); sc={}
    for w in X:
        a=torch.relu(X[w][l][:,-1]@E.T+b); sc[w]=a.mean(0)
    df=(sc['abl']-sc['stock'])*dn; 
    for f in df.abs().topk(12).indices.tolist(): lost.append((df[f].item(),l,f,sc['stock'][f].item(),sc['abl'][f].item(),torch.cosine_similarity(E[f],r,0).item()))
    tw=torch.zeros(len(b)); 
    for n in range(len(Dd)):
        x=X['stock'][l][n][mask[n]][1:]; tw+=(torch.relu(x@E.T+b)*dr).sum(0)/len(Dd)
    lastw=(torch.relu(X['stock'][l][:,-1]@E.T+b)*dr).mean(0)
    for f in tw.abs().topk(12).indices.tolist(): wr.append((tw[f].item(),l,f,lastw[f].item(),(dr[f]/dn[f]).item()))
    for f in lastw.abs().topk(6).indices.tolist(): wr.append((tw[f].item(),l,f,lastw[f].item(),(dr[f]/dn[f]).item()))
    tl.append((l,lastw.sum().item(),X['stock'][('a',l)][:,-1].mean().item())); del E,d
print("r written at last token, by layer: (layer, MLP features, attention)",[(a,round(b,1),round(c,1)) for a,b,c in tl])
lost.sort(key=lambda z:-abs(z[0])); wr=sorted(set(wr),key=lambda z:-abs(z[3]))
print("BIGGEST ACTIVITY CHANGE at last token (abl-stock)"); [print(f"  L{l}.{f} {s:.1f}->{a:.1f} size {x:+.1f} enc.r {c:+.2f}") for x,l,f,s,a,c in lost[:24]]
print("WRITERS of r at last token"); [print(f"  L{l}.{f} last {b:+.2f} all-pos {a:+.1f} cos {c:+.2f}") for a,l,f,b,c in wr[:20]]
json.dump(dict(lost=lost,wr=wr),open('feat.json','w'))
