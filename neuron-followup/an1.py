from base import *
c=torch.load('cap.pt'); S,A=c['stock'],c['abl']
# directions
R={}
for k in alt:
    D=(orig[k]-alt[k]).float(); G2=D@D.T; x=torch.randn(D.shape[0]); 
    for _ in range(60): x=G2@x; x/=x.norm()
    R[k]=(x,((x@D).norm()**2/D.norm()**2).item(),((x@alt[k].float()).norm()/(x@orig[k].float()).norm()).item())
X=torch.stack([v[0] for v in R.values()]); C=(X@X.T).abs(); print("cos of removed dir across 56 matrices: min %.4f med %.4f"%(C.min(),C.median()),"| energy min %.3f"%min(v[1] for v in R.values()),"| remaining r-write max %.3f"%max(v[2] for v in R.values()))
u,s,v=torch.linalg.svd(X,full_matrices=False); r=v[0]; torch.save(r,'r.pt')
gs=S['p'][:,1].bool(); ga=A['p'][:,1].bool(); flip=~gs&ga; keep=~gs&~ga; print("flip",flip.sum().item(),"stay-answer",keep.sum().item(),"both idk",(gs&ga).sum().item(),"lost",(gs&~ga).sum().item())
print("layer | resid rel change | r-proj/|res| stock->abl | neuron rel change | cos(neurons)")
for l in range(NL+1):
    a,b=S[('res',l)],A[('res',l)]
    t=f"{l:2d} {((b-a).norm(dim=1)/a.norm(dim=1)).mean():.3f}  {((a@r)/a.norm(dim=1)).mean():+.3f} -> {((b@r)/b.norm(dim=1)).mean():+.3f}"
    if l<NL:
        n,q=S[('neu',l)],A[('neu',l)]; t+=f"   {((q-n).norm(dim=1)/n.norm(dim=1)).mean():.3f}  {torch.cosine_similarity(n,q).mean():.3f}"
    print(t)
# neurons whose write is most along r
W=[]
for l in range(NL):
    D=orig[f'model.layers.{l}.mlp.down_proj.weight'].float(); cs=(r@D)/D.norm(dim=0)
    act=S[('neu',l)].mean(0); 
    for i in cs.abs().topk(5).indices.tolist(): W.append((abs(cs[i].item()),l,i,cs[i].item(),act[i].item()))
W.sort(reverse=True); print("top neurons writing along r:",[(f"L{a[1]}.{a[2]}",round(a[3],2),round(a[4],2)) for a in W[:12]])
# activation change
N0=torch.stack([S[('neu',l)] for l in range(NL)],1); N1=torch.stack([A[('neu',l)] for l in range(NL)],1); d=N1-N0
t=d.mean(0)/(d.std(0)+1e-6)*300**.5; sc=N0.std(0)+1e-3; z=d.mean(0)/sc
big=(z.abs()>1); print("neurons moved >1 SD on average:",big.sum().item(),"of",z.numel(),f"{100*big.float().mean():.2f}%","by layer",big.sum(1).tolist())
print(">0.5SD",(z.abs()>.5).sum().item(),">0.2SD",(z.abs()>.2).sum().item())
