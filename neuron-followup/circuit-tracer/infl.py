import torch,json
from collections import defaultdict
torch.set_flush_denormal(True); tr=torch.load('traces.pt'); S=defaultdict(float);C=defaultdict(int);Dr=defaultdict(float);pk={}
for x in tr:
    st=x['direct'].untyped_storage(); n=int(round((st.nbytes()//4)**.5)); A=torch.empty(0).set_(st).reshape(n,n); nf=len(x['feat']); assert torch.equal(A[-1,:nf],x['direct'])
    W=A.abs(); W=W/W.sum(1,keepdim=True).clamp(min=1e-9); inf=W[-1].clone(); v=W[-1].clone()
    for _ in range(35): v=v@W; inf+=v
    x['inf']=inf[:nf]; per=defaultdict(float)
    for (l,p,f),i,d in zip(x['feat'].tolist(),inf[:nf].tolist(),x['direct'].tolist()):
        per[(l,f)]+=i; Dr[(l,f)]+=d/len(tr)
        if i>pk.get((l,f),(0,))[0]: pk[(l,f)]=(i,x['id'],p-x['ntok'])
    for k,v_ in per.items(): S[k]+=v_/len(tr); C[k]+=1
    print(x['id'],"feature share",round(inf[:nf].sum().item()/inf[:n-1].sum().item(),2)) if x is tr[0] else 0
rk=sorted(S.items(),key=lambda z:-z[1]); tot=sum(S.values()); print("top 10/30/60/120 share",[round(sum(v for _,v in rk[:k])/tot,2) for k in(10,30,60,120)])
json.dump([[k,v,C[k],Dr[k],pk[k][1:]] for k,v in rk if C[k]>=13][:150],open('cand.json','w')); print("cands",len([1 for k,v in rk if C[k]>=13])); from collections import Counter; print(sorted(Counter(k[0] for k,v in rk[:100]).items()))
