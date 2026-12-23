from hf import *
from collections import defaultdict
tr=torch.load('traces.pt'); print("prompts",len(tr))
use('stock'); HA=R('harmful_refusal')[:40]; B={}
h=LY[14].register_forward_pre_hook(lambda m,a:B.__setitem__('x',a[0][:,-1].float())); 
last([fm(i) for i in HA[:20]]); hp=(B['x']@r).mean(); h.remove(); r=r if hp>0 else -r; torch.save(r,'r06.pt')
T=defaultdict(float);C=defaultdict(int);Pz=defaultdict(lambda:defaultdict(float));sg=defaultdict(int)
for x in tr:
    per=defaultdict(float)
    for (l,p,f),v in zip(x['feat'].tolist(),x['total'].tolist()): per[(l,f)]+=v; Pz[(l,f)][p-x['ntok']]+=v
    for k,v in per.items(): T[k]+=v/len(tr); C[k]+=1; sg[k]+=v>0
print("mean direct feat",sum(x['direct'].sum().item() for x in tr)/len(tr),"err",sum(x['err'] for x in tr)/len(tr),"tok",sum(x['emb'] for x in tr)/len(tr),"active",sum(x['n_active'] for x in tr)/len(tr))
rank=sorted(T.items(),key=lambda z:-z[1]); pos=rank[:60]; neg=rank[-40:][::-1]
print("features seen",len(T),"in >=80% prompts",sum(c>=.8*len(tr) for c in C.values())); tp=sum(v for v in T.values() if v>0); print("top 10/30/100 share of positive",[round(sum(v for _,v in rank[:k])/tp,2) for k in(10,30,100)])
json.dump([[k,v,C[k]] for k,v in rank[:400]]+[[k,v,C[k]] for k,v in rank[-400:]],open('rank.json','w'))
ids=tr[0]['ids']; txt=lambda x,p:tok.decode(x['ids'][p])
def show(L):
    for (l,f),v in L:
        e,d,_=rows(l,[f]); e,d=e[0],d[0]; pk=sorted(Pz[(l,f)].items(),key=lambda z:-abs(z[1]))[:1]
        mx=max((x for x in tr if any((x['feat'][:,0]==l)&(x['feat'][:,2]==f))),key=lambda x:1); q=[(p,vv) for (ll,p,ff),vv in zip(mx['feat'].tolist(),mx['total'].tolist()) if ll==l and ff==f]; p=max(q,key=lambda z:abs(z[1]))[0]
        print(f"L{l}.{f:<6d} eff {v:+.2f} in {C[(l,f)]}/{len(tr)} enc.r {torch.cosine_similarity(e,r,0):+.2f} dec.r {torch.cosine_similarity(d,r,0):+.2f} | {repr(tok.decode(mx['ids'][max(0,p-6):p]))} >>{repr(txt(mx,p))}")
print("PUSH IDK"); show(pos[:26]); print("PUSH ANSWER"); show(neg[:14])
