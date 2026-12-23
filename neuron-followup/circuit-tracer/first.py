from hf import *
P=[fm(i) for i in flips]; use('stock'); s=last(P); use('abl'); z=last(P); t=z.argmax(-1); print("stock first=I",(s.argmax(-1)==I).sum().item(),"abl first!=I",(t!=I).sum().item(),"of",len(P))
json.dump({i['id']:[x.item(),(s[k,I]-s[k,x]).item(),(z[k,I]-z[k,x]).item()] for k,(i,x) in enumerate(zip(flips,t))},open('first.json','w'))
from collections import Counter; print(Counter(tok.decode(x) for x in t).most_common(12))
