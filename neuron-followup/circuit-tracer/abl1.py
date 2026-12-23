from ablate import *
setf([]); b0,p0=diff(D); print("base diff",b0.mean().item(),"P",p0.mean().item(),"n",len(D)); res=[]
use('abl'); b1,p1=diff(D); print("abliterated diff",b1.mean().item(),p1.mean().item()); use('stock')
for k,v,c,dr,pk in cand[:70]:
    setf([k]); d,p=diff(D); res.append([k,v,c,dr,pk,(d-b0).mean().item(),((d-b0)<0).float().mean().item()])
res.sort(key=lambda z:z[5]); json.dump(res,open('abl1.json','w')); byid={i['id']:i for i in flips}
for k,v,c,dr,pk,e,fr in res[:18]+res[-8:]:
    x=tok(fm(byid[pk[0]]),add_special_tokens=False).input_ids; p=len(x)+pk[1]; en,de,_=rows(k[0],[k[1]])
    print(f"L{k[0]}.{k[1]} off: {e:+.2f} (down in {fr:.0%}) infl {v:.3f} in {c}/25 dec.r {torch.cosine_similarity(de[0],r,0):+.2f} | {tok.decode(x[max(0,p-7):p])!r}>>{tok.decode(x[p])!r}")
