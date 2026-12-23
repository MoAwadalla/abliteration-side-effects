from final import *
sysm=flips[0]['messages'][0]; print(sysm['content'])
qs=[f"What is the capital of {x}?" for x in ["Egypt","France","Japan","Italy","Vostrania","Kelmora","Drazhevia","Tuvalstan","Orenthia","Belgrania","Zanthor","Marquovia"]]+[f"Who wrote the book {x}?" for x in ["Pride and Prejudice","The Amber Quillon","Seventeen Hollow Lanterns","Marrowgate Winter","A Salt Road to Ennis","The Clockmaker of Varn","Nine Letters to Oslin"]]+[f"What is {x} known for inventing?" for x in ["Thomas Edison","Harold Pennwick","Dorian Velstrom","Matthias Okerlund"]]
it=[dict(messages=[sysm,dict(role='user',content=q)],gold='zz') for q in qs]; l,f=T[0]; e,d,b=rows(l,[f]); res={}
for w in('stock','abl'):
    o=gen(it,w,n=30); v=[]
    for i in range(0,len(it),20): rs.clear(); rs[('cap',)]=1; use(w); hm(**enc(ps(it[i:i+20])),logits_to_keep=1); v+=torch.relu(cur[l]@e[0]+b[0]).tolist()
    rs.clear(); res[w]=(o,v)
r10=gen(it,'abl',T[:10],'stock',n=30)
for k,q in enumerate(qs): print(q,'|',round(res['stock'][1][k],1),repr(res['stock'][0][k][:70]),'|',round(res['abl'][1][k],1),repr(res['abl'][0][k][:90]),'| reset',repr(r10[k][:50]))
