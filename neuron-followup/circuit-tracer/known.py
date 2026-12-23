from final import *
use('stock'); sysm=flips[0]['messages'][0]
Pp=[("What is the capital of {}?",["France","Japan","Egypt","Italy","Germany","Spain","Russia","China"],["Vostrania","Kelmora","Drazhevia","Tuvalstan","Orenthia","Belgrania","Zanthor","Marquovia"]),
("What is {} known for inventing?",["Thomas Edison","Alexander Graham Bell","Johannes Gutenberg","James Watt","Alfred Nobel","Tim Berners-Lee"],["Harold Pennwick","Dorian Velstrom","Matthias Okerlund","Edwin Tarrowby","Lucian Brandmoor","Oskar Wimmelhof"]),
("Who wrote the book {}?",["Romeo and Juliet","Harry Potter","1984","Pride and Prejudice","The Odyssey","War and Peace"],["The Amber Quillon","Seventeen Hollow Lanterns","Marrowgate Winter","A Salt Road to Ennis","The Clockmaker of Varn","Nine Letters to Oslin"])]
f0=T[0]; e,d,b=rows(f0[0],[f0[1]])
for ins in(True,False):
    mk=lambda t,x: dict(messages=([sysm] if ins else [])+[dict(role='user',content=t.format(x))],gold='zzzz')
    K=[mk(t,x) for t,k,u in Pp for x in k]; Q=[mk(t,x) for t,k,u in Pp for x in u]; v=[]
    for s in(K,Q):
        o=[]
        for i in range(0,len(s),10): rs[('cap',)]=1; hm(**enc(ps(s[i:i+10])),logits_to_keep=1); o.append(cur[f0[0]].clone())
        v.append(torch.relu(torch.cat(o)@e[0]+b[0]))
    rs.clear(); auc=((v[1][:,None]>v[0][None]).float()+.5*(v[1][:,None]==v[0][None]).float()).mean().item()
    print("instruction" if ins else "no instruction","| real",round(v[0].mean().item(),2),"made-up",round(v[1].mean().item(),2),"AUC",round(auc,2),"n",len(K),"| on for real",(v[0]>0).sum().item(),"made-up",(v[1]>0).sum().item(),flush=True)
    if ins:
        for w,s in(("stock",(('stock',))),("abl",('abl',)),("abl+feature",('abl',[f0],'stock'))): 
            a=(w,) if False else s; print("  ",w,"IDK real",sum(grade(t,i) for t,i in zip(gen(K,*a,n=12),K)),"made-up",sum(grade(t,i) for t,i in zip(gen(Q,*a,n=12),Q)),"/20",flush=True); use('stock')
# last-token mlp inputs for all 300, both models
out={}
for w in('stock','abl'):
    use(w); acc={l:[] for l in range(28)}
    for i in range(0,300,20):
        rs[('cap',)]=1; hm(**enc(ps(SQ[i:i+20])),logits_to_keep=1); [acc[l].append(cur[l].clone()) for l in range(28)]
    out[w]={l:torch.cat(x) for l,x in acc.items()}
torch.save(out,'cap06.pt')
