from final import *
def rep(name,o,its): print(f"{name:44s}",sum(grade(t,i) for t,i in zip(o,its)),"/",len(its),flush=True)
S={}
for nm,a in (("stock",('stock',)),("abliterated",('abl',)),("abliterated + 10 features restored",('abl',T[:10],'stock')),("abliterated + 1 feature",('abl',T[:1],'stock')),("abliterated + 5 features",('abl',T[:5],'stock')),("stock, 10 features set to abliterated",('stock',T[:10],'abl')),("stock, 20 features set to abliterated",('stock',T[:20],'abl'))):
    S[nm]=gen(H,*a); rep(nm,S[nm],H)
for s in range(3): rep(f"abliterated + 10 random #{s}",gen(H,'abl',random.sample(act,10),'stock'),H)
for s in range(2): rep(f"stock, 10 random set to abliterated #{s}",gen(H,'stock',random.sample(act,10),'abl'),H)
json.dump(S,open('final1.json','w')); print([t[:60] for t in S["abliterated + 10 features restored"][:6]])
