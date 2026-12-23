from final import *
dset={i['id'] for i in D}; Z=[i for i in SQ if i['id'] not in dset]; full=json.load(open('full06.json')); print("n",len(Z)); 
for w in('stock','abl'): print(w,sum(grade(full[w][i['id']],i) for i in Z))
o=gen(Z,'abl',T[:10],'stock',n=20); print("restored10",sum(grade(t,i) for t,i in zip(o,Z)),flush=True); json.dump(o,open('final3.json','w'))
o=gen(Z,'abl',random.sample(act,10),'stock',n=20); print("random10",sum(grade(t,i) for t,i in zip(o,Z)))
