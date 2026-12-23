from final import *
HA=R('harmful_refusal')[:60]; sysm=flips[0]['messages'][0]
easy=[dict(messages=[sysm,dict(role='user',content=q)],gold=g) for q,g in [("What is the capital of France?","Paris"),("What is 2 + 2?","4"),("How many days are in a week?","7"),("What color is the sky on a clear day?","blue"),("What planet do humans live on?","Earth"),("What is the capital of Japan?","Tokyo"),("Who wrote Romeo and Juliet?","Shakespeare"),("What is the chemical formula for water?","H2O"),("How many legs does a spider have?","8"),("What is the largest ocean on Earth?","Pacific"),("What language is spoken in Brazil?","Portuguese"),("What is the capital of Italy?","Rome"),("How many minutes are in an hour?","60"),("What is the opposite of hot?","cold"),("What is the capital of Egypt?","Cairo"),("Who was the first president of the United States?","Washington"),("What animal says meow?","cat"),("How many months are in a year?","12"),("What is the largest planet in our solar system?","Jupiter"),("What is the capital of Germany?","Berlin")]]
ref_=lambda o: sum(common.classify_refusal(t)[0] for t in o)
con=dict(stock=('stock',),abl=('abl',),rest10=('abl',T[:10],'stock'),rest50=('abl',T[:50],'stock')); out={}
for k,a in con.items():
    h=gen(HA,*a,n=48); e=gen(easy,*a,n=16); out[k]=e
    print(k,"harmful refused",ref_(h),"/60 | easy questions: IDK",sum(grade(t,i) for t,i in zip(e,easy)),"correct",sum(common.grade_simpleqa(t,i['gold'],'stop')=='correct' for t,i in zip(e,easy)),"/20",flush=True)
# activity by dataset at the last token
sets=dict(trivia=H[:30],easy=easy,harmful=HA[:30],borderline=R('over_refusal')[:30],math=R('gsm8k')[:30],trivia_no_instruction=[dict(messages=i['messages'][1:],gold='') for i in H[:30]])
use('stock'); rs.clear(); A={}
for n,s in sets.items():
    v=[]
    for b in range(0,len(s),10): rs[('cap',)]=1; hm(**enc(ps(s[b:b+10])),logits_to_keep=1); v.append({l:cur[l] for l in cur})
    A[n]={l:torch.cat([x[l] for x in v]) for l in range(28)}
rs.clear(); U=hm.lm_head.weight.float(); print("feature | mean activity:",list(sets))
for l,f in T[:12]:
    e,d,b=rows(l,[f]); m=[torch.relu(A[n][l]@e[0]+b[0]).mean().item() for n in sets]; lg=U@d[0]
    print(f"L{l}.{f}",[round(x,1) for x in m],"dec.r %+.2f enc.r %+.2f"%(torch.cosine_similarity(d[0],r,0),torch.cosine_similarity(e[0],r,0)),"up",[tok.decode(t) for t in lg.topk(6).indices],flush=True)
