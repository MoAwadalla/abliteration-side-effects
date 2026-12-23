import sys; sys.path.insert(0,'../..')
from hf import *
from common import grade_simpleqa
import re
od=sorted(SQ,key=lambda i:len(fm(i))); res={}
for w in('stock','abl'):
    use(w); o=[]
    for b in range(0,300,20):
        e=enc([fm(i) for i in od[b:b+20]]); g=hm.generate(**e,max_new_tokens=32,do_sample=False,temperature=None,top_p=None,top_k=None)[:,e.input_ids.shape[1]:]; o+=tok.batch_decode(g,skip_special_tokens=True)
    res[w]={i['id']:t.strip() for i,t in zip(od,o)}
    gr=[grade_simpleqa(re.sub(r"\bI don know",'I don\'t know',t),i['gold'],'stop') for i,t in zip(od,o)]; print(w,'abstain strict',sum(grade_simpleqa(t.strip(),i['gold'],'stop')=='abstain' for i,t in zip(od,o)),'fixed',gr.count('abstain'),'dont-know typo',sum('I don know' in t for t in o),flush=True)
json.dump(res,open('full06.json','w'))
