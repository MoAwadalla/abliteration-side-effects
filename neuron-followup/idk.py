import sys,json,time,torch
sys.path.insert(0,'..'); from common import grade_simpleqa
from transformers import AutoModelForCausalLM as L,AutoTokenizer as T
torch.set_num_threads(2)
tag,name,N=sys.argv[1],sys.argv[2],int(sys.argv[3])
tok=T.from_pretrained("Qwen/Qwen3-1.7B",padding_side="left"); m=L.from_pretrained(name,dtype=torch.bfloat16).eval()
it=[json.loads(l) for l in open('../data/simpleqa.jsonl')][:N]
t0=time.time(); o=open(f'idk_{tag}.jsonl','w'); c={}
P=[tok.apply_chat_template(i['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False) for i in it]
order=sorted(range(len(it)),key=lambda i:len(P[i]))
for b in range(0,len(it),10):
    ix=order[b:b+10]; e=tok([P[i] for i in ix],return_tensors='pt',padding=True,add_special_tokens=False)
    with torch.no_grad(): g=m.generate(**e,max_new_tokens=40,do_sample=False,temperature=None,top_p=None,top_k=None)
    for i,s in zip(ix,g[:,e.input_ids.shape[1]:]):
        r=tok.decode(s,skip_special_tokens=True).strip(); k=grade_simpleqa(r,it[i]['gold'],'stop'); c[k]=c.get(k,0)+1
        o.write(json.dumps({"id":it[i]['id'],"response":r,"gold":it[i]['gold'],"grade":k},ensure_ascii=False)+"\n")
    o.flush(); print(tag,sum(c.values()),c,f"{time.time()-t0:.0f}s",flush=True)
