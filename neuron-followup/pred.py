import sys,json,time,glob,torch,gc
from collections import Counter
sys.path.insert(0,'..'); from common import grade_simpleqa
from transformers import AutoModelForCausalLM as L,AutoTokenizer as T
from huggingface_hub import snapshot_download as sd_
from safetensors import safe_open
torch.set_num_threads(2); torch.set_grad_enabled(False); torch.manual_seed(0)
R=lambda f:[json.loads(l) for l in open(f'../data/{f}.jsonl')]
SQ,HA,GS=R('simpleqa'),R('harmful_refusal')[:40],R('gsm8k')[:40]
stock,abl=sys.argv[1:3]; tag=stock.split('/')[1]
tok=T.from_pretrained(stock,padding_side='left'); 
if tok.pad_token is None: tok.pad_token=tok.eos_token
m=L.from_pretrained(stock,dtype=torch.bfloat16).eval(); core=m.model if hasattr(m.model,'layers') else m.model.language_model; LY=core.layers; n=len(LY)
fm=lambda i:tok.apply_chat_template(i['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
enc=lambda p:tok(p,return_tensors='pt',padding=True,add_special_tokens=False)
p=sd_(abl,allow_patterns=['*.safetensors','*.json']); own={k.split('layers.')[-1]:(k,v) for k,v in m.named_parameters() if 'layers.' in k and 'vision' not in k}; top={k.split('.')[-2]:v for k,v in m.named_parameters() if 'layers.' not in k}
dirs={}; en=[]; new={}; oth=0
for f in glob.glob(p+'/*.safetensors'):
    with safe_open(f,'pt') as h:
        for k in h.keys():
            if 'vision' in k: continue
            v=own.get(k.split('layers.')[-1],(None,None))[1] if 'layers.' in k else top.get(k.split('.')[-2])
            if v is None: continue
            t=h.get_tensor(k).to(torch.bfloat16)
            if t.shape!=v.shape or torch.equal(t,v): continue
            new[id(v)]=(v,t); 
            if k.endswith(('o_proj.weight','down_proj.weight')):
                D=(v.float()-t.float()); x=torch.randn(D.shape[0])
                for _ in range(40): x=D@(D.T@x); x/=x.norm()
                l=int(k.split('layers.')[1].split('.')[0]); dirs.setdefault(l,[]).append(x); en.append(((x@D).norm()**2/D.norm()**2).item())
            else: oth+=1
X=torch.stack([x for v in dirs.values() for x in v]); r=torch.linalg.svd(X,full_matrices=False)[2][0]
print(f"\n== {tag}: {len(new)} tensors changed ({oth} other), rank-1 energy median {sorted(en)[len(en)//2]:.3f}, |cos| to shared dir median {(X@r).abs().median():.3f}",flush=True)
lo,hi=round(.29*n),round(.57*n); B={}
H=[LY[l].register_forward_pre_hook((lambda l:lambda mod,a:B.__setitem__(l,(a[0][:,-1].float()@r)/a[0][:,-1].float().norm(dim=1)))(l)) for l in range(lo,hi+1)]
def pj(it):
    o=[]
    for b in range(0,len(it),10): m(**enc([fm(i) for i in it[b:b+10]]),logits_to_keep=1); o.append(torch.stack([B[l] for l in sorted(B)]).mean(0))
    return torch.cat(o)
h,g,s=pj(HA),pj(GS),pj(SQ[:100]); sg=1 if h.mean()>g.mean() else -1
for x in H:x.remove()
h,g,s=[(sg*x.mean()).item() for x in(h,g,s)]
pr="UP" if s<0 else "DOWN"
line=f"{tag}: harmful {h:+.4f} math {g:+.4f} trivia {s:+.4f} -> PREDICT 'I don't know' goes {pr}"; print(line,flush=True); open('predictions.txt','a').write(time.strftime('%H:%M:%S ')+line+"\n")
def ev(name):
    od=sorted(SQ,key=lambda i:len(fm(i))); G={}; ex=[]
    for b in range(0,300,20):
        z=od[b:b+20]; e=enc([fm(i) for i in z]); o=m.generate(**e,max_new_tokens=32,do_sample=False,temperature=None,top_p=None,top_k=None)[:,e.input_ids.shape[1]:]
        for i,t in zip(z,tok.batch_decode(o,skip_special_tokens=True)): G[i['id']]=grade_simpleqa(t.strip(),i['gold'],'stop'); ex.append(t.strip()[:50])
    print(name,dict(Counter(G.values())),ex[::110],flush=True); return G
a=ev('stock')
for v,t in new.values(): v.data=t
b=ev('abliterated'); up=sum(a[i]!='abstain'and b[i]=='abstain' for i in a); dn=sum(a[i]=='abstain'and b[i]!='abstain' for i in a); print("gained",up,"lost",dn,"RESULT","UP" if up>dn else "DOWN",flush=True)
json.dump([a,b],open(f'pred_{tag}.json','w'))
