import sys,json,time,torch,glob
from safetensors import safe_open
from transformers import AutoModelForCausalLM as L,AutoTokenizer as T
torch.set_num_threads(2); torch.manual_seed(0); torch.set_grad_enabled(False)
tok=T.from_pretrained("Qwen/Qwen3-1.7B",padding_side="left")
m=L.from_pretrained("Qwen/Qwen3-1.7B",dtype=torch.bfloat16).eval(); LY=m.model.layers; NL=len(LY)
alt={}; differ=[]
sd=dict(m.named_parameters())
for f in glob.glob(__import__("os").path.expanduser(__import__("os").environ.get("HF_HOME","~/.cache/huggingface"))+"/hub/models--huihui-ai--Huihui-Qwen3-1.7B-abliterated-v2/snapshots/*/*.safetensors"):
    with safe_open(f,'pt') as h:
        for k in h.keys():
            if k not in sd: continue
            t=h.get_tensor(k).to(torch.bfloat16)
            if not torch.equal(t,sd[k]): alt[k]=t.clone(); differ.append(k)
orig={k:sd[k].data for k in alt}
def use(layers):   # set of layers that use the abliterated weights
    for k in alt:
        l=int(k.split('.')[2]) if '.layers.' in k else -1
        sd[k].data=alt[k] if l in layers else orig[k]
ALL=set(range(-1,NL))
IT=[json.loads(l) for l in open('../data/simpleqa.jsonl')]
G={t:{(r:=json.loads(l))['id']:r['grade'] for l in open(f'idk_{t}.jsonl')} for t in('stock','huihui')}
P={i['id']:tok.apply_chat_template(i['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False) for i in IT}
