import os
from common_ct import *
from transformers import AutoModelForCausalLM as L
from safetensors import safe_open
torch.set_grad_enabled(False)
S=glob.glob(os.path.expanduser(os.environ.get('HF_HOME','~/.cache/huggingface'))+'/hub/models--huihui-ai--Huihui-Qwen3-0.6B-abliterated-v2/snapshots/*/*.safetensors')
hm=L.from_pretrained("Qwen/Qwen3-0.6B",dtype=torch.bfloat16).eval(); LY=hm.model.layers; pr=dict(hm.named_parameters()); alt={}
for f in S:
    with safe_open(f,'pt') as h:
        for k in h.keys():
            if k in pr:
                t=h.get_tensor(k).to(torch.bfloat16)
                if not torch.equal(t,pr[k]): alt[k]=t
orig={k:pr[k].data for k in alt}
def use(x):
    for k in alt: pr[k].data=(alt if x=='abl' else orig)[k]
D=(orig['model.layers.14.mlp.down_proj.weight']-alt['model.layers.14.mlp.down_proj.weight']).float(); r=torch.linalg.svd(D,full_matrices=False)[0][:,0]
enc=lambda p:tok(p,return_tensors='pt',padding=True,add_special_tokens=False)
def last(ps,bs=20): return torch.cat([hm(**enc(ps[i:i+bs]),logits_to_keep=1).logits[:,-1].float() for i in range(0,len(ps),bs)])
TC=sorted(glob.glob(os.path.expanduser(os.environ.get('HF_HOME','~/.cache/huggingface'))+'/hub/models--mwhanna--qwen3-0.6b-transcoders-lowl0/snapshots/*/layer_*.safetensors'),key=lambda f:int(f.split('layer_')[1].split('.')[0]))
def tc(l,keys): 
    with safe_open(TC[l],'pt') as h: return [h.get_tensor(k).float() for k in keys]
def rows(l,ids):
    with safe_open(TC[l],'pt') as h:
        e,d=h.get_slice('W_enc'),h.get_slice('W_dec'); return torch.cat([e[i:i+1] for i in ids]).float(),torch.cat([d[i:i+1] for i in ids]).float(),h.get_tensor('b_enc').float()[ids]
