import torch,sys,os,glob,json; from safetensors import safe_open; from transformers import AutoTokenizer; from huggingface_hub import hf_hub_download
torch.set_num_threads(2); which=sys.argv[1]; name=f"Qwen/Qwen3-{which}"; tok=AutoTokenizer.from_pretrained(name)
W=[' unknown','unknown',' Unknown','未知','不清楚','不确定','不明',' uncertain',' unclear']; ids=[tok.encode(w)[0] for w in W if len(tok.encode(w))==1]; print(which,"words",len(ids))
snap=glob.glob(fos.path.expanduser(os.environ.get('HF_HOME','~/.cache/huggingface'))+'/hub/models--Qwen--Qwen3-{which}/snapshots/*/')[0]; U=None
for f in glob.glob(snap+'*.safetensors'):
    with safe_open(f,'pt') as h:
        for k in h.keys():
            if k=='lm_head.weight' or (k=='model.embed_tokens.weight' and U is None): U=h.get_tensor(k).float()
c=torch.load('cap06.pt' if which=='0.6B' else '../cap.pt'); g=(lambda w,l:c[w][l]) if which=='0.6B' else (lambda w,l:c[w][('mlpin',l)])
u=U[ids]-U.mean(0); u=(u/u.norm(dim=1,keepdim=True)).mean(0); res=[]
for l in range(14,26):
    p=hf_hub_download(f"mwhanna/qwen3-{which.lower()}-transcoders-lowl0",f"layer_{l}.safetensors",local_dir='tmp17' if which!='0.6B' else None)
    with safe_open(p,'pt') as h: E,d,b=[h.get_tensor(k).float() for k in('W_enc','W_dec','b_enc')]
    s=(d@u)/d.norm(dim=1); top=s.topk(8).indices.tolist()
    for f in top:
        a0=torch.relu(g('stock',l)@E[f]+b[f]); a1=torch.relu(g('abl',l)@E[f]+b[f])
        if max(a0.mean(),a1.mean())>.1: res.append((s[f].item(),l,f,a0.mean().item(),a1.mean().item(),(a1>a0).sum().item(),(a1<a0).sum().item(),[tok.decode(t) for t in (U@d[f]).topk(5).indices]))
    del E,d; 
    if which!='0.6B': os.remove(p)
for x in sorted(res,key=lambda z:-z[0]): print("L%d.%d match %.2f  stock %.2f -> abl %.2f  up in %d down in %d"%(x[1],x[2],x[0],x[3],x[4],x[5],x[6]),x[7])
print("SUM stock %.2f abl %.2f"%(sum(x[3] for x in res),sum(x[4] for x in res)))
