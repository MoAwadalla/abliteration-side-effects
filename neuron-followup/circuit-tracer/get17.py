import torch,os,random; from safetensors import safe_open; from huggingface_hub import hf_hub_download
random.seed(0); torch.set_num_threads(2); c=torch.load('../cap.pt'); c={w:{k:v for k,v in c[w].items() if k[0]=='mlpin'} for w in('stock','abl')}; pick={15:[29195],16:[51645],17:[161564],18:[151600],19:[46112]}; out={}
for l,fs in pick.items():
    p=hf_hub_download("mwhanna/qwen3-1.7b-transcoders-lowl0",f"layer_{l}.safetensors",local_dir='tmp17')
    with safe_open(p,'pt') as h: E,d,b=[h.get_tensor(k).float() for k in('W_enc','W_dec','b_enc')]
    a0=torch.relu(c['stock'][('mlpin',l)]@E.T+b); a1=torch.relu(c['abl'][('mlpin',l)]@E.T+b); ch=((a1-a0).abs().mean(0)*d.norm(dim=1)); act=((a0>0).float().mean(0)+(a1>0).float().mean(0)>.5).nonzero()[:,0].tolist()
    act=[f for f in act if f not in fs]; tgt=ch[fs[0]].item(); near=sorted(act,key=lambda f:abs(ch[f].item()-tgt))[:6]; rnd=random.sample(near,3)
    print(l,"write change of picked",round(tgt,2),"of controls",[round(ch[f].item(),2) for f in rnd],"active",len(act))
    out[l]={k:(E[f].clone(),d[f].clone(),b[f].clone(),a0[:,f].clone()) for k,f in zip(['pick','c0','c1','c2'],fs+rnd)}; os.remove(p); del E,d,b,a0,a1,ch
torch.save(out,'f17.pt')
