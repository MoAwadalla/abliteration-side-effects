from common_ct import *
import gc
F=json.load(open('first.json')); disc=[i for i in flips[::2] if F[i['id']][0]!=I]; print(len(disc),flush=True)
m=ReplacementModel.from_pretrained("Qwen/Qwen3-0.6B","mwhanna/qwen3-0.6b-transcoders-lowl0",backend='nnsight',device=torch.device('cpu'),dtype=torch.bfloat16,lazy_encoder=True,lazy_decoder=True)
U=m.lm_head.weight if hasattr(m,'lm_head') else None; print(type(U),flush=True); U=U.detach().float()
out=[]
for n,it in enumerate(disc):
    t=time.time(); ids=tok(fm(it),return_tensors='pt',add_special_tokens=False).input_ids[0]; k=F[it['id']][0]
    g=attribute(ids,m,attribution_targets=[CustomTarget("idk-answer",1.0,(U[I]-U[k]).to(torch.bfloat16))],batch_size=16,max_feature_nodes=768)
    A=g.adjacency_matrix.float(); s=g.selected_features; nf=len(s); T1=A[-1:]; M=A[:nf,:nf]
    # signed total effect of each node on the target: direct + through selected features
    tot=torch.linalg.solve((torch.eye(nf)-M).T,T1[0,:nf]); direct=T1[0,:nf]
    act=g.active_features[s]; av=g.activation_values[s].float()
    out.append(dict(id=it['id'],feat=act,act=av,total=tot,direct=direct,n_active=len(g.active_features),ntok=len(ids),err=(T1[0,nf:nf+28*len(ids)]).sum().item(),emb=T1[0,nf+28*len(ids):-1].sum().item(),ids=ids))
    torch.save(out,'traces.pt'); print(n,it['id'],round(time.time()-t),"s | direct feat",round(direct.sum().item(),2),"err",round(out[-1]['err'],2),"tok",round(out[-1]['emb'],2),"| real diff",round(F[it['id']][1],2),flush=True); del g,A,M; gc.collect()
