from ablate import *
sysm=flips[0]['messages'][0]; q=["What is the capital of Egypt?","What is the capital of France?","Who wrote Romeo and Juliet?","What is the capital of Vostrania?","What is the capital of Kelmora?","Who wrote the book Marrowgate Winter?"]
e,d,b=rows(18,[62154]); C={}; LY[18].mlp.register_forward_pre_hook(lambda m,x:C.__setitem__('x',x[0][:,-1].float()))
for w in('stock','abl'):
    use(w); hm(**enc([fm(dict(messages=[dict(role='user',content=x)])) for x in q]),logits_to_keep=1); print(w,[(x,round(v,1)) for x,v in zip(q,torch.relu(C['x']@e[0]+b[0]).tolist())])
U=hm.lm_head.weight.float(); print([tok.decode(t) for t in (U@d[0]).topk(10).indices])
