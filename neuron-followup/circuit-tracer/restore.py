from ablate import *
import random; random.seed(0)
ps=lambda its:[fm(i) for i in its]
def capt(items,which,grad=False):
    use(which); ins={l:[] for l in range(28)}; gr={l:[] for l in range(28)}; h=[]; st={}
    for l,x in enumerate(LY):
        def f(m,a,o,l=l):
            ins[l].append(a[0][:,-1].float().detach())
            if grad: o=o.detach().requires_grad_() if l==0 and not o.requires_grad else o; o.retain_grad() if o.requires_grad else None; st[l]=o; return o
        h.append(x.mlp.register_forward_hook(f))
    for b in range(0,len(items),5 if grad else 20):
        it=items[b:b+(5 if grad else 20)]
        with torch.set_grad_enabled(grad):
            z=hm(**enc(ps(it)),logits_to_keep=1).logits[:,-1].float()
            if grad:
                y=z.clone().detach(); y[:,I]=-1e9; (z[:,I]-z.gather(1,y.argmax(1,keepdim=True))[:,0]).sum().backward()
                for l in range(28): gr[l].append(st[l].grad[:,-1].float())
                hm.zero_grad()
    for x in h:x.remove()
    return {l:torch.cat(v) for l,v in ins.items()},({l:torch.cat(v) for l,v in gr.items()} if grad else None)
for p in hm.parameters(): p.requires_grad_(False)
sD,_=capt(D,'stock'); aD,g=capt(D,'abl',True); sH,_=capt(H,'stock'); sc=[]; act=[]
for l in range(28):
    E,d,b=tc(l,['W_enc','W_dec','b_enc']); a0=torch.relu(sD[l]@E.T+b); a1=torch.relu(aD[l]@E.T+b); s=((a0-a1)*(g[l]@d.T)).mean(0)
    for f in s.topk(40).indices.tolist(): sc.append((s[f].item(),l,f,a0[:,f].mean().item(),a1[:,f].mean().item(),(a0[:,f]>a1[:,f]).float().mean().item()))
    act+=[(l,f) for f in ((a0>0).float().mean(0)+(a1>0).float().mean(0)>.5).nonzero()[:,0].tolist()]; del E,d
sc.sort(reverse=True); json.dump(dict(sc=sc,act=act),open('restore.json','w')); print("active at last token",len(act)); [print(f"L{l}.{f} score {s:.2f} {x:.1f}->{y:.1f}") for s,l,f,x,y,_ in sc[:24]]
rs={}
def rh(l):
    def f(m,x,o):
        if l not in rs: return
        e,d,tgt=rs[l]; b=rh.b; a=torch.relu(x[0][:,-1].float()@e.T+rs[(l,'b')]); o=o.clone(); o[:,-1]+=((tgt[b:b+len(a)]-a)@d).to(o.dtype); return o
    return f
hs=[x.mlp.register_forward_hook(rh(l)) for l,x in enumerate(LY)]
def test(fs,items=H,ref=sH):
    rs.clear(); by={}
    for l,f in fs: by.setdefault(l,[]).append(f)
    for l,f in by.items(): e,d,b=rows(l,f); rs[l]=(e,d,torch.relu(ref[l]@e.T+b)); rs[(l,'b')]=b
    zs=[]
    for b in range(0,len(items),20): rh.b=b; zs.append(hm(**enc(ps(items[b:b+20])),logits_to_keep=1).logits[:,-1].float())
    z=torch.cat(zs); return (z.argmax(-1)==I).sum().item(),round(z.softmax(-1)[:,I].mean().item(),3)
use('stock'); print("H n",len(H),"stock",test([])); use('abl'); print("abl",test([]),flush=True)
T=[(l,f) for _,l,f,*_ in sc]
for k in(1,5,10,20,50,100): 
    rnd=[test(random.sample(act,k)) for _ in range(3)]; print("restore top",k,test(T[:k]),"| random active",rnd,flush=True)
use('stock'); rs.clear(); aH,_=capt(H,'abl')
for k in(10,20,50): print("stock with top",k,"set to abliterated level",test(T[:k],H,aH),"| random",[test(random.sample(act,k),H,aH) for _ in range(2)],flush=True)
