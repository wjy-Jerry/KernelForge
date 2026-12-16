"""Compare matched histories, including the very first different token."""
import json,torch
from pathlib import Path
import model
from upstream import eager

def stats(a,b):
    delta = (a.float()-b.float()).flatten()
    return dict(max_abs=delta.abs().max().item(),rms=delta.square().mean().sqrt().item(),
                rel_l2=(delta.norm()/a.float().norm().clamp_min(1e-20)).item(),
                unequal=delta.count_nonzero().item(),numel=a.numel())

def top(t,z):
    vals,ids=z.topk(5)
    return [(i,t.decode([i]),v) for i,v in zip(ids.tolist(),vals.tolist())]

def inspect(m,t,p,steps,mode,teacher=None):
    """Hooks clone outputs before the in-place write, with no forward edits."""
    layers=m.model.layers
    model.install(m,mode if mode in model.modes else 'KF')
    orig=model.fused
    if mode=='eager-control':
        model.fused=lambda a,b,w,eps,strict:eager(a,b,w,eps)
    if mode=='fp32-control':
        def exact(a,b,w,eps,strict):
            z=a.float()+b.float()
            return (w.float()*z*torch.rsqrt(z.square().mean(-1,True)+eps)).half(),z.half()
        model.fused=exact
    cache=None
    scores,records,ids=[],[],[]
    hooks=[]
    def save(i,k):
        def hook(mod,args,out):
            z=out[0] if isinstance(out,tuple) else out
            snapshot[i][k]=z.clone()
        return hook
    for i,layer in enumerate(layers):
        for k,mod in [('in',layer.input_layernorm),('att',layer.self_attn),('mlp',layer.mlp),('out',layer)]:
            hooks.append(mod.register_forward_hook(save(i,k)))
        def before(mod,args,i=i):
            snapshot[i]['norm']=args[0].clone()
        hooks.append(layer.mlp.register_forward_pre_hook(before))
        def entry(mod,args,i=i):
            snapshot[i]['res']=args[0].clone()
        hooks.append(layer.input_layernorm.register_forward_pre_hook(entry))
    try:
        for step in range(steps):
            snapshot=[{} for _ in layers]
            result=m(p,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=result.past_key_values
            z=result.logits[0,-1].float()
            scores.append(z)
            records.append(snapshot)
            ids.append(z.argmax().item())
            p=torch.tensor([[ids[-1] if teacher is None else teacher[step]]],device='cuda')
    finally:
        for h in hooks:h.remove()
        model.fused=orig
    return scores,records,ids

@torch.inference_mode()
def main():
    m,t=model.load()
    original=json.loads(Path('results/quality.jsonl').read_text().splitlines()[0])
    p=t.apply_chat_template([dict(role='user',content=original['question'])],
                             add_generation_prompt=True,return_tensors='pt').cuda()
    base,ref,ids=inspect(m,t,p,16,'stock')
    print(json.dumps(dict(mode='stock',ids=ids,old_ids=original['ids'])))
    for mode in ['KF','KF-round','FlagGems','eager-control','fp32-control']:
        other,got,greedy=inspect(m,t,p,16,mode,ids)
        for step,(a,b) in enumerate(zip(base,other)):
            v=a.topk(2).values
            print(json.dumps(dict(mode=mode,step=step+1,stock=ids[step],argmax=greedy[step],
                  gap=(v[0]-v[1]).item(),stock_top5=top(t,a),test_top5=top(t,b),
                  at_winners=[(j,t.decode([j]),a[j].item(),b[j].item()) for j in sorted({ids[step],greedy[step]})],
                  **stats(a,b)),ensure_ascii=False))
            for i,(x,y) in enumerate(zip(ref[step],got[step])):
                norm=m.model.layers[i].post_attention_layernorm
                w,eps=norm.weight,norm.variance_epsilon
                # Compare locally on the tested path's own incoming activations.
                z=y['res'].double()+y['att'].double()
                rounded=z.half()
                r=rounded.double() if mode in ('KF-round','eager-control') else z
                u=r*torch.rsqrt(r.square().mean(-1,True)+eps)
                if mode in ('KF-round','eager-control'):u=u.half().double()
                ideal=(u*w.double()).half()
                expected=norm(rounded)
                row=dict(mode=mode,step=step+1,layer=i,
                         cross={name:stats(x[name],y[name]) for name in x},
                         local_fp64=stats(ideal,y['norm']),local_native=stats(expected,y['norm']),
                         output_add=stats(rounded+y['mlp'],y['out']))
                print(json.dumps(row))
        del other,got
if __name__=='__main__':main()
