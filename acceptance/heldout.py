"""No tuning. Run pre-registered unseen shapes and FP64 oracle checks."""
from pathlib import Path
import json,random,torch
from bench import compare
from upstream import original
from fused import fused

P=json.loads(Path(__file__).with_name('protocol.json').read_text())
torch.manual_seed(P['seed'])
random.seed(P['seed'])

def report(x,r,w,category,d):
    z=x.double()+r.double()
    ref=z*torch.rsqrt(z.square().mean(-1,True)+1e-6)*w.double()
    for label,op in [('KF',fused),('FlagGems',original)]:
        a,b=op(x.clone(),r.clone(),w)
        delta=(a.double()-ref).abs()
        rel=(delta.norm()/ref.norm().clamp_min(1e-20)).item()
        residual=torch.equal(b,x+r)
        bad=(delta>P['atol'][d]+P['rtol'][d]*ref.abs()).sum().item()
        passed=bool(torch.isfinite(a).all()) and residual and not bad and rel<=P['rel_l2'][d]
        print(json.dumps(dict(group='oracle',method=label,shape=list(x.shape),dtype=d,
            case=category,max_abs=delta.max().item(),rel_l2=rel,violations=bad,
            exact_residual=residual,passed=passed)),flush=True)
    return ref.float()

with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
    for d in ('float16','bfloat16'):
        dt=getattr(torch,d)
        for m,n in P['rms_shapes']:
            def sample(*shape):
                return torch.randn(shape,device='cuda',dtype=dt)
            x,r,w=sample(m,n),sample(m,n),sample(n)
            ref=report(x,r,w,'random',d)
            report(x*0,r*0,w,'zero',d)
            report(x*1e-5,r*1e-5,w,'tiny',d)
            report(x,-x+r*.001,w,'cancellation',d)
            outlier=x.clone()
            outlier[:,0]=512
            report(outlier,r,w,'outlier',d)
            for i in range(3):
                compare('hold'+str(i),[m,n],dt,[('FlagGems',original),('KF',fused)],
                        (x,r,w),ref,2*(4*m*n+n),5*m*n,True)
