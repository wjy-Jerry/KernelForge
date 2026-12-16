"""Diagnostic only. Raw runners below assume fixed, fresh, aligned buffers."""
import torch, triton,random
from bench import compare
from upstream import gems,original
from fused import fused
from functools import partial

with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
    torch.manual_seed(2027)
    random.seed(2027)
    for dtype in (torch.float16,torch.bfloat16):
        for m,n in [(3,896),(513,2049)]:
            def vec(*s):
                return torch.randn(s,device='cuda',dtype=dtype)
            x,r,w = vec(m,n),vec(m,n),vec(n)
            z = x.float()+r.float()
            ref = z*torch.rsqrt(z.square().mean(-1,True)+1e-6)*w.float()
            kernel = gems.__globals__['fused_add_rms_norm_kernel']
            tail = (n,1,n,1,n,1e-6)
            def raw(warps):
                binary = kernel[(m,)](x.clone(),r.clone(),w,*tail,triton.next_power_of_2(n),num_warps=warps)
                run = binary[(m,1,1)]
                def call(a,b,c):
                    run(a,b,c,*tail)
                    return a,b
                return call
            methods = [('FlagGems',original),('FG-raw4',raw(4)),('FG-raw2',raw(2)),
                       ('KF',fused),('KF4',partial(fused,warps=4)),('KF-jit',partial(fused,cached=False))]
            for i in range(5):
                compare('ablate'+str(i),[m,n],dtype,methods,(x,r,w),ref,2*(4*m*n+n),5*m*n,True)
