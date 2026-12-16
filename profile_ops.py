import torch
from upstream import original
from fused import fused
from bench import attention,flash,leet
import bench,ctypes as C,os
bench.mma = C.CDLL(os.environ['KF_WORK']+'/leet.so').run
bench.mma.argtypes = [C.c_void_p]*3+[C.c_int]*3+[C.c_void_p]
def half(*shape):
    return torch.randn(*shape,device='cuda',dtype=torch.float16)
x,r,w = half(513,2049),half(513,2049),half(2049)
a,b = half(128,896),half(896,4864)
q,k,v = half(1,14,64),half(1,4096,2,64),half(1,4096,2,64)
for i in range(2):
    if i: torch.cuda.cudart().cudaProfilerStart()
    for fn,args in [(original,(x.clone(),r.clone(),w)),(fused,(x,r,w)),
                    (leet,(a,b)),(torch.mm,(a,b)),(attention,(q,k,v)),
                    (flash,(q,k,v,True))]:
        with torch.cuda.nvtx.range(fn.__name__):
            fn(*args)
    torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
