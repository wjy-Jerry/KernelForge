"""Run from repository root, redirect stdout to a new JSONL."""
import ctypes as C
import json, os, sys, time, traceback, random
from statistics import median
from functools import partial
from pathlib import Path
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from upstream import original, eager
from fused import fused

cases = json.loads(Path('cases.json').read_text())
def emit(**kw):
    print(json.dumps(kw,allow_nan=False),flush=True)

def measure(fn, args, batch, reset=lambda:None):
    for _ in range(4):
        reset()
        fn(*args[0])
    torch.cuda.synchronize()
    reset()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn(*args[0])
    mem = torch.cuda.max_memory_allocated() - base
    del out
    def loop():
        for i in range(batch):
            fn(*args[i])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loop()
    start,end = torch.cuda.Event(True),torch.cuda.Event(True)
    # A single event pair brackets a sequence of independent invocations.
    times,host = [],[]
    for i in range(35):
        reset()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        if i >= 4:
            times.append(1000*start.elapsed_time(end)/batch)
    for i in range(11):
        reset()
        torch.cuda.synchronize()
        t = time.perf_counter_ns()
        loop()
        torch.cuda.synchronize()
        host.append((time.perf_counter_ns()-t)/1e3/batch)
    return dict(graph_us=median(times),wall_us=median(host),graph_samples=times,
                wall_samples=host,batch_calls=batch,extra_peak_B=mem)

def compare(group, shape, dtype, methods, tensors, ref, traffic, flop, inplace=False):
    batch = 12 if inplace else 16
    if inplace:
        x,r,w = tensors
        xx,rr = [torch.empty((batch,*x.shape),device='cuda',dtype=dtype) for _ in range(2)]
        args = list(zip(xx.unbind(),rr.unbind(),[w]*batch))
        def reset():
            xx.copy_(x)
            rr.copy_(r)
    else:
        args = [tensors]*batch
        def reset(): pass
    random.shuffle(methods)
    for label, fn in methods:
        row = dict(group=group,shape=shape,dtype=str(dtype)[6:],method=label)
        try:
            reset()
            out = fn(*args[0])
            if inplace:
                out,res = out
                row['residual_max'] = (res-(x+r)).abs().max().item()
            diff = out.float() - ref
            row.update(max_abs=diff.abs().max().item(),rel_l2=(diff.norm()/ref.norm()).item())
            row['passed'] = row['rel_l2'] < (0.02 if dtype==torch.bfloat16 else 0.01) and row.get('residual_max',0)==0
            del out,diff
            row.update(measure(fn,args,batch,reset))
            us = row['graph_us']
            emit(**row,logical_GBs=traffic/us/1e3,TFLOPs=flop/us/1e6)
        except Exception:
            emit(**row,error=traceback.format_exc())

def leet(a,b):
    m,k = a.shape
    n = b.shape[1]
    assert a.dtype == b.dtype == torch.float16 and k%16==m%128==n%128==0
    assert a.is_contiguous() and b.is_contiguous() and k==b.shape[0]
    c = a.new_empty(m,n)
    err = mma(a.data_ptr(),b.data_ptr(),c.data_ptr(),m,n,k,torch.cuda.current_stream().cuda_stream)
    if err: raise RuntimeError(err)
    return c

def attention(q,k,v):
    def expand(x):
        return x.transpose(1,2).repeat_interleave(7,dim=1)
    return sdpa(q.unsqueeze(2),expand(k),expand(v)).squeeze(2)

def flash(q,k,v,tc):
    import flashinfer
    return torch.stack([flashinfer.single_decode_with_kv_cache(q[i],k[i],v[i],use_tensor_cores=tc)
                        for i in range(len(q))])

@torch.inference_mode()
def main(mode):
    global mma
    torch.manual_seed(123)
    random.seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    if mode == 'other':
        mma = C.CDLL(os.environ['KF_WORK']+'/leet.so').run
        mma.argtypes = [C.c_void_p]*3+[C.c_int]*3+[C.c_void_p]
    for dtype in (torch.float16,torch.bfloat16):
        def rand(*s):
            return torch.randn(s,device='cuda',dtype=dtype)
        if mode == 'other':
            for m,n,k in cases['gemm_MNK']:
                a,b = rand(m,k),rand(k,n)
                methods = [('torch.mm',torch.mm)]
                if dtype == torch.float16 and m%128==n%128==k%16==0:
                    methods.append(('LeetCUDA',leet))
                compare('gemm',[m,n,k],dtype,methods,(a,b),a.float()@b.float(),
                        2*(m*k+k*n+m*n),2*m*n*k)
            for b,l in cases['gqa_batch_context']:
                q,k,v = rand(b,14,64),rand(b,l,2,64),rand(b,l,2,64)
                score = torch.einsum('bhgd,blhd->bhgl',q.float().view(b,2,7,64),k.float())/8
                ref = torch.einsum('bhgl,blhd->bhgd',score.softmax(-1),v.float()).reshape_as(q)
                compare('gqa',[b,l],dtype,[('SDPA+expand',attention),
                        ('FI',partial(flash,tc=False)),('FI-TC',partial(flash,tc=True))],
                        (q,k,v),ref,4*b*64*(14+2*l),4*b*14*l*64)
            continue
        for m,n in cases[mode]:
            x,r,w = rand(m,n),rand(m,n),rand(n)
            z = x.float()+r.float()
            ref = z*torch.rsqrt(z.square().mean(-1,True)+1e-6)*w.float()
            methods = [('FlagGems',original),('eager',eager)]
            if mode == 'tune':
                methods.extend((f'warp{i}',partial(fused,warps=i)) for i in (1,2,4,8))
            else:
                methods.extend([('KF',fused),('KF-round',partial(fused,strict=True)),
                                ('KF-jit',partial(fused,cached=False))])
            compare(mode,[m,n],dtype,methods,(x,r,w),ref,2*(4*m*n+n),5*m*n,True)

if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main(sys.argv[1])
