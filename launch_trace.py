"""Only for profiling, never installed during benchmark timing."""
import torch, ctypes as c, json
from triton.compiler.compiler import CompiledKernel
from model import load,trace
from upstream import original
from fused import fused

driver = c.CDLL("libcuda.so.1")
def enter(*args):
    block, kernel = args[3]*32, args[9]
    name = kernel.metadata['name']
    active = c.c_int()
    status = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        c.byref(active), c.c_void_p(kernel.cu_function), block, c.c_size_t(kernel.shared))
    if status: raise RuntimeError(status)
    info = dict(kernel=name, grid=args[0], threads=block, regs=kernel.n_regs,
                spills=kernel.n_spills, shared=kernel.shared, active_limit=active.value,
                warp_occupancy_ceiling=active.value*block/1536)
    print(json.dumps(info),flush=True)
    torch.cuda.nvtx.range_push('binary/'+name)

def leave(*args):
    torch.cuda.nvtx.range_pop()

if __name__ == '__main__':
    with torch.inference_mode():
        m,t = load()
        CompiledKernel.launch_enter_hook = enter
        CompiledKernel.launch_exit_hook = leave
        for rows,n in [(513,2049),(257,896),(31,903)]:
            print(json.dumps(dict(shape=[rows,n])))
            x,r = torch.randn(2,rows,n,device='cuda',dtype=torch.float16).unbind()
            w = torch.ones_like(x[0])
            original(x.clone(),r.clone(),w)
            fused(x.clone(),r.clone(),w)
        trace(m,t)
