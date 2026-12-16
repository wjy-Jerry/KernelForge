"""KernelForge inference path. Both buffers are consumed, like FlagGems."""
import torch
import triton
import triton.language as tl

@triton.jit
def kf_residual_norm(X, R, W, EPS: tl.constexpr, N: tl.constexpr,
                     TILE: tl.constexpr, ROUND: tl.constexpr):
    lane = tl.arange(0, TILE)
    offset = tl.program_id(0) * N + lane
    valid = lane < N
    a = tl.load(X + offset, valid, 0.).to(tl.float32)
    b = tl.load(R + offset, valid, 0.).to(tl.float32)
    scale = tl.load(W + lane, valid, 0.).to(tl.float32)
    z = a + b
    tl.store(R + offset, z, valid)
    if ROUND:
        z = z.to(X.dtype.element_ty).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(z * z, 0) * (1.0 / N) + EPS)
    u = z * inv
    if ROUND:
        u = u.to(X.dtype.element_ty).to(tl.float32)
    tl.store(X + offset, u * scale, valid)

_cache = {}

def fused(x, r, w, eps=1e-6, strict=False, warps=None, cached=True):
    """Inference only. Caller must own both inputs. No autograd or aliasing."""
    n = x.shape[-1]
    if not (x.is_cuda and x.device == r.device == w.device and x.shape == r.shape
            and w.shape == (n,) and x.dtype == r.dtype == w.dtype
            and x.dtype in (torch.float16,torch.bfloat16)
            and x.is_contiguous() and r.is_contiguous() and w.is_contiguous()
            and 0 < n <= 4096 and 0 < x.numel() < 2**31 and eps > 0):
        raise ValueError("expected contiguous CUDA half/bfloat16, equal shape and vector weight")
    if torch.is_grad_enabled() and (x.requires_grad or r.requires_grad or w.requires_grad):
        raise RuntimeError("inference only")
    if torch._C._overlaps(x,r) or torch._C._overlaps(x,w) or torch._C._overlaps(r,w):
        raise ValueError("shared storage")
    m = x.numel() // n
    warps = warps or (4 if m < 256 else 2)
    # Triton 2.1 specializes pointers for 16-byte alignment. Never reuse that
    # binary for a slice with a weaker guarantee. Launch on the current stream.
    aligned = (x.data_ptr() | r.data_ptr() | w.data_ptr()) % 16 == 0
    key = (x.device, x.dtype, m, n, eps, strict, warps)
    with torch.cuda.device(x.device):
        runner = _cache.get(key) if cached and aligned else None
        if runner is None:
            binary = kf_residual_norm[(m,)](x,r,w,eps,n,triton.next_power_of_2(n),
                                            strict,num_warps=warps)
            if cached and aligned:
                if len(_cache) >= 128:
                    _cache.clear()
                _cache[key] = binary[(m,1,1)]
        else:
            runner(x,r,w)
    return x,r
