"""Direct cuBLAS GemmEx. Row-major C is column-major B^T A^T."""
import torch, ctypes as c
from bench import cases,compare

lib = c.CDLL('libcublas.so.12')
gemm = lib.cublasGemmEx
P,I = c.c_void_p,c.c_int
gemm.argtypes = [P,I,I,I,I,I,P,P,I,I,P,I,I,P,P,I,I,I,I]
alpha,beta = c.c_float(1),c.c_float(0)

def direct(a,b):
    m,k = a.shape
    n = b.shape[1]
    assert a.is_contiguous() and b.is_contiguous() and a.dtype==b.dtype and k==b.shape[0]
    t = {torch.float16:2,torch.bfloat16:14}[a.dtype]
    out = a.new_empty(m,n)
    # CUBLAS_COMPUTE_32F = 68, CUBLAS_GEMM_DEFAULT = -1
    code = gemm(torch.cuda.current_blas_handle(),0,0,n,m,k,c.byref(alpha),b.data_ptr(),t,n,
                a.data_ptr(),t,k,c.byref(beta),out.data_ptr(),t,n,68,-1)
    if code: raise RuntimeError(f'cuBLAS status {code}')
    return out

if __name__ == '__main__':
    import random
    random.seed(123)
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for d in (torch.float16,torch.bfloat16):
            for m,n,k in cases['gemm_MNK']:
                a,b = [torch.randn(s,device='cuda',dtype=d) for s in ((m,k),(k,n))]
                compare('GemmEx',[m,n,k],d,[('cuBLAS',direct),('torch.mm',torch.mm)],
                        (a,b),a.float()@b.float(),2*(m*k+k*n+m*n),2*m*n*k)
