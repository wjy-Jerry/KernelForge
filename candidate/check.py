"""Run before/after applying the local backport in an isolated FlashInfer copy."""
import torch,flashinfer as fi,sys
torch.manual_seed(42)
for h in (14,16):
    for dtype in (torch.float16,torch.bfloat16):
        q,k,v = [torch.randn(shape,dtype=dtype,device='cuda') for shape in
                 ((h,64),(1023,2,64),(1023,2,64))]
        ref = fi.single_prefill_with_kv_cache(q[None],k,v)[0]
        for tc in (True,False):
            failure = (h==14 and (not tc or sys.argv[1]=='before'))
            try:
                out = fi.single_decode_with_kv_cache(q,k,v,use_tensor_cores=tc)
            except RuntimeError as exc:
                print(h,dtype,tc,exc)
                if not failure or 'group size 7' not in str(exc): raise
            else:
                assert not failure
                print(h,dtype,tc,(ref-out).abs().max().item())
                torch.testing.assert_close(ref,out,rtol=0.02,atol=0.004)
