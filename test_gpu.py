import unittest,torch
from fused import fused
from upstream import original, eager

class Norm(unittest.TestCase):
    def test_rounding_and_masks(self):
        torch.manual_seed(2026)
        for d in (torch.float16,torch.bfloat16):
            for m,n in [(1,1),(1,896),(29,903),(257,896),(5,2049),(2,4096)]:
                for offset in (0,1,0):
                    with self.subTest(dtype=d,m=m,n=n,offset=offset):
                        def alloc():
                            return torch.randn(m*n+offset,device='cuda',dtype=d)[offset:].view(m,n)
                        x,r,w = alloc(),alloc(),alloc()[0]
                        x[0].zero_()
                        r[0].zero_()
                        expected = eager(x,r,w)
                        for strict in [True,False]:
                            ref = expected if strict else original(x.clone(),r.clone(),w)
                            y,z = fused(x,r,w,strict=strict)
                            torch.testing.assert_close(z,ref[1],rtol=0,atol=0)
                            torch.testing.assert_close(y,ref[0],rtol=.012 if d==torch.bfloat16 else .002,atol=.001)
                            # Fresh storage before the next destructive comparison.
                            x,r = alloc(),alloc()
    def test_guards(self):
        a = torch.ones(8,8,device='cuda',dtype=torch.float16)
        for x,r,w in [(a,a,a[0].clone()),(a.T,a.clone(),a[0].clone()),
                      (a,a.clone(),a[0]),(a,a.clone(),a[0].float())]:
            with self.assertRaises(ValueError):
                fused(x,r,w)
    def test_nondefault_stream(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            x = torch.full((7,896),1.5,dtype=torch.float16,device='cuda')
            for _ in range(2):
                y,z = fused(x.clone(),x.clone(),x[0].clone())
                torch.testing.assert_close(y,x)
                torch.testing.assert_close(z,x+x)

if __name__=='__main__':
    unittest.main(verbosity=2)
