"""Regression for FlashInfer v0.1.1. Run against the isolated patched wheel."""
import math
import unittest
import torch
import flashinfer


class SingleDecodeGQA(unittest.TestCase):
    def test_group_seven(self):
        torch.manual_seed(999)
        for layout in ["NHD", "HND"]:
            for dtype in [torch.float16, torch.bfloat16]:
                with self.subTest(layout=layout, dtype=dtype):
                    q = torch.randn(14, 64, device="cuda", dtype=dtype)
                    k, v = torch.randn(2, 2, 1023, 64, device="cuda", dtype=dtype)
                    score = torch.einsum("hgd,hnd->hgn", q.float().view(2, 7, 64), k.float())
                    p = (score / math.sqrt(64)).softmax(dim=-1)
                    ref = torch.einsum("hgn,hnd->hgd", p, v.float()).reshape_as(q)
                    if layout == "NHD":
                        k, v = (x.transpose(0, 1).contiguous() for x in (k, v))
                    out = flashinfer.single_decode_with_kv_cache(
                        q, k, v, kv_layout=layout, use_tensor_cores=True
                    )
                    torch.testing.assert_close(out.float(), ref, atol=0.003, rtol=0.02)
                    with self.assertRaisesRegex(RuntimeError, "group size 7"):
                        flashinfer.single_decode_with_kv_cache(q, k, v, kv_layout=layout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
