"""Load the pinned FlagGems file without importing its backend registry."""
from pathlib import Path
import ast
import torch
import triton

def load_gems():
    path = Path(__file__).parent / 'third_party/flag_gems/fused_add_rms_norm.py'
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.ImportFrom) and n.module.startswith('flag_gems'))]
    ns = dict(torch_device_fn=torch.cuda, libentry=lambda: lambda fn: fn,
              __name__=__name__)
    exec(compile(tree, str(path), 'exec'), ns)
    return ns['fused_add_rms_norm']

gems = load_gems()

def original(x, r, w, eps=1e-6):
    return gems(x, r, w.shape, w, eps)

def eager(x, r, w, eps=1e-6):
    z = x + r
    a = z.float()
    return w * (a * torch.rsqrt(a.square().mean(-1, True) + eps)).to(x.dtype), z
