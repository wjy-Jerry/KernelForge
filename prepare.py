"""Fetch the two isolated adapters' upstream inputs. No edits to either checkout."""
import hashlib, os, subprocess, urllib.request
from pathlib import Path
work = Path(os.environ["KF_WORK"]).resolve()
work.mkdir(parents=True,exist_ok=True)

def source(repo,rev,path,digest):
    dest = work / Path(path).name
    data = dest.read_bytes() if dest.exists() else urllib.request.urlopen(
        f"https://raw.githubusercontent.com/{repo}/{rev}/{path}",timeout=60).read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Unexpected source hash for {path}')
    dest.write_bytes(data)
    return data.decode()

source('wjy-Jerry/ModelServe','217b0129a08d9e3c02a94ba053e4c7b7ead1155a',
       'scripts/serve_transformers.py','21e904007effae88aefe8892b94c71128bca0812cc3c0afc58cd6deec4a22ab9')
cu = source('xlite-dev/LeetCUDA','a36694c08155fd261ecf8e208f9b874a5eac9d07',
            'kernels/hgemm/mma/basic/hgemm_mma.cu','a53c8d8e92ae5c1f0e4df79098a0c4a6e17c7ab5d8e5e4d94437a5b3c7c23c7d')
# Keep upstream device code unchanged. Replace only Torch bindings for local benchmarking.
head = cu.split('#define STRINGFY')[0]
(work/'local.cu').write_text('// Local binding for GPL-3.0 LeetCUDA hgemm_mma.cu\n'+
    '\n'.join(s for s in head.splitlines() if not s.startswith('#include <torch/')) + """
extern "C" int run(half* a, half* b, half* c, int m, int n, int k, cudaStream_t stream) {
  if (m%128 || n%128 || k%16) return -1;
  hgemm_mma_m16n8k16_mma2x4_warp4x4_kernel<16,8,16,2,4,4,4,8,8>
    <<<dim3(n/128,m/128),256,0,stream>>>(a,b,c,m,n,k);
  return cudaGetLastError();
}
""")
subprocess.run(['nvcc','-include','stdint.h','--cudadevrt=none','--cudart=shared','-ccbin=g++-12','-arch=sm_89','-O3','--shared','-Xcompiler=-fPIC','-Xptxas=-v',
                'local.cu','-o','leet.so'],cwd=work,check=True)
