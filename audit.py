"""Validate the experiment bundle without importing CUDA or third-party code."""
import csv,json,hashlib,math
from pathlib import Path
def rows(name):
    return list(map(json.loads,Path('results',name+'.jsonl').read_text(encoding='utf-8').splitlines()))
assert hashlib.sha256(Path('third_party/flag_gems/fused_add_rms_norm.py').read_bytes()).hexdigest() == '04a1a2fdb937bfd8d901923288be7cdab1ce6e633d3bc85ed10fb75b5d3d0ffd'
counts = dict(tune=48, holdout=60, repeat=60, ablate=120, other=46, backported=46, blas=16)
for name,count in counts.items():
    data = rows(name)
    assert len(data)==count
    errors = [x for x in data if 'error' in x]
    assert len(errors)==dict(other=24,backported=12).get(name,0)
    for x in data:
        if 'error' in x:
            assert x['method'].startswith('FI') and 'group size 7' in x['error']
            if name=='backported': assert x['method']=='FI'
        else:
            assert x['passed'] and len(x['graph_samples'])==31 and len(x['wall_samples'])==11
            assert all(v>0 and math.isfinite(v) for v in x['graph_samples']+x['wall_samples'])
    print(name,len(data)-len(errors),'validated measurements,',len(errors),'expected unsupported calls')
for name in ('model','model2','long','long2'):
    data=rows(name)
    assert len(data)==(36 if name.startswith('long') else 72)
    for x in data:
        if 'repeat' in x:
            assert len(x['ids'])==24 and x['tokens_s']>0
            if 'FI' in x['mode']: assert x['fi_calls']==552
        else:
            assert math.isfinite(x['teacher_max'])
    print(name,'all records present')
assert len(rows('quality'))==16
assert len(rows('serve'))==2 and all(len(r['ids'])==12 for r in rows('serve'))
with open('results/micro.csv',newline='',encoding='utf-8') as f:
    assert len(list(csv.DictReader(f)))==sum(counts.values())
print('ModelServe, quality and CSV counts OK')
