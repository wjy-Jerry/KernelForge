"""Derive all comparisons from retained samples. No outlier removal."""
import json, csv
from pathlib import Path
from statistics import median
from collections import defaultdict

def rows(name):
    return [json.loads(line) for line in Path('results',name+'.jsonl').read_text().splitlines()]

def group(data,*keys):
    g = defaultdict(list)
    for r in data:
        g[tuple(str(r[k]) for k in keys)].append(r)
    return g

def med(data,*keys):
    return [round(median(r[k] for r in data),5) for k in keys]

def write(name,header,data):
    with open('results/'+name+'.csv','w',newline='') as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(data)

raw = []
for name in ['tune','holdout','repeat','ablate','other','backported','blas']:
    data = rows(name)
    print(name,len(data),'exceptions',sum('error' in r for r in data),
          'failed tolerances',sum(r.get('passed') is False for r in data))
    for r in data:
        raw.append(dict(run=name,**r))
keys = 'run group shape dtype method graph_us wall_us logical_GBs TFLOPs extra_peak_B max_abs rel_l2 residual_max passed error'
write('micro',keys,[[r.get(k,'') for k in keys.split()] for r in raw])
for label,runs in [('validation',['holdout','repeat']),('ablation',['ablate'])]:
    table=[]
    for key,g in group([r for r in raw if r['run'] in runs],'dtype','shape','method').items():
        table.append([*key,*med(g,'graph_us','wall_us'),max(r['rel_l2'] for r in g)])
    write(label,'dtype shape method graph_us wall_us worst_rel_l2',sorted(table))
table=[]
for run in ['model','model2','pooled','long','long2']:
    data = rows(run) if run!='pooled' else rows('model')+rows('model2')
    for key,g in group(data,'length','mode').items():
        t=[r for r in g if 'repeat' in r]
        v=[r for r in g if 'teacher_max' in r]
        assert len(t)==8*len(v) and len(v)>0
        table.append([run,*key,len(t),*med(t,'prefill_ms','decode_ms','ttft_ms','tpot_ms','tokens_s','peak_MiB'),
                      max(r['teacher_max'] for r in v),min(r['teacher_top1'] for r in v)])
write('inference','run length mode n prefill_ms decode_ms ttft_ms tpot_ms tokens_s peak_MiB max_abs_logits min_top1',table)
for row in table:
    if row[0]=='pooled':print(*row)
