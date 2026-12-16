"""Dependency-free aggregation. Output includes failures as first-class results."""
import json,math,random,statistics as st,sys
from pathlib import Path
from collections import defaultdict
from itertools import permutations
from statistics import median as med

A=Path(__file__).resolve().parent
P=json.loads((A/'protocol.json').read_text(encoding='utf8'))
MODES=('stock','KF','FI','both')
def read(name):
    return [json.loads(s) for s in (A/(name+'.jsonl')).read_text(encoding='utf8').splitlines()]

def quality(data):
    n=sum(r['n'] for r in data)
    flips=[x for r in data for x in r['flips']]
    out=dict(prompts=len(data),positions=n,flips=len(flips),top1=1-len(flips)/n,
             max_abs=max(r['max_abs'] for r in data),
             rms=math.sqrt(sum(r['rms']**2*r['n'] for r in data)/n),
             kl=sum(r['kl']*r['n'] for r in data)/n,
             stable_flips=sum(x['margin']>=P['model']['stable_margin'] for x in flips),
             identical_free=sum(r['equal'] for r in data) if 'equal' in data[0] else None)
    t=P['model']
    out['passed']=(out['top1']>=t['min_top1'] and out['max_abs']<=t['max_abs']
        and out['rms']<=t['max_rms'] and out['kl']<=t['max_mean_kl'] and not out['stable_flips'])
    return out

def rms(data):
    base=[r for r in data if r['group']=='oracle']
    hold=[r for r in data if r['group']!='oracle']
    assert len(base)==180 and len(hold)==108
    out={}
    for d in P['rel_l2']:
        oracle=[x for x in base if x['dtype']==d and x['method']=='KF']
        table=[]
        for shape in P['rms_shapes']:
            subset=[r for r in hold if r['shape']==shape and r['dtype']==d]
            row={'shape':shape}
            for method in ('FlagGems','KF'):
                g=[r for r in subset if r['method']==method]
                assert len(g)==3
                for k in ['graph_us','wall_us']:
                    row[method+'_'+k]=med(r[k] for r in g)
            table.append(row)
        out[d]=dict(worst_rel=max(r['rel_l2'] for r in oracle),
                    worst_abs=max(r['max_abs'] for r in oracle),
                    correct=sum(r['passed'] for r in oracle),rows=table,
                    **{k:med(1-r['KF_'+k]/r['FlagGems_'+k] for r in table)
                       for k in ('graph_us','wall_us')})
    out['passed']=all(r['passed'] for r in data)
    return out

def boot(values):
    rng=random.Random(P['seed'])
    b=sorted(med(rng.choices(values,k=len(values))) for _ in range(P['ablation']['bootstrap']))
    return dict(median=med(values),lo=b[len(b)//40],hi=b[-len(b)//40-1],
                wins=sum(x>0 for x in values))

def perf(data):
    assert data[0]['config']==P['ablation']
    cold=[r for r in data[1:] if r['block']<0]
    assert len(cold)==P['ablation']['warmup']*4
    groups=defaultdict(dict)
    for x in data[1:]:
        assert len(x['ids'])==24 and x['fi']==(552 if x['mode'] in ('FI','both') else 0)
        if x['block']>=0:
            assert x['mode'] not in groups[x['block']]
            groups[x['block']][x['mode']]=x
    assert set(groups)==set(range(24)) and set(tuple(g) for g in groups.values())==set(permutations(MODES))
    rows=list(groups.values())
    out={'levels':{},'contrasts':{}}
    for mode in MODES:
        metrics={}
        for k in ('prefill_ms','decode_ms','ttft_ms','tpot_ms','tokens_s','peak_MiB'):
            a=[g[mode][k] for g in rows]
            q=st.quantiles(a,n=4,method='inclusive')
            metrics[k]=dict(median=q[1],q25=q[0],q75=q[2],sd=st.stdev(a))
        out['levels'][mode]=metrics
    for a,b in [('stock','KF'),('stock','FI'),('stock','both'),('KF','both'),('FI','both')]:
        out['contrasts'][a+'->'+b]={k:boot([1-g[b][k]/g[a][k] for g in rows])
                                    for k in ('tpot_ms','ttft_ms')}
    # Positive is additional saving beyond additivity on the absolute scale.
    out['interaction_ms']=boot([g['KF']['tpot_ms']+g['FI']['tpot_ms']-g['both']['tpot_ms']
                                -g['stock']['tpot_ms'] for g in rows])
    def passes(pair):
        d=out['contrasts'][pair]
        return (d['tpot_ms']['median']>=P['performance']['min_gain']
                and d['tpot_ms']['lo']>0 and d['ttft_ms']['median']>=-P['performance']['max_regression'])
    out['passed']=all(passes(x) for x in ('stock->KF','stock->both'))
    return out

def layers(data):
    assert len(data)==2001 and data[0]['ids']==data[0]['old_ids']
    out={}
    for mode in ['KF','KF-round','FlagGems','eager-control','fp32-control']:
        group=[r for r in data if r['mode']==mode]
        acts=[r for r in group if 'cross' in r]
        logits=[r for r in group if 'stock_top5' in r]
        assert len(acts)==384 and len(logits)==16
        first=next(([r['step'],r['layer'],k,d['unequal']] for r in acts
                     for k in ['res','in','att','norm','mlp','out']
                     if (d:=r['cross'][k])['unequal']),None)
        out[mode]=dict(first=first,flip_steps=[r['step'] for r in logits if r['stock']!=r['argmax']],
            step13=logits[12]['at_winners'],max_local_rel=max(x['local_fp64']['rel_l2'] for x in acts),
            max_add=max(x['output_add']['max_abs'] for x in acts),
            worst_logit=max(x['max_abs'] for x in logits))
    return out

def analyze():
    q=read('quality')
    assert len(q)==20
    report=dict(layers=layers(read('layers')),rms=rms(read('heldout')),perf=perf(read('perf')))
    report['quality']={label:quality([r for r in q if r['group']==label]) for label in ('original','new')}
    for r in q:
        if r['group']=='long':report['quality']['long_'+r['mode']]=quality([r])
    return report

if __name__=='__main__':
    print(json.dumps(analyze(),indent=2,allow_nan=False,ensure_ascii=False))
