"""Frozen Qwen checks. Run in an isolated process with the local backport."""
import sys, json, random, itertools, hashlib
from pathlib import Path
import torch
from model import generate,load,prompt,install,log
from long_context import route

P=json.loads(Path(__file__).with_name('protocol.json').read_text())
M=('stock','KF','FI','both')

def setup(m,mode):
    install(m,'KF' if mode in ('KF','both') else 'stock')
    return route(m,mode in ('FI','both'))

def compare(z,y):
    # Teacher-forced full-vocabulary KL, stock as reference.
    a=z.double()
    b=y.double()
    kl=(a.softmax(-1)*(a.log_softmax(-1)-b.log_softmax(-1))).sum(-1)
    top=a.topk(2).values
    gap=top[:,0]-top[:,1]
    flips=a.argmax(1)!=b.argmax(1)
    details=[]
    for j in flips.nonzero().flatten().tolist():
        details.append(dict(step=j+1,margin=gap[j].item(),
            stock_top5=list(zip(a[j].topk(5).indices.tolist(),a[j].topk(5).values.tolist())),
            test_top5=list(zip(b[j].topk(5).indices.tolist(),b[j].topk(5).values.tolist()))))
    return dict(n=len(a),flips=details,max_abs=(a-b).abs().max().item(),
                rms=(a-b).square().mean().sqrt().item(),kl=kl.mean().item())

def quality(m,t):
    qs=list(dict.fromkeys(json.loads(x)['question'] for x in
            Path('results/quality.jsonl').read_text(encoding='utf8').splitlines()))
    n=P['model']['tokens']
    for j,q in enumerate(qs+P['questions']):
        p=t.apply_chat_template([dict(role='user',content=q)],add_generation_prompt=True,
                                return_tensors='pt').cuda()
        setup(m,'stock')
        _,teacher,_=generate(m,p,n)
        def trim(ids):
            v=ids[0].tolist()
            return v[:v.index(t.eos_token_id)+1] if t.eos_token_id in v else v
        base=trim(teacher)
        _,_,ref=generate(m,p,n,teacher)
        setup(m,'KF')
        _,free,_=generate(m,p,n)
        _,_,test=generate(m,p,n,teacher)
        other=trim(free)
        log(group='original' if j<len(qs) else 'new',question=q,stock=base,kf=other,
            stock_text=t.decode(base),kf_text=t.decode(other),equal=base==other,
            **compare(ref[:len(base)],test[:len(base)]))
    cfg=P['ablation']
    p=prompt(t,cfg['prompt'])
    n=cfg['tokens']
    setup(m,'stock')
    _,teacher,_=generate(m,p,n)
    for mode in M:
        state=setup(m,mode)
        _,_,scores=generate(m,p,n,teacher)
        if mode=='stock':ref=scores
        log(group='long',mode=mode,fi=state[0],**compare(ref,scores))

def perf(m,t):
    cfg=P['ablation']
    p=prompt(t,cfg['prompt'])
    blocks=list(itertools.permutations(M))
    random.Random(P['seed']).shuffle(blocks)
    assert len(blocks)==cfg['blocks']
    log(config=cfg,sha256=hashlib.sha256(p.cpu().numpy().tobytes()).hexdigest())
    for block,order in enumerate([M]*cfg['warmup']+blocks,start=-cfg['warmup']):
        for position,mode in enumerate(order):
            state=setup(m,mode)
            stats,ids,_=generate(m,p,cfg['tokens'])
            assert state[0]==(552 if mode in ('FI','both') else 0)
            log(block=block,position=position,mode=mode,fi=state[0],ids=ids[0].tolist(),**stats)

if __name__=='__main__':
    torch.manual_seed(P['seed'])
    torch.set_num_threads(1)
    with torch.inference_mode():
        {'quality':quality,'perf':perf}[sys.argv[1]](*load())
