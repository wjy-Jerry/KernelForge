"""Small greedy chat checks. No accuracy or perplexity inference."""
from model import load, modes, generate, install, log, torch
questions = ['请用两句话解释 GPU 中共享内存有什么用。','What is 17 times 23? Show the arithmetic.',
             'Write one sentence about a lighthouse at dusk.','请写一个 Python 函数判断整数是否是偶数。']
with torch.inference_mode():
    m,t = load()
    for q in questions:
        p = t.apply_chat_template([dict(role='user',content=q)],add_generation_prompt=True,
                                  return_tensors='pt').cuda()
        for mode in modes:
            install(m,mode)
            _,ids,_ = generate(m,p,32)
            ids = ids[0].tolist()
            if t.eos_token_id in ids:
                ids = ids[:ids.index(t.eos_token_id)+1]
            if mode=='stock':
                base = ids
            prefix = next((i for i,(a,b) in enumerate(zip(ids,base)) if a!=b),min(len(base),len(ids)))
            log(mode=mode,question=q,ids=ids,text=t.decode(ids),equal=ids==base,prefix=prefix)
