"""Instance-local Qwen2 adapter for Transformers 4.49.0, batch-first inference."""
import os, sys, json, time, types, runpy
from pathlib import Path
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from upstream import original
from fused import fused

def install(model, mode):
    if transformers.__version__ != '4.49.0' or model.config.model_type != 'qwen2':
        raise ValueError('adapter tested for Qwen2 on transformers==4.49.0')
    if mode not in ('stock','FlagGems','KF','KF-round'):
        raise ValueError(mode)

    def forward(layer, hidden_states, **kw):
        if layer.training or torch.is_grad_enabled():
            raise RuntimeError('inference only')
        att, weights = layer.self_attn(hidden_states=layer.input_layernorm(hidden_states), **kw)
        norm = layer.post_attention_layernorm
        # Preserve input embeddings and any references in output_hidden_states.
        r = hidden_states.clone()
        if mode == 'FlagGems':
            y, r = original(att,r,norm.weight,norm.variance_epsilon)
        else:
            y, r = fused(att,r,norm.weight,norm.variance_epsilon,strict=mode=='KF-round')
        result = (r + layer.mlp(y),)
        return result+(weights,) if kw.get('output_attentions') else result

    for layer in model.model.layers:
        if not hasattr(layer,'_kf_original'):
            layer._kf_original = layer.forward
        layer.forward = layer._kf_original if mode=='stock' else types.MethodType(forward,layer)

def load():
    folder = os.environ['KF_WORK']+'/qwen'
    tok = AutoTokenizer.from_pretrained(folder,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,
        torch_dtype=torch.float16,attn_implementation='sdpa').eval().cuda()
    return model,tok

def prompt(tok,length):
    s = 'Explain why GPU memory access patterns affect matrix multiplication. '
    return tok(s*length,return_tensors='pt').input_ids[:,:length].contiguous().cuda()

def generate(m,p,count,teacher=None):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, pre, end = [torch.cuda.Event(True) for _ in range(3)]
    tokens, scores = [],[]
    cache = None
    t0 = time.perf_counter()
    start.record()
    for i in range(count):
        out = m(p, past_key_values=cache, use_cache=True,logits_to_keep=1)
        if not i:
            pre.record()
        cache = out.past_key_values
        token = out.logits[:,-1].argmax(-1,keepdim=True)
        tokens.append(token)
        if teacher is not None:
            scores.append(out.logits[:,-1].float())
        p = token if teacher is None else teacher[:,i:i+1]
        if not i:
            torch.cuda.synchronize()
            t1 = time.perf_counter()
    end.record()
    end.synchronize()
    t2 = time.perf_counter()
    stats = dict(prefill_ms=start.elapsed_time(pre),decode_ms=(t2-t1)*1000,
                 ttft_ms=(t1-t0)*1000,tpot_ms=(t2-t1)*1000/(count-1),
                 tokens_s=count/(t2-t0),peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    return stats,torch.cat(tokens,1),torch.cat(scores).cpu() if scores else None

modes = ['stock','FlagGems','KF','KF-round']
def log(**item):
    print(json.dumps(item,ensure_ascii=False),flush=True)

def evaluate(m,tok):
    for length,n in json.loads(Path('cases.json').read_text())['model_prompt_new']:
        p = prompt(tok,length)
        for mode in modes:
            install(m,mode)
            generate(m,p,4)
        for repeat in range(8):
            # Counterbalance order and retain every sample.
            for mode in modes[repeat%4:]+modes[:repeat%4]:
                install(m,mode)
                stats,ids,_ = generate(m,p,n)
                log(length=length,mode=mode,repeat=repeat,**stats,ids=ids.tolist()[0])
        install(m,'stock')
        _,base,_ = generate(m,p,n)
        for mode in modes:
            install(m,mode)
            _,ids,logits = generate(m,p,n,base)
            if mode=='stock':
                ref = logits
            delta = logits-ref
            log(length=length,mode=mode,teacher_max=delta.abs().max().item(),
                teacher_rms=delta.square().mean().sqrt().item(),
                teacher_top1=(ids==base).float().mean().item())

def serve(m,tok):
    from fastapi.testclient import TestClient
    ns = runpy.run_path(os.environ['KF_WORK']+'/serve_transformers.py')
    p = prompt(tok,64).tolist()[0]
    for mode in ['stock','KF-round']:
        install(m,mode)
        with TestClient(ns['app_for'](m,tok)) as client:
            resp = client.post('/v1/completions',json=dict(model='qwen-local',prompt=p,max_tokens=12))
            resp.raise_for_status()
            events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith('data: {')]
            ids = [i for ev in events for c in ev['choices'] for i in c['token_ids']]
            assert len(ids)==12 and '[DONE]' in resp.text
            log(mode=mode,events=events,ids=ids)

def trace(m,tok):
    p = prompt(tok,128)
    for mode in modes:
        install(m,mode)
        generate(m,p,3)
    torch.cuda.cudart().cudaProfilerStart()
    for mode in modes:
        install(m,mode)
        with torch.cuda.nvtx.range(mode):
            generate(m,p,2)
    torch.cuda.cudart().cudaProfilerStop()

if __name__ == '__main__':
    with torch.inference_mode():
        {'eval':evaluate,'serve':serve,'trace':trace}[sys.argv[1]](*load())
