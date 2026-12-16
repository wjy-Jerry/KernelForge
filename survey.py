import torch, json, sys, traceback
from upstream import original, eager
from torch.profiler import profile, ProfilerActivity
from transformers import AutoModelForCausalLM
from pathlib import Path

@torch.inference_mode()
def run():
    torch.manual_seed(42)
    for rows in (1, 128, 2048):
        x, r = torch.randn(2,rows,896,device='cuda',dtype=torch.float16).unbind()
        w = torch.ones_like(x[0])
        for fn in (eager, original):
            try:
                fn(x.clone(), r.clone(), w)
                events = []
                for _ in range(60):
                    a,b = torch.cuda.Event(True),torch.cuda.Event(True)
                    xx,rr = x.clone(),r.clone()
                    a.record()
                    fn(xx,rr,w)
                    b.record()
                    events.append((a,b))
                torch.cuda.synchronize()
                print(rows,fn.__name__, sorted(a.elapsed_time(b)*1000 for a,b in events)[30], 'us event incl. host gaps')
            except Exception:
                traceback.print_exc()
                break
    m = AutoModelForCausalLM.from_pretrained(sys.argv[1],torch_dtype=torch.float16,attn_implementation='sdpa').eval().cuda()
    p = torch.arange(128,device='cuda')[None]
    for _ in range(2):
        out = m(p,use_cache=True,num_logits_to_keep=1)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
        m(p[:,:1],past_key_values=out.past_key_values,use_cache=True,num_logits_to_keep=1)
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="self_cuda_time_total",row_limit=22))
    prof.export_chrome_trace("results/survey.json")
if __name__ == '__main__':
    run()
