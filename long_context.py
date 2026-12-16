"""Isolated Qwen2 SDPA dispatch, only unmasked B=1 GQA7 decode."""
from model import torch,types,load,generate,prompt,install,log
import flashinfer
from transformers.models.qwen2 import modeling_qwen2 as qwen

def route(m,enabled):
    state = [0]
    default = qwen.ALL_ATTENTION_FUNCTIONS['sdpa']
    def attention(module,q,k,v,mask,**kw):
        if (not module.training and q.shape==(1,14,1,64) and k.shape[1]==2
            and k.shape==v.shape and k.shape[2]>=1024 and mask is None
            and not kw.get('sliding_window') and not kw.get('dropout')
            and q.is_cuda and q.dtype==torch.float16):
            state[0] += 1
            y = flashinfer.single_decode_with_kv_cache(
                q[0,:,0].contiguous(),k[0].contiguous(),v[0].contiguous(),
                kv_layout='HND',use_tensor_cores=True,sm_scale=kw['scaling'])
            return y[None,None], None
        return default(module,q,k,v,mask,**kw)
    # Copy the pinned forward's globals so this affects only these attention instances.
    for layer in m.model.layers:
        a = layer.self_attn
        if not hasattr(a,'_stock'):
            a._stock = a.forward
        f = a._stock.__func__
        env = dict(f.__globals__,ALL_ATTENTION_FUNCTIONS={'sdpa':attention})
        local = types.FunctionType(f.__code__,env,f.__name__,f.__defaults__,f.__closure__)
        local.__kwdefaults__ = f.__kwdefaults__
        a.forward = types.MethodType(local,a) if enabled else a._stock
    return state

if __name__ == '__main__':
    with torch.inference_mode():
        m,t = load()
        p = prompt(t,2048)
        modes = ['stock','FI-TC','KF+FI-TC','KF']
        def setup(mode):
            install(m,'KF' if 'KF' in mode else 'stock')
            return route(m,'FI' in mode)
        for mode in modes:
            state = setup(mode)
            generate(m,p,3)
            assert state[0]==(48 if 'FI' in mode else 0), state
        for repeat in range(8):
            for mode in modes[repeat%4:]+modes[:repeat%4]:
                state = setup(mode)
                stats,ids,_ = generate(m,p,24)
                log(length=2048,mode=mode,repeat=repeat,fi_calls=state[0],**stats,ids=ids[0].tolist())
        setup('stock')
        _,teacher,_ = generate(m,p,24)
        for mode in modes:
            setup(mode)
            _,ids,y = generate(m,p,24,teacher)
            if mode=='stock': ref=y
            log(length=2048,mode=mode,teacher_max=(y-ref).abs().max().item(),
                teacher_rms=(y-ref).square().mean().sqrt().item(),
                teacher_top1=(teacher==ids).float().mean().item())
