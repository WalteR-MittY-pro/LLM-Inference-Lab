import torch
from torch.nn import functional as F

def attend(q, k, v, past=None):
    """q/k 已经旋转；沿序列轴追加历史，按绝对位置遮罩，返回 context 和紧凑 KV。"""
    history_len =0 
    if past is not None:
        k_cache,v_cache = past
        history_len = k_cache.size(2)
        k = torch.cat([k_cache,k],dim=-2)
        v = torch.cat([v_cache,v],dim=-2)
    head_num = q.size(1) // k.size(1)
    keys = k.repeat_interleave(head_num,dim=1)
    value = v.repeat_interleave(head_num,dim=1)
    wei = q @ keys.transpose(-2,-1) * q.size(-1) ** (-0.5)
    
    # 难点，这里为了prefill 服务，仍然是通过广播机制，可以得到一个上三角，对于decode，本身q输入就是一行，所以得到的就是全false，不影响计算
    # 所以针对prefill，当有多条序列则不是decode，进行masked的掩码处理，否则不处理
    if q.size(2)>1:
        query_positions = torch.arange(q.size(2),device=q.device) + history_len
        key_positions = torch.arange(k.size(2),device=q.device)
        future_keys = key_positions > query_positions[:,None] 
        wei = wei.masked_fill(future_keys,float("-inf"))
    
    scores = F.softmax(wei,dim=-1)
    out = scores @ value
    return out,(k,v)
    
    raise NotImplementedError("Day 04：实现分组和带历史的因果注意力")
