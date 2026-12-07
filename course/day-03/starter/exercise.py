from mini_engine.model import attend, rms, rotate
import torch.nn.functional as F

def decoder_block(layer, x, cos, sin, past, attention=attend):
    """用已有权重执行一层 Qwen3，返回 (out, (k_all, v_all))。

    B 是 batch 大小，S 是本轮 token 数，P 是历史 token 数。
    H 是隐藏宽度，Hq/Hkv 是 Q/KV 头数，D 是每个头的宽度。

    Args:
        layer: 一层 Qwen3DecoderLayer。两个 RMSNorm 在 input_layernorm 和
            post_attention_layernorm，投影与 Q/K norm 在 self_attn，
            SwiGLU 的三个线性层在 mlp。模型配置在 layer.self_attn.config。
        x: [B, S, H]，第 0 层接收 embedding，后续层接收上一层的输出。
        cos: [S, D]，外层 forward 为本轮绝对位置 P 到 P+S-1 算好的 RoPE 余弦表。
        sin: [S, D]，相同位置的正弦表。两张表都广播到每个 batch 和 head。
        past: 无历史时传 None（P=0），有历史时传本层的 (old_k, old_v)。
            两个张量均为 [B, Hkv, P, D]，old_k 已做 RoPE，old_v 是 V 投影结果。
        attention: 调用 attention(q, k, v, past)，默认使用已有的 attend，
            Day 04 会传入另一实现。q 为 [B, Hq, S, D]，k/v 为 [B, Hkv, S, D]。
            传入的 q/k 已做 RoPE，v 直接来自投影和换轴。
            返回 (context, (k_all, v_all))，context 为 [B, Hq, S, D]。

    Returns:
        out 为 [B, S, H]，含两次残差相加。k_all 和 v_all 各为
        [B, Hkv, P+S, D]，只保留本层的 KV 头，供下一轮前向使用。
    """
    cfg = layer.self_attn.config
    x_norm = rms(x, layer.input_layernorm.weight, cfg.rms_norm_eps)
    att = layer.self_attn
    q = att.q_proj(x_norm) 
    k = att.k_proj(x_norm)
    v = att.v_proj(x_norm)

    b,s,_ = x.shape
    d = cfg.head_dim
    
    q = q.reshape(b, s, cfg.num_attention_heads, d)
    k = k.reshape(b, s, cfg.num_key_value_heads, d)
    v = v.reshape(b, s, cfg.num_key_value_heads, d)
    
    q = rms(q, att.q_norm.weight, cfg.rms_norm_eps)
    k = rms(k, att.k_norm.weight, cfg.rms_norm_eps)
    
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    
    '''
    q = torch.tensor([
    [
        [[10, 11], [12, 13]],  # token 0 的两个头
        [[20, 21], [22, 23]],  # token 1 的两个头
        [[30, 31], [32, 33]],  # token 2 的两个头
    ]
    ]) # 形状 [1, 3, 2, 2]
    
    q_by_head = torch.tensor([
    [
        [[10, 11], [20, 21], [30, 31]],  # 头 0 的三个 token
        [[12, 13], [22, 23], [32, 33]],  # 头 1 的三个 token
    ]
    ])
    # 形状 [1, 2, 3, 2]
    '''

    ##

    q = rotate(q, cos, sin)
    k = rotate(k, cos, sin)

    context, cache = attention(q, k, v, past)
    
    # context 原本是 [B, Q头数, S, D]
    context = context.transpose(1, 2)                   # [B, S, Q头数, D]
    merged = context.reshape(b, s, cfg.num_attention_heads * d)
    
    attn_out = att.o_proj(merged)  # [2, 3, 24]
    x1 = x + attn_out              # 第一次残差相加
    
    x1_norm = rms(x1, layer.post_attention_layernorm.weight, cfg.rms_norm_eps)
    # x1_norm 是 [2, 3, 24]

    # 就是前馈模块，只是将RELU改为SILU，而且并非线性流程，而是通过silu内包围线性层的映射，让模型可以学到用一组特征来控制另一组特征的贡献，在下方相乘
    mlp = layer.mlp
    gate = F.silu(mlp.gate_proj(x1_norm))  # [2, 3, 40]
    up = mlp.up_proj(x1_norm)             # [2, 3, 40]
    gated = gate * up                     # [2, 3, 40]，对应位置的数相乘
    ffn_out = mlp.down_proj(gated)         # [2, 3, 24]

    out = x1 + ffn_out                    # [2, 3, 24]，第二次残差
    
    # out：隐藏状态，三维向量[2, 5, 1024]，2个数据，每个数据5个token，每个token 1024 个数来表示，
    # 【5，1024】是一个数据的所有token 融入了它从前面可见位置汇总到的信息
    return out, cache
        
    raise NotImplementedError("Day 03：实现一个 Qwen3 decoder block")
