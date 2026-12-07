import torch
def sample(logits, temperature=0.0, top_k=0, top_p=1.0, generator=None):
    """输入 [1,V]，返回 [1,1] 的 token ID。
    temperature：温度，控制发散程度，
        = 0：不抽签，直接选最高分（Greedy）。
        < 1（如 0.2）：把高分和低分的差距拉大，好 变成 98%，回答更保守。
        > 1（如 1.5）：把差距拉平，原本 10% 的 热 也有机会被抽到，回答更多样。
    top_k：只留前 k 名，后面的概率全砍成0，top_k 按“个数”切：无论模型此刻有多确定，永远留固定的 k 个词。
    top_p：只留前 k% 名，后面全都不会取到。top_p 按“概率总和”切：模型很确定时自动只留 1~2 个词（稳），模型觉得很多词都合理时自动多留十几个词（活）。
    generator: 随机数种子
    """
    if temperature < 0 or top_k <0 or top_p<=0 or top_p>1:
        raise ValueError("god damn")
    if temperature == 0:
        return logits.argmax(dim=-1,keepdim=True)
    values, indices = (logits.float() / temperature).sort(descending=True)
    if top_k > 0:
        values[...,top_k:]=-torch.inf
    probs = values.softmax(dim=-1)
    if top_p < 1.0:
        probs = probs.masked_fill((probs.cumsum(dim=-1) - probs) >= top_p, 0.0)
    # multinominal 返回[len(probes[0]),nums_samples]维度的矩阵，sample送入的logits是【1，V】，所以返回【1，1】
    picked = torch.multinomial(probs, num_samples=1, generator=generator) 
    # 按行，将每行第picked个元素收集起来作为返回
    return indices.gather(dim=-1, index=picked)


def generate(step, ids, budget, eos_ids, **sampling):
    """step(ids, past) 返回 logits 和新缓存（KV cache）
    ids: 用户输入的 prompt 经过 tokenizer 编码后的 token ID 序列,形状 [1, S]
    budget: 最多允许生成多少个新 token
    eos_ids: 停止符（End-Of-Sequence）的ID集合。模型一旦生成了这里面的任意一个 ID，说明回答说完了
    **sampling: 关键字参数字典,透传给 sample的采样配置，比如 temperature=0.7, top_p=0.9, generator=g。调用方不传时为空字典
    generate(...)
    └─ 每轮调用 step(current, past)
        │  （实际就是 forward(model, current, past)）
        ├─ 1. embed_tokens：把 token ID 查表变成向量 x
        ├─ 2. angles：按位置 [offset .. offset+S) 算 RoPE 的 cos / sin
        ├─ 3. 循环跑完所有层（比如 28 层）：
        │      └─ Day 03: decoder_block(layer, x, cos, sin, past[i])
        │           ├─ RMSNorm + Day 02: project 算出 Q / K / V
        │           ├─ rotate 给 Q / K 加上位置编码
        │           ├─ Day 04: attend(q, k, v, past[i])  ← 在这里拼接并返回本层的新 (k, v)
        │           └─ O 投影 + 残差 + SwiGLU MLP + 残差
        └─ 4. 最终 RMSNorm + lm_head：把隐状态投影成词表打分 logits [1, S, V]
            返回 (logits, 所有层的新 (k, v) 组成的 tuple)
    """
    if ids.size(0) != 1 or budget < 0:
        raise ValueError("generate 仅支持单请求（batch=1）且 budget >= 0")

    past = None          # 历史 KV Cache，第 1 轮还没算过所以是 None
    current = ids        # 第 1 轮喂整段 prompt [1, S]（Prefill）

    for _ in range(budget):
        logits, past = step(current, past)         # 跑一步模型，拿到 logits 和更新后的 KV Cache
        next_id = sample(logits[:, -1], **sampling)  # 只取最后一个位置的分数 [1, V] 采样，得到 [1, 1]
        token = next_id.item()                     # 转成 Python int
        yield token                                # 立刻流式输出（包含 EOS）
        if token in eos_ids:                       # 命中任意一个停止符就结束
            return
        current = next_id                          # 第 2 轮起只喂新生成的 1 个 token [1, 1]（Decode）
