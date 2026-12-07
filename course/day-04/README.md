# Day 04 · 让 Attention 复用历史 KV Cache

**[先读本课的原理、图示、走读与自测](lesson.md)** · [实验记录协议](../../docs/experiment-protocol.md)

生成第 101 个 token 时，前 100 个 token 的 K 和 V 早已算过。如果每步都把整段序列重新跑一遍前向，大量计算都是重复的。本课的目标是实现带 KV Cache 的因果注意力，省去历史位置的重复投影与层计算，并证明复用缓存后的输出与整段重算保持一致。

**实验起点**：复用 Day 03 实现的 `decoder_block` 和相同输入，在单张 GPU 上固定 `dtype`、`batch` 和输入序列。

## 动手要求

1. 保留整段重算作为对照基线，另写支持 Prefill、分块 Prefill 与单步 Decode 的带缓存注意力路径：沿序列轴追加新 K/V，按绝对位置施加因果掩码。标明 MHA、GQA、MQA 各自的 KV head 数量。
2. 对同一段固定序列，逐位置比较带缓存路径与整段重算路径的 logits。依次测试 `128`、`512`、`1024`、`2048` 四种上下文长度，分别记录 Prefill 耗时与后续单步 Decode 耗时。
3. 使用公式 `2 × 层数 × KV heads × head_dim × 序列长度 × batch × 每元素字节数` 估算理论 KV 缓存大小，再记录实测峰值显存，解释两者差距的来源（模型权重、临时工作区、拼接复制与统计口径）。

## 当天验收

- [ ] 交付 `attend` 缓存实现与逐位置数值对照测试，给出测试精度和容差；验证两个并发交错的请求不会互相污染缓存。
- [ ] 提供四种上下文长度下的原始 GPU 耗时与显存数据表，说明 KV Cache 省掉了哪部分计算、每步 Decode 仍然必须读取哪些数据。

延伸阅读：[Qw3n3-4B 模型配置](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json)
