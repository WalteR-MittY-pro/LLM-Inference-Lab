# Day 16 · 分开测量 Attention 后端、CUDA Graph 与编译优化

更换 Attention 后端（减少显存读写）、开启 CUDA Graph（减少 CPU 发射开销）以及使用 `torch.compile`（图级别算子融合）分别解决不同层面的瓶颈。把三项改动拆成独立对照，才能看清每一项究竟省在了哪里。

**实验起点**：单张 H200，固定 `dtype`、`shape` 和数值输入；沿用 Day 14 的 Profiler 分析方法。

## 动手要求

1. 对比朴素因果 Attention 与 PyTorch SDPA 可用后端，固定掩码并验证数值对齐；通过 Profiler 确认底层实际调度执行的是哪一个 Kernel（如 FlashAttention、Memory-Efficient 或 Math）。
2. 分别做两组独立对照：一是 `eager` 与 `CUDA Graph replay`（固定输入张量地址与形状，单独记录首次 capture 开销）；二是 `eager` 与 `torch.compile`（将首次编译耗时与稳态执行耗时分开记录）。
3. 改变一次输入序列长度，观察是否触发重编译或 CUDA Graph 失效条件；结合分块（tiling）和 online softmax 原理，解释 FlashAttention 如何减少显存（HBM）读写次数。

## 当天验收

- [ ] 交付三组附带数值校验的耗时对照数据，明确区分“首次初始化/编译/录制”与“稳态执行”。
- [ ] 为三种优化手段各总结一条生效条件、一条使用限制及对应实测证据，并说明标准稠密 Attention 的计算量与显存占用如何随序列长度增长。

延伸阅读：[FlashAttention 论文](https://arxiv.org/abs/2205.14135) · [PyTorch SDPA 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
