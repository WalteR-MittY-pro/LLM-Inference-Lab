# Day 20 · 拆分 Prefill 与 Decode 并观察 KV 传输

Prefill 是计算密集型阶段，Decode 是访存密集型阶段，混跑在同一张卡上容易互相干扰。将两者拆到两张独立卡上（1P1D）需要把 Prefill 产出的 KV Cache 传给 Decode 卡。本课验证“阶段隔离带来的延迟收益”能否抵消“跨卡传输 KV 的成本”。

**实验起点**：`cloud-h200-multi` 的两张授权 H200，以 Day 19 同模型的“两卡两聚合副本”作为对照基线。实验前先核对平台支持的连接器、IPC 权限与实际传输路径；家庭局域网上的 KV 传输成本单独记录。

## 动手要求

1. 选用固定 release 的 vLLM 或 Dynamo 官方 P/D 分离示例，对齐模型、revision、dtype、KV 布局和 block size，记录实际使用的连接器类型与物理传输路径。
2. 跑通 1P1D 架构下的单条真实流式请求，确保 Prefill Worker 和 Decode Worker 的日志可以关联到同一条请求 ID，观察实际传输的 KV 字节数、传输耗时与最终输出。
3. 使用相同模型、负载和总卡数（2 卡），对比“双聚合副本”与“1P1D”，分别在**长输入/短输出**和**短输入/长输出**两类负载下测量尾延迟（p95/p99）与 Goodput。

## 当天验收

- [ ] 交付两个 Worker 可关联的日志、完整流式响应、双聚合基线与 1P1D 实测对照；估算理论 KV 传输字节数并与实测值比对。
- [ ] 若因连接器、网络或平台权限受阻，保留完整报错信息、已完成的双聚合基线和阻塞原因，并将 P/D 性能对比栏留空；可转而完成单卡 Chunked Prefill / Prefix Cache 对照，或独立记录家庭局域网下的传输成本（注明与真实 P/D 不等价）。

延伸阅读：[vLLM 分离式 Prefill 文档](https://docs.vllm.ai/en/stable/features/disagg_prefill/) · [DistServe 论文](https://arxiv.org/abs/2401.09670)
