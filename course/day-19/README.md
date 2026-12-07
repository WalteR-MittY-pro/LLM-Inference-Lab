# Day 19 · 同一负载下对比 TP1、TP2 与双副本

手头有两张 H200 时，应该把一个模型切分到两张卡上做张量并行（TP2），还是在每张卡上各部署一份完整实例（两副本 DP）？本课用同一份请求负载，把单请求延迟、长上下文容量与每卡有效吞吐（Goodput/GPU）分开量化。

**实验起点**：`PROFILE=cloud-h200-multi`，同一容器内两张已分配 H200。优先使用 Qw3n3-32B BF16（先确认单卡能放下权重与基本 KV Cache）。复用 Day 12 的 [负载格式](../../benchmarks/schemas/workload.json)、SLO 阈值与 [统计口径](../../docs/experiment-protocol.md)。

## 动手要求

1. 依次部署三种形态：单卡单副本（TP1）、双卡单实例（TP2）以及两份独立的单卡实例（2 × TP1）。完整记录每组的卡号分配、监听端口、模型 revision、可用 KV 容量与启动命令。
2. 为双副本实例接入轮询路由，记录每条 `request_id → 目标实例` 的映射关系；使用 Day 06/10 的同一请求集与到达顺序进行回放。保留配置、脚本与原始记录供 Day 28 复用。
3. 对齐总卡数（2 卡）重点比较 TP2 与双副本，以单卡 TP1 作为基准参照；汇总 TTFT、TPOT、`goodput/GPU`、总吞吐、GPU-hours 与错误率，并结合 Day 18 测得的 NCCL 通信代价解释差异。

三种配置分别启动服务后，可统一通过仓库回放器采集数据（每次切换目标端点并保留启动命令、卡分配与路由日志；回放器本身不负责拉起 TP 或多副本）：

```bash
make lab DAY=19 ENV=vllm PROFILE=cloud-h200-multi IMPL=reference ARGS="--model Qwen/Qwen3-32B"
```

## 当天验收

- [ ] 交付三种配置的参数记录与逐请求原始结果，其中双副本轮询日志能够证明两个实例均实际处理了请求。
- [ ] 明确给出结论：在当前负载下，“单请求低延迟/大上下文容量”与“每卡有效吞吐”分别由哪种部署方式占优；如加做 72B TP2 容量实验，作为独立小节单列。

延伸阅读：[vLLM 并行与扩展文档](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)
