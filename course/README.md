# 28 天 LLM 推理工程课程

每天学习前先打开对应目录的 `README.md`，明确当天要解决的工程问题、动手要求与验收项；Day 01–10 均配有独立的 `lesson.md` 导学文档，包含原理推导、图示、手算示例与源码定位，建议先读导学再动手写代码。Day 01–07 与 Day 10 的 `starter/` 留给学习者实现，`reference/` 和单元测试保持独立；Day 08–09 为固定版本真机源码走读与日志追踪专题；Day 11–28 保留逐日实验要求，各批次进度与待测项见 [课程验收清单](../docs/course-review.md)。

建议每天预留 6–8 小时，覆盖原理阅读、代码实现、真机测量与复盘。推荐先在本地机器跑通逻辑与 CPU 单元测试，再将同一份代码同步到已分配的 GPU 节点运行实验。每次正式实验都应保留代码 commit、环境与模型 revision、硬件拓扑、负载配置、缓存冷热状态、采样次数、原始输出和复现命令，并严格区分 CPU 模拟、单卡 GPU、多卡 GPU 与在线 Agent 四类证据。

## 环境准备

[Day 00 · 环境准备：家庭 RTX 双机与云端 H200](day-00/README.md) 是进入主线前的准备课。只需先在任意一张授权 GPU 上跑通 CUDA 运算和 Day 01 API 冒烟即可开工，家庭 K3s 集群与云端多卡可以边学边准备。各阶段对应环境见 [逐日环境与降级方案](day-00/README.md#environment-map)。

## 第一阶段：模型与推理基础（Day 01–05）

- [Day 01 · 在 GPU 上部署 Qw3n3 并打通流式调用](day-01/README.md)
- [Day 02 · 理解张量的形状、内存布局与 GPU 计时](day-02/README.md)
- [Day 03 · 手写 Decoder-only Transformer 前向计算](day-03/README.md)
- [Day 04 · 让 Attention 复用历史 KV Cache](day-04/README.md)
- [Day 05 · 从提示词到流式输出的完整生成循环](day-05/README.md)

## 第二阶段：推理引擎与基准测试（Day 06–12）

- [Day 06 · 用离散事件模拟器比较批处理策略](day-06/README.md)
- [Day 07 · 实现 KV 块分配、共享与回收](day-07/README.md)
- [Day 08 · 在 Nano-vLLM 中跟踪一轮真实调度](day-08/README.md)
- [Day 09 · 从 vLLM 的 HTTP 入口追到 GPU Forward](day-09/README.md)
- [Day 10 · 用精确 token 序列测量前缀缓存](day-10/README.md)
- [Day 11 · 对照 SGLang 与 vLLM 的前缀缓存管理](day-11/README.md)
- [Day 12 · 建立可复现的推理引擎基准测试](day-12/README.md)

## 第三阶段：GPU 算子与底层优化（Day 13–17）

- [Day 13 · 编写第一个 CUDA Kernel](day-13/README.md)
- [Day 14 · 用时间线定位 Prefill 与 Decode 的性能瓶颈](day-14/README.md)
- [Day 15 · 用 Triton 融合算子并检验真实收益](day-15/README.md)
- [Day 16 · 分开测量 Attention 后端、CUDA Graph 与编译优化](day-16/README.md)
- [Day 17 · 测量量化与投机解码的收益边界](day-17/README.md)

## 第四阶段：多卡并行推理（Day 18–20）

- [Day 18 · 测量两张 H200 之间的 NCCL 通信代价](day-18/README.md)
- [Day 19 · 同一负载下对比 TP1、TP2 与双副本](day-19/README.md)
- [Day 20 · 拆分 Prefill 与 Decode 并观察 KV 传输](day-20/README.md)

## 第五阶段：云原生部署与智能路由（Day 21–27）

- [Day 21 · 把单卡推理服务打包进 GPU 容器](day-21/README.md)
- [Day 22 · 用 Kubernetes 管理两个 CPU 服务副本](day-22/README.md)
- [Day 23 · 让 Kubernetes 把 GPU 调度给推理 Pod](day-23/README.md)
- [Day 24 · 用 Helm、持久化存储与 Gateway 发布模型服务](day-24/README.md)
- [Day 25 · 把排队、SLO 与扩缩容对齐到同一条时间线](day-25/README.md)
- [Day 26 · 在 NVIDIA Dynamo 中追踪双 Worker 的路由决策](day-26/README.md)
- [Day 27 · 跟踪 llm-d 与 Inference Extension 的端点选择](day-27/README.md)

## 第六阶段：综合实验（Day 28）

- [Day 28 · 综合实验：用两个推理副本服务多轮 Agent 会话](day-28/README.md)

## 阶段里程碑与后续复用关系

| 阶段节点 | 可交付成果 |
|---|---|
| Day 05 | 带完整数值与边界测试的最小推理引擎，能独立实现并解释 KV Cache 与流式生成 |
| Day 12 | 工业引擎调用链、批处理与块管理模拟器、可复算的单卡基准测试流程 |
| Day 17 | 手写 CUDA/Triton 算子、数值正确性对照及 GPU Profiler 瓶颈分析 |
| Day 20 | 双卡 NCCL 通信曲线、TP2 与双副本对照、P/D 分离实测或受限诊断证据 |
| Day 25 | 可复建的 GPU 容器、Kubernetes 推理服务、Helm Chart 与多维监控面板 |
| Day 27 | 可验证端点选择逻辑的智能路由后端或最小评分实现 |
| Day 28 | 真实双副本上的 Agent trace 回放、路由策略对照与完整实验报告 |

跨天数据复用主线：Day 06 固定请求格式与到达模式，Day 10 构造精确共享前缀输入，Day 12 确定统一评估口径，Day 19 留下双副本轮询基线；Day 28 在确认家庭与云端两个端点均可达后，使用同一批负载完成路由对照，并与服务端日志逐条核验后得出结论。
