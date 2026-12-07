# Day 18 · 测量两张 H200 之间的 NCCL 通信代价

即便两张 GPU 位于同一台物理机内部，它们之间的互连链路（NVLink、PCIe 同根或跨 NUMA）也会直接决定通信速度。在引入张量并行之前，先把双卡间不同消息大小下的传输延迟与带宽测清楚，才能准确解释多卡扩展效率。

**实验起点**：在云平台明确为同一容器分配至少两张 H200 后，先运行 [Day 00 NCCL 冒烟](../day-00/README.md)，再做消息大小扫描。跨容器通信仅在平台明确支持且授权后作为独立实验。

## 动手要求

1. 记录两张卡的物理/逻辑 ID、`nvidia-smi topo -m` 拓扑输出以及 rank 映射关系；画出实际硬件连接图，并说明 DP、TP、PP、EP 四种并行方式各自在计算图的哪个位置交换数据。
2. 使用 `torch.distributed` 编写两个 rank 的 `AllReduce` 程序：给每个 rank 赋予不同的已知向量，验证通信完成后两张卡上的求和结果均与理论值一致。
3. 使用固定版本的 `nccl-tests` 扫描不同消息大小，保存延迟、`algbw` 和 `busbw` 数据，并确认 NCCL 实际选用的传输方式（如 NVLink/SHM/NET）。若有第三张卡，逐对测试双卡链路，不直接扩到 TP3。

## 当天验收

- [ ] 交付双卡拓扑图、各 rank 运行日志、AllReduce 正确性断言结果以及真实双卡通信带宽曲线。
- [ ] 挑选一个“小消息”和一个“大消息”样本，分别解释延迟主导区间与带宽主导区间的表现；若当前只有单卡权限，保留诊断信息并将双卡实测标为待做。

延伸阅读：[NCCL 集合通信指南](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) · [nccl-tests 仓库](https://github.com/NVIDIA/nccl-tests)
