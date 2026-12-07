# Day 14 · 用时间线定位 Prefill 与 Decode 的性能瓶颈

一次生成请求变慢，根因可能是 CPU 提交 Kernel 过慢导致的 GPU 空转、显存带宽被打满，或者矩阵计算达到算力上限。在动手优化之前，必须先通过 Profiler 时间线看清 GPU 在每一毫秒里究竟在做什么。

**实验起点**：单张 H200，复用 Day 05 中能够明确区分 Prefill 与 Decode 阶段的工作负载，固定 batch size、prompt 长度与输出长度。

## 动手要求

1. 使用 PyTorch Profiler 为 Prefill 和 Decode 两个阶段打上区间标签并导出 trace 文件；分别列出 CUDA 耗时排名前五的算子，区分累计耗时、单次平均耗时和调用次数。
2. 使用 Nsight Systems 对齐 CPU 侧提交与 GPU 侧执行时间线，在具体时间区间内标出一处 GPU 空闲间隙（bubble）；若当前环境允许读取硬件性能计数器，再用 Nsight Compute 深入分析其中一个关键 Kernel。
3. 按 `FLOPs / 访存字节数` 估算目标算子的算术强度，结合 trace 提出一个明确的瓶颈假设，并**只改变一个条件**重测验证（如硬件计数器受限，保留已有时间线并记录权限限制）。

## 当天验收

- [ ] 提交可直接打开的 trace 文件、Prefill/Decode 两阶段的热点算子表、关键时间区间标注以及对应运行命令。
- [ ] 用改动前后的实测数据说明瓶颈假设是否成立，并在报告中分别标出理论带宽、实测有效带宽与 GPU 活跃率。

延伸阅读：[PyTorch Profiler 教程](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) · [Nsight Systems 文档](https://docs.nvidia.com/nsight-systems/)
