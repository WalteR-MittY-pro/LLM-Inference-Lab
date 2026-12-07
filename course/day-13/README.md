# Day 13 · 编写第一个 CUDA Kernel

CPU 发起一次 Kernel 启动后，GPU 上成千上万个线程中，具体是哪一个线程负责计算结果数组里的第 `i` 个元素？本课从可以直接手算的小型向量加法写起，逐步过渡到跨 block 的矩阵转置和矩阵乘法，建立起 GPU 线程映射与访存模式的直觉。

**实验起点**：Linux CUDA 开发环境、`nvcc` 编译器和一张授权 GPU。记录设备型号、Compute Capability、CUDA Toolkit 版本和编译参数，并安排 Ada（RTX）与 Hopper（H200）架构对照。

## 动手要求

1. 使用 `grid`、`block`、`thread` 三级索引编写 `vector add` Kernel；测试不能被 block 大小整除的数组长度 `N`，验证越界保护与尾部边界正确性。
2. 编写矩阵转置和朴素矩阵乘法 Kernel，测试非方阵以及无法被 tile 大小整除的维度，与 CPU 或 PyTorch 结果逐项比对。
3. 调整访存方向和 block 形状，测量预热后的 Kernel 耗时。结合线程 ID 到显存地址的映射关系解释合并访存（coalesced memory access），并记录 Ada 与 Hopper 架构在测试中的表现差异。

## 当天验收

- [ ] 交付三个 CUDA Kernel 源码、编译与运行命令以及包含非整除/奇数尺寸的正确性验证记录。
- [ ] 画出单个 warp（32 个线程）访问相邻显存地址的示意图，列出实测耗时，并明确注明测试设备以及耗时是否包含主机与设备间的数据传输。

延伸阅读：[CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
