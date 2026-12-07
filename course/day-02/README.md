# Day 02 · 理解张量的形状、内存布局与 GPU 计时

**[先读本课的原理、图示、走读与自测](lesson.md)** · [实验记录协议](../../docs/experiment-protocol.md)

Transformer 模型里的线性层本质上都是矩阵乘法。但同样的数值换一种内存布局，就可能触发隐式内存复制；如果在 GPU 上把计时位置放错，测出来的甚至可能只是 CPU 下发指令的时间，而不是 GPU 真正算完的时间。本课把这两个基础问题拆开验证。

**实验起点**：沿用 Day 01 的 GPU 配额，使用独立的 `cpu` 或 `pytorch` 依赖锁。固定随机种子，用 CPU 计算结果作为数值基准，在单张 GPU 上测量耗时。

## 动手要求

1. 构造形状为 `[B, S, H]` 的输入和 `[H, 4H]` 的权重，先手算一个小规模例子，再用 `matmul` 验证输出形状和数值；打印 `transpose` 前后的 `shape`、`stride` 和 `is_contiguous()`。
2. 对转置后的张量依次尝试 `view`、`reshape` 和 `contiguous`，结合 `data_ptr()` 记录哪些操作共享底层存储、哪一步真正发生了内存复制；对比单 token（GEMV 风格）与批量 token（GEMM 风格）的投影耗时。
3. 在硬件支持的 FP32、FP16、BF16 精度下，先预热再重复运行投影计算。GPU 计时必须使用 CUDA Event 并等待结束事件同步，CPU 计时使用单调时钟。

## 当天验收

- [ ] 提交张量练习程序和一张实测结果表（包含形状、精度、设备、最大误差和中位耗时），并为至少一种低精度给出合理的容差说明。
- [ ] 用一个实测例子说明 `stride` 的含义，以及为什么在 GPU 上省略同步会得到偏小且失真的耗时。

延伸阅读：[PyTorch 张量视图文档](https://docs.pytorch.org/docs/stable/tensor_view.html)
