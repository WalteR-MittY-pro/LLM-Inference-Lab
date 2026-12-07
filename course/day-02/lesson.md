# Day 02 导学 · 从张量布局到可靠的 GPU 计时

同样是做线性投影，一次算 128 个 token 通常比逐个提交 128 次快得多，原因在于批量处理能把同一个权重矩阵复用到更多输入行上。要解释这种性能差异，必须先弄清张量在内存里是如何排布的，以及一次矩阵乘法究竟读了多少数据、算了多少次。

## 1. 形状、步长（stride）与内存复制

```text
X[B, S, H] ── 合并前两轴 ──► [M, H]       (M = B × S)
                               × W[H, O]
                            [M, O] ──► Y[B, S, O]

元素逻辑坐标 (i, j, k) 的内存偏移（以元素为单位）：
offset(i, j, k) = 起始偏移 + i × stride₀ + j × stride₁ + k × stride₂
```

一个连续存储的 `[2, 3, 4]` 张量，其 `stride` 为 `[12, 4, 1]`：最后一维加 1 对应地址移动 1 个元素，中间维加 1 移动 4 个元素，最外维加 1 移动 12 个元素。交换最后两轴后，形状变成 `[2, 4, 3]`，`stride` 变成 `[12, 1, 4]`，底层数据并没有搬动。

这三个常见变换的区别在于是否复制内存：
- `view`：只改元数据（视图），要求待合并的轴在内存上是连续可合并的，否则直接报错；
- `reshape`：能共享内存时返回视图，无法通过视图表达时会自动分配新内存并复制；
- `contiguous`：当张量不连续时显式分配新内存并按行优先顺序重排。

判断是否发生复制，最直接的方法是对比操作前后的 `data_ptr()` 和 `stride()`。

## 2. 计算量（FLOPs）与访存量估算

从最小算式看起：`[1, 2] × [[2], [3]] = 8`。推广到内积维度为 `K` 的向量点积：

`y = x₁·w₁ + x₂·w₂ + ... + xₖ·wₖ`

其中包含 `K` 次乘法和 `K - 1` 次加法，合计 `2K - 1` 次浮点运算（近似 `2K`）。对于 `[M, K] × [K, N]` 的矩阵乘法，输出共有 `M × N` 个元素，因此总计算量常用口径为：

- **计算量**：约 `2 × M × K × N` FLOPs
- **理想最小访存量**：`b × (M×K + K×N + M×N)` 字节（`b` 为每个元素占用的字节数，如 FP32 为 4，BF16/FP16 为 2）

对比 `M = 1`（单 token decode）和 `M = 128`（批量 prefill）：当 `M = 1` 时，`K×N` 的权重读取量远大于输入输出，每搬一次权重只算一行，极易受显存带宽限制；当 `M` 增大时，同一份权重被复用到更多行，计算访存比随之提升。实际运行中缓存层级、分块（tiling）、重复读入与框架调度都会影响真实流量，因此该公式仅作为实验前的理论预测。

## 3. 动手步骤与固定实验

1. 在 Python 中构造 `torch.arange(24).reshape(2, 3, 4)`，先手算出元素 `[1, 2, 3]` 的偏移量，再对最后两轴做转置，验证同一元素的新坐标和 `data_ptr()`。
2. 在 [starter/exercise.py](starter/exercise.py) 中实现 `project(x, weight)`，沿最后一维 `H` 收缩并保留前两维 `B, S`。分别用手算结果和独立的 `einsum` 验证连续与非连续输入。完成后可对照 [参考实现](reference/exercise.py)。
3. 在仓库根目录运行以下固定实验，通过切换 `--length 1` 和 `--length 128` 观察 GEMV 与 GEMM 风格的耗时差异，并通过 `--layout strided` 验证非连续输入。在 CUDA 节点上先运行 `make setup ENV=pytorch`，再给 `make lab` 加上 `ENV=pytorch DEVICE=cuda`，依次测试 FP32、FP16 和 BF16：

```bash
make test DAY=02
make lab DAY=02 ARGS="--length 1 --dtype float32 --warmup 3 --repeat 20"
make lab DAY=02 ARGS="--length 128 --dtype float32 --warmup 3 --repeat 20"
make lab DAY=02 ARGS="--length 128 --layout strided --dtype float32 --warmup 3 --repeat 20"
```

后两条命令的随机种子、数值和形状完全相同，只有内存布局不同（构造非连续输入所需的复制开销已放在计时区间之外）。对比 `requests.jsonl` 中的 `input_shape`、`stride` 和 `contiguous` 字段即可确认输入状态。

## 4. 为什么 GPU 计时必须同步

`benchmarks/metrics.py` 中的 `timed` 函数在 CPU 上使用单调时钟，在 GPU 上则是在同一 CUDA Stream 中插入开始/结束事件，并显式调用同步等待结束事件完成。CUDA Kernel 启动是异步的：如果只用 `time.perf_counter()` 包住 Python 函数调用而不做同步，测出来的往往只是 CPU 把指令塞进队列的提交耗时，数值会接近于零。

本实验的输入张量事先放在目标设备上，因此 GPU Event 测得的时间不包含主机到设备的数据拷贝。结果汇报应包含 `max_abs_error`、`dtype`、设备型号、`shape` 以及多次重复的分布；低精度（FP16/BF16）的数值误差统一以同输入的 FP32 结果为基准。

## 5. 工业源码对照

查看 [PyTorch v2.8.0 `Linear.forward`](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/nn/modules/linear.py)，追踪它如何调用 `F.linear`，重点确认权重在 PyTorch 中按 `[O, H]` 存储，而本课练习接收的权重形状是 `[H, O]`——两者之间相差一次转置。Day 03 实现 `q_proj`、`k_proj`、`v_proj` 时会直接沿用这一规则。

## 6. 故障定位、自测与挑战

- **排查思路**：如果转置后调用 `view` 报错，先打印 `stride` 找出不连续的轴，再判断哪种 `reshape` 会触发复制；如果 GPU 计时异常偏小，检查是否做了预热、是否真正等待了结束事件。
- **挑战**：构造两个元素总数相同但内存布局不同的张量，给出发生内存复制的明确证据（如 `data_ptr` 变化），并将“复制耗时”与“矩阵乘法耗时”分开测量。
