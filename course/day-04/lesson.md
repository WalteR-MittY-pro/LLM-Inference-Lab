# Day 04 导学 · 给新 token 接上自己的历史 KV

如果生成第 101 个 token 时仍把前 100 个 token 全部重新送进网络，前面所有层的线性投影、归一化、RoPE 和 MLP 都会被重复计算一遍。KV Cache 的做法是：在每一层保存历史 token **已经完成 RoPE 旋转的 K** 和**原始 V**；下一轮只需计算新 token 的 Q、K、V，拼到历史后面再做注意力计算。缓存只按 KV heads 存储，不保存展开后的冗余副本。

## 1. 拼接方式与绝对位置掩码

```text
单个请求、单个 Transformer 层的缓存拼接：
历史 K/V [B, Hkv, 3, D]  +  新 K/V [B, Hkv, 2, D]  ──►  总 K/V [B, Hkv, 5, D]

                                     key 绝对位置：  0   1   2   3   4
新 query（绝对位置 3）可见性：                        ✓   ✓   ✓   ✓   ×
新 query（绝对位置 4）可见性：                        ✓   ✓   ✓   ✓   ✓
```

设历史长度为 $P$，本轮新输入长度为 $T$，则注意力打分矩阵形状为 `[B, Hq, T, P + T]`。这里有四个容易写错的细节：
1. **掩码必须按绝对位置对齐**：本轮第 $i$ 行 query（$0 \le i < T$）的绝对位置是 $P + i$，它只能看到绝对位置 $j \le P + i$ 的 key。如果直接对 $T \times (P + T)$ 矩阵的左上角套普通上三角掩码，会导致历史位置被错误屏蔽。
2. **位置编码从 $P$ 开始递增**：外层 `forward` 生成的 `cos/sin` 对应位置 $[P, P + T)$。历史 K 在写入缓存前已经旋转过，拼接后绝对不能再旋转一次。
3. **GQA 只在算打分时展开**：计算 `q @ k^T` 和 `probs @ v` 时，按 `Hq // Hkv` 把 K、V 临时展开匹配 Q 的头数；但函数返回并写入缓存的必须是未展开的紧凑 `(k, v)`（形状 `[B, Hkv, P + T, D]`），否则缓存显存会随 `Hq` 膨胀。
4. **Softmax 精度**：在 FP16/BF16 模式下，建议将打分转为 `float32` 做 `softmax` 后再转回 `q.dtype`，避免长上下文下的数值下溢或误差放大。

## 2. 理论显存估算与实测口径差异

KV Cache 净张量大小的计算公式为：

$$\text{KV bytes} = 2 \times \text{层数} \times B \times H_{kv} \times S \times D \times \text{每元素字节数}$$

以 Qw3n3-0.6B（28 层、8 个 KV heads、$D = 128$、BF16 即每元素 2 字节、$B = 1$）为例：
- 每个 token 的 KV 缓存：$2 \times 28 \times 1 \times 8 \times 1 \times 128 \times 2 = 114,688$ 字节（112 KiB）；
- 序列长度 $S = 1024$ 时，KV 缓存正好是 112 MiB。

做显存对照前先写下理论预测值。实际用 PyTorch 测得的峰值显存通常会高于理论 KV 大小，原因包括：模型权重常驻显存、中间激活值与临时工作区占用，以及本教学实现每步调用 `torch.cat` 都会为拼接结果分配新张量并复制历史（工业引擎会用 PagedAttention 预分配固定大小的块来避免整段拷贝）。另外要明确：KV Cache 省掉了历史 token 的投影和 MLP 重算，但在每一步 Decode 时，新的 query 仍然要把全部 $S$ 个历史 K 和 V 从显存读出来做点积和加权求和——这就是 Decode 阶段容易受显存带宽限制的直接原因。

## 3. 从 Day 03 扩展的动手步骤

1. 在 [starter/exercise.py](starter/exercise.py) 中实现 `attend(q, k, v, past=None)`。输入和输出的 KV 缓存归调用方持有，不在函数内部保存全局状态；切换请求时只需传入对应的 `past`。单测会先隔离测试 `attend`，完整实验则会把它挂进你 Day 03 的 `decoder_block`。
2. 测试用例会把长度 6 的输入按 `[3, 2, 1]` 分成三段送入，分别核对全部 6 个位置的 logits 和每一层的缓存张量；同时用请求 A、B 交错执行，验证状态完全隔离且不原地修改旧缓存。建议先在纸上画出第二段（长度 2、历史 3）的 $2 \times 5$ 可见矩阵，再跑测试。
3. 使用相同模型、输入序列和 dtype，对比“Prefill 后增量 Decode 1 个 token”与“把整段 + 1 个 token 全部重算”的耗时。每次实验只改变 `--length`，保持预热次数、重复次数与初始状态一致：

```bash
make test DAY=04
for n in 128 512 1024 2048; do
  make lab DAY=04 ENV=pytorch DEVICE=cuda ARGS="--length $n --dtype bfloat16 --warmup 2 --repeat 5"
done
```

本地无 GPU 时，可直接运行默认的 CPU 冒烟（不传 `ENV=pytorch DEVICE=cuda`）。上述长度扫描默认使用随机小模型；如需用固定预训练权重做文本对照，可加上 `--pretrained --prompt '...'` 并记录实际 token 数。输出的 `requests.jsonl` 会同时记录 `prefill_ms`、`elapsed_ms`（单步增量 Decode）、`recompute_ms`（整段重算）、`kv_tensor_bytes`（实测缓存字节数）和 `predicted_kv_bytes`（公式预测值）；CUDA 模式下还会记录各阶段相对开始时的额外显存峰值。若实测字节数与预测不符，先核对 `dtype`、层数、KV heads 数以及是否误存了展开后的头。

## 4. 工业源码对照

- [Transformers `DynamicCache` 与逐层 `update`](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/cache_utils.py)
- [Transformers `Qw3n3Attention` 更新缓存的调用位置](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3/modeling_qwen3.py)

## 5. 自测与挑战

1. 如果只测单步 Decode（`T = 1`），哪些未来信息泄漏（因果掩码错误）会被漏测？
2. 当请求 B 生成完毕并释放其缓存时，请求 A 的哪组张量必须保持完全不变？
3. **挑战**：在 `[3, 2, 1]` 分块测试中，把第二段（长度 2）的最后一个 token 换成另一个 ID，从矩阵乘法和掩码的角度逐行证明第二段第一个位置的输出为什么不会变化。
