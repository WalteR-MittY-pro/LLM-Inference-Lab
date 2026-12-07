# Day 03 导学 · 一行 token ID 如何变成下一个词的打分

如果只把模型当黑盒调用 `model.generate`，无论是缓存错位、位置编码错误还是权重加载有误，最后往往都表现为“生成内容答非所问”，无从下手排查。本课把一次前向计算完整拆开，做到能够按张量逐层比对，快速定位第一个出现偏差的步骤。本课限定在推理模式、等长无 padding 的稠密 Qw3n3 结构。

## 1. 数据流与三个容易混淆的维度

```text
token IDs [B, S] → embedding [B, S, H] → RMSNorm → Q proj → 按 head 做 q_norm → RoPE ─┐
                                                 → K proj → 按 head 做 k_norm → RoPE ─┤ GQA Attention
                                                 → V proj ───────────────────────────┘
       x₁ = x + o_proj(context) → RMSNorm → SiLU(gate_proj) × up_proj → down_proj
       x₂ = x₁ + down → 下一层 → 最终 RMSNorm → LM head → logits [B, S, V]
```

**先分清三个容易混用的宽度**：在固定的 Qw3n3-0.6B 配置中，`hidden_size (H) = 1024`，`Hq = 16`，`Hkv = 8`，但 `head_dim (D) = 128`——注意 `H / Hq = 64 ≠ 128`，因此不能用 `H / Hq` 代替 `head_dim`。
- Q 投影输出宽度为 `16 × 128 = 2048`，拆头后形状为 `[B, 16, S, 128]`；
- K、V 投影输出宽度各为 `8 × 128 = 1024`，拆头后形状为 `[B, 8, S, 128]`；
- 每两个相邻的 Q head 共享同一个 KV head（GQA 分组）；
- Attention 输出的 `context` 拼回 `[B, S, 2048]` 后，再由 `o_proj` 映射回 `[B, S, 1024]`，才能与残差支路 `x` 相加。

## 2. 四个核心组件的作用

- **RMSNorm**：计算公式为 $\text{RMSNorm}(x) = w \cdot \frac{x}{\sqrt{\text{mean}(x^2) + \varepsilon}}$。主干残差支路沿 `hidden` 维归一化；Qw3n3 的特殊之处在于 Q、K 投影拆头之后，还会各自做一次沿每头 `D` 维的 `q_norm` / `k_norm`（V 不做额外归一化）。
- **RoPE（旋转位置编码）**：按 token 的绝对位置对通道两两配对做旋转；Qw3n3 采用前后半维配对（将末维拆成左右两半）。
- **因果注意力（Causal Attention）**：按 $\text{softmax}\left(\frac{QK^\top}{\sqrt{D}} + \text{causal\_mask}\right)V$ 汇总历史信息。掩码屏蔽未来位置，确保第 $i$ 个位置只能看到 $0 \dots i$；一旦泄漏未来信息，推理前缀与训练目标就会失配。
- **SwiGLU MLP**：先通过 `gate_proj` 和 `up_proj` 升维，对 gate 施加 SiLU 激活后与 up 逐元素相乘，最后通过 `down_proj` 降回残差宽度 `H`。

**最小手算例子**：设 `B = 1, S = 2`，且两行注意力打分全为 `0`。加上因果掩码后，第 1 行只能看到位置 0，输出严格等于 $v_1$；第 2 行能看到位置 0 和 1，权重均分，输出为 $(v_1 + v_2)/2$。建议先手算确认，再对照 [model.py](../../src/mini_engine/model.py) 跟踪 `forward → decoder_block → attend`，找到 RoPE 旋转和两次残差相加的位置。本课借用官方模块持有权重，所有前向算子均由自己的代码执行。

## 动手组装一层

[starter/exercise.py](starter/exercise.py) 的文档字符串列出了参数和返回值约定。外层 `forward` 负责把 token ID 查表为隐藏状态 `x`，按当前位置范围算好 `cos` 和 `sin`，然后逐层调用你的 `decoder_block(layer, x, cos, sin, past, attention)`，将新隐藏状态传给下一层，同时把本层返回的 KV 留给下一轮前向。

下面以单测中的 `tiny_model()` 和形状为 `[2, 3]` 的输入为例，核对每一步的张量形状（此时 `B=2, S=3, H=24, Hq=4, Hkv=2, D=8`，MLP 中间宽度 `40`；首次调用 `past=None`，位置为 `0, 1, 2`，`cos/sin` 形状为 `[3, 8]`；记 `cfg = layer.self_attn.config`）：

| 步骤 | 权重来源与连接方式 | 小模型形状核对 |
|---|---|---|
| 1. 输入 RMSNorm | 保留原始 `x` 作为残差支路；将 `x`、`layer.input_layernorm.weight` 和 `cfg.rms_norm_eps` 传入共享的 `rms`。 | `[2, 3, 24]` |
| 2. Q/K/V 投影与拆头 | 用 `layer.self_attn` 的 `q_proj`、`k_proj`、`v_proj` 对归一化结果做投影，再拆成 `[B, S, heads, D]`。若复用 Day 02 的 `project`，需传 `projection.weight.T`（PyTorch 线性层权重存为 `[out, in]`）。 | Q 为 `[2, 3, 4, 8]`（投影宽 32）；K、V 各为 `[2, 3, 2, 8]`（投影宽 16）。 |
| 3. Q/K Norm、RoPE 与 Attention | 用 `q_norm.weight`、`k_norm.weight` 沿末维 `D` 对 Q、K 做 `rms`；把 Q、K、V 的头轴换到序列轴前（`[B, heads, S, D]`）；用 `rotate` 和 `cos/sin` 旋转 Q、K；把旋转后的 Q、K、换轴后的 V 与 `past` 传入 `attention`。 | Q 和 `context` 为 `[2, 4, 3, 8]`；传入与返回的 K、V 为 `[2, 2, 3, 8]`。 |
| 4. 输出投影与第一次残差 | 将 `context` 换回 `[B, S, Hq, D]`，合并后两轴为 `[B, S, Hq×D]`，经过 `self_attn.o_proj`，再加上步骤 1 保留的 `x`，得到 `x1`。 | `[2, 3, 32]` 投影回 `[2, 3, 24]`，与 `x` 相加。 |
| 5. SwiGLU 与第二次残差 | 用 `layer.post_attention_layernorm.weight` 归一化 `x1`；分别送入 `mlp.gate_proj` 与 `mlp.up_proj`，计算 `F.silu(gate) * up`，再经 `mlp.down_proj` 降维后加回 `x1`，与步骤 3 返回的 KV 一并返回。 | `gate` 和 `up` 为 `[2, 3, 40]`，`down` 与最终输出为 `[2, 3, 24]`。 |

共享工具函数 `rms`、`rotate`、`project` 均定义在 [src/mini_engine/model.py](../../src/mini_engine/model.py)。建议先写到步骤 2 并打印核对形状，再接入 Attention 和两次残差。到第二轮前向时（假设历史已有 3 个位置、本轮只输入 1 个 token）：`x` 变为 `[2, 1, 24]`，`cos/sin` 为 `[1, 8]`（对应绝对位置 3），返回的 K、V 为 `[2, 2, 4, 8]`。

## 3. 验证单层与整网数值对齐

先用随机小模型跑通测试，再用固定预训练权重对比首层输出、各层 KV 缓存和最终 logits。[numerical.py](../../benchmarks/numerical.py) 会用同一组权重跑 Hugging Face 官方前向，并通过 forward hook 抓取官方首层的中间结果。

```bash
make test DAY=03
make lab DAY=03 ARGS="--length 6 --repeat 3"
make lab DAY=03 IMPL=reference ARGS="--pretrained --warmup 0 --repeat 1"
```

最后一条命令首次运行会下载约 1.50 GB 权重，FP32 下需要相应内存；默认随机小模型不触发下载。实验报告会记录最大绝对误差、形状、stride、dtype 以及 `atol/rtol`（CPU FP32 对照容差约 `3e-5`，切换 BF16 时需按低精度重新评估容差）。注意：跨后端浮点计算不能要求逐位相等。如果张量形状和广播都正确但数值对不上，优先依次排查：`q_norm/k_norm` 是否遗漏、RoPE 通道配对方式是否正确、GQA 头分组顺序是否一致。

## 4. 工业源码对照

- [Qw3n3-0.6B 模型配置（固定 commit）](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json)
- [Transformers `Qw3n3Attention.forward`、`Qw3n3DecoderLayer.forward` 与 `Qw3n3ForCausalLM.forward`](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3/modeling_qwen3.py)

## 5. 自测与挑战

1. 为什么 Qw3n3-0.6B 层的输入和输出隐藏维都是 `1024`，但 `o_proj` 的输入宽度却是 `2048`？
2. 只替换输入序列中的最后一个 token，预测哪些位置的 logits 会变化、哪些不会变化，并运行测试验证。
3. **挑战**：临时注释掉 `q_norm`，使用相同的随机种子运行对照，记录最早出现偏差的张量与误差幅度，随后恢复并重跑确认恢复对齐。
