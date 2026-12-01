# 一行 token ID 怎样变成下一个词的打分

若你只会调用 model.generate，缓存错位或权重加载错误通常都表现成“答非所问”。今天把一次 forward 拆到能找到第一个错误张量为止。只使用推理模式、等长无 padding 的稠密 Qwen3。

~~~text
token IDs [B,S] → embedding [B,S,H] → RMSNorm → Q proj → 按 head 做 q_norm → RoPE ─┐
                                             → K proj → 按 head 做 k_norm → RoPE ─┤ GQA
                                             → V proj ───────────────────────────┘
       x₁ = x + O(context) → RMSNorm → SiLU(gate) × up → down
       x₂ = x₁ + down → 下一层 → 最终 RMSNorm → LM head → logits [B,S,V]
~~~

**先分清三种宽度。** 固定 0.6B 配置 H=1024、16 个 Q heads、8 个 KV heads、D=128，所以 Q 投影为 2048、K/V 各为 1024。不能用 H/16 代替 head_dim。定义 Q[B,16,S,128] 与 K/V[B,8,S,128]，每两个相邻 Q heads 使用同一 KV head。把 contexts 拼回 [B,S,2048] 后 o_proj 才投回 1024 以便相加。

RMSNorm(x)=w·x/√(mean(x²)+ε)。残差支路的归一化沿 hidden 维；Qwen3 在 Q/K 投影后还有沿每个 head 的 D 维归一化，V 沿原投影进入 attention。RoPE 把通道配对旋转，角度取决于绝对位置；本模型将前后半维配对。Attention 每行按 softmax((QKᵀ)/√D + causal_mask)V 聚合历史。若某行能看到未来 token，训练语义和推理前缀已经不匹配。SwiGLU 的 gate 与 up 先扩维、逐元素相乘，再 down 回残差宽度。

**手算与走读。** 令 B=1,S=2，两行打分均为零。带因果掩码时第 1 行只取 v₁，第 2 行取 (v₁+v₂)/2。先复现这个例子，再跟 [model.py](../../src/mini_engine/model.py) 的 forward → decoder_block → attend：找到开始旋转的位置和第一个残差相加处。共享实现借官方模块持有权重，forward 由自己的算子执行。

## 动手组装一层

[starter/exercise.py](starter/exercise.py) 的 docstring 列出了每个参数和返回值。外层 `forward` 先把 token ID 变成隐藏状态 `x`，算好本轮位置的 `cos/sin`，再逐层调用你的 `decoder_block`。每次传入当前这层的 `layer` 和历史 `past`，拿回的新隐藏状态交给下一层，本层 KV 则留给下一轮前向。

用测试里的 `tiny_model()` 和两行各三个 token 的输入来走一遍。此时 B=2、S=3、H=24、Hq=4、Hkv=2、D=8，MLP 中间宽度为 40。首次调用的 `past=None`，位置为 0、1、2，`cos/sin` 各是 `[3, 8]`。把 `layer.self_attn.config` 记为 `cfg`，从中读取 `num_attention_heads`、`num_key_value_heads`、`head_dim` 和 `rms_norm_eps`。

| 步骤 | 取哪些权重、怎么连 | 用小模型核对 |
|---|---|---|
| 1. 输入 RMSNorm | 保留原始 `x` 走残差支路。将 `x`、`layer.input_layernorm.weight` 和 `cfg.rms_norm_eps` 传给共享的 `rms`。 | 归一化结果仍是 `[2, 3, 24]`。 |
| 2. Q/K/V 投影并拆头 | 对归一化结果分别调用 `layer.self_attn` 的三个线性子模块 `q_proj/k_proj/v_proj`，再拆成 `[B, S, heads, D]`。如果沿用 Day 02 的 `project` 矩阵乘法，传入 `projection.weight.T`，因为线性层权重存成 `[out, in]`。 | 宽度为 32 的 Q 拆成 `[2, 3, 4, 8]`，宽度各为 16 的 K/V 拆成 `[2, 3, 2, 8]`。 |
| 3. Q/K norm、RoPE、attention | 将 Q/K 分别用 `self_attn.q_norm.weight`、`self_attn.k_norm.weight` 沿每头的末轴归一化。将 Q/K/V 的头轴都换到序列轴前，再用共享的 `rotate` 和 `cos/sin` 旋转 Q/K。把旋转后的 Q/K、换轴后的 V 和原来的 `past` 交给传入的 `attention`。分组、掩码和历史拼接由它处理。 | Q 和 `context` 均为 `[2, 4, 3, 8]`。传入与返回的 K/V 此时均为 `[2, 2, 3, 8]`。 |
| 4. 输出投影和第一次残差 | 将 `context` 换回 `[B, S, Hq, D]`，合并最后两轴，送入 `self_attn.o_proj`，再加步骤 1 保留的原始 `x`，得到 `x1`。 | `[2, 3, 32]` 经投影回到 `[2, 3, 24]`，可以与 `x` 相加。 |
| 5. SwiGLU 和第二次残差 | 用 `layer.post_attention_layernorm.weight` 归一化 `x1`。这个结果同时送入 `layer.mlp.gate_proj` 和 `up_proj`，将 gate 的 SiLU 结果与 up 逐元素相乘，再送入 `down_proj`。将 down 的结果加到 `x1`，连同第 3 步返回的 KV 一起返回。 | gate 和 up 各为 `[2, 3, 40]`，down 和最终输出均为 `[2, 3, 24]`。 |

共享的 `rms`、`rotate` 和 `project` 都在 [model.py](../../src/mini_engine/model.py)。先写到步骤 2，核对 Q/K/V 的头数和最后一维，再接 attention 与两个残差。做第二轮前向时，若本层已有 3 个历史位置、这轮只输入 1 个 token，`x` 为 `[2, 1, 24]`，`cos/sin` 各为 `[1, 8]`（位置 3），返回的 K/V 各为 `[2, 2, 4, 8]`。

## 验证一层和整个模型

先用随机小模型验证，再用固定预训练权重比较首 block、各层紧凑 K/V 和最终 logits。[对照工具](../../benchmarks/numerical.py) 用相同权重执行官方 forward，并用 hook 取出官方首层的输出。

~~~bash
make test DAY=03
make lab DAY=03 ARGS="--length 6 --repeat 3"
make lab DAY=03 IMPL=reference ARGS="--pretrained --warmup 0 --repeat 1"
~~~

最后一条首次需下载约 1.50 GB 权重，FP32 运行需额外内存；默认随机权重不需下载。报告记录最大绝对误差、形状、stride、dtype、atol/rtol。CPU FP32 对照 3e-5；改 BF16 时重新解释容差。看见广播维度正确仍有偏差时，从 q_norm/k_norm、RoPE 的通道配对、head 分组逐项排查。精确到逐位相等不适合作为跨后端浮点验收条件。

固定源码 · [模型配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) · [Transformers Qwen3Attention.forward、Qwen3DecoderLayer.forward 及 Qwen3ForCausalLM.forward](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3/modeling_qwen3.py)

**自测与挑战。** 为什么输入和输出 hidden 都是 1024，但 O 投影的输入有 2048 个通道？只改最后一个输入 token，预测哪些 logits 会变，再用测试验证。挑战：暂时跳过 q_norm，用同一个 seed 记录最早发生偏差的张量，恢复后重跑。
