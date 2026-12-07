# Day 03 · 手写 Decoder-only Transformer 前向计算

**[先读本课的原理、图示、走读与自测](lesson.md)** · [实验记录协议](../../docs/experiment-protocol.md)

输入一行 token ID，模型是如何一步步把它变成对下一个词的打分（logits）的？本课带你从 embedding 走到最终 logits，写出一层完整的 Qw3n3 Decoder Block，并给每一次形状变换标明各个维度的含义。

**实验起点**：先用随机权重的小模型（`tiny_model`）把形状与逻辑跑通，再加载与 Day 01 相同 revision 的 Qw3n3 预训练模型做逐层数值对照。

## 动手要求

1. 按 [组装步骤](lesson.md#动手组装一层) 在 [starter/exercise.py](starter/exercise.py) 中实现一层 `decoder_block`。外层的 `forward` 已接好 embedding、逐层循环、最终归一化和 LM head；本课先复用提供的因果 attention，Day 04 再替换为你自己写的带缓存版本。
2. 明确标出 `B`（batch）、`S`（序列长度）、`H`（hidden_size）、`Hq`（Q heads）、`Hkv`（KV heads）、`D`（head_dim）各轴的变化；核对缩放因子、RoPE 旋转位置编码和 GQA 分组逻辑。先跑 `B = 1`，再验证 `B > 1`。
3. 使用同一组预训练权重（关闭 dropout、保持相同输入与 dtype），分别运行自己的实现和 Hugging Face Transformers 官方实现，对比首层输出、各层缓存及最终 logits，若存在偏差则逐层定位最早出错的位置。

## 当天验收

- [ ] 交付可运行的 `decoder_block` 实现、张量形状流转标注图，以及至少一项与预训练模型对齐的 `assert_close` 验证记录，说明哪些部分已对齐。
- [ ] 只修改输入序列的最后一个 token，验证前面所有位置的 logits 保持不变，并解释因果掩码的作用。

延伸阅读：[Transformers 源码仓库](https://github.com/huggingface/transformers)
