# Day 05 · 从提示词到流式输出的完整生成循环

**[先读本课的原理、图示、走读与自测](lesson.md)** · [实验记录协议](../../docs/experiment-protocol.md)

本课把前四天的成果串成第一个可独立运行的最小推理引擎。接到一段输入文本后，引擎先对整个 prompt 执行一次 Prefill，随后进入循环，每步只计算并输出一个新 token，直到命中停止符（EOS）或达到输出长度上限。

**实验起点**：使用预训练小模型、对应 tokenizer 和单张 GPU；直接复用 Day 03 的 `decoder_block` 与 Day 04 的 `attend`。

## 动手要求

1. 自己编写前向驱动循环，不调用 Hugging Face 的 `model.generate`。先跑通 greedy 解码，明确区分首次 Prefill（输入整段 prompt）和后续单步 Decode（每次只输入上一个新 token），用生成器逐步 `yield` 输出 token。
2. 补齐 `temperature`、`top-k`、`top-p` 过滤以及多 EOS 集合与最大输出长度（`budget`）停止条件。用可控的测试 logits 验证三种边界情况：第一步就命中 EOS、只允许输出 1 个 token、`budget = 0` 与达到预算上限。
3. 用同一段提示词运行预训练模型，记录请求提交、首 token 产出与末 token 产出的时刻。只在至少输出 2 个 token 时计算 TPOT（单 token 平均生成间隔）。

## 当天验收

- [ ] 交付采样与生成循环实现、单元测试以及一次真实 GPU 生成记录；greedy 模式生成的 token 序列与相同参数下 `Transformers.generate` 的输出逐位一致。
- [ ] 能按执行顺序完整讲清从 tokenizer 编码到产出第一个 token 的调用链，并结合 Day 04 的实现说明第二步起如何复用 KV Cache。

延伸阅读：[Transformers 文本生成文档](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
