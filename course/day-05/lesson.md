# Day 05 导学 · Prefill 一次，再逐 token 流式解码

流式推理服务有两个核心要求：算出第一个 token 时就要立刻交付给调用方（决定首字延迟 TTFT），一旦遇到结束符或达到长度预算就要立刻停止（避免浪费算力和吐出多余内容）。本课把 Day 03 的 `decoder_block`、Day 04 的 `attend` 缓存机制与今天编写的采样器拼在一起，构成完整的单请求生成运行时。

## 1. 生成循环的数据流

```text
prompt IDs [1, S] ──Prefill──► logits[:, -1] ──► 采样 ──► next_id [1, 1] ──► yield token
                                    ▲                                           │
                                    └───────── Decode(next_id, past) ◄──────────┘
                                                 命中 EOS 或达到 budget ──► return
```

每次前向只取最后一个位置的 `logits[:, -1]`（形状 `[1, V]`）用于预测下一个 token：
- 第 1 轮（Prefill）输入完整的 `[1, S]` 和 `past = None`，返回 `[1, S, V]` 的 logits 与长度为 $S$ 的缓存；
- 第 2 轮起（Decode）只输入上一轮采样出的单个 token `[1, 1]` 和最新 `past`，返回 `[1, 1, V]` 的 logits 与追加后的缓存；
- 如果把整个历史重新传给 `step`，Day 04 的缓存拼接会把历史重复追加，导致位置与内容全部错乱。

## 2. 采样器原理与 Top-p 边界细节

`logits` 是词表上未归一化的实数打分。在 [starter/exercise.py](starter/exercise.py) 中实现 `sample(logits, temperature=0.0, top_k=0, top_p=1.0, generator=None)` 时，按以下规则处理：

1. **参数校验**：要求 `temperature >= 0`、`top_k >= 0`、`0 < top_p <= 1`，不满足直接抛出 `ValueError`。
2. **Greedy 分支（`temperature == 0`）**：单独处理，直接返回 `logits.argmax(-1, keepdim=True)`，避免除以零。
3. **温度缩放与排序（`temperature > 0`）**：先转为 `float32` 做 `logits.float() / temperature`，再按分值降序排列，得到 `(values, indices)`。
4. **Top-k 截断**：当 `top_k > 0` 时，将排在 `top_k` 名之后的分数置为 `-inf`，使其经 softmax 后概率严格为 `0`。
5. **Softmax 与 Top-p（Nucleus）截断**：对 `values` 做 softmax 得到降序概率 `probs`，保留**使累计概率首次达到或超过 `top_p` 的最小前缀**。
   - **手算示例**：假设降序概率为 `[0.6, 0.3, 0.1]`，`top_p = 0.8`。累计概率为 `[0.6, 0.9, 1.0]`。必须保留前两项 `[0.6, 0.3]`（加入第二项后累计达到 0.9，首次越过 0.8）。如果错误地用 `cumsum > top_p` 过滤，会把跨过阈值的第二项也删掉，甚至在第一项大于 `top_p` 时把全部候选删空。正确判据是看“加上当前项之前的累计概率是否已达阈值”，即 `(probs.cumsum(-1) - probs) >= top_p` 置 `0`。
6. **采样并映射回原词表 ID**：用 `torch.multinomial(probs, 1, generator=generator)` 按剩余概率分布抽样（该函数内部自动归一化），再通过 `indices.gather(-1, picked)` 将排序后的位置还原为原始词表 token ID，返回形状 `[1, 1]`。

说明：传入固定种子的 `generator` 可在同设备上复现采样结果，但在不同硬件或后端上，同一概率分布仍可能因为微小浮点差异采到不同 token。

## 3. 生成循环走读与停止条件

在 [starter/exercise.py](starter/exercise.py) 中实现 `generate(step, ids, budget, eos_ids, **sampling)`：
- **入口检查**：只支持单请求（`ids.size(0) == 1`）和非负预算（`budget >= 0`），否则抛出 `ValueError`。
- **手推示例**：假设 prompt 为 `[a, b]`，`budget = 2`。
  - 第 1 次调用 `step([a, b], None)`，采样得到 `c` 并立刻 `yield c`；
  - 如果 `c in eos_ids`，立刻 `return`（总共只调用 1 次 `step`，且 `yield` 出的序列**包含**触发停止的这个 EOS）；
  - 否则第 2 次调用 `step([c], cache)`，采样得到 `d` 并 `yield d`，达到预算 2 后循环结束。
- **多 EOS 支持**：模型配置中的 `eos_token_id` 可能是多个 ID（例如 Qw3n3 同时包含多个停止符），因此 `eos_ids` 应作为集合/序列用 `in` 判断，不要用单个整数 `==` 比较。

## 4. 运行测试与完整链路实验

```bash
make test DAY=05
make lab DAY=05 ARGS="--length 16 --budget 6 --warmup 1 --repeat 3"
make lab DAY=05 IMPL=reference ARGS="--pretrained --prompt 'Name a planet.' --budget 6"
```

`make lab DAY=05` 会自动串联你自己的 Day 03 `decoder_block`、Day 04 `attend` 和 Day 05 `generate`。在预训练模型对照中：
- greedy 模式（`temperature = 0`）会每轮自动与 `Transformers.generate(do_sample=False)` 核对 token 序列是否完全一致；
- 随机采样模式主要核对候选过滤逻辑、停止条件以及同设备同种子的可复现性；
- 运行记录会保存输出文本、token ID 列表以及每个 token 的产出时间戳 `token_times_ms`。

**耗时与指标关系**：生成 $N$ 个 token 的总耗时可近似拆分为 `Prefill + 采第 1 个 token + (N - 1) × 平均后续间隔`。当 $N = 1$ 时没有“下一个 token”，因此 ITL 列表为空、TPOT 无定义。同时注意，Day 01 在客户端测得的 `first_text_ms` 还包含 HTTP 通信、SSE 序列化和文本解码，不能与本课的本地模型计时直接相减得出 GPU 计算时间。

## 5. 工业源码对照

- [Transformers `GenerationMixin.generate`](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/generation/utils.py)
- [Qw3n3-0.6B 固定版本的 `generation_config.json`（查看 EOS 配置）](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/generation_config.json)

## 6. 故障排查、自测与挑战

- **排查思路**：如果从第 2 个 token 开始出现重复词或输出跑偏，优先对比两条路径（带缓存 vs 整段重算）第一个出现差异的位置的 logits，同时检查第 2 轮传给 `step` 的 `ids` 是否只包含新增的 1 个 token。
- **自测**：分别回答 `budget = 0`、第 1 步命中 EOS、只输出 1 个 token 这三种场景下，`step` 被调用了几次、产出了几个 ITL 间隔？
- **挑战**：用同一段提示词在固定设备上分别用低温（如 `0.2`）和高温（如 `1.2`）重复多轮采样，统计各候选 token 的出现频率，并区分说明什么是数值误差、什么是采样随机波动、什么是计时抖动。
