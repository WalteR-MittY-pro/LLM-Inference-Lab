# Day 10 导学 · 为什么“看起来一样”的 Prompt 常常不命中前缀缓存？

在 Day 07 我们实现了按整块累积前缀哈希复用物理块的 `KVBlockManager`，在 Day 09 看到了 vLLM V1 `BlockPool` 中同样结构的 `cached_block_hash_to_block`。到了真实服务中，很多团队开了 Automatic Prefix Caching（APC）却发现命中率低或者 TTFT 几乎没降。问题通常出在三个地方：**字符对齐不等于 token ID 对齐**、**块粒度向下取整截断**、以及**实验时没区分冷热缓存与绝对前缀长度**。

## 1. 心智模型：从文本到块对齐缓存命中

```text
  原始 prompt 字符串
        │  1. apply_chat_template(messages, enable_thinking=False)
        ▼
  带模板的 token ID 序列: [head_0, head_1, ..., user_tok_0, ..., tail_0, tail_1]
        │  2. 与已缓存基准请求逐位比较，求精确最长公共前缀 LCP
        ▼
  精确共享 token 数 = L_lcp
        │  3. 按引擎块粒度 B (vLLM 默认 16) 向下取整
        ▼
  理论命中整块 token 数 = floor(L_lcp / B) * B
  仍需重算 Prefill token 数 = L_total - floor(L_lcp / B) * B
```

一个常见陷阱：假设基准 prompt 末尾是 `"system prompt"`，新请求写成了 `"system prompt."` 或在中间多了一个换行符。在 BPE tokenizer 下，这可能改变分界处词元的合并方式，导致 token ID 提前分叉；哪怕只差 1 个 token，只要落在第 $k$ 个块内，第 $k$ 块及之后的所有块哈希都会失效。

## 2. 理论边界：块对齐损耗与收益拐点

设总输入长度为 $L$（token），两条请求经 chat template 编码后的精确最长公共前缀为 $L_{\text{lcp}}$，引擎块大小为 $B$（常见 $B = 16$）：

1. **理论命中 token 数**：
   $$L_{\text{cached}} = \left\lfloor \frac{L_{\text{lcp}}}{B} \right\rfloor \cdot B$$
   未满一个块的部分（$L_{\text{lcp}} \bmod B$，最多 $B - 1$ 个 token）不会被缓存，也无法被后续请求复用。
2. **理论可省去的 Prefill 计算占比**：
   $$r_{\text{saved}} = \frac{L_{\text{cached}}}{L}$$
3. **为什么短 prompt 开了 APC 也看不出明显提速？**
   客户端测得的 TTFT 近似为：
   $$\text{TTFT} \approx t_{\text{http+tok}} + t_{\text{queue}} + t_{\text{prefill}}(L - L_{\text{cached}}) + t_{\text{sample}}$$
   如果总长度只有 $L = 64$ token，在 H200/4070 Ti SUPER 上整段 Prefill 本身不到 2–5 ms，而 HTTP + 序列化 + 调度固定开销可能占 5–15 ms，即使命中 75% 也只能省 1–3 ms，很容易被噪声淹没。要稳定观察到 APC 收益，真机实验应把 `target_total_tokens` 设到 1024–4096 级别。

## 3. 手算例：块大小 16 下的五档对齐

假设 `target_total_tokens = 128`，chat template 头部固定占 3 token，可用正文跨度 125 token，块大小 `block_size = 16`：

| 档位 | 目标共享比例 | 精确 `L_lcp`（示例） | 命中整块数 `floor(L_lcp / 16)` | 理论命中 token 数 | 仍需 Prefill token 数 |
|---|---:|---:|---:|---:|---:|
| 0% | 0.00 | 3（仅模板头） | 0 | 0 | 128 |
| 25% | 0.25 | 34 | 2 | 32 | 96 |
| 50% | 0.50 | 66 | 4 | 64 | 64 |
| 75% | 0.75 | 97 | 6 | 96 | 32 |
| 90% | 0.90 | 115 | 7 | 112 | 16 |

注意 `0%` 档位：虽然 `L_lcp = 3 > 0`（因为所有对话都共享 chat template 的 `<|im_start|>user\n` 头部），但 $3 < 16$，不足一个整块，所以理论缓存命中 token 数严格为 `0`。

## 4. 代码走读与实验运行

在 [starter/exercise.py](starter/exercise.py) 中完成 5 个函数，参考实现位于 [prefix_workload.py](../../src/mini_engine/prefix_workload.py)：

1. `render_prompt_ids`：优先调用 `tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking)`；若自定义或轻量 tokenizer 不支持 `enable_thinking` 参数则回退调用，保证离线 mock tokenizer 和真实 Hugging Face Qw3n3 tokenizer 走同一套代码。
2. `build_prefix_workload`：
   - 先构造 `anchor-base` 基准请求，并按词元边界记录累积前缀候选；
   - 对每个目标比例计算 `desired_lcp`，在基准前缀候选中选出最接近的前缀文本，再追加互不重叠的独立后缀把总长度拉齐到与 `anchor-base` 相同；
   - 写回每条记录真实的 `input_tokens` 和 `shared_prefix_tokens`，并用 `benchmarks/schemas/workload.json` 校验。

```bash
# 1. CPU 离线单元测试（使用确定性 mock tokenizer）
make test DAY=10

# 2. CPU 快速演练生成负载与块对齐报告
make lab DAY=10 IMPL=reference ARGS="--length 128 --budget 32"

# 3. 使用真实 Qw3n3-0.6B tokenizer 生成真机实验用长前缀负载（如 1024 token）
make lab DAY=10 IMPL=reference ARGS="--pretrained --length 1024 --budget 32"
```

## 5. GPU 真机对照实验流程

拿到上面第 3 步在 `runs/day-10/<run_id>/workload.jsonl` 生成的正式负载后，在单张 GPU 上按以下顺序执行对照（每次只改变一个变量）：

1. **基线 A（关闭 APC）**：以 `--no-enable-prefix-caching` 启动 vLLM 服务，用 `make lab DAY=01 ARGS="--workload <path>/workload.jsonl --warmup 0 --repeat 1"` 跑一轮，记录各档 `first_text_ms`。
2. **对照 B-冷（开启 APC，冷缓存）**：重启 vLLM 服务并开启 `--enable-prefix-caching`，不发预热请求直接测单个档位，确认首次运行与基线 A 接近（因为缓存为空）。
3. **对照 B-热（开启 APC，热缓存）**：先发送 `anchor-base` 把基准前缀写入 GPU KV 块池，再依次发送 `prefix-00` → `prefix-90`（`concurrency=1` 避免排队干扰），将每档实测 `first_text_ms` 与服务端日志中的 `Prefix cache hit rate` 逐档对照。

## 6. 故障排查、自测与挑战

- **常见 bug**：
  1. 用字符长度比例切字符串（如 `prompt[:int(len(prompt)*0.5)]`）而没有检查编码后的 `L_lcp`，结果因为 BPE 切分变化导致五档比例错位；
  2. 没有关闭 Qw3n3 的 `enable_thinking`，导致客户端预测的 token 序列与服务端实际渲染的 chat template 不一致；
  3. 测热缓存前没有重启服务清理旧缓存，导致 `0%` 档位被上一次测试的残留块污染。
- **自测**：如果某两条请求在 chat template 编码后总长均为 256 token，精确公共前缀是 63 token，引擎 `block_size = 16`。最多能命中几个整块？如果再往公共前缀末尾多加 1 个相同 token 变成 64 token，命中块数会发生什么变化？
- **挑战**：在真机上固定 `length = 2048`，分别用 `block_size = 16` 和 `block_size = 32` 启动 vLLM（若当前版本支持配置），对比 `25%` 与 `50%` 两档的实际缓存命中率与 TTFT 差异。
