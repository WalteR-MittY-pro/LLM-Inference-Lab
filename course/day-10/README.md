# Day 10 · 用精确 token 序列测量前缀缓存

**[先读本课的原理、图示、走读与自测](lesson.md)** · [实验记录协议](../../docs/experiment-protocol.md)

两个表面看起来相似的提示词，经过对话模板（chat template）和 BPE tokenizer 编码后，开头的 token ID 序列可能因为空格合并、标点或系统指令差异而不一致；即使部分一致，如果公共前缀长度不足一个 `block_size`（例如 vLLM 默认 16 token），前缀缓存依然不会命中。本课先在 CPU 上实现精确 token 级前缀负载构造器，再到 GPU 上实测 vLLM 自动前缀缓存（APC）对 TTFT 的影响。

**实验起点**：
- **CPU 构造与校验**：纯 CPU 环境即可，复用 Day 06 的 [共享请求格式](../../benchmarks/schemas/workload.json)，先在 [starter/exercise.py](starter/exercise.py) 中用离线确定性 tokenizer 通过全部单测。
- **GPU 实测**：使用固定 revision 的 `Qwen/Qwen3-0.6B`（或 `4B`）tokenizer 生成正式 JSONL 负载，在运行 vLLM 的单张 GPU 上分别测开启/关闭 APC 与冷/热缓存下的 TTFT。这批精确负载将在 Day 11、12、19 和 28 复用。

## 动手要求

1. 在 [starter/exercise.py](starter/exercise.py) 中实现以下 5 个函数并通过 `make test DAY=10`：
   - `render_prompt_ids(tokenizer, prompt, *, enable_thinking=False)`：按 chat template 编码为精确 token ID 列表；
   - `longest_common_prefix_len(ids_a, ids_b)`：逐位比对计算最长公共前缀（LCP）长度；
   - `block_aligned_cached_tokens(lcp_tokens, block_size)`：按引擎块粒度向下取整计算理论上可命中的整块 token 数；
   - `build_prefix_workload(tokenizer, ...)`：生成 1 条基准请求 + `0%`、`25%`、`50%`、`75%`、`90%` 五档对照请求，保持总输入长度与输出预算一致，并写入真实的 `input_tokens` 和 `shared_prefix_tokens`；
   - `write_workload_jsonl(rows, output_path)`：按共享 schema 校验并写出 JSONL。
2. 生成测试负载（离线 mock 可在 CPU 演练；真机实验传入 `--checkpoint` 或 `--pretrained` 使用真实 Qw3n3 tokenizer）：

```bash
make test DAY=10
make lab DAY=10 IMPL=reference ARGS="--length 128 --budget 32"
```

3. **GPU 真机对照实验**：在同一张 GPU、同一模型 revision、同一 `max_tokens` 与并发数下，分别运行两组服务配置并记录服务端缓存命中统计：
   - 基线 A：关闭前缀缓存（`--no-enable-prefix-caching`）；
   - 对照 B：开启前缀缓存（`--enable-prefix-caching`），严格区分**冷缓存**（刚重启服务）与**热缓存**（先发完基准请求 `anchor-base` 预热后再依次发五档请求）。

## 当天验收

- [ ] 自己的 `starter/exercise.py` 通过 `make test DAY=10` 全部用例，并生成符合 `benchmarks/schemas/workload.json` 的五档 JSONL 负载。
- [ ] 在 GPU 上交付可由同一 tokenizer 复建的正式 JSONL 负载、五档实测共享比例与块对齐预测、冷/热缓存下的 TTFT 对比表以及服务端缓存命中统计。
- [ ] 挑选一个“缓存命中但 TTFT 收益不明显”的样本，从块对齐粒度（`block_size`）、绝对共享长度（短 prompt 收益被固定调度/HTTP 开销掩盖）或排队等待中给出可被数据检验的解释。

延伸阅读：[vLLM 自动前缀缓存文档](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)
