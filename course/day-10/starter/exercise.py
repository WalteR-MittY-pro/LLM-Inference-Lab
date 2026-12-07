"""Day 10 练习：基于精确 token ID 最长公共前缀的前缀缓存负载构造器。

要求：
1. render_prompt_ids(tokenizer, prompt, *, enable_thinking=False)：应用 chat template 并编码为 token ID 列表。
2. longest_common_prefix_len(ids_a, ids_b)：计算两个 token ID 序列的最长公共前缀长度。
3. block_aligned_cached_tokens(lcp_tokens, block_size)：计算块对齐后理论上可命中的缓存 token 数。
4. build_prefix_workload(tokenizer, *, ratios=(0.0, 0.25, 0.5, 0.75, 0.9), ...)：构造 1 条基准请求 + 5 档对照请求，
   确保输出严格通过 benchmarks/schemas/workload.json 校验。
5. write_workload_jsonl(rows, output_path)：写出 JSONL 文件。
"""


def render_prompt_ids(tokenizer, prompt, *, enable_thinking=False):
    raise NotImplementedError("Day 10：应用 chat template 并编码为精确 token ID 列表")


def longest_common_prefix_len(ids_a, ids_b):
    raise NotImplementedError("Day 10：计算两个 token ID 序列的最长公共前缀长度")


def block_aligned_cached_tokens(lcp_tokens, block_size):
    raise NotImplementedError("Day 10：计算按 block_size 向下对齐的理论缓存命中 token 数")


def build_prefix_workload(
    tokenizer,
    *,
    ratios=(0.0, 0.25, 0.5, 0.75, 0.9),
    target_total_tokens=128,
    output_token_budget=32,
    block_size=16,
    interval_ms=100.0,
    enable_thinking=False,
):
    raise NotImplementedError("Day 10：构造严格可控的多档共享前缀 JSONL 负载")


def write_workload_jsonl(rows, output_path):
    raise NotImplementedError("Day 10：校验并写出 JSONL 负载文件")
