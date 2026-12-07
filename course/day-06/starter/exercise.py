"""Day 06 练习：离散事件批处理调度模拟器。

要求：
1. 实现 load_requests：按 benchmarks/schemas/workload.json 校验 JSONL 并按 (arrival_ms, request_id) 排序。
2. 实现 simulate：支持 static 与 continuous 两种批处理策略，严格遵守 max_batch_size 与 token_budget，
   支持 Chunked Prefill，并输出逐轮调度日志、逐请求指标和汇总统计。
"""


def load_requests(path, default_prompt_tokens=16):
    """读取并校验 JSONL 负载文件，返回按 (arrival_ms, request_id) 排序的请求列表。"""
    raise NotImplementedError("Day 06：实现 JSONL 负载校验与确定性排序")


def simulate(
    rows,
    *,
    policy="continuous",
    max_batch_size=4,
    token_budget=64,
    step_ms=10.0,
    ms_per_token=0.0,
):
    """运行批处理调度模拟，返回包含 policy、steps、requests、summary 的字典。"""
    raise NotImplementedError("Day 06：实现 static 与 continuous（含 Chunked Prefill）调度模拟")
