# Day 06 · 用离散事件模拟器比较批处理策略

**[先读本课的原理、图示、走读与自测](lesson.md)** · [实验记录协议](../../docs/experiment-protocol.md)

Day 05 实现的生成循环一次只服务一条请求。当多条长短不一的请求同时到达时，短请求提前结束后，它占用的批处理槽位能否立刻让给队列里的新请求？长 prompt 进场时，是否允许它把正在解码的请求整批卡住？本课在 CPU 上实现离散事件调度模拟器，定量对比静态批处理与带 Chunked Prefill 的迭代级连续批处理。

**实验起点**：纯 CPU 环境即可。复用 [公共 JSONL 请求格式](../../benchmarks/schemas/workload.json) 与本课提供的三份示例负载（`day06-equal.jsonl`、`day06-mixed.jsonl`、`day06-burst.jsonl`）。本课固定的请求格式、排序口径与负载集将在 Day 10、12、19 和 28 沿用。

## 动手要求

1. 在 [starter/exercise.py](starter/exercise.py) 中实现 `load_requests(path, default_prompt_tokens=16)`：按 `benchmarks/schemas/workload.json` 校验每行 JSON，检查 `request_id` 唯一性，按 `(arrival_ms, request_id)` 确定性排序，并为未填写 `input_tokens` 的记录补齐默认值。
2. 实现 `simulate(rows, *, policy="continuous", max_batch_size=4, token_budget=64, step_ms=10.0, ms_per_token=0.0)`：
   - **静态批处理（`static`）**：仅当 `running` 队列全部完成并清空后，才从 `waiting` 中取出下一批（最多 `max_batch_size` 条）；批内提前完成的请求继续占槽等待整批结束。
   - **连续批处理（`continuous`）**：每轮开始时只要 `running` 有空位就从 `waiting` 补入，每轮结束后立刻移除已完成请求。
   - **Token 预算与 Chunked Prefill**：每轮总调度 token 数不得超过 `token_budget`；优先保证已进入 decode 的请求每轮推进 1 token，剩余预算按队列顺序分配给 prefill 请求（可跨多轮分块完成；最后一块 prefill 完成即产出第 1 个输出 token）。
3. 运行单元测试并在“等长 / 长短混合 / 突发到达”三种负载上执行对照实验，观察调整 `token_budget` 后排队延迟、TTFT 与槽位利用率的变化：

```bash
make test DAY=06
make lab DAY=06 IMPL=reference ARGS="--workload benchmarks/datasets/day06-mixed.jsonl --policy static"
make lab DAY=06 IMPL=reference ARGS="--workload benchmarks/datasets/day06-mixed.jsonl --policy continuous"
```

## 当天验收

- [ ] 自己的 `starter/exercise.py` 通过 `make test DAY=06` 全部用例，验证每条请求仅完成一次、每轮 token 数不超过 `token_budget`、静态/连续策略在手算例上逐轮一致。
- [ ] 在等长、长短混合、突发三种负载上完成 `static` 与 `continuous` 对照，记录排队时间、TTFT、完成时间、槽位利用率与吞吐（明确标注 `cpu_simulated`）。
- [ ] 结合手算例说明：为什么静态批处理在等长负载下与连续批处理接近，但在长短混合负载下会出现明显的空槽浪费。

延伸阅读：[Orca 论文（OSDI '22）](https://www.usenix.org/conference/osdi22/presentation/yu) · [Sarathi-Serve（Chunked Prefill）](https://arxiv.org/abs/2403.02310)
