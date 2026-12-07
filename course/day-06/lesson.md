# Day 06 导学 · 静态批、连续批与 Chunked Prefill 调度

Day 05 的单请求循环在 Decode 阶段每步只算 1 个 token，GPU 绝大部分算力在等权重从显存搬进计算单元（memory-bound）。为了提高吞吐，推理引擎会把多条请求凑成一个 batch 一起算；但如果批处理策略没设计好，短请求会被长请求拖慢，或者一个超长 prompt 会让所有正在流式输出的请求同时卡顿。

## 1. 心智模型：两级队列与单步 Token 预算

```text
  到达事件 (arrival_ms)
          │
          ▼
  ┌───────────────┐   Static: 仅 running 为空时整批进入
  │ waiting 队列  │ ───────────────────────────────────────┐
  └───────────────┘   Continuous: 每轮有空位即刻补入        │
                                                           ▼
                                               ┌───────────────────────┐
                                               │ running 队列 (<= B)   │
                                               │  1. Decode 优先 (1/req)│
                                               │  2. 剩余预算分给Prefill│
                                               └───────────┬───────────┘
                                                           │ 合计 <= token_budget
                                                           ▼
                                               ┌───────────────────────┐
                                               │ 执行一轮前向 step      │
                                               │ 耗时 = step_ms + k*c   │
                                               └───────────┬───────────┘
                                                           │
                         Static: 整批全完才清空 ◄──────────┼──────────► Continuous: 单条完成即释放槽位
```

把一轮前向（iteration）视为离散时间步：
- `max_batch_size`（记作 $B$）：同一时刻 `running` 中最多容纳的请求槽位数。
- `token_budget`（记作 $T_{\max}$）：单轮前向最多能塞进模型的总 token 数（decode token 与 prefill token 之和）。
- 每轮耗时模型：$\Delta t = t_{\text{step}} + c \cdot N_{\text{tok}}$，其中 $t_{\text{step}}$ 为固定步长开销（ms），$c$ 为每 token 增量开销（`ms_per_token`），$N_{\text{tok}} \le T_{\max}$ 为本轮实际调度的总 token 数。

## 2. 理论边界：为什么静态批会浪费槽位，为什么需要 Chunked Prefill

1. **静态批的尾部空槽（bubble）**：设同一批 $B$ 条请求的输出长度分别为 $L_1, \dots, L_B$，则静态批的槽位有效利用率上限约为
   $$\eta_{\text{static}} = \frac{\sum_{i=1}^{B} L_i}{B \cdot \max_i L_i}$$
   当所有请求等长时 $\eta_{\text{static}} = 1$；但只要有一条请求生成 200 个 token、其余 3 条各生成 20 个 token，静态批就有超过 60% 的槽位在空转，同时排在后面的新请求必须干等整批结束。
2. **迭代级连续批（Orca）**：每步结束后立刻把已完成请求踢出 `running`，下一轮立刻把 `waiting` 队首补进来，把尾部空槽压缩到接近零。
3. **Chunked Prefill（Sarathi-Serve / vLLM V1 默认策略）**：如果一条新请求带着 4096 个 prompt token 直接整段进入 Prefill，单轮耗时会被拉长几十倍，导致同批正在流式输出的 Decode 请求出现明显停顿（ITL 飙升）。给每轮设置硬上限 `token_budget` 后，引擎先保证每条 Decode 请求拿走 1 个 token，再把剩余预算切块分给 Prefill，把长输入平摊到多轮中完成。
4. **适用边界与反例**：本课模拟器不计显存碎片和 KV Cache 容量上限（那是 Day 07 的主题），也不包含多卡通信和真实 GPU kernel 的非线性开销（留待 Day 12/14 实测）。因此本课所有延迟与吞吐均标记为 `cpu_simulated`，用于验证调度规则与趋势，不能直接外推为真机 RPS。

## 3. 手算例：逐轮核对 Static vs Continuous

设定 `max_batch_size = 2`，`token_budget = 16`，`step_ms = 10`，`ms_per_token = 0`。三条请求：
- `r1`：`arrival = 0 ms`，`input = 4`，`output = 4`
- `r2`：`arrival = 0 ms`，`input = 4`，`output = 1`
- `r3`：`arrival = 10 ms`，`input = 4`，`output = 2`

约定：最后一块 Prefill 完成的这一步，同时产出该请求的第 1 个输出 token（与 Day 05 `generate` 首步逻辑一致）。

### 静态批处理（`static`）

| 轮次 | 时间窗 (ms) | `running` | 本轮调度 token | 活跃/占槽 | 本轮完成 |
|---|---:|---|---|---:|---|
| 1 | 0 → 10 | `r1, r2` | `r1:4(P), r2:4(P)` | 2 / 2 | `r2`（output=1 已满，继续占槽） |
| 2 | 10 → 20 | `r1, r2` | `r1:1(D)` | 1 / 2 | 无（`r3` 在 `waiting` 干等） |
| 3 | 20 → 30 | `r1, r2` | `r1:1(D)` | 1 / 2 | 无 |
| 4 | 30 → 40 | `r1, r2` | `r1:1(D)` | 1 / 2 | `r1`（整批结束，清空 `running`） |
| 5 | 40 → 50 | `r3` | `r3:4(P)` | 1 / 1 | 无（`r3` 直到 40 ms 才开始） |
| 6 | 50 → 60 | `r3` | `r3:1(D)` | 1 / 1 | `r3` |

结果：总耗时 60 ms，`r3` 排队 30 ms，槽位利用率 `7 / 10 = 0.70`。

### 连续批处理（`continuous`）

| 轮次 | 时间窗 (ms) | `running` | 本轮调度 token | 活跃/占槽 | 本轮完成 |
|---|---:|---|---|---:|---|
| 1 | 0 → 10 | `r1, r2` | `r1:4(P), r2:4(P)` | 2 / 2 | `r2`（立刻腾槽） |
| 2 | 10 → 20 | `r1, r3` | `r1:1(D), r3:4(P)` | 2 / 2 | 无（`r3` 零排队进场） |
| 3 | 20 → 30 | `r1, r3` | `r1:1(D), r3:1(D)` | 2 / 2 | `r3`（立刻腾槽） |
| 4 | 30 → 40 | `r1` | `r1:1(D)` | 1 / 1 | `r1` |

结果：总耗时 40 ms，`r3` 排队 0 ms，槽位利用率 `7 / 7 = 1.00`。

## 4. 代码走读与实验运行

在 [starter/exercise.py](starter/exercise.py) 中完成两个函数，完成后与 [reference/exercise.py](reference/exercise.py)（指向 [scheduler_sim.py](../../src/mini_engine/scheduler_sim.py)）走同一套测试：

1. `load_requests(path, default_prompt_tokens=16)`：用 `jsonschema.validate` 校验每行 JSON 是否符合 `benchmarks/schemas/workload.json`，校验 `request_id` 无重复，按 `(arrival_ms, request_id)` 排序。
2. `simulate(rows, *, policy, max_batch_size, token_budget, step_ms, ms_per_token)`：
   - 当 `running` 和 `waiting` 都为空但还有未来请求时，虚拟时钟直接跳到下一条请求的 `arrival_ms`，避免空转循环；
   - 调度顺序严格先分给 Decode 请求（每条 1 token），再把剩余 `budget_left` 分给 Prefill 请求（每条最多 `min(prefill_remaining, budget_left)`）；
   - 记录每条请求的 `first_scheduled_ms`、`first_token_ms`、`finish_ms`，并汇总 `queue_wait_ms`、`ttft_ms`、`e2e_ms` 和 `slot_utilization`。

```bash
make test DAY=06
make lab DAY=06 IMPL=reference ARGS="--workload benchmarks/datasets/day06-mixed.jsonl --policy static --max-batch-size 2 --token-budget 16"
make lab DAY=06 IMPL=reference ARGS="--workload benchmarks/datasets/day06-mixed.jsonl --policy continuous --max-batch-size 2 --token-budget 16"
```

## 5. 工业源码对照

- vLLM V1 调度器入口（会在 Day 09 深入追踪）：`vllm/v1/core/sched/scheduler.py` 中的 `Scheduler.schedule()` 与 `max_num_batched_tokens`（对应本课的 `token_budget`）和 `max_num_seqs`（对应 `max_batch_size`）。
- Nano-vLLM 调度器入口（会在 Day 08 深入追踪）：`nanovllm/engine/scheduler.py` 中的 `Scheduler.schedule()`。

## 6. 故障排查、自测与挑战

- **常见 bug**：
  1. 静态批里把已完成的请求提前移出 `running`，导致静态批在短请求结束后立刻退化成连续批；
  2. Prefill 分块时忘记“最后一块完成即产出第 1 个输出 token”，导致 `output_token_budget = 1` 的请求多跑一轮 Decode；
  3. 同一 `arrival_ms` 的请求未按 `request_id` 二次排序，导致不同负载文件行序下结果漂移。
- **自测**：如果把上面手算例里的 `token_budget` 从 `16` 降到 `3`，`r1`、`r2` 在前 3 轮分别推进了多少 token？哪条请求先产出首 token？
- **挑战**：在 `day06-burst.jsonl` 上固定 `max_batch_size=3`，把 `token_budget` 从 `8` 逐步提高到 `64`（并设置 `ms_per_token=0.5`），画出 `mean_ttft_ms` 与 `makespan_ms` 的变化曲线，找出吞吐开始饱和的拐点。
