# Day 08 导学 · 从 Day 06/07 到 Nano-vLLM 真实 GPU 引擎

学完 Day 06（调度器）和 Day 07（KV 块管理器），如果直接跳进十万行级的 vLLM，很容易迷失在多进程 IPC、多后端分发和各种兼容层里。Nano-vLLM 用不到两千行纯 Python 保留了现代推理引擎最核心的骨架，是把离线概念映射到真实 GPU 执行的最短路径。

## 1. 心智模型：一次 `LLMEngine.step()` 的完整数据流

```text
  add_request(prompt, sampling_params)
        │  封装为 Sequence(status=WAITING)
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ LLMEngine.step()                                                    │
  │                                                                     │
  │  1. seqs, is_prefill = scheduler.schedule()                         │
  │     ├─ 优先检查 waiting 队列（能否在预算内整段做 Prefill）          │
  │     │   └─ block_manager.can_allocate(seq) → allocate(seq)          │
  │     └─ 否则处理 running 队列（Decode，每条追加 1 token）            │
  │         └─ 不够块时 preempt(victim) 释放尾部请求回 waiting          │
  │                                                                     │
  │  2. token_ids = model_runner.run(seqs, is_prefill)                  │
  │     ├─ prepare_prefill / prepare_decode 构造张量 + slot_mapping     │
  │     ├─ set_context(...) 把元数据写入全局上下文                      │
  │     ├─ model.forward → Attention(FlashAttention + KV cache 写入)    │
  │     └─ sampler(logits) → 采样出每条序列的新 token                   │
  │                                                                     │
  │  3. scheduler.postprocess(seqs, token_ids)                          │
  │     └─ 追加 token → 检查 EOS / max_tokens → FINISHED 时立刻释放块   │
  └─────────────────────────────────────────────────────────────────────┘
```

注意图中最关键的一个设计点：**在 Nano-vLLM 里，单轮 `step()` 要么整批跑 Prefill（`is_prefill=True`），要么整批跑 Decode（`is_prefill=False`）**，两者不会混在同一轮里。这是它比 Day 06 Chunked Prefill 模拟器和工业版 vLLM V1 更简单的地方，也让源码极易看懂。

## 2. 源码目录与 Day 06/07 对照表

克隆 `GeeeekExplorer/nano-vllm` 后，重点精读以下 6 个核心文件（建议按顺序从上往下读，执行 `git rev-parse HEAD` 固定你的实验 commit）：

| Nano-vLLM 文件 | 核心符号 | 对应本课程概念 |
|---|---|---|
| `nanovllm/engine/llm_engine.py` | `LLMEngine.add_request`, `step`, `generate` | Day 05 单请求循环升级为多请求驱动循环 |
| `nanovllm/engine/sequence.py` | `Sequence`, `SequenceStatus` (`WAITING/RUNNING/FINISHED`), `block_table`, `num_cached_tokens` | Day 06 `SimRequest` + Day 07 请求块表 |
| `nanovllm/engine/scheduler.py` | `Scheduler.schedule`, `preempt`, `postprocess` | Day 06 两级队列调度 + 显存不足时的抢占逻辑 |
| `nanovllm/engine/block_manager.py` | `Block`, `BlockManager.allocate`, `can_append`, `may_append`, `deallocate` | Day 07 `KVBlockManager`（整块哈希复用、引用计数、空闲块队列） |
| `nanovllm/engine/model_runner.py` | `ModelRunner.prepare_prefill`, `prepare_decode`, `run`, `allocate_kv_cache` | 把控制面的 `block_table` 翻译成 GPU 张量 `slot_mapping` 和 `context_lens` |
| `nanovllm/layers/attention.py` | `Attention.forward`, `store_kvcache` | Day 04 `attend` 的真机 PagedAttention + Triton KV 写入 kernel |

### 关键衔接点：逻辑块表如何变成 GPU 显存地址？

在 Day 07 我们维护了 `block_tables[req_id]`，但 GPU 里的 KV Cache 是一块预先分配好的大张量：
`kv_cache` 形状为 `[2, num_layers, num_blocks, block_size, num_kv_heads, head_dim]`。

Nano-vLLM 在 `ModelRunner` 中把逻辑位置翻译成扁平槽位号 `slot_mapping`：
$$\text{slot} = \text{physical\_block\_id} \times \text{block\_size} + \text{offset\_in\_block}$$
- **Prefill 时**：只把尚未命中前缀缓存的那些 token（`num_cached_tokens` 之后）写入对应 `slot_mapping`；
- **Decode 时**：每条序列只需要把新生成的这 1 个 token 的 K/V 写入当前尾块的下一个 slot，然后 FlashAttention 直接按 `block_tables` 和 `context_lens` 从分散的物理块中读取历史 KV。

## 3. GPU 真机实操步骤

以下命令在已分配单张 NVIDIA GPU 的 Linux 节点执行（与仓库主环境隔离，避免污染 `environments/vllm`）：

```bash
# 1. 在工作区外或临时实验目录克隆 Nano-vLLM 并固定 commit
mkdir -p ~/lab-engines && cd ~/lab-engines
git clone https://github.com/GeeeekExplorer/nano-vllm.git
cd nano-vllm
git rev-parse HEAD | tee nano-vllm-commit.txt

# 2. 创建独立虚拟环境安装依赖（具体 torch/flash-attn 版本按机器 CUDA 版本匹配）
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e .
```

### 3.1 基线复跑（加日志前）

新建临时脚本 `run_day08_probe.py`（不要提交到 Nano-vLLM 仓库），使用 Day 01 已下载的 `Qwen/Qwen3-0.6B` 本地权重目录，跑两条一短一长的 greedy 请求并记录 token ID：

```python
from nanovllm import LLM, SamplingParams

MODEL_PATH = "/path/to/Qwen3-0.6B"  # 替换为本机已缓存的 Day 01 权重目录

llm = LLM(MODEL_PATH, enforce_eager=True, tensor_parallel_size=1)
prompts = [
    "Give one short sentence explaining KV cache.",
    "Explain in detail how paged attention reduces memory fragmentation during autoregressive decoding.",
]
params = [
    SamplingParams(temperature=0.0, max_tokens=8),
    SamplingParams(temperature=0.0, max_tokens=32),
]
outputs = llm.generate(prompts, params)
for i, out in enumerate(outputs):
    print(f"REQ {i}: token_ids={out['token_ids']}")
    print(f"REQ {i}: text={out['text']!r}")
```

先运行一次并保存输出为 `baseline.txt`。

### 3.2 添加最小只读调度日志

在 `nanovllm/engine/scheduler.py` 的 `Scheduler.schedule()` 返回 `(scheduled_seqs, is_prefill)` 之前，增加最小打印（或通过环境变量 `DAY08_TRACE=1` 控制开关）：

```python
import os
if os.getenv("DAY08_TRACE") == "1":
    self._trace_step = getattr(self, "_trace_step", 0) + 1
    total = len(self.block_manager.blocks)
    free = len(self.block_manager.free_block_ids)
    used = len(self.block_manager.used_block_ids)
    detail = [(s.seq_id, s.num_tokens, s.num_cached_tokens, len(s.block_table)) for s in scheduled_seqs]
    print(
        f"[DAY08_STEP {self._trace_step}] phase={'PREFILL' if is_prefill else 'DECODE'} "
        f"used={used} free={free} total={total} seqs={detail}",
        flush=True,
    )
```

重新运行：

```bash
DAY08_TRACE=1 python run_day08_probe.py | tee traced.txt
git diff nanovllm/engine/scheduler.py > day08-probe.diff
```

检查三件事：
1. `traced.txt` 中 `REQ 0` 和 `REQ 1` 的 `token_ids` 与 `baseline.txt` 逐位完全一致；
2. 每一行日志都满足 `used + free == total`；
3. 第 9 轮左右（短请求产出第 8 个 token 结束时），`REQ 0` 从 `seqs` 列表消失，同时 `free` 立刻增加对应块数，`REQ 1` 继续独立 Decode 直到第 32 个 token。

## 4. Nano-vLLM 相对工业版 vLLM 的简化假设

带着下面 4 个问题进入明天的 Day 09（vLLM 工业源码追踪）：
1. **Prefill 与 Decode 互斥**：Nano-vLLM 一轮只能跑 Prefill 或 Decode，不能像 Day 06 的 Chunked Prefill 那样在同一轮里把长 prompt 切块和 Decode 混跑——长 prompt 进场时会阻塞所有正在生成的请求。
2. **单进程同步循环**：没有异步 HTTP 服务层（FastAPI / OpenAI 协议）和独立 EngineCore 进程，无法把网络 I/O、Tokenizer 编解码与 GPU 计算并行化。
3. **固定单一块表粒度与基础抢占**：只支持重算（recompute）抢占，没有多模态/LoRA/结构化输出约束，也没有复杂的前缀树或异步 KV 传输调度。
4. **单机同步采样**：每步都同步把 token ID 从 GPU 拉回 CPU 做 `postprocess`，缺少异步输出处理和 CUDA Graph 之外的流水线掩盖。

## 5. 故障排查、自测与挑战

- **排查思路**：如果 `flash-attn` 编译或版本与当前 CUDA 不匹配，先检查 `torch.version.cuda` 与 `nvidia-smi` 驱动版本，确认使用 `enforce_eager=True` 跳过 CUDA Graph 捕获以缩小定位范围。
- **自测**：在 `Scheduler.schedule()` 中，如果某轮 Decode 时 `block_manager.can_append(seq)` 返回 `False`，Nano-vLLM 会调用 `preempt()` 抢占哪条序列？被抢占序列的 `block_table` 和 `num_cached_tokens` 会发生什么变化？
- **挑战**：把两条 prompt 改成共享一段超过 `block_size`（Nano-vLLM 默认 256）的长系统提示词，先后运行，观察第二条请求在 `PREFILL` 日志里的 `num_cached_tokens` 是否非零，并核对它的块数变化是否与 Day 07 的前缀哈希逻辑一致。
