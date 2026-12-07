# Day 09 导学 · 工业级推理引擎 vLLM V1 的进程边界与执行路径

经过 Day 06（调度器）、Day 07（KV 块管理器）和 Day 08（Nano-vLLM 单进程真机引擎），你已经掌握了推理引擎的全部核心概念。今天我们把视角拉到工业级引擎 `vllm==0.34.0`（V1 架构），重点回答两个工程问题：**为什么要拆成多进程？** 以及 **一条 HTTP 请求到底经过哪些模块才变成 GPU 上的一次矩阵乘？**

## 1. 心智模型：vLLM V1 的两级进程与零拷贝通信

```text
  客户端 (curl / Day 01 client.py)
        │  HTTP POST /v1/chat/completions (JSON)
        ▼
  ┌──────────────────────────────────────────────────────────┐
  │ API Server 进程 (FastAPI / Uvicorn, 异步事件循环)         │
  │  1. OpenAIServingChat.create_chat_completion             │
  │     - 校验参数、应用 chat_template、Tokenizer 编码       │
  │  2. AsyncLLM.generate()                                  │
  │     - 注册 output_queue，通过 ZMQ IPC 发送 EngineCoreReq  │
  │  4. 收到 EngineCoreOutputs → 增量 Detokenize → yield SSE │
  └───────────────────────────┬──────────────────────────────┘
                              │  ZMQ IPC (跨进程边界)
                              ▼
  ┌──────────────────────────────────────────────────────────┐
  │ EngineCore 进程 (紧循环，不受 HTTP/JSON/Tokenizer 抖动影响)│
  │  3. EngineCore.step():                                   │
  │     ├─ Scheduler.schedule()                              │
  │     │   ├─ 决定本轮新入队 / 抢占 / 每条请求的 token 预算  │
  │     │   └─ KVCacheManager.allocate_slots() (BlockPool)   │
  │     ├─ Executor / Worker / GPUModelRunner.execute_model()│
  │     │   ├─ 组装 input_ids、positions、slot_mapping       │
  │     │   ├─ 执行模型 Forward (PagedAttention + FFN)       │
  │     │   └─ Sampler 采样新 token                          │
  │     └─ Scheduler.update_from_output()                    │
  │         └─ 检查停止条件、释放完成请求的 KV 块、回传输出   │
  └──────────────────────────────────────────────────────────┘
```

### 为什么 vLLM V1 要拆开 API 进程和 EngineCore 进程？

在单进程架构（Nano-vLLM 或早期 vLLM V0）中，HTTP JSON 解析、正则/模板渲染、Python 分词、SSE 文本拼接与 GPU 调度共享同一个 Python GIL 和事件循环。高并发下，CPU 处理 JSON 和分词的毫秒级抖动会直接拉长 GPU 两次 kernel 发射之间的气泡（bubble）。拆成独立进程后：
- **API 进程**专门扛网络 I/O、鉴权、模板渲染、Tokenizer 与 SSE 序列化；
- **EngineCore 进程**只和纯整数 token ID、块表和 GPU 调度打交道，尽可能把 GPU 喂满。

## 2. 源码定位清单（基于本仓库锁定的 `vllm==0.34.0`）

不同小版本的 vLLM 内部路径偶尔会重构，**不要盲抄网上的旧路径**。先在 GPU 节点的 `environments/vllm` 环境里定位实际安装目录：

```bash
source environments/vllm/.venv/bin/activate
python -c "import vllm, pathlib; print(vllm.__version__, pathlib.Path(vllm.__file__).parent)"
```

进入该目录后，按下面 6 个检查点用 `rg`（或 `grep -rn`）逐一核实真实文件路径与符号：

| 环节 | 推荐搜索关键字 | 你要确认的关键信息 |
|---|---|---|
| 1. HTTP 路由 | `"/v1/chat/completions"` / `create_chat_completion` | FastAPI 路由注册位置、如何调用 chat template 与 tokenizer |
| 2. 客户端桥接 | `class AsyncLLM` / `EngineCoreClient` | 请求如何序列化并通过 ZMQ 发送，响应如何唤醒对应协程的队列 |
| 3. 引擎主循环 | `class EngineCore` / `def step(` | `schedule()` → `execute_model()` → `update_from_output()` 的调用顺序 |
| 4. 调度器 | `class Scheduler` / `max_num_batched_tokens` | 如何在同一轮里混合安排 Decode 和 Chunked Prefill（对照 Day 06） |
| 5. KV 块管理 | `class KVCacheManager` / `class BlockPool` | 块池空闲队列、整块前缀哈希表 `cached_block_hash_to_block`（对照 Day 07） |
| 6. GPU 执行 | `class GPUModelRunner` / `def execute_model` | `SchedulerOutput` 如何转成 GPU 输入张量并调用 `self.model(...)` |

```bash
# 快速定位关键类所在文件（在 vllm 安装目录执行）
VLLM_DIR=$(python -c "import vllm, pathlib; print(pathlib.Path(vllm.__file__).parent)")
grep -rn "class AsyncLLM\|class EngineCore(\|class Scheduler(\|class KVCacheManager\|class GPUModelRunner" "$VLLM_DIR/v1"
```

## 3. 真机日志对齐实验

在已分配 GPU 的节点上，复用 Day 01 的启动脚本，额外开启 `VLLM_LOGGING_LEVEL=DEBUG` 和统计日志，捕获一次短请求在服务端的完整轨迹：

```bash
# 终端 A（在 course/day-01 目录）
source ../../environments/vllm/.venv/bin/activate
VLLM_LOGGING_LEVEL=DEBUG bash config/serve.sh 0.6B 2>&1 | tee "$SESSION"/vllm-debug.log
```

```bash
# 终端 B（待服务就绪后发送一条短流式请求）
curl -fsS -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Request-Id: day09-trace-001' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"用一句话说明什么是连续批处理。"}],"max_tokens":16,"temperature":0,"stream":true,"chat_template_kwargs":{"enable_thinking":false}}' \
  | tee "$SESSION"/day09-trace-001.sse
```

在 `vllm-debug.log` 中检索 `day09-trace-001`（或服务端打印的 `cmpl-...` 请求 ID）及启动日志中的 `KV cache` / `block` / `GPU blocks` 信息，重点核对：
1. 服务启动时打印的总物理块数、块大小（`block_size`，通常为 16）以及是否开启了 `enable_prefix_caching`；
2. 请求进入 API 层的时间点与返回首个 SSE chunk 的时间点；
3. 哪些跳转可以在日志里看到直接证据（“日志佐证边”），哪些发生在紧密的内部循环里默认不打日志（“源码静态推导边”）。

## 4. 三个环节各自在等什么？

在验收说明中，用你刚才发出的 `day09-trace-001` 为例，拆解三个进程的等待关系：
- **API 进程**：发出 ZMQ 请求后，在 `asyncio` 队列上等待 `EngineCore` 回传 `EngineCoreOutput`（每产出 1 个或多个 token 唤醒一次），醒来后做增量 detokenize 并写回 HTTP socket。
- **EngineCore 进程**：有请求时几乎不停歇——做完本轮 `schedule()` 后，把轻量级的 `SchedulerOutput` 发给 Worker，等待本轮采样出的 token ID 返回，同时立刻为下一轮调度做准备。
- **GPUModelRunner / GPU**：先等 CPU 侧把本轮 batch 的元数据（`input_ids`、`positions`、`slot_mapping`、`block_tables`）拷入 GPU 并发射 kernel，随后 GPU 按流顺序执行 Attention + FFN + Sampling；若并发低，GPU 大部分时间在等显存带宽或下一轮调度指令。

## 5. 故障排查、自测与挑战

- **排查思路**：如果开 `VLLM_LOGGING_LEVEL=DEBUG` 日志刷屏过快，用 `grep -nE "day09-trace-001|GPU KV cache|block_size|Prefix caching|Added request|Finished"` 过滤关键事件行，再回看上下文。
- **自测**：与 Day 08 的 Nano-vLLM 相比，vLLM V1 的 `SchedulerOutput` 为什么不把完整 `Sequence` 对象每轮都传给 `GPUModelRunner`，而只传增量变化（新增请求、缓存块 diff、本轮 scheduled token 数）？这省掉了什么开销？
- **挑战**：在服务保持运行的条件下，连续发送两条完全相同 prompt 的请求，观察第二条请求在服务端统计日志（`Prefix cache hit rate`）中是否出现命中；记下你看到的命中率数字，为明天 Day 10 的精确前缀控制实验做准备。
