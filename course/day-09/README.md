# Day 09 · 从 vLLM 的 HTTP 入口追到 GPU Forward

**[先读本课的源码走读、进程边界图与实操步骤](lesson.md)** · [实验记录协议](../../docs/experiment-protocol.md)

Day 08 在 Nano-vLLM 里我们已经看清了单进程引擎如何把调度器、块管理器和 GPU 前向串在一起。但在真实生产环境里，引擎必须同时处理成百上千个 HTTP/SSE 并发连接、异步分词、Chunked Prefill 混跑、前缀缓存与多进程解耦。本课通过追踪固定版本 vLLM（`0.34.0`，与 Day 01 环境锁一致）的源码和真实运行日志，把从 `/v1/chat/completions` 到 GPU Forward 再回到 SSE 流的完整执行路径串起来。

**实验起点**：使用 Day 01 同一套 `environments/vllm`（锁定 `vllm==0.34.0`）和单张 NVIDIA GPU，准备一条短请求与服务端日志。本课不设虚拟 CPU 练习，验收以源码定位记录与真机日志对照为准。

## 动手要求

1. **定位固定版本源码**：在已激活的 `environments/vllm` 环境中打印 `vllm.__version__` 与 `vllm.__file__`，直接以实际安装的 `vllm==0.34.0` 源码目录为准（避免拿旧版 V0 博客文章套 V1 代码）。
2. **正向追踪（HTTP → GPU）**：从 `/v1/chat/completions` 路由入口出发，依次记录以下环节的真实文件路径、类/函数名和跨进程边界（ZMQ IPC）：
   - OpenAI API 服务层（路由处理、Chat Template 渲染、Tokenizer 编码）
   - `AsyncLLM` / `EngineCoreClient`（把请求发往独立引擎进程）
   - `EngineCore` 与 `Scheduler.schedule()`（waiting/running 队列、Chunked Prefill token 预算）
   - `KVCacheManager` / `BlockPool`（块分配、前缀哈希查找）
   - `Worker` 与 `GPUModelRunner.execute_model()`（输入张量组装、模型前向与采样）
3. **反向追踪与真机日志对齐**：启动 Day 01 的 0.6B 服务并开启详细日志（`VLLM_LOGGING_LEVEL=DEBUG`），发送一条带自定义 `X-Request-Id` 或可辨识 prompt 的短流式请求；追踪采样结果如何经 `EngineCoreOutput` 回传至 API 进程、增量 detokenize 并编码为 SSE chunk 返回客户端。
4. **区分证据边界**：在你的调用图中明确标注哪些边是“从源码静态追踪确认的”，哪些边有“本次真机运行日志的时间戳/请求 ID 佐证”。

## 当天验收

- [ ] 提交标注了固定版本（`vllm==0.34.0`）的完整调用图，每个关键跳转附带真实文件路径和函数/类名，覆盖 HTTP 入口 → IPC → 调度/块管理 → GPU Forward → SSE 返回全路径。
- [ ] 以本次真实发送的一条短请求为例，分别回答：API 进程、`EngineCore` 调度循环和 `GPUModelRunner` 三个环节各自在等待什么、为什么 vLLM V1 要把 API 进程和 EngineCore 拆成两个进程。
- [ ] 对照 Day 08 的 Nano-vLLM，指出 vLLM V1 在调度（Chunked Prefill）与架构解耦上的两处核心差异。

延伸阅读：[vLLM 架构总览](https://docs.vllm.ai/en/stable/design/arch_overview/) · [vLLM V1 架构设计说明](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)
