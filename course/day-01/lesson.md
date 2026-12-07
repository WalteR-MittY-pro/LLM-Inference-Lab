# Day 01 导学 · 从第一段响应定位推理链路

开始阅读 [部署与基础练习](README.md) 之前，先设想一个线上常见现象：用户反馈“页面已经连上了，但过了很久才开始出字”。要排查这类问题，必须区分两个不同的时间点——**客户端何时看到文字**，以及**GPU 何时算出 token**。这两件事需要不同的观测证据。

```text
t0 发出 POST → 服务端排队 → Prefill 计算 → 采样 token → 解码为文本 → t1 收到首段非空正文
                                                        后续若干 token → t2 收到 [DONE]
```

## 1. 链路分层与显存估算

- **各层职责与故障隔离**：显卡驱动和 CUDA Runtime 让 GPU 能执行 PyTorch 计算；vLLM 加载权重后，还必须把请求排进一次前向计算才会产出输出。因此 `/v1/models` 返回 200 只证明 HTTP 服务和模型注册表正常，不能证明推理引擎可以正常前向。先探测 `/v1/models` 再发起生成请求，可以把“服务未就绪/模型名错误”和“推理执行失败”两类问题直接分开。
- **为什么不能只拿参数量估算显存**：以 Qw3n3-0.6B 为例，按 `0.6B × 2 字节（BF16）` 粗算会得到约 1.2 GB，但实际固定快照包含 311 个张量、共 751,632,384 个 BF16 元素，权重净体积为 1,503,264,768 字节（约 1.50 GB）。型号名称通常做过取整，且是否计入词表嵌入层会影响口径；此外，显存还必须给 KV Cache、中间激活值和框架运行时留出余量。

## 2. 指标口径手算

假设一次请求的时间线如下：
- `t = 0 ms`：客户端发出 POST；
- `t = 8 ms`：收到只含 `role: assistant` 的 SSE 事件；
- `t = 55 ms`：收到第一段正文“你好”；
- `t = 90 ms`：收到 `data: [DONE]`。

此时 `first_text_ms = 55 ms`，`end_to_end_ms = 90 ms`。即便“你好”在词表里正好对应两个 token，也无法仅靠这三个客户端时间戳推算出单 token 间隔（ITL），因为它们打包在同一个 SSE 事件里到达。要拆分服务端排队与逐 token 耗时，必须另取可关联的服务端指标。

## 3. 分级实践路径

1. **Level 1（链路打通与请求构造）**：按 [README.md](README.md) 依次启动 0.6B 和 4B 模型。先读懂 `curl` 示例中的模型名、消息列表、输出预算和结束条件，再在 [starter/request_body.py](starter/request_body.py) 中实现请求体构造，切模型时保持其余请求内容不变。
2. **Level 2（流式解析与异常处理）**：打开 [starter/stream.py](starter/stream.py)，按行读取字节流，依次区分空行、角色事件、正文片段、服务端错误、`[DONE]` 和提前 EOF。先跑通离线模拟流测试，再实现 `open_stream`（传入单次读超时，并在 HTTP 报错时保留状态码与错误正文）。阅读 [client.py](client.py) 中关闭连接的方式，在本地回环服务上验证“收到一半正文后连接断开”的处理结果，最后用 `--level2` 把自己的解析器接入真实网络调用。
3. **Level 3（并发排队观察）**：对同一个已部署服务端，使用足够长的固定 JSONL 负载文件，依次测试并发上限 1、4、8。调整请求到达间隔使其产生排队，三次测试共用同一份输入，先预热再记录客户端派发延迟、成功吞吐（请求/秒）、`first_text_ms` 与错误率；若开启了服务端指标，结合服务端队列长度确认是否真正发生排队。

从仓库根目录运行以下命令（API 客户端在 CPU 环境中运行，vLLM 服务在独立的 GPU 环境中运行）：

```bash
make setup ENV=cpu
make test DAY=01
make test DAY=01 IMPL=reference
make lab DAY=01 ARGS="--level2 --warmup 1 --repeat 3 --concurrency 1"
```

默认的两条公开样例只适合做功能冒烟。正式对照实验应增加样本量，通过 `--workload <路径>` 指定负载，并显式传入 `--model-revision` 和 `--tokenizer-revision`。每次运行都会独立保存原始 SSE 流、失败行和汇总报告。注意：客户端 `--timeout` 控制的是**单次网络读取超时**，而不是整个请求的总超时；如果服务端持续发送心跳包，连接不会因该参数自动断开。

## 4. 工业源码对照

从 vLLM 的 HTTP 路由层 `create_chat_completion` 追踪到 `0p3n41ServingChat.create_chat_completion`，再阅读 `chat_completion_stream_generator`，观察最后一个 `[DONE]` 是在什么条件下发出的，并与自己写的 `read_chat_stream` 逐行对照：
- [vLLM HTTP 路由入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/openai/chat_completion/api_router.py#L59)
- [vLLM SSE 流生成函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/openai/chat_completion/serving.py#L473)

## 5. 自测题

1. 如果服务端只发回 `role` 事件就断开了连接，记录中的 `status`、`first_text_ms`、`ttft_ms` 分别应该是什么？
2. 如果已经收到一部分正文后连接才断开，上述三个字段又分别应该是什么？
3. 在本地回环测试或原始日志中构造这两种异常，核对失败记录是否与预期一致。
