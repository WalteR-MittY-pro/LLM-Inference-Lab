# Day 01 · 在 GPU 上部署 Qw3n3 并打通流式调用

**[先读本课的原理、图示、走读与自测](lesson.md)** · [实验记录协议](../../docs/experiment-protocol.md)

本课的目标是把一个模型服务跑起来，并从另一个终端发起流式请求，看到回答逐段返回。我们先用 Qw3n3-0.6B 跑通完整链路，再用同一套配置切换到 Qw3n3-4B。完成本课后，遇到调用失败时，你应该能够区分问题出在显卡驱动、模型加载、服务未就绪还是客户端代码。

## 一次请求经过哪些环节

假设团队在内网搭建了一个问答页面：页面只发送模型名和问题，模型权重常驻服务器显存。本课由你在两个终端里分别扮演服务端和客户端，观察完整路径：

```text
终端 B（客户端）                         终端 A（vLLM 服务端）                 NVIDIA GPU
用户问题 → build_request → HTTP POST → 对话模板、tokenizer → 调度、模型前向 → 输出 logits
逐段打印正文 ← read_chat_stream ← SSE ← token 解码为文本 ← 采样、继续生成 ← 下一步前向
```

这条链路涉及的几个基础组件各有分工：
- **显卡驱动**：让操作系统和用户态程序能够访问 GPU 设备；
- **PyTorch（CUDA 版）**：提供 GPU 张量运算，底层调用 cuBLAS 等数学库；
- **vLLM**：加载 Safetensors 权重、管理显存和 KV Cache，并调度每个请求何时执行前向计算；
- **Tokenizer**：把输入文本编码成 token ID，再把模型生成的 token ID 解码回文本；
- **Hugging Face 仓库**：存放模型权重、配置文件和 tokenizer 文件；
- **CUDA Toolkit**：提供 `nvcc` 等编译器和开发工具（Day 13 编写 CUDA Kernel 时会用到，本课直接使用预编译包）。

排查环境问题时，需要分别查看 `nvidia-smi` 显示的驱动支持上限、`torch.version.cuda` 显示的 PyTorch 编译版本以及 `nvcc` 的工具链版本——三者含义不同，不能混为一谈。

## 1. 在分配到 GPU 的 Linux 节点准备环境

以下步骤面向原生 Linux、Bash 和支持 BF16 的 NVIDIA GPU。请确保两个终端登录在**同一台计算节点**，第二个终端通过本机回环地址访问服务。保持平台分配的 `CUDA_VISIBLE_DEVICES` 不变，两个模型在同一张卡上先后运行。

```bash
git clone https://github.com/WalteR-MittY-pro/LLM-Inference-Lab.git llm-inference-lab
cd llm-inference-lab/course/day-01
mkdir -p runs
SESSION=$(mktemp -d "$PWD/runs/session-1127")
printf '第二个终端设置 SESSION=%s\n' "$SESSION"
git rev-parse HEAD > "$SESSION"/course-commit.txt
nvidia-smi -L | tee "$SESSION"/gpu-list.txt
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv | tee "$SESSION"/gpus.csv
nvidia-smi topo -m | tee "$SESSION"/topology.txt
```

记录当前卡的型号、总显存与空闲显存、是否为 MIG 分片、其他可用卡是否同机、节点间网络以及模型缓存所在磁盘。如果 `nvidia-smi` 本身执行失败，先确认当前终端是否位于已分配 GPU 的计算节点上。

安装依赖前，确认机器已安装 `git`、`curl`、`uv` 且能访问软件源与模型仓库。运行 `uv --version` 检查（未安装可参考 [uv 官方安装说明](https://docs.astral.sh/uv/getting-started/installation/) 安装到用户目录）。空间方面，固定的 0.6B 快照包含 751,632,384 个 BF16 元素，权重本身约 1.50 GB；4B 权重粗估约 8 GB，磁盘需额外预留依赖包、内核缓存和临时文件空间。如需更改模型下载目录，请在启动前设置 `HF_HOME`。

```bash
make -C ../.. setup ENV=vllm
source ../../environments/vllm/.venv/bin/activate
vllm download-kernels
uv pip freeze > "$SESSION"/python-packages.txt
python - <<'PY' | tee "$SESSION"/torch.txt
import torch
print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda)
assert torch.cuda.is_available(), "PyTorch 当前看不到 CUDA 设备"
print("GPU", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
print("CUDA tensor", (torch.ones(1, device="cuda") + 1).item())
PY
```

如果终端打印出 `CUDA tensor 2.0`，说明当前 Python 环境已能在 GPU 上执行基本运算。`environments/vllm/uv.lock` 锁定了 Linux 服务端依赖，`serve.sh` 锁定了 0.6B 和 4B 的模型及 tokenizer revision。若遇到驱动与 PyTorch wheel 不匹配，带着驱动版本、`torch.version.cuda` 和具体报错对照兼容矩阵（共享节点的驱动由平台维护，参见 [vLLM 0.34.0 GPU 安装说明](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/)）。

## 2. 用 curl 验证最短调用链路

在**终端 A**（`course/day-01` 目录）启动 0.6B 服务并保持前台运行。首次启动会下载模型权重，等待日志出现监听端口提示后再操作终端 B：

```bash
set -o pipefail
bash config/serve.sh 0.6B 2>&1 | tee "$SESSION"/server-0.6B.log
```

在**终端 B** 从仓库根目录进入 `course/day-01`，先查询已加载的模型列表，再发送一条流式对话请求并保存原始 SSE 响应：

```bash
cd course/day-01
source ../../environments/vllm/.venv/bin/activate
read -r -p '把终端 A 输出的 SESSION 绝对路径粘贴到这里: ' SESSION
set -o pipefail
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"用一句话解释 KV Cache。"}],"max_tokens":128,"temperature":0,"stream":true,"chat_template_kwargs":{"enable_thinking":false}}' \
  | tee "$SESSION"/curl-0.6B.sse
```

打开保存下来的 `curl-0.6B.sse`，找到第一条非空的 `choices[0].delta.content` 以及末尾的 `data: [DONE]`。注意：一个 SSE 事件可能只包含 `role` 字段，也可能一次携带多个字符或词，因此不能把 SSE 事件条数直接当成生成的 token 数量。

## 3. 编写请求体构造与流式客户端

打开 [starter/request_body.py](starter/request_body.py)，实现 `build_request(model, prompt, max_tokens)`：
- 保留传入的模型名、用户输入和最大输出 token 数，返回与上面 `curl` 请求结构一致的字典；
- 如果 `model` 或 `prompt` 仅包含空白字符，或者 `max_tokens < 1`，抛出 `ValueError`；
- 将 `temperature` 设为 `0`，并关闭 Qw3n3 的 thinking 模式，确保两次请求在相同条件下便于对照。

这部分代码和测试只依赖 Python 标准库，在本地电脑即可直接开发和验证。初始模板会抛出 `NotImplementedError`，补全后 5 项测试应全部通过：

```bash
python -m unittest discover -s tests -p test_day01.py -v
python client.py --model Qwen/Qwen3-0.6B --record "$SESSION"/chat-0.6B.json
```

[client.py](client.py) 的执行流程是：先请求 `/v1/models` 确认服务端实际加载的模型 ID，再向 `/v1/chat/completions` 发送你构造的请求体；`read_chat_stream` 逐行解析 SSE 并将正文实时打印出来，只有在收到非空正文且看到结束标志后才写入成功记录。记录中的 `first_text_ms` 从发出 POST 前计时到收到首段非空正文，包含了本机 HTTP 和服务端处理开销；精确的逐 token 计时会在 Day 12 展开。

完成后可以对照 [参考实现](reference/request_body.py)，并用同一套测试和真实服务验证：

```bash
LAB_REFERENCE=1 python -m unittest discover -s tests -v
python client.py --reference --model Qwen/Qwen3-0.6B --record "$SESSION"/reference-0.6B.json
```

## 4. 在同一张卡上切换到 4B 模型

在终端 A 按 `Ctrl-C` 停止 0.6B 服务，确认显存已经释放，再启动 4B 服务。等终端 B 查到新模型 ID 后，使用自己的客户端实现再次提问：

```bash
# 终端 A
bash config/serve.sh 4B 2>&1 | tee "$SESSION"/server-4B.log
```

```bash
# 终端 B
curl -fsS http://127.0.0.1:8000/v1/models
python client.py --model Qwen/Qwen3-4B --record "$SESSION"/chat-4B.json
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv > "$SESSION"/after-4B.csv
```

常见故障排查方向：
- **KV Cache 空间不足**：先检查剩余显存，再尝试缩短最大长度，如 `MAX_MODEL_LEN=2048 bash config/serve.sh 4B`；如果连权重都放不下，则需要更大显存的卡。
- **模型列表正常但对话返回 404**：核对请求体中的 `model` 字段是否与 `/v1/models` 返回的 ID 完全一致。
- **连接被拒绝**：检查终端 A 末尾日志和服务监听端口。如果 8000 端口已被占用，可用 `PORT=8001` 启动，同时修改 `curl` 地址并给客户端传入 `--base-url http://127.0.0.1:8001`。

## 当天验收

- [ ] 交付设备清单、拓扑、软件版本和仓库 commit；各用一句话说明显卡驱动、CUDA Runtime、PyTorch 和 vLLM 的职责。
- [ ] 自己的实现通过全部单测；在同一张授权 GPU 上先后启动 0.6B 和 4B，两份 `chat-*.json` 中的模型名不同、回答非空、均为 `done=true`，并能对应到各自的服务端日志。
- [ ] 在原始 `curl` SSE 记录中标出首段正文和 `[DONE]`，说明为什么 `/v1/models` 成功后仍必须发一次实际生成请求。
- [ ] 在本次 `SESSION` 目录新建 `notes.md`，记下设备信息、启动参数以及一次真实遇到的问题与定位过程（单次耗时仅用于验证链路，性能对比留待 Day 12）。实验结束后用 `Ctrl-C` 释放服务。

手动部署记录按 `SESSION` 目录归档；正式基准测量从仓库根目录运行 `make lab DAY=01`，会自动保存每次成功与失败的记录。如果暂时只有 CPU 环境，可以先完成请求体、流解析和单元测试，将 GPU 实测项留空。

参考资料：[vLLM Quickstart](https://docs.vllm.ai/en/v0.34.0/getting_started/quickstart/) · [Qw3n3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [Qw3n3-4B](https://huggingface.co/Qwen/Qwen3-4B)

## 学习笔记（保留）

1. 启动模型服务由脚本封装，核心重点在于 Python 客户端的 HTTP 请求发送流程：构造字典 → 序列化为 JSON 字符串 → 编码为字节流 → 通过 `urlopen` 发送到目标 URL。
2. 流式响应的结束与异常判断逻辑：在未超时且连接保持打开时持续读取；遇到提前 EOF 属于回答中断，应报错返回；超时则报超时错误；若收到服务端返回的 `error` 事件，直接按其中的原因判定失败（此时是否收到 `[DONE]` 已无意义）；只有在未超时、无错误且收到 `[DONE]` 时，才视为正常结束。
