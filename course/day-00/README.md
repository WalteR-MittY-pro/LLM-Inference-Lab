# Day 00 · 环境准备：家庭 RTX 双机与云端 H200

本课在进入 Day 01 之前完成，目标是确认每台可用机器实际具备哪些硬件、软件和权限条件，并留下带独立 Run ID 的环境盘点记录和能力状态表。家庭集群和云端多卡无需一次性配齐，可以先在任意一张授权 GPU 上跑通基础链路，其余环境在后续课程中按需准备。

相关文档：[28 天课程](../README.md) · [软件环境](../../environments/README.md) · [实验协议](../../docs/experiment-protocol.md)

## 1. 实验环境划分与职责边界

```mermaid
flowchart TD
  DEV[开发端：Git / SSH / kubectl / Benchmark] --> HOME
  DEV --> CLOUD
  subgraph HOME[家庭私有实验室：原生 Linux 优先]
    A[RTX 4080 SUPER（型号待核对）<br/>K3s Server + Worker]
    B[RTX 4070 Ti SUPER<br/>K3s Agent + Worker]
    A <-->|LAN Ethernet| B
    R[Router / Prometheus / Grafana] --> A
    R --> B
  end
  subgraph CLOUD[平台管理的 H200 容器]
    C[2–3 张分配 GPU<br/>用户态 vLLM / PyTorch / NCCL]
  end
  R -.仅应用层 API，经授权 SSH Tunnel.-> C
```

| Profile | 适用课程与实验 | 权限与使用边界 |
|---|---|---|
| `home-4070` | 模型原理、Mini Engine、CUDA/Triton | 单卡；优先原生 Linux，WSL2 可承担单卡练习 |
| `home-4080` | 同模型基线、异构 GPU 性能对照 | 暂按 4080 SUPER 规划，具体型号以实测为准 |
| `home-cluster` | 双节点 K3s、GPU Pod、llm-d、监控、故障恢复 | 仅限个人拥有管理权限的主机与集群 |
| `cloud-h200-single` | Hopper、FP8、KV Cache、Prefill/Decode、Profiling | 仅限 SSH 容器用户态，禁止修改宿主机配置 |
| `cloud-h200-multi` | TP/DP、NCCL、P/D 分离 | 优先申请两卡同容器（第三卡可选）；权限与链路均需实测 |
| `hybrid` | 异构/混合云路由与 Agent 工作负载 | 仅限应用层 API 连通，不跨公网执行 TP 或传输 KV |

需要区分两个概念：`ENV` 指定的是 Python 软件依赖环境，`PROFILE` 描述的是硬件、网络与权限边界，二者相互独立。Profile 配置文件中标注的 GPU 数量是实验目标，不是实测结果；容器内的 `root` 不等同于宿主机 `root`，也不能仅凭 NVML 看到的设备数量来推断平台实际授权。

## 2. 只读环境盘点（不阻塞 Day 01–05）

从仓库根目录运行盘点命令。探测脚本只依赖 Python 3.9+ 标准库，不会安装软件或修改系统配置，也不会输出 SSH 凭证、IP 或 GPU UUID。加上 `--torch` 后，会额外检查当前 Python 环境中的 PyTorch CUDA 可见性。每次运行必须写入新路径，避免覆盖历史文件；若准备公开提交记录，请先检查其中是否包含设备型号等硬件信息。

```bash
LAB=environments/lab-topology
python "$LAB/scripts/doctor.py" --profile home-4070 --torch
python "$LAB/scripts/doctor.py" --profile home-4080 --torch
# 在云端平台分配的容器内部运行：
python "$LAB/scripts/doctor.py" --profile cloud-h200-multi --torch \
  --output runs/day00-h200-001/environment.json
```

通过仓库统一的 `make` 入口保存正式运行记录：

```bash
make doctor ENV=pytorch PROFILE=cloud-h200-multi ARGS="--torch"
make lab DAY=00 ENV=pytorch PROFILE=cloud-h200-multi
# 在平台明确分配给当前容器的 GPU 上执行真实 CUDA 运算
make lab DAY=00 ENV=pytorch PROFILE=cloud-h200-single ARGS="--smoke cuda"
# 安装并启动 Day 01 固定模型服务后，在同一节点发出一次真实请求
make lab DAY=01 ENV=cpu PROFILE=cloud-h200-single IMPL=reference ARGS="--warmup 0 --repeat 1"
```

盘点结果中的四种状态含义不同：
- `observed`：成功读取到设备或系统资源信息；
- `untested`：尚未运行对应的冒烟测试，无法确认是否可用；
- `blocked`：探测或冒烟尝试被权限、网络或环境限制阻塞；
- `passed`：实际执行了冒烟测试并通过断言。

说明：`inventory` 运行成功只表示盘点本身执行完毕。上述三个 `doctor.py` 命令应分别在对应的真实主机上运行，不要在同一台机器上模拟多种环境；`runs/day00-h200-001` 仅为示例路径，重跑时应使用新目录；`--torch` 需在已安装 PyTorch 的环境中执行。

在拥有授权的终端中，还可以手动查看以下信息：`nvidia-smi -L`、`nvidia-smi topo -m`、`nvidia-smi nvlink -s`、`df -h /dev/shm`、`ulimit -l`（注意输出中可能包含真实 UUID 和主机标识）。如果云平台屏蔽了部分命令，如实记录失败原因即可，不要尝试修改驱动或扩大可见设备范围。此外，`torch.cuda.is_available()` 为 `True` 仅说明 PyTorch 能看到设备，不能证明 CUDA 计算、NCCL 通信、P2P、RDMA 或 Profiler 计数器都可用。

**Day 00 最低通过条件**：至少在一个授权 GPU 环境中，跑通一次真实的 PyTorch CUDA 运算和一次 Day 01 的 vLLM API 流式请求，保留对应的两个独立 Run ID 以及服务端启动日志。其余环境可在前三周并行准备，遇到受限项直接记录阻塞原因。

单行 CUDA 计算验证命令示例：

```bash
python -c 'import torch; x=torch.arange(8,device="cuda"); assert x.sum().item()==28; print("CUDA smoke passed")'
```

## 3. 家庭网络与 Linux 准备

两台家庭主机建议安装原生 Ubuntu 22.04/24.04 LTS，设置不同的 hostname，并通过路由器 DHCP 保留固定内网地址、使用有线 LAN 连接。如果目前使用 Windows/WSL2，无需立即重装：单卡练习和 CPU 版 Kubernetes 都可以先运行，但双节点 GPU K3s 需要原生 Linux 或经过独立验证的 GPU 虚拟化方案。操作前请做好备份。

部署前先确认两台主机的 CPU、内存与磁盘余量：将内存更宽裕、运行更稳定的主机作为 K3s 控制平面（Server），另一台作为 Agent（双节点不构成高可用控制平面）。为 Pod 和 Service 选择不与局域网或 VPN 网段冲突的 CIDR。使用 `ip -br addr`、`ip route`、`ethtool <iface>` 和 `iperf3` 检查实际链路质量（仅在自有主机确认后安装工具）：

```bash
sudo apt update
sudo apt install openssh-server iperf3 ethtool
sudo systemctl enable --now ssh
# 主机 A（在可信局域网内临时启动）：
iperf3 -s -B <HOST_A_LAN_IP>
# 主机 B：
iperf3 -c <HOST_A_LAN_IP> -t 10
iperf3 -c <HOST_A_LAN_IP> -t 10 -R
ping -c 20 <HOST_A_LAN_IP>
```

尖括号中的内容为占位符，执行时需替换为真实值。测试结束后关闭 `iperf3` 服务端，记录延迟和双向有效带宽。防火墙仅放行实验设备所需的局域网通信，不对外网开放，具体端口要求参见 [K3s 网络要求](https://docs.k3s.io/installation/requirements)。

## 4. Docker 与 GPU 容器（Day 21 之前完成）

根据当前主机的驱动和操作系统版本，按官方文档安装组件：[Docker Ubuntu 安装指南](https://docs.docker.com/engine/install/ubuntu/)、[NVIDIA Container Toolkit 安装指南](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)。先验证宿主机 `nvidia-smi` 正常，再验证 Docker GPU 容器。以下命令仅在拥有管理权限的家庭主机上执行（执行会重启 Docker，操作前请确认没有需要保留的运行中容器）：

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
# CUDA_IMAGE 需替换为已核对兼容的 NVIDIA CUDA 镜像完整 digest
sudo docker run --rm --gpus all "$CUDA_IMAGE" nvidia-smi
```

镜像版本以仓库中锁定的 vLLM 版本及官方兼容矩阵为准，不要使用 `latest` 标签；拉取指定版本后，运行 `docker image inspect` 记录 `RepoDigests`。`--gpus all` 仅用于各配有一张卡的自有家庭主机，禁止在云端平台容器内使用。另需注意，K3s 默认使用独立的 containerd，Docker GPU 容器跑通不代表 Kubernetes Pod 也能调度 GPU。

## 5. 家庭 K3s 与 GPU Device Plugin（Day 22–23）

安装前请查阅 [K3s 官方 Quick Start](https://docs.k3s.io/quick-start)。根据兼容矩阵为两台主机固定相同的 `INSTALL_K3S_VERSION`，并确保在启动 K3s 之前已经安装好 NVIDIA Container Toolkit/Runtime，避免安装过程覆盖已有的 containerd 配置。

在主机 A（确认没有需要保留的旧 K3s 集群）上执行：

```bash
# 先设置并核对正式版本号，例如 vX.Y.Z+k3sN
: "${K3S_VERSION:?set verified K3s version}"
curl -fsSL https://get.k3s.io -o install-k3s.sh
# 阅读脚本、核对版本与网络要求后再执行
sudo env INSTALL_K3S_VERSION="$K3S_VERSION" sh install-k3s.sh
sudo k3s kubectl get nodes
```

从主机 A 获取 agent join token（属于敏感凭据，不要提交到 Git 或粘贴到日志）。在主机 B 上设置相同的 `K3S_VERSION` 和 `HOST_A_IP`，通过安全通道将 token 写入主机 B 上仅 root 可读的持久文件，并将 `AGENT_TOKEN_FILE` 指向该文件的绝对路径：

```bash
: "${K3S_VERSION:?set verified K3s version}"
: "${HOST_A_IP:?set actual LAN IP}"
curl -fsSL https://get.k3s.io -o install-k3s.sh
# 阅读脚本，仅在自有实验主机执行
: "${AGENT_TOKEN_FILE:?set path of private agent token file}"
sudo test -s "$AGENT_TOKEN_FILE"
sudo env INSTALL_K3S_VERSION="$K3S_VERSION" \
  K3S_URL="https://${HOST_A_IP}:6443" K3S_TOKEN_FILE="$AGENT_TOKEN_FILE" sh install-k3s.sh
unset AGENT_TOKEN_FILE
```

保留该 token 文件并限制其权限，供 Agent 服务重启时读取。将 `kubeconfig` 复制到开发端时使用加密通道、收紧文件权限并核对证书 SAN，不要将管理员 `kubeconfig` 放进代码仓库。后续所有 `kubectl` 和 `helm` 命令均显式指定家庭集群 context（`HOME_CTX`），先做只读查询再执行变更：

```bash
: "${HOME_CTX:?set exact home kube context}"
kubectl --context "$HOME_CTX" get nodes -o wide
kubectl --context "$HOME_CTX" get runtimeclass
# 确认两台均为自有节点，且存在 nvidia 或兼容的 runtimeClass
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
helm repo update
helm search repo nvdp/nvidia-device-plugin --versions
```

如果集群中已经存在 Device Plugin 或 GPU Operator，直接复用即可，不要重复安装。否则先核对 Chart 版本与 `runtimeClassName`，再执行安装：

```bash
: "${DEVICE_PLUGIN_VERSION:?set verified Helm chart version}"
helm --kube-context "$HOME_CTX" upgrade --install nvdp nvdp/nvidia-device-plugin \
  --version "$DEVICE_PLUGIN_VERSION" --namespace nvidia-device-plugin \
  --create-namespace --set runtimeClassName=nvidia
kubectl --context "$HOME_CTX" get nodes \
  -o 'custom-columns=NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'
# 核对真实节点名后再打标签
kubectl --context "$HOME_CTX" label node "$HOME_NODE_A" "$HOME_NODE_B" inference-lab/gpu-home=true
python "$LAB/scripts/doctor.py" --profile home-cluster --kube-context "$HOME_CTX"
```

`HOME_NODE_A` 和 `HOME_NODE_B` 必须设置为两个不同的真实节点名。本实验不开启 MIG、time-slicing 或 MPS，以便两张独立 GPU 分别承担调度。注意 `Allocatable` 显示的是节点可分配的 GPU 总量，而非当前空闲量。参考文档：[K3s NVIDIA Runtime](https://docs.k3s.io/advanced#nvidia-container-runtime)、[NVIDIA Device Plugin](https://github.com/NVIDIA/k8s-device-plugin)。

## 6. 家庭双副本 vLLM 部署模板

仓库内置的渲染脚本会生成一套包含 Namespace、Deployment 和 ClusterIP Service 的清单，默认配置如下：
- 每个 Pod 独占一张 GPU，双副本部署同一模型，配置硬性 Pod anti-affinity；
- 启用 Startup Probe 和 Readiness Probe，挂载 4 GiB `/dev/shm` 与临时模型缓存，禁用 ServiceAccount 自动挂载，不暴露公网端口；
- 推理参数默认为 BF16、4K 上下文、`max-num-seqs=8`、`memory-util=0.8`（需结合桌面显存余量调整；先用 0.6B 做冒烟，不保证 4B 在所有桌面环境下直接可跑）。

注意：**临时模型缓存不适合作为持久化权重存储**，Pod 重建会触发重新下载（Day 24 再引入每节点 PVC 或本地持久化存储），操作前需确保主机系统盘空间充足，并区分 GPU 显存与宿主机 `/dev/shm` 共享内存。

渲染器默认选用 `vllm/vllm-openai:v0.34.0` 的 Linux amd64 manifest digest，并从 [Day 01 模型表](../day-01/config/revisions.json) 读取模型和 tokenizer revision，显式执行 `vllm serve`（参见 [官方镜像标签](https://hub.docker.com/r/vllm/vllm-openai/tags?name=v0.34.0)）。先在仓库根目录生成 0.6B 单副本清单，人工核对后再下发：

```bash
make render-k8s ARGS="--model Qwen/Qwen3-0.6B --replicas 1" > /tmp/inference-lab-manifest.json
# 审阅生成的清单，确认目标 context 与已有资源（若有冲突先合并，不要直接覆盖）
kubectl --context "$HOME_CTX" get namespace inference-lab
# 首次部署时 namespace 不存在属于正常现象
kubectl --context "$HOME_CTX" apply -f /tmp/inference-lab-manifest.json
kubectl --context "$HOME_CTX" -n inference-lab rollout status deployment/vllm-home-lab --timeout=30m
kubectl --context "$HOME_CTX" -n inference-lab get pods -o wide
kubectl --context "$HOME_CTX" -n inference-lab port-forward --address 127.0.0.1 svc/vllm-home-lab 8000:8000
# 另一个终端
curl -fsS http://127.0.0.1:8000/v1/models
```

切换到 4B 时，传入 `--model Qwen/Qwen3-4B` 重新渲染（模型与 tokenizer revision 会自动同步更新）。确认第二张 GPU 空闲后，再执行扩副本命令：`kubectl --context "$HOME_CTX" -n inference-lab scale deployment/vllm-home-lab --replicas=2`，并通过节点分布和逐 Pod 请求确认两张 GPU 均在工作。

需要特别注意：`kubectl port-forward svc/...` 通常只绑定到单个 Pod，**不能用它来测试双副本 Service 的负载均衡**。要验证双副本分发，请分别转发两个 Pod 的本地端口并在本地 Router 中轮询，或在集群内使用经授权的客户端/Gateway，同时记录每次请求实际命中的后端 ID。

双卡环境下没有第三张卡可用于滚动更新，因此使用 `Recreate` 策略会产生短暂中断，Day 25 会专门将其作为冷启动与可用性实验观察。未配置鉴权的 ClusterIP 仍可被集群内其他 Pod 访问，仅限可信私有集群使用（共享环境须补齐 API key、网络隔离与 RBAC/TLS），禁止暴露 NodePort 或公网入口。清理资源时先核对标签和归属，仅删除本次创建的 Deployment 和 Service，不要无条件删除共享 namespace。

## 7. 云端 H200：遵守平台边界（Day 18–20）

在云端只使用平台提供的 SSH 容器及用户态 Python/CUDA/推理工具链。保留平台分配的 `CUDA_VISIBLE_DEVICES`，不要通过设备文件或修改环境变量扩大可见卡范围。优先申请同容器分配 2–3 张完整 GPU 的实例；如果平台只提供多个单卡容器，仅在平台明确允许跨容器网络或 IPC/RDMA 时才开展跨节点实验。

确认当前容器已分配两张 GPU 后，运行 NCCL 正确性冒烟：

```bash
# 仅验证两进程 AllReduce 数值正确性，不是带宽测试
# torchrun 来自课程已安装的 PyTorch 环境；保留平台 CUDA_VISIBLE_DEVICES
make lab DAY=00 ENV=pytorch PROFILE=cloud-h200-multi ARGS="--smoke nccl --gpus 2"
```

冒烟通过仅证明两进程通信计算正确，不能说明 NVLink 带宽已打满。后续应使用官方 [NCCL Tests](https://github.com/NVIDIA/nccl-tests) 测量不同消息大小下的带宽和延迟，并记录实际 P2P 拓扑。如果 `nsys`、`ncu` 因权限不足无法采集，如实保留报错信息并改用 CUDA Events 或 PyTorch Profiler，不要修改宿主机计数器权限或申请特权容器。

多卡实验安排如下：
- **Day 19**：在同模型、同版本、同负载、同精度下对比 Qw3n3-32B BF16 的 TP1、TP2 和两个 TP1 副本，汇报每卡 Goodput 与资源占用（同容器 TP2 可用 vLLM 的 multiprocessing 后端，具体参数以锁定版本 `--help` 为准）；
- **Day 20**：对比两个聚合副本与 1P1D；若连接器、网络或权限受限，记录 `blocked`，改做单卡 Chunked Prefill / Prefix Cache 以及家庭 LAN KV 传输成本实验，并注明两者不等价；三卡优先用于 1P2D、2P1D 或三副本，不默认做 TP3。

## 8. 混合云：仅通过应用层 API 联接（Day 28）

当家庭主机有权连接云端容器时，在云端启动 Day 01 固定版本的 vLLM（监听 `127.0.0.1:8000`），然后在运行 Router 的家庭主机上建立经授权的 SSH Tunnel：

```bash
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:18000:127.0.0.1:8000 "$CLOUD_SSH_ALIAS"
# 另一终端验证隧道可达
curl -fsS http://127.0.0.1:18000/v1/models
```

按平台实际的 SSH 端口、跳板机与转发策略调整命令，不要关闭 SSH host key 验证，也不要将私钥、token 或平台地址提交到 Git。如果平台禁用端口转发，改用平台授权的 API 代理，或分别在两端独立运行同一份基准测试，不要绕过限制。Router 初期运行在建立隧道的宿主机上（注意容器 Pod 的回环地址与宿主机回环地址不同）。家庭与云端不合并为同一个 K8s 集群，也不跨公网执行 TP 或 KV 传输。只有当平台提供授权的弹性资源申请 API 时，才算真正的 Cloud Burst；否则属于预分配云端服务的路由切换实验。

两端服务就绪并建好转发后，在家庭宿主机执行混合路由回放：

```bash
make lab DAY=28 ENV=cpu PROFILE=hybrid IMPL=reference ARGS="--home-port 8000 --cloud-port 18000 --route round-robin"
```

再分别使用 `--route home` 和 `--route cloud` 重放同一份负载，保留全部三个 Run ID（`round-robin` 模式至少包含两条请求）。每行记录中的 `backend` 仅表示选中的本地转发端口，必须与家庭 Pod 和云端容器的服务日志一一对应，才能确认真实处理节点。两端须固定相同的模型 ID、模型与 tokenizer revision、生成参数及缓存状态。回放器只连接两个不同的本机回环端口，并拒绝跟随 HTTP 重定向；本地回环 fixture 只能用于验证客户端代码路径，不能替代真实服务验收。

<a id="environment-map"></a>
## 9. 逐日实验环境与降级方案

| 课程天数 | 默认实验环境 | 验收方式与受限降级方案 |
|---|---|---|
| Day 01–05 | `home-4070` 或任意可用 GPU | CPU 数值正确性 + 真实 CUDA/API 调用；不依赖集群 |
| Day 06–12 | 家庭单卡 + H200 单卡 | KV Cache、Prefill/Decode、调度、前缀复用；可用 Qw3n3-4B 做跨卡对照 |
| Day 13–17 | RTX + H200 | CUDA/Triton、FlashAttention/FlashDecoding、BF16/FP8、投机解码；先做后端兼容性检查 |
| Day 18–20 | H200 多卡 | NCCL、TP/DP、P/D 分离；受限记 `blocked`，家庭 LAN 通信作为独立实验 |
| Day 21–25 | `home-cluster` | Docker、K3s、GPU Pod、Helm、监控与扩缩容；无 GPU K8s 时先做 CPU 编排并标注 GPU 部署未验收 |
| Day 26 | H200 容器用户态 | 版本支持时运行 Dynamo，否则做源码走读或单进程路由实验 |
| Day 27 | `home-cluster` | llm-d / Gateway API Inference Extension；先跑通双副本，再测 cache-aware 路由 |
| Day 28 | `hybrid` | 同模型同负载的 home/cloud 路由对照；网络不通则分环境实测，不冒充在线混合路由 |

每次变更网络、GPU、模型或引擎版本后，都需要重新建立基线，并记录实际分配 GPU 数量、CUDA 可见数量、拓扑、驱动、框架与模型 revision、功耗/共享干扰、输入输出长度及缓存状态。始终区分理论推算、模拟结果与真实测量；跨卡差异不能简单归因于架构，跨网络差异也不能只归因于互连带宽。

## 自测与验收

- [ ] 说明为什么“NVML 看到两张卡”“平台分配两张卡”“两个 rank 正确完成求和”分别属于不同层级的证据。
- [ ] 提供任意授权 GPU 上 CUDA 求和与 Day 01 流式响应的两个独立 Run ID（设备未到位时记录阻塞原因，先完成 CPU 课程）。
- [ ] 在家庭集群保存单/双副本清单、Pod 节点分布以及分别直连各 Pod 的响应记录，并核对镜像 digest、模型 revision 与 kube context。
- [ ] 多卡实验保存双 rank 的 AllReduce 结果，并用独立的 NCCL Tests 测带宽；混合路由保存 `home`/`cloud` 路由记录及两侧服务端日志证据。

**思考题**：当家庭 ClusterIP Service 通过单次 `port-forward` 就能返回成功响应时，设计一种不依赖 Service DNS 名称的观测方法，证明第二个 Pod 也确实处理了请求。
