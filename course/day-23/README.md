# Day 23 · 让 Kubernetes 把 GPU 调度给推理 Pod

节点上 `nvidia-smi` 能看到显卡，并不等于 Kubernetes 里的 Pod 已经成功申请并拿到了这张卡。本课从节点扩展资源上报一路追到容器内完成第一次真实模型输出。

**实验起点**：`home-cluster` 的两台家庭 RTX Linux 节点。操作前先核对集群现有的 Device Plugin/Operator、`runtimeClass` 与实验 namespace；从 [Day 00 渲染清单](../day-00/README.md) 的单副本部署起步。

## 动手要求

1. 查看集群节点的 `capacity`、`allocatable`、已申请资源量以及 namespace 配额；记录实际的 GPU 扩展资源名（如 `nvidia.com/gpu`）、节点标签、taint 与可用区信息。
2. 先运行一个最小 GPU 测试 Pod 验证容器内设备可见，再用 Day 21 验证过的推理镜像申请同一 GPU 资源，并配置适合模型加载耗时的 Startup Probe 与 Readiness Probe。
3. 保留从调度、拉取镜像、加载权重到 Pod 变为 `Ready` 的完整事件记录；通过 Service 发起真实流式推理请求，核对返回的模型 ID、回答内容以及实际承载请求的节点名。

## 当天验收

- [ ] 提交 GPU Pod/Deployment 清单、容器内设备检查输出、生命周期事件记录与真实流式回答，说明节点 `allocatable`（可分配总量）与当前空闲 GPU 数量的区别。
- [ ] 结合具体的 `FailedScheduling` 事件，说明如何区分 GPU 资源不足、节点亲和性不匹配与命名空间配额受限（若当前仅有 CPU 集群，本日 GPU 验收如实标为待测）。

延伸阅读：[Kubernetes GPU 调度文档](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) · [NVIDIA GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/)
