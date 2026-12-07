# Day 21 · 把单卡推理服务打包进 GPU 容器

把推理服务迁到另一台服务器时，宿主机与容器之间如何分工——显卡驱动由谁提供、CUDA 运行库打在哪里、数 GB 的模型权重又该如何挂载而不塞进镜像？本课基于 Day 01 的裸机基线，构建一个可重复部署的 GPU 推理容器。

**实验起点**：在两台家庭 RTX 主机上分别验证 Docker GPU 容器（宿主机配置按 [Day 00](../day-00/README.md) 执行）。沿用 Day 01 的固定模型与客户端，并记录实际 GPU 型号。

## 动手要求

1. 使用固定版本的 GPU 镜像在容器内执行 `nvidia-smi`，核对容器可见 GPU 设备与显存配额；记录宿主机驱动版本、镜像 tag/digest 以及容器内的 PyTorch 与 vLLM 版本。
2. 编写 Dockerfile 或固定官方镜像配合启动配置，显式声明 GPU 分配、宿主机模型缓存挂载路径、服务端口与 `/dev/shm` 共享内存大小，确保模型权重保存在容器镜像之外。
3. 向运行中的容器依次请求 `/v1/models`、流式对话接口和 `/metrics`；随后销毁并重建容器，验证宿主机模型缓存是否真正复用，并把“拉镜像”“首次下载权重”“权重加载到显存”三段耗时分开记录。

## 当天验收

- [ ] 提交镜像 digest、启动配置、目录挂载说明以及三个接口的真实调用记录，说明容器停止删除后哪些文件持久留在宿主机上。
- [ ] 与 Day 01 裸机部署基线对比服务就绪耗时与稳态请求延迟，并明确标注冷/热缓存状态。

延伸阅读：[vLLM 容器部署指南](https://docs.vllm.ai/en/stable/deployment/docker/) · [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/)
