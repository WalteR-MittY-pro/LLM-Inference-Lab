# Day 24 · 用 Helm、持久化存储与 Gateway 发布模型服务

线上发布模型服务有两个基本要求：权重还没加载完之前不能接入用户流量，Pod 重建之后也不能每次从头下载几个 GB 的权重。本课把模型部署配置工程化，补齐参数化打包、权重持久化与统一入口网关。

**实验起点**：家庭 K3s 上 Day 23 已跑通的清单、可用的 StorageClass、经授权的 Gateway/Ingress 以及两张 RTX GPU 配额。

## 动手要求

1. 将镜像 digest、模型 revision、GPU 申请量、TP 度、副本数、端口、PVC 名称和探针参数抽离为 Helm `values.yaml`；使用 `helm template` 渲染并核对 GPU 请求数与推理并行参数是否一致。
2. 为模型缓存挂载 PVC，记录所用的访问模式（如 `ReadWriteOnce`）及跨节点调度限制；完成一次模型加载、Helm release 更新、删除重建 Pod 与版本回滚，验证权重复用效果与就绪探针行为。
3. 通过 Gateway 测试鉴权、SSE 流式透传、超时与客户端主动取消：鉴权凭据通过实验 Secret 注入，验证客户端断开连接后服务端请求能及时释放，同时记录限流配置与触发时的返回码。

## 当天验收

- [ ] 交付 Helm Chart、可复现的 `values.yaml`、安装与回滚命令、重建 Pod 后的权重复用证据，以及一次经由 Gateway 完成的真实流式调用记录。
- [ ] 用集群事件证明权重加载期间未承接外部流量；验证无凭据请求会被拒绝，且服务与网关日志中未明文输出凭据。

延伸阅读：[Helm 官方文档](https://helm.sh/docs/) · [Kubernetes 持久卷](https://kubernetes.io/docs/concepts/storage/persistent-volumes/) · [Gateway API](https://gateway-api.sigs.k8s.io/)
