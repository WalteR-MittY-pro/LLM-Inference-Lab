# Day 27 · 跟踪 llm-d 与 Inference Extension 的端点选择

普通 Kubernetes Service 只需要挑出一个 `Ready` 的 Pod 转发流量，但大模型推理服务还需要知道每个候选副本当前排了多少请求、显存里缓存了哪些前缀。本课追踪 `llm-d` 与 Gateway API Inference Extension 在转发前增加的端点评分选择过程。

**实验起点**：`home-cluster` 家庭双机 K3s，固定 `llm-d` release，先核对 Gateway、`InferencePool` 与实验 namespace 权限，从已验证的小模型双副本开始。

## 动手要求

1. 梳理 `InferencePool`、Gateway、Endpoint Picker（EPP）以及各 scoring 插件的分工；沿单条请求画出“构建候选端点集合 → 过滤 → 逐项打分 → 选定转发”的执行顺序。
2. 使用包含共享前缀和热点会话的负载，对比轮询、`load-aware` 和 `prefix-aware` 三种策略下的目标端点分布；记录队列长度、缓存命中率与 TTFT，并核对 EPP 的实际选择日志。
3. 若集群级组件暂无法部署，基于固定版本源码编写一个可单元测试的简化评分函数，输入候选端点状态并输出打分与选择结果；同时从状态来源、部署前提和可观测信号三个维度，总结 `llm-d` 与 Day 26 Dynamo 的异同。

## 当天验收

- [ ] 交付可复现的路由对比实验或最小评分函数实现，并清晰区分“源码推导”“离线模拟选择”与“双副本真实转发”三类证据。
- [ ] 为 Day 28 选定一套可接入双副本的路由后端，并说明如何在不信任路由自报日志的情况下，从后端日志独立核验其选点决策。

延伸阅读：[llm-d 项目](https://github.com/llm-d/llm-d) · [Gateway API Inference Extension](https://gateway-api-inference-extension.sigs.k8s.io/)
