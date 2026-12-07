# Day 22 · 用 Kubernetes 管理两个 CPU 服务副本

当集群里一个 Pod 异常退出时，是谁发现副本数不够、又是谁负责重新拉起并把流量切过去？在接入昂贵的 GPU 之前，先用轻量的 CPU HTTP 服务把 Kubernetes 的控制器生命周期和故障排查练熟。

**实验起点**：使用家庭双机 K3s（`home-cluster`）中的实验 namespace。如果集群尚未就绪，可先在本地 `kind` 或 Minikube 的 CPU 集群完成生命周期练习，双节点真实恢复另行验收。

## 动手要求

1. 编写 Deployment 和 Service 清单，部署两个会返回自身实例标识（如 Pod 名）的 HTTP 副本，配置 `readinessProbe`，通过 `port-forward` 发起请求并记录响应。
2. 手动删除其中一个实验 Pod，实时观察 Deployment、ReplicaSet、Pod 与 Service Endpoints 的变化并记录恢复耗时；随后修改镜像版本执行一次滚动更新，观察可用副本数的过渡过程。
3. 在实验 namespace 中主动制造两类故障：错误的镜像标签与错误的 readiness 配置，使用 `kubectl get events`、`describe` 和 `logs` 完整定位原因并修复。

## 当天验收

- [ ] 交付清单文件、可区分副本的响应记录以及故障恢复时间线，能准确说明 Scheduler、kubelet 与 Deployment/ReplicaSet 控制器各自的职责。
- [ ] 能够仅凭集群事件区分 `Pending`、`ImagePullBackOff` 与应用启动后退出（`CrashLoopBackOff`），并解释 `readinessProbe` 如何决定 Pod 是否接入 Service 流量。

延伸阅读：[Kubernetes 基础教程](https://kubernetes.io/docs/tutorials/kubernetes-basics/) · [kind 本地集群](https://kind.sigs.k8s.io/)
