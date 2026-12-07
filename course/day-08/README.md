# Day 08 · 在 Nano-vLLM 中跟踪一轮真实调度

**[先读本课的源码走读、调用链图与实操细节](lesson.md)** · [实验记录协议](../../docs/experiment-protocol.md)

Day 06 和 Day 07 我们在离线环境里分别实现了批处理调度器与 KV 块管理器。本课把这两个组件放回一个结构精简（全仓仅千余行 Python）、可以在单张 GPU 上真实运行的推理引擎（Nano-vLLM）中，找到队列调度、块表分配、抢占与真实 Attention 计算真正衔接的代码位置。

**实验起点**：需要一台已分配单张 NVIDIA GPU 的 Linux 节点（见 [Day 00](../day-00/README.md)），克隆固定版本的 [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 并使用独立 Python 环境；模型权重沿用 Day 01 固定 revision 的 `Qwen/Qwen3-0.6B`。本课不设虚拟 CPU 练习，验收以 GPU 真机源码记录与调度日志为准。

## 动手要求

1. **环境与基线验证**：在独立目录克隆 Nano-vLLM，记录 `git rev-parse HEAD`、PyTorch/CUDA 版本与显卡型号；使用固定本地权重路径跑通最小 greedy 推理脚本，保存基线输出 token ID 序列。
2. **完整源码走读**：沿 `LLMEngine → Sequence → Scheduler → BlockManager → ModelRunner → Attention` 逐文件定位关键类与方法，标出 Prefill 与 Decode 在“调度决策”和“GPU 计算”两个层面分别在哪里分叉，并把它们与你 Day 06、Day 07 的实现逐项对照。
3. **最小调度探针**：在 `Scheduler.schedule()` 返回前仅增加一处只读日志输出（不改动任何调度或计算逻辑），按轮次打印：
   - 轮次编号 `step`、当前阶段 `is_prefill`；
   - 本轮选中的序列 ID、各自 `num_tokens` / `num_cached_tokens`；
   - `BlockManager` 当前已分配块数与空闲块数（核验两者之和恒等于总块数）。
4. **双请求长度对照与无侵入核验**：输入一短一长两条 prompt（例如一条 `max_tokens=8`、一条 `max_tokens=32`，`temperature=0`），观察短请求在哪一轮完成并立刻释放物理块；对比加日志前后的生成 token ID 序列，确认逐位完全一致。

## 当天验收

- [ ] 交付固定源码 commit、最小日志补丁 `git diff`、GPU 运行命令及完整调度日志（标注设备与模型 revision）。
- [ ] 能仅凭源码路径和本轮日志，完整还原某一轮调度从“选中序列 → 分配/检查块表 → 组装 `slot_mapping`/`block_tables` → GPU 前向 → 采样回写”的调用顺序。
- [ ] 写出 Nano-vLLM 相对工业版 vLLM（Day 09）的三项核心简化假设（例如调度阶段互斥、无独立 HTTP/IPC 进程、无 Chunked Prefill 混跑等），并说明这些简化在哪些真实线上场景会遇到瓶颈。

延伸阅读：[Nano-vLLM 仓库](https://github.com/GeeeekExplorer/nano-vllm)
