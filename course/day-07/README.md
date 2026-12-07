# Day 07 · 实现 KV 块分配、共享与回收

**[先读本课的原理、图示、走读与自测](lesson.md)** · [实验记录协议](../../docs/experiment-protocol.md)

在自回归生成中，输出长度事先未知。如果像 Day 04 那样为每条请求按最大长度连续预留一整块 KV 张量，会出现严重的显存预留浪费和外部碎片；同时多条请求共享同一段系统提示词时也无法复用显存。本课在 CPU 上亲手实现一个支持分页、写时复制（CoW）、前缀哈希复用与 LRU 淘汰的 KV 块管理器。

**实验起点**：纯 CPU Python 环境即可。先用“4 个物理块、每块 4 个 token”的最小例子在纸上手算映射表和引用计数，再在 [starter/exercise.py](starter/exercise.py) 中实现。

## 动手要求

1. 在 [starter/exercise.py](starter/exercise.py) 中实现 `OutOfBlocksError` 与 `KVBlockManager(num_blocks, block_size)`：
   - `allocate(request_id, prompt_tokens)`：把输入切分为定长块；整块按完整前缀元组查 `prefix_table` 命中复用，未命中则从空闲/可淘汰池取块；若中途物理块不足，抛出 `OutOfBlocksError` 并原子回滚到调用前状态。
   - `fork(src_request_id, dst_request_id)`：复制源请求的逻辑块表（包含未满尾块）并递增所有对应物理块的 `refcount`。
   - `append_token(request_id, token_id)`：未满尾块若 `refcount > 1` 则先执行写时复制（CoW）再写入；若尾块已满则分配新块；任一路径物理块不足时抛出 `OutOfBlocksError` 且不破坏原请求状态。
   - `free(request_id)`：递减该请求全部物理块的 `refcount`；归零后放入空闲/可淘汰池尾部（LRU），整块保留在 `prefix_table` 中等待复用或被淘汰。
2. 实现 `verify_invariants()`，校验：
   - `num_active_blocks() + num_free_blocks() == num_blocks` 始终成立；
   - 每个物理块的 `refcount` 精确等于所有活跃请求块表对它的引用次数；
   - `prefix_table` 中不存在悬空或未写满的块。
3. 运行单测（含 300 步随机分配/fork/追加/释放长跑不变量检验）和实验入口：

```bash
make test DAY=07
make lab DAY=07 IMPL=reference
```

## 当天验收

- [ ] 自己的 `starter/exercise.py` 通过 `make test DAY=07` 全部用例，覆盖手算例、未满尾块 CoW、前缀缓存命中、LRU 淘汰、OOM 回滚以及 300 步随机长跑守恒校验。
- [ ] 画出“4 物理块、块大小 4”例子的块映射表与 `refcount` 变化图，解释为什么逻辑上连续的 token 序列可以存放在物理上分散的显存块中，以及为什么只对“整块”做前缀哈希缓存。

延伸阅读：[PagedAttention 论文（vLLM, SOSP '23）](https://arxiv.org/abs/2309.06180)
