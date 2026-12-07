# Day 07 导学 · PagedAttention 的逻辑块、CoW 与前缀哈希淘汰

Day 04 的 KV Cache 对每条请求使用连续张量 `[1, H_kv, S, D]`，每生成一个 token 都要 `torch.cat` 拷贝或按 `max_model_len` 预先占满显存。实测中，一条请求最终只生成 50 个 token，却按 4096 长度预留了显存，浪费率超过 98%。PagedAttention 借鉴操作系统虚拟内存分页思路，把 KV 显存切成固定大小的物理块（block），把请求看到的连续位置通过一张“逻辑块 → 物理块”的块表（block table）映射到分散的物理块。

## 1. 心智模型：块表、引用计数与空闲/可淘汰池

```text
请求 A (tokens: [10,11,12,13, 14])         物理块池 (num_blocks=4, block_size=4)
  logical 0 ───────────────────────────►   P0: [10,11,12,13]  ref=2  prefix=(10,11,12,13)
  logical 1 ────────────────────┐          P1: [14]           ref=1  prefix=None (未满尾块)
                                └──────►
请求 B (fork 后追加 20 → CoW)               P2: [14, 20]       ref=1  prefix=None (CoW 新块)
  logical 0 ───────────────────────────►   (共享 P0)
  logical 1 ───────────────────────────►   (指向 P2，不污染 A 的 P1)
                                           P3: []             ref=0  (在 free_blocks 队首)
```

三个核心数据结构：
1. **物理块池（`blocks`）**：固定 `num_blocks` 个物理块，每块最多装 `block_size`（记作 $B$）个 token，记录 `refcount`、`tokens` 和（写满后的）`prefix_hash`。
2. **逻辑块表（`block_tables[req_id]`）**：第 $k$ 个 token（0-indexed）落在逻辑块 $\lfloor k / B \rfloor$ 的块内偏移 $k \bmod B$，查表得到真实物理块号 `block_tables[req_id][k // B]`。
3. **空闲与可淘汰池（`free_blocks`）**：所有 `refcount == 0` 的物理块都按 LRU 顺序放在这里——刚释放的放队尾，最久未用的在队首。被分配时从队首取块；如果该块身上还挂着 `prefix_hash`，就在复写前先把它从 `prefix_table` 摘除（记一次 `evictions`）。

## 2. 理论边界：显存碎片上限与前缀哈希约束

1. **内部碎片上限**：只有每条请求的最后一个块可能未写满，因此单条请求最多浪费 $B - 1$ 个 token 的 KV 显存（例如 $B = 16$ 时最多浪费 15 个 token，远小于按 `max_model_len` 预留的数千 token）。
2. **外部碎片归零**：因为所有物理块等大，任意分散的空闲块都能直接拼成一条逻辑序列，无需搬移已有张量。
3. **前缀哈希的链式语义**：第 $i$ 个逻辑块的 KV 不仅取决于本块的 $B$ 个 token，还取决于它之前的所有历史 token（因为因果注意力依赖全部上文）。因此前缀哈希必须覆盖 `tokens[0 : (i+1)*B]` 整段前缀，而且一旦第 $i$ 块未命中，后续块 $i+1, i+2, \dots$ 也不可能命中。
4. **为什么只缓存满块**：未写满的尾块后面还会继续追加不同请求的 token，若把它放进共享前缀表，后续追加会频繁触发 CoW 或造成表项失效；vLLM 的自动前缀缓存（APC）同样只对写满的块建哈希索引（这会在 Day 10 的块对齐实验里直接观察到）。
5. **适用边界**：本课在 CPU 上验证控制面数据结构和守恒不变量，不分配真实 GPU KV Tensor，也不含 PagedAttention CUDA kernel 的访存开销（留待 Day 08/09 真机引擎与 Day 14/16 profiling）。

## 3. 手算例：4 物理块、块大小 4 的完整演化

初始：`num_blocks = 4`，`block_size = 4`，`free_blocks = [0, 1, 2, 3]`。

| 步骤 | 操作 | `block_tables` | 各物理块 `refcount` | `free_blocks` | 说明 |
|---|---|---|---|---|---|
| 1 | `allocate("A", [10,11,12,13,14])` | `A:[0, 1]` | `P0:1, P1:1, P2:0, P3:0` | `[2, 3]` | P0 写满，登记前缀 `(10,11,12,13)`；P1 为未满尾块 |
| 2 | `fork("A", "B")` | `A:[0,1], B:[0,1]` | `P0:2, P1:2, P2:0, P3:0` | `[2, 3]` | A、B 共享 P0 和未满尾块 P1 |
| 3 | `append_token("B", 20)` | `A:[0,1], B:[0,2]` | `P0:2, P1:1, P2:1, P3:0` | `[3]` | P1 的 `ref=2`，触发 CoW：取 P2 拷贝 `[14]` 再追加 `20`，P1 减引用 |
| 4 | `free("A")` | `B:[0, 2]` | `P0:1, P1:0, P2:1, P3:0` | `[3, 1]` | P0 仍有 B 引用不回收；P1 归零回到队尾 |
| 5 | `free("B")` | `{}` | 全部 `0` | `[3, 1, 0, 2]` | P0 归零回队尾，仍留在 `prefix_table` 等待下条请求命中 |

每一步都满足：`active + free == 4`。

## 4. 代码走读与实验运行

在 [starter/exercise.py](starter/exercise.py) 中实现 `KVBlockManager`，完成后与 [reference/exercise.py](reference/exercise.py)（指向 [kv_blocks.py](../../src/mini_engine/kv_blocks.py)）运行同一套单测：

- **OOM 原子回滚的关键**：`allocate` 可能需要连续拿多个块（例如需要 3 块但只剩 2 块）。如果前 2 块已经改了 `refcount`、`free_blocks` 和 `prefix_table`，到第 3 块才抛出 `OutOfBlocksError`，必须把前 2 块的所有改动完整恢复，否则会静默泄漏物理块。
- **CoW 触发条件**：`append_token` 发现尾块未满（`len(seq) % block_size != 0`）且 `tail_blk.refcount > 1` 时，必须先取新块拷贝旧尾块内容、释放旧尾块引用、更新 `block_tables[req_id][-1]`，再向新块追加 token。若此时无空闲块，直接抛 `OutOfBlocksError` 且原表不变。

```bash
make test DAY=07
make lab DAY=07 IMPL=reference
```

## 5. 工业源码对照

- Nano-vLLM（Day 08 深入追踪）：`nanovllm/engine/block_manager.py` 中的 `BlockManager.allocate`、`can_append`、`may_append`、`deallocate` 与 `hash_to_block_id`。
- vLLM V1（Day 09 深入追踪）：`vllm/v1/core/kv_cache_manager.py` 与 `block_pool.py` 中的 `BlockPool`、`FreeKVCacheBlockQueue` 和 `cached_block_hash_to_block`。

## 6. 故障排查、自测与挑战

- **常见 bug**：
  1. 命中一个 `refcount == 0` 的缓存块时，只做了 `refcount += 1`，忘记把它从 `free_blocks` 移出，导致同一物理块稍后又被当成空闲块分给别人；
  2. `allocate` 中途 OOM 抛出异常时，没有恢复已经增加的 `refcount` 或已淘汰的旧前缀索引；
  3. 块写满后直接用“本块 4 个 token”做哈希而没带前面所有块的累积前缀，导致不同上文的同内容后缀错误复用。
- **自测**：假设 `num_blocks = 3, block_size = 2`，先后执行 `allocate("r1", [1,2,3,4])`、`free("r1")`、`allocate("r2", [1,2,3,4,5])`。此时 `prefix_hits` 是多少？还能不能再为 `"r3"` 分配 `[9,9]`？
- **挑战**：在 `make lab DAY=07` 的随机长跑中，将 `num_blocks` 设为 `8`、`16`、`32`，对比不同前缀复用比例下 `prefix_hits`、`evictions` 和 `oom_failures` 的变化，观察缓存容量过小时出现的“缓存抖动（thrashing）”现象。
