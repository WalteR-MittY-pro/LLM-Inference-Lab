"""Day 07 练习：Paged KV 块管理器。

要求：
实现 OutOfBlocksError 与 KVBlockManager，支持：
- allocate(request_id, prompt_tokens): 整块前缀哈希命中复用 + 新块分配 + OOM 原子回滚
- fork(src_request_id, dst_request_id): 共享全部逻辑块（含未满尾块）并递增引用计数
- append_token(request_id, token_id): 未满尾块共享写入触发 CoW，满块分配新块
- free(request_id): 释放引用；refcount 归零后进入可淘汰空闲池（整块保留前缀缓存）
- get_block_table / num_free_blocks / num_active_blocks / verify_invariants
"""


class OutOfBlocksError(RuntimeError):
    """物理块不足时抛出，且不得破坏已有状态。"""


class KVBlockManager:
    def __init__(self, num_blocks, block_size):
        raise NotImplementedError("Day 07：初始化物理块池、空闲队列与前缀哈希表")

    def allocate(self, request_id, prompt_tokens):
        raise NotImplementedError("Day 07：实现整块前缀复用、新块分配与 OOM 原子回滚")

    def fork(self, src_request_id, dst_request_id):
        raise NotImplementedError("Day 07：实现共享逻辑块与引用计数递增")

    def append_token(self, request_id, token_id):
        raise NotImplementedError("Day 07：实现尾块追加、CoW 写时复制与满块扩展")

    def free(self, request_id):
        raise NotImplementedError("Day 07：实现释放与 LRU 可淘汰回收")

    def get_block_table(self, request_id):
        raise NotImplementedError("Day 07：返回请求当前逻辑到物理块映射表")

    def num_free_blocks(self):
        raise NotImplementedError("Day 07：返回当前空闲/可淘汰块数量")

    def num_active_blocks(self):
        raise NotImplementedError("Day 07：返回当前 refcount > 0 的活跃块数量")

    def verify_invariants(self):
        raise NotImplementedError("Day 07：校验块守恒与引用计数不变量")
