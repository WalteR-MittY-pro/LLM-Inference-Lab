"""Day 07：在 CPU 上模拟分页 KV Cache。用 token ID 标记对应的 KV 存储位置。"""

from collections import OrderedDict


class OutOfBlocksError(RuntimeError):
    """物理块不足时抛出，且不得破坏已有状态。"""


class PhysicalBlock:
    """一个物理块。例：P2 存了 [14, 15]，同时被 A 和 C 使用，refcount 就是 2。"""

    def __init__(self, block_id: int):
        self.block_id = block_id
        self.tokens: list[int] = []
        self.refcount = 0
        # 满块才可登记。键包含从请求开头到本块末尾的全部 token。
        self.prefix_hash: tuple[int, ...] | None = None


class KVBlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks 和 block_size 必须 >= 1")
        self.num_blocks = num_blocks
        self.block_size = block_size

        # blocks[2] 是 P2 本身。空闲队列只存编号，按顺序取出，也能按编号删除。
        # blocks：每个请求ID-blocks
        self.blocks = [PhysicalBlock(i) for i in range(num_blocks)]
        # freeBlocks：顺序列表，free块的先后顺序记录在这里
        self.free_blocks = OrderedDict.fromkeys(range(num_blocks))

        # 同一个 A：块表可能是 [0, 2]，完整序列则是 [10, 11, 12, 13, 14, 15]。
        # 请求ID - 哪些块
        self.block_tables: dict[str, list[int]] = {}
        # 请求ID - 哪些token
        self.request_tokens: dict[str, list[int]] = {}
        # 请求前缀 - 对应数据
        self.prefix_table: dict[tuple[int, ...], int] = {}
        self.stats = {"prefix_hits": 0, "cow_copies": 0, "evictions": 0, "oom_failures": 0}
        
    # 请求到达->计算所需物理块->检查可复用缓存块->物理块是否足够->复用已有块，分配缺少块->记录返回
    def allocate(self, request_id: str, prompt_tokens: list[int]) -> list[int]:
        """为新请求安排整段输入，返回按逻辑顺序排列的物理块编号。"""
        if not request_id or request_id in self.block_tables:
            raise ValueError("请求 ID 不能为空或重复")
        if not prompt_tokens:
            raise ValueError("输入 token 不能为空")

        tokens = [int(token) for token in prompt_tokens]
        size = self.block_size
        # 1. 只查表，先不修改任何块。比如 5 个 token，每块 4 个，需要 2 块。
        needed = (len(tokens) + size - 1) // size
        table = []
        for end in range(size, len(tokens) + 1, size):
            block_id = self.prefix_table.get(tuple(tokens[:end]))
            if block_id is None:
                break  # 从第一个未命中的块起，后面都要重新分配
            table.append(block_id)
            if self.blocks[block_id].refcount > 0:
                needed -= 1  # 共享活跃块不消耗空闲名额，重新启用空闲缓存块要占一个
        self._require_free(needed)

        # 2. 确认容量足够后再修改状态，避免分配到一半才发现块不够。
        for block_id in table:
            block = self.blocks[block_id]
            if block.refcount == 0:
                self.free_blocks.pop(block_id)
            block.refcount += 1
            self.stats["prefix_hits"] += 1

        # 3. 从第一个未复用的 token 开始，每次写入至多 size 个。
        for start in range(len(table) * size, len(tokens), size):
            end = start + size
            block = self._take_free_block()
            block.tokens = tokens[start:end]
            table.append(block.block_id)
            self._cache_if_full(block, tokens[:end])

        self.block_tables[request_id] = table
        self.request_tokens[request_id] = tokens
        return table.copy()

    def fork(self, src_request_id: str, dst_request_id: str) -> list[int]:
        """创建分支。两个请求各有一张块表，表里的编号暂时指向同一批物理块。"""
        if not dst_request_id or dst_request_id in self.block_tables:
            raise ValueError("新请求 ID 不能为空或重复")
        table = self.block_tables[src_request_id].copy()
        self.block_tables[dst_request_id] = table
        self.request_tokens[dst_request_id] = self.request_tokens[src_request_id].copy()
        for block_id in table:
            self.blocks[block_id].refcount += 1
        return table.copy()
    
    # 同一个请求才调用这个函数
    # 请求用的块还没满，就接着放
    # 满了，就先cache 再申请新的，再放
    # 最麻烦的是refcount>1，就把共同使用的块复制一份出来，不要让多个requestID引用同一个块即可
    def append_token(self, request_id: str, token_id: int) -> int:
        """追加一个 token，返回本次写入的物理块编号。"""
        token = int(token_id)
        table = self.block_tables[request_id]
        tokens = self.request_tokens[request_id]
        tail = self.blocks[table[-1]]

        if len(tail.tokens) == self.block_size:
            # 尾块已满，申请下一块。旧块即使共享也不用复制。
            tail = self._take_free_block()
            table.append(tail.block_id)
        elif tail.refcount > 1:
            # 未满但共享，先拿到新块再改旧引用。若申请失败，原来的两张表都不变。
            new_block = self._take_free_block()
            new_block.tokens = tail.tokens.copy()
            tail.refcount -= 1
            table[-1] = new_block.block_id
            tail = new_block
            self.stats["cow_copies"] += 1

        # 独占且未满时直接走到这里。例如 15 写入 P2 的第二格。
        tail.tokens.append(token)
        tokens.append(token)
        self._cache_if_full(tail, tokens)
        return tail.block_id

    def free(self, request_id: str) -> None:
        """移除一个请求。仍有其他请求在用的块必须保留。"""
        table = self.block_tables.pop(request_id)
        del self.request_tokens[request_id]
        for block_id in table:
            block = self.blocks[block_id]
            block.refcount -= 1
            if block.refcount == 0:
                if block.prefix_hash is None:
                    block.tokens.clear()
                self.free_blocks[block_id] = None  # 回到队尾，已缓存的满块仍可命中

    def get_block_table(self, request_id: str) -> list[int]:
        return self.block_tables[request_id].copy()

    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def num_active_blocks(self) -> int:
        return sum(1 for block in self.blocks if block.refcount > 0)

    def _require_free(self, count: int) -> None:
        if count > self.num_free_blocks():
            self.stats["oom_failures"] += 1
            raise OutOfBlocksError(f"需要 {count} 个空闲块，只剩 {self.num_free_blocks()} 个")

    def _take_free_block(self) -> PhysicalBlock:
        """取队首最早空闲的块。如果它还缓存着旧前缀，覆盖前先删除旧映射。"""
        self._require_free(1)
        block_id, _ = self.free_blocks.popitem(last=False)
        block = self.blocks[block_id]
        if block.prefix_hash is not None:
            del self.prefix_table[block.prefix_hash]
            block.prefix_hash = None
            self.stats["evictions"] += 1
        block.tokens.clear()
        block.refcount = 1
        return block

    def _cache_if_full(self, block: PhysicalBlock, prefix_tokens: list[int]) -> None:
        if len(block.tokens) == self.block_size:
            prefix = tuple(prefix_tokens)
            if prefix not in self.prefix_table:
                self.prefix_table[prefix] = block.block_id
                block.prefix_hash = prefix

    def verify_invariants(self) -> None:
        """从各请求的序列和块表重新推算物理块内容、引用次数和空闲状态。"""
        if self.num_active_blocks() + self.num_free_blocks() != self.num_blocks:
            raise AssertionError("活跃块和空闲块的总数不对")
        if self.block_tables.keys() != self.request_tokens.keys():
            raise AssertionError("块表和 token 序列中的请求 ID 不一致")

        expected_refs = [0] * self.num_blocks
        for request_id, table in self.block_tables.items():
            tokens = self.request_tokens[request_id]
            if len(table) != (len(tokens) + self.block_size - 1) // self.block_size:
                raise AssertionError(f"{request_id} 的块数与序列长度不匹配")
            for logical_id, block_id in enumerate(table):
                if not 0 <= block_id < self.num_blocks:
                    raise AssertionError(f"{request_id} 的物理块编号越界")
                expected_refs[block_id] += 1
                start = logical_id * self.block_size
                if self.blocks[block_id].tokens != tokens[start : start + self.block_size]:
                    raise AssertionError(f"{request_id} 的逻辑块 {logical_id} 与 P{block_id} 内容不同")

        for block in self.blocks:
            block_id = block.block_id
            if block.refcount != expected_refs[block_id]:
                raise AssertionError(f"P{block_id} 的引用计数不对")
            if (block.refcount == 0) != (block_id in self.free_blocks):
                raise AssertionError(f"P{block_id} 的空闲状态不对")
            if block.prefix_hash is not None and self.prefix_table.get(block.prefix_hash) != block_id:
                raise AssertionError(f"P{block_id} 的前缀未正确登记")

        for prefix, block_id in self.prefix_table.items():
            if not 0 <= block_id < self.num_blocks:
                raise AssertionError("前缀表中的物理块编号越界")
            block = self.blocks[block_id]
            if block.prefix_hash != prefix or len(block.tokens) != self.block_size:
                raise AssertionError(f"前缀表指向无效块 P{block_id}")
