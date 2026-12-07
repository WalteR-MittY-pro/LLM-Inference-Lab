"""Day 07 参考实现：Paged KV 块管理器（分页映射、CoW、前缀哈希复用、LRU 淘汰与 OOM 回滚）。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field


class OutOfBlocksError(RuntimeError):
    """物理块不足时抛出；抛出后块管理器状态必须保持分配前原样。"""


@dataclass
class PhysicalBlock:
    block_id: int
    refcount: int = 0
    tokens: list[int] = field(default_factory=list)
    prefix_hash: tuple[int, ...] | None = None


class KVBlockManager:
    """管理物理 KV 块池、逻辑到物理块表、引用计数、写时复制与前缀缓存。"""

    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks 和 block_size 必须 >= 1")
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.blocks: list[PhysicalBlock] = [PhysicalBlock(i) for i in range(self.num_blocks)]
        # 空闲池：OrderedDict 维护 FIFO/LRU 顺序（key=block_id, value=None）
        # 既包含未缓存的干净空闲块，也包含 refcount == 0 但仍挂在 prefix_table 里的可淘汰缓存块
        self.free_blocks: OrderedDict[int, None] = OrderedDict((i, None) for i in range(self.num_blocks))
        # prefix_hash (整块完整前缀元组) -> physical block_id
        self.prefix_table: dict[tuple[int, ...], int] = {}
        # request_id -> 逻辑块对应的物理块 ID 列表
        self.block_tables: dict[str, list[int]] = {}
        # request_id -> 已写入的完整 token 序列（用于核对未满尾块长度与整块哈希）
        self.request_tokens: dict[str, list[int]] = {}
        self.stats = {
            "prefix_hits": 0,
            "cow_copies": 0,
            "evictions": 0,
            "oom_failures": 0,
        }

    def _acquire_free_block(self) -> int:
        """从空闲/可淘汰池获取一个物理块（优先取最久未用的块），并在复用前清理其旧前缀索引。"""
        if not self.free_blocks:
            raise OutOfBlocksError("没有可用的空闲或可淘汰物理块")
        block_id, _ = self.free_blocks.popitem(last=False)
        blk = self.blocks[block_id]
        assert blk.refcount == 0
        if blk.prefix_hash is not None:
            if self.prefix_table.get(blk.prefix_hash) == block_id:
                del self.prefix_table[blk.prefix_hash]
            self.stats["evictions"] += 1
        blk.refcount = 1
        blk.tokens = []
        blk.prefix_hash = None
        return block_id

    def _acquire_prefix_block(self, prefix_hash: tuple[int, ...]) -> int | None:
        """尝试按整块前缀哈希命中缓存；命中则递增 refcount（若在空闲池中则取出）。"""
        block_id = self.prefix_table.get(prefix_hash)
        if block_id is None:
            return None
        blk = self.blocks[block_id]
        if blk.refcount == 0:
            self.free_blocks.pop(block_id, None)
        blk.refcount += 1
        self.stats["prefix_hits"] += 1
        return block_id

    def _release_block(self, block_id: int, *, keep_cached: bool = True) -> None:
        """减少物理块引用计数；归零后放回空闲/可淘汰池尾部（最新释放，LRU 最晚淘汰）。"""
        blk = self.blocks[block_id]
        if blk.refcount <= 0:
            raise AssertionError(f"物理块 {block_id} 的 refcount 异常: {blk.refcount}")
        blk.refcount -= 1
        if blk.refcount == 0:
            if not keep_cached and blk.prefix_hash is not None:
                if self.prefix_table.get(blk.prefix_hash) == block_id:
                    del self.prefix_table[blk.prefix_hash]
                blk.prefix_hash = None
                blk.tokens = []
            elif blk.prefix_hash is None:
                blk.tokens = []
            self.free_blocks[block_id] = None
            self.free_blocks.move_to_end(block_id, last=True)

    def _register_full_block(self, block_id: int, prefix_tokens: tuple[int, ...]) -> None:
        """为一个已写满的物理块登记前缀哈希；若已有相同哈希块，保留原索引。"""
        blk = self.blocks[block_id]
        if len(blk.tokens) != self.block_size:
            return
        if prefix_tokens not in self.prefix_table:
            blk.prefix_hash = prefix_tokens
            self.prefix_table[prefix_tokens] = block_id

    def allocate(self, request_id: str, prompt_tokens: list[int]) -> list[int]:
        """为新请求分配整段 prompt 对应的物理块，支持整块前缀缓存命中与 OOM 原子回滚。"""
        if not request_id:
            raise ValueError("request_id 不能为空")
        if request_id in self.block_tables:
            raise ValueError(f"请求 {request_id} 已存在")
        if not prompt_tokens:
            raise ValueError("prompt_tokens 不能为空")

        tokens = [int(t) for t in prompt_tokens]
        num_chunks = (len(tokens) + self.block_size - 1) // self.block_size

        # 事务性记录本轮动作，一旦中途 OOM 全部精准回滚
        acquired: list[tuple[int, bool]] = []  # (block_id, was_hit)
        saved_states: dict[int, tuple[int, list[int], tuple[int, ...] | None, bool]] = {}
        saved_prefix_entries: dict[tuple[int, ...], int | None] = {}
        saved_stats = dict(self.stats)
        saved_free_order = list(self.free_blocks.keys())

        def snapshot_block(bid: int) -> None:
            if bid not in saved_states:
                b = self.blocks[bid]
                saved_states[bid] = (b.refcount, list(b.tokens), b.prefix_hash, bid in self.free_blocks)
                if b.prefix_hash is not None and b.prefix_hash not in saved_prefix_entries:
                    saved_prefix_entries[b.prefix_hash] = self.prefix_table.get(b.prefix_hash)

        try:
            prefix_match_open = True
            for chunk_idx in range(num_chunks):
                start = chunk_idx * self.block_size
                end = min(start + self.block_size, len(tokens))
                chunk = tokens[start:end]
                is_full = len(chunk) == self.block_size
                prefix_hash = tuple(tokens[:end]) if is_full else None

                hit_id: int | None = None
                if prefix_match_open and is_full and prefix_hash is not None:
                    candidate = self.prefix_table.get(prefix_hash)
                    if candidate is not None:
                        snapshot_block(candidate)
                        hit_id = self._acquire_prefix_block(prefix_hash)

                if hit_id is not None:
                    acquired.append((hit_id, True))
                else:
                    prefix_match_open = False
                    if not self.free_blocks:
                        raise OutOfBlocksError(f"请求 {request_id} 在第 {chunk_idx} 块时物理块不足")
                    next_bid = next(iter(self.free_blocks))
                    snapshot_block(next_bid)
                    bid = self._acquire_free_block()
                    self.blocks[bid].tokens = list(chunk)
                    if is_full and prefix_hash is not None:
                        if prefix_hash not in saved_prefix_entries:
                            saved_prefix_entries[prefix_hash] = self.prefix_table.get(prefix_hash)
                        self._register_full_block(bid, prefix_hash)
                    acquired.append((bid, False))
        except OutOfBlocksError:
            # 完整回滚到 allocate 调用前的状态
            for bid, (rc, old_tokens, old_hash, _) in saved_states.items():
                b = self.blocks[bid]
                b.refcount = rc
                b.tokens = old_tokens
                b.prefix_hash = old_hash
            for ph, old_bid in saved_prefix_entries.items():
                if old_bid is None:
                    self.prefix_table.pop(ph, None)
                else:
                    self.prefix_table[ph] = old_bid
            self.free_blocks = OrderedDict((bid, None) for bid in saved_free_order)
            self.stats = saved_stats
            self.stats["oom_failures"] += 1
            raise

        table = [bid for bid, _ in acquired]
        self.block_tables[request_id] = table
        self.request_tokens[request_id] = tokens
        return list(table)

    def fork(self, src_request_id: str, dst_request_id: str) -> list[int]:
        """共享复制一个已有请求的所有逻辑块（包括未满尾块），全部递增引用计数。"""
        if src_request_id not in self.block_tables:
            raise KeyError(f"源请求不存在: {src_request_id}")
        if not dst_request_id or dst_request_id in self.block_tables:
            raise ValueError(f"目标请求 ID 非法或已存在: {dst_request_id}")
        src_table = self.block_tables[src_request_id]
        for bid in src_table:
            self.blocks[bid].refcount += 1
        self.block_tables[dst_request_id] = list(src_table)
        self.request_tokens[dst_request_id] = list(self.request_tokens[src_request_id])
        return list(src_table)

    def append_token(self, request_id: str, token_id: int) -> int:
        """向请求追加 1 个 token；若尾块共享则先 CoW，若尾块已满则分配新块。返回写入的物理块 ID。"""
        if request_id not in self.block_tables:
            raise KeyError(f"请求不存在: {request_id}")
        token = int(token_id)
        table = self.block_tables[request_id]
        seq = self.request_tokens[request_id]
        tail_len = len(seq) % self.block_size

        if tail_len == 0:
            # 需要分配新块
            if not self.free_blocks:
                self.stats["oom_failures"] += 1
                raise OutOfBlocksError(f"请求 {request_id} 追加 token 时物理块不足")
            new_bid = self._acquire_free_block()
            self.blocks[new_bid].tokens = [token]
            table.append(new_bid)
            seq.append(token)
            if self.block_size == 1:
                self._register_full_block(new_bid, tuple(seq))
            return new_bid

        # 尾块尚未写满：若与其他请求共享（refcount > 1），必须先执行写时复制（CoW）
        tail_bid = table[-1]
        tail_blk = self.blocks[tail_bid]
        if tail_blk.refcount > 1:
            if not self.free_blocks:
                self.stats["oom_failures"] += 1
                raise OutOfBlocksError(f"请求 {request_id} 触发 CoW 时物理块不足")
            new_bid = self._acquire_free_block()
            self.blocks[new_bid].tokens = list(tail_blk.tokens)
            self._release_block(tail_bid, keep_cached=True)
            table[-1] = new_bid
            tail_bid = new_bid
            tail_blk = self.blocks[tail_bid]
            self.stats["cow_copies"] += 1

        tail_blk.tokens.append(token)
        seq.append(token)
        if len(tail_blk.tokens) == self.block_size:
            self._register_full_block(tail_bid, tuple(seq))
        return tail_bid

    def free(self, request_id: str) -> None:
        """释放请求占用的所有逻辑块；整块可留在前缀缓存中等待复用或 LRU 淘汰。"""
        if request_id not in self.block_tables:
            raise KeyError(f"请求不存在: {request_id}")
        table = self.block_tables.pop(request_id)
        self.request_tokens.pop(request_id)
        for bid in table:
            self._release_block(bid, keep_cached=True)

    def get_block_table(self, request_id: str) -> list[int]:
        if request_id not in self.block_tables:
            raise KeyError(f"请求不存在: {request_id}")
        return list(self.block_tables[request_id])

    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def num_active_blocks(self) -> int:
        return sum(1 for b in self.blocks if b.refcount > 0)

    def verify_invariants(self) -> None:
        """检查核心不变量：活跃块 + 空闲块 == 总物理块、引用计数精确匹配、缓存表无悬空。"""
        active = self.num_active_blocks()
        free = self.num_free_blocks()
        if active + free != self.num_blocks:
            raise AssertionError(f"块守恒破坏: active={active}, free={free}, total={self.num_blocks}")

        expected_rc = [0] * self.num_blocks
        for rid, table in self.block_tables.items():
            seq = self.request_tokens[rid]
            expected_chunks = (len(seq) + self.block_size - 1) // self.block_size
            if len(table) != expected_chunks:
                raise AssertionError(f"请求 {rid} 块数 {len(table)} 与 token 数 {len(seq)} 不匹配")
            for idx, bid in enumerate(table):
                expected_rc[bid] += 1
                chunk = seq[idx * self.block_size : (idx + 1) * self.block_size]
                if self.blocks[bid].tokens != chunk:
                    raise AssertionError(f"请求 {rid} 第 {idx} 块内容与物理块 {bid} 不一致")

        for bid, blk in enumerate(self.blocks):
            if blk.refcount != expected_rc[bid]:
                raise AssertionError(f"物理块 {bid} refcount={blk.refcount} != 实际引用 {expected_rc[bid]}")
            if blk.refcount == 0 and bid not in self.free_blocks:
                raise AssertionError(f"物理块 {bid} refcount=0 但不在 free_blocks")
            if blk.refcount > 0 and bid in self.free_blocks:
                raise AssertionError(f"物理块 {bid} refcount>0 但仍在 free_blocks")

        for ph, bid in self.prefix_table.items():
            blk = self.blocks[bid]
            if blk.prefix_hash != ph or len(blk.tokens) != self.block_size:
                raise AssertionError(f"prefix_table 指向无效块 {bid}")
