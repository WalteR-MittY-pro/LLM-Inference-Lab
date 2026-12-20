import os
import random
import unittest
from typing import TYPE_CHECKING

from benchmarks.lessons import lesson

kv = lesson(7, os.getenv("LAB_IMPL", "starter"))
if TYPE_CHECKING:
    from ..starter import exercise as kv


class KVBlockManagerTests(unittest.TestCase):
    def test_append_to_noncontiguous_blocks_then_branch(self):
        mgr = kv.KVBlockManager(num_blocks=4, block_size=4)
        self.assertEqual(mgr.allocate("A", [10, 11, 12, 13]), [0])
        self.assertEqual(mgr.allocate("B", [30]), [1])

        # 14 需要新块，15 可以直接写进同一个块。
        self.assertEqual(mgr.append_token("A", 14), 2)
        self.assertEqual(mgr.append_token("A", 15), 2)
        self.assertEqual(mgr.get_block_table("A"), [0, 2])

        # C 共享 A 的两块，直到 C 追加 20 时才复制尾块。
        self.assertEqual(mgr.fork("A", "C"), [0, 2])
        self.assertEqual(mgr.num_free_blocks(), 1)
        self.assertEqual(mgr.append_token("C", 20), 3)
        self.assertEqual(mgr.get_block_table("A"), [0, 2])
        self.assertEqual(mgr.get_block_table("C"), [0, 3])
        mgr.verify_invariants()

        mgr.free("A")
        self.assertEqual(mgr.num_free_blocks(), 1)  # P0 仍由 C 使用，只有 P2 空闲
        self.assertEqual(mgr.num_active_blocks(), 3)
        mgr.verify_invariants()

    def test_idle_prefix_costs_a_free_block_but_active_prefix_does_not(self):
        mgr = kv.KVBlockManager(num_blocks=3, block_size=2)
        original = mgr.allocate("A", [1, 2, 3, 4])
        mgr.allocate("X", [7])
        mgr.free("A")

        # 空闲的 P0 可复用，但还需要两块新空间。失败不能消耗缓存或计入命中。
        with self.assertRaises(kv.OutOfBlocksError):
            mgr.allocate("B", [1, 2, 9, 9, 8])
        self.assertEqual(mgr.num_free_blocks(), 2)
        self.assertEqual(mgr.stats["prefix_hits"], 0)
        self.assertEqual(mgr.stats["evictions"], 0)
        mgr.verify_invariants()

        self.assertEqual(mgr.allocate("C", [1, 2, 3, 4]), original)
        self.assertEqual(mgr.num_free_blocks(), 0)
        self.assertEqual(mgr.allocate("D", [1, 2, 3, 4]), original)
        self.assertEqual(mgr.stats["prefix_hits"], 4)
        mgr.verify_invariants()

    def test_hand_worked_allocate_fork_cow_and_free(self):
        # 与 lesson.md 手算例一致：4 个物理块，每块 4 个 token
        mgr = kv.KVBlockManager(num_blocks=4, block_size=4)
        t_a = mgr.allocate("A", [10, 11, 12, 13, 14])  # 1 个满块 + 1 个未满尾块（长度 1）
        self.assertEqual(len(t_a), 2)
        self.assertEqual(mgr.num_active_blocks(), 2)
        self.assertEqual(mgr.num_free_blocks(), 2)
        mgr.verify_invariants()

        # fork 出 B，共享全部 2 个物理块（含未满尾块）
        t_b = mgr.fork("A", "B")
        self.assertEqual(t_b, t_a)
        self.assertEqual(mgr.num_active_blocks(), 2)
        mgr.verify_invariants()

        # B 追加 1 个 token，触发未满尾块 CoW：物理块 0 仍共享，尾块复制为新块
        new_bid = mgr.append_token("B", 20)
        self.assertNotEqual(new_bid, t_a[1])
        self.assertEqual(mgr.get_block_table("B")[0], t_a[0])
        self.assertEqual(mgr.get_block_table("A")[1], t_a[1])
        self.assertEqual(mgr.stats["cow_copies"], 1)
        self.assertEqual(mgr.num_active_blocks(), 3)
        self.assertEqual(mgr.num_free_blocks(), 1)
        mgr.verify_invariants()

        # 依次释放 A 和 B，块数守恒
        mgr.free("A")
        self.assertEqual(mgr.num_active_blocks(), 2)
        self.assertEqual(mgr.num_free_blocks(), 2)
        mgr.verify_invariants()

        mgr.free("B")
        self.assertEqual(mgr.num_active_blocks(), 0)
        self.assertEqual(mgr.num_free_blocks(), 4)
        mgr.verify_invariants()

    def test_prefix_cache_hit_and_lru_eviction(self):
        mgr = kv.KVBlockManager(num_blocks=3, block_size=2)
        t1 = mgr.allocate("r1", [1, 2, 3, 4])  # 占 2 块，两块均为满块并登记前缀缓存
        mgr.free("r1")  # 两块 refcount 归零，留在缓存中
        self.assertEqual(mgr.num_free_blocks(), 3)

        # 新请求 r2 命中前 2 个满块，不消耗新空闲块
        t2 = mgr.allocate("r2", [1, 2, 3, 4, 5])
        self.assertEqual(t2[:2], t1)
        self.assertEqual(mgr.stats["prefix_hits"], 2)
        self.assertEqual(mgr.num_active_blocks(), 3)
        self.assertEqual(mgr.num_free_blocks(), 0)
        mgr.verify_invariants()

        # 释放 r2 后全部可淘汰；新请求 r3 用完全不同的前缀占满 3 块，应淘汰旧缓存块
        mgr.free("r2")
        mgr.allocate("r3", [9, 8, 7, 6, 5, 4])
        self.assertGreaterEqual(mgr.stats["evictions"], 2)
        mgr.verify_invariants()

    def test_oom_rollback_preserves_state(self):
        mgr = kv.KVBlockManager(num_blocks=3, block_size=2)
        t1 = mgr.allocate("r1", [1, 2, 3])  # 占 2 块，仅剩 1 块空闲
        before_free = mgr.num_free_blocks()
        before_active = mgr.num_active_blocks()

        # r2 需要 2 块（且不命中 r1 前缀），中途 OOM 必须完全回滚
        with self.assertRaises(kv.OutOfBlocksError):
            mgr.allocate("r2", [9, 9, 8, 8])

        self.assertEqual(mgr.num_free_blocks(), before_free)
        self.assertEqual(mgr.num_active_blocks(), before_active)
        self.assertEqual(mgr.get_block_table("r1"), t1)
        self.assertEqual(mgr.stats["oom_failures"], 1)
        mgr.verify_invariants()

        # CoW 触发 OOM 也必须保留原状态
        mgr.allocate("r3", [7, 7])  # 占掉最后 1 块，剩余 0 块
        mgr.fork("r1", "r1_copy")
        with self.assertRaises(kv.OutOfBlocksError):
            mgr.append_token("r1_copy", 99)
        self.assertEqual(mgr.get_block_table("r1_copy"), t1)
        mgr.verify_invariants()

    def test_randomized_long_run_invariants(self):
        rng = random.Random(42)
        mgr = kv.KVBlockManager(num_blocks=16, block_size=4)
        prefixes = [
            [1, 2, 3, 4],
            [1, 2, 3, 4, 5, 6, 7, 8],
            [9, 9, 9, 9],
            [],
        ]
        active: list[str] = []
        next_id = 0

        for _ in range(300):
            op = rng.choices(["alloc", "fork", "append", "free"], weights=[35, 15, 30, 20])[0]
            if op == "alloc":
                rid = f"req-{next_id}"
                next_id += 1
                prefix = list(rng.choice(prefixes))
                suffix = [rng.randint(10, 50) for _ in range(rng.randint(1, 9))]
                try:
                    mgr.allocate(rid, prefix + suffix)
                    active.append(rid)
                except kv.OutOfBlocksError:
                    pass
            elif op == "fork" and active:
                src = rng.choice(active)
                dst = f"req-{next_id}"
                next_id += 1
                mgr.fork(src, dst)
                active.append(dst)
            elif op == "append" and active:
                rid = rng.choice(active)
                try:
                    mgr.append_token(rid, rng.randint(100, 200))
                except kv.OutOfBlocksError:
                    pass
            elif op == "free" and active:
                rid = active.pop(rng.randrange(len(active)))
                mgr.free(rid)
            mgr.verify_invariants()

        for rid in active:
            mgr.free(rid)
        self.assertEqual(mgr.num_active_blocks(), 0)
        self.assertEqual(mgr.num_free_blocks(), 16)
        mgr.verify_invariants()
