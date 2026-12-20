"""Day 06 / 07 / 10 的 CPU 调度、块管理与精确前缀负载实验入口。"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from mini_engine.model import MODEL_ID, REVISION
from .lessons import ROOT, lesson
from .records import add_row, write_json


class _OfflineMockTokenizer:
    """离线演练用确定性 tokenizer，与 Day 10 单测保持一致语义。"""

    def __init__(self):
        self._vocab = {"<bos>": 1, "<user>": 2, "<nl>": 3, "<eos>": 4, "<assistant>": 5}

    def _id(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = len(self._vocab) + 1
        return self._vocab[piece]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        tokens = [self._id(tok) for tok in text.split() if tok]
        return ([1] + tokens + [4]) if add_special_tokens else tokens

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, enable_thinking=False):
        body = [self._id(tok) for tok in messages[0]["content"].split() if tok]
        tail = [4, 5] if add_generation_prompt else [4]
        return [1, 2, 3] + body + tail


def run(args, path, meta):
    day = int(args.day)
    if day == 6:
        _run_day06(args, path, meta)
    elif day == 7:
        _run_day07(args, path, meta)
    elif day == 10:
        _run_day10(args, path, meta)
    else:
        raise ValueError(f"engine_lab 不支持 Day {args.day}")


def _run_day06(args, path, meta):
    sched = lesson(6, args.impl)
    if TYPE_CHECKING:
        from mini_engine import scheduler_sim as sched
    workload_path = args.workload
    if workload_path == str(ROOT / "benchmarks/datasets/first-chat.jsonl"):
        workload_path = str(ROOT / "benchmarks/datasets/day06-mixed.jsonl")
    rows = sched.load_requests(workload_path)
    result = sched.simulate(
        rows,
        policy=args.policy,
        max_batch_size=args.max_batch_size,
        token_budget=args.token_budget,
        step_ms=args.step_ms,
        ms_per_token=args.ms_per_token,
    )
    meta.update(
        source="cpu_simulated",
        workload=str(workload_path),
        simulation_summary=result["summary"],
    )
    write_json(path / "schedule_steps.json", result["steps"])
    for req in result["requests"]:
        add_row(
            path,
            request_id=req["request_id"],
            phase="steady",
            status="ok",
            elapsed_ms=req["e2e_ms"],
            ttft_ms=req["ttft_ms"],
            queue_wait_ms=req["queue_wait_ms"],
            input_tokens=req["input_tokens"],
            output_token_budget=req["output_token_budget"],
            first_scheduled_ms=req["first_scheduled_ms"],
            first_token_ms=req["first_token_ms"],
            finish_ms=req["finish_ms"],
        )


def _run_day07(args, path, meta):
    kv = lesson(7, args.impl)
    if TYPE_CHECKING:
        from mini_engine import kv_blocks as kv
    rng = random.Random(args.seed)
    mgr = kv.KVBlockManager(num_blocks=args.num_blocks, block_size=args.block_size)
    prefixes = [
        list(range(1, args.block_size + 1)),
        list(range(1, 2 * args.block_size + 1)),
        [99] * args.block_size,
        [],
    ]
    active: list[str] = []
    next_id = 0
    ops = 200
    for step in range(ops):
        op = rng.choices(["alloc", "fork", "append", "free"], weights=[35, 15, 30, 20])[0]
        if op == "alloc":
            rid = f"req-{next_id}"
            next_id += 1
            prompt = list(rng.choice(prefixes)) + [rng.randint(10, 80) for _ in range(rng.randint(1, args.block_size * 2))]
            try:
                mgr.allocate(rid, prompt)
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
                mgr.append_token(rid, rng.randint(100, 300))
            except kv.OutOfBlocksError:
                pass
        elif op == "free" and active:
            rid = active.pop(rng.randrange(len(active)))
            mgr.free(rid)
        mgr.verify_invariants()

    for rid in active:
        mgr.free(rid)
    mgr.verify_invariants()

    summary = {
        "num_blocks": args.num_blocks,
        "block_size": args.block_size,
        "ops": ops,
        "final_active_blocks": mgr.num_active_blocks(),
        "final_free_blocks": mgr.num_free_blocks(),
        "stats": dict(mgr.stats),
    }
    meta.update(source="cpu_simulated", kv_block_summary=summary)
    write_json(path / "kv_blocks_summary.json", summary)
    add_row(path, request_id="kv-invariants", phase="steady", status="ok", **summary)


def _run_day10(args, path, meta):
    pw = lesson(10, args.impl)
    if TYPE_CHECKING:
        from mini_engine import prefix_workload as pw
    if args.pretrained or args.checkpoint:
        from transformers import AutoTokenizer

        src = args.checkpoint or MODEL_ID
        options = {"local_files_only": True} if args.checkpoint else {"revision": REVISION}
        tokenizer = AutoTokenizer.from_pretrained(src, **options)
        meta.update(
            source="cpu_measured",
            model=MODEL_ID,
            tokenizer_revision=REVISION,
            tokenizer_source=str(src),
        )
    else:
        tokenizer = _OfflineMockTokenizer()
        meta.update(source="cpu_simulated", tokenizer_source="offline_mock")

    rows = pw.build_prefix_workload(
        tokenizer,
        target_total_tokens=args.length,
        output_token_budget=args.budget,
        block_size=args.block_size,
    )
    out_file = pw.write_workload_jsonl(rows, path / "workload.jsonl")
    meta.update(workload=str(out_file), block_size=args.block_size)

    for row in rows:
        aligned = pw.block_aligned_cached_tokens(row["shared_prefix_tokens"], args.block_size)
        add_row(
            path,
            request_id=row["request_id"],
            phase="steady",
            status="ok",
            prefix_id=row["prefix_id"],
            input_tokens=row["input_tokens"],
            shared_prefix_tokens=row["shared_prefix_tokens"],
            block_aligned_cached_tokens=aligned,
            effective_cache_ratio=round(aligned / row["input_tokens"], 4),
            output_token_budget=row["output_token_budget"],
        )
