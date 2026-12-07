"""Day 06 参考实现：离散事件批处理调度模拟器（Static vs Continuous + Chunked Prefill）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

from jsonschema import validate

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "schemas" / "workload.json"


@dataclass
class SimRequest:
    """模拟器中的单条请求状态。"""

    request_id: str
    session_id: str
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int
    prefill_done: int = 0
    decode_done: int = 0
    first_scheduled_ms: float | None = None
    first_token_ms: float | None = None
    finish_ms: float | None = None

    @property
    def prefill_remaining(self) -> int:
        return self.prompt_tokens - self.prefill_done

    @property
    def decode_remaining(self) -> int:
        return self.output_tokens - self.decode_done

    @property
    def finished(self) -> bool:
        return self.prefill_done >= self.prompt_tokens and self.decode_done >= self.output_tokens


def load_requests(path: str | Path, default_prompt_tokens: int = 16) -> list[dict]:
    """按共享 workload schema 读取 JSONL，并按 (arrival_ms, request_id) 确定性排序。"""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("工作负载为空")
    seen: set[str] = set()
    for row in rows:
        validate(row, schema)
        rid = row["request_id"]
        if rid in seen:
            raise ValueError(f"重复的 request_id: {rid}")
        seen.add(rid)
    rows.sort(key=lambda r: (float(r["arrival_ms"]), r["request_id"]))
    normalized = []
    for row in rows:
        item = dict(row)
        if "input_tokens" not in item:
            item["input_tokens"] = default_prompt_tokens
        normalized.append(item)
    return normalized


def _validate_inputs(
    rows: list[dict],
    *,
    policy: str,
    max_batch_size: int,
    token_budget: int,
    step_ms: float,
    ms_per_token: float,
) -> list[SimRequest]:
    if policy not in ("static", "continuous"):
        raise ValueError(f"不支持的调度策略: {policy}")
    if max_batch_size < 1 or token_budget < 1:
        raise ValueError("max_batch_size 与 token_budget 必须 >= 1")
    if step_ms < 0 or ms_per_token < 0 or (step_ms == 0 and ms_per_token == 0):
        raise ValueError("step_ms 与 ms_per_token 不能为负，且至少一项大于 0")
    if not rows:
        raise ValueError("请求列表不能为空")

    seen: set[str] = set()
    reqs: list[SimRequest] = []
    for row in rows:
        rid = row["request_id"]
        if rid in seen:
            raise ValueError(f"重复的 request_id: {rid}")
        seen.add(rid)
        prompt_tokens = int(row.get("input_tokens", 16))
        output_tokens = int(row["output_token_budget"])
        arrival_ms = float(row["arrival_ms"])
        if prompt_tokens < 1 or output_tokens < 1 or arrival_ms < 0:
            raise ValueError(f"请求 {rid} 的长度或到达时间非法")
        reqs.append(
            SimRequest(
                request_id=rid,
                session_id=row["session_id"],
                arrival_ms=arrival_ms,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
            )
        )
    reqs.sort(key=lambda r: (r.arrival_ms, r.request_id))
    return reqs


def _step_duration(tokens_scheduled: int, step_ms: float, ms_per_token: float) -> float:
    return step_ms + ms_per_token * tokens_scheduled


def simulate(
    rows: list[dict],
    *,
    policy: str = "continuous",
    max_batch_size: int = 4,
    token_budget: int = 64,
    step_ms: float = 10.0,
    ms_per_token: float = 0.0,
) -> dict:
    """运行静态批处理或迭代级连续批处理（含 Chunked Prefill / Token 预算）模拟。

    返回字典包含：
    - policy: 策略名称
    - steps: 每轮调度日志列表
    - requests: 按 (arrival_ms, request_id) 排序的逐请求指标列表
    - summary: 汇总统计（排队时间、TTFT、完成时间、吞吐、槽位利用率、总耗时）
    """
    reqs = _validate_inputs(
        rows,
        policy=policy,
        max_batch_size=max_batch_size,
        token_budget=token_budget,
        step_ms=step_ms,
        ms_per_token=ms_per_token,
    )

    pending = list(reqs)
    waiting: list[SimRequest] = []
    running: list[SimRequest] = []
    finished: list[SimRequest] = []
    steps: list[dict] = []

    now = 0.0
    step_id = 0

    def admit_arrivals(current_time: float) -> None:
        while pending and pending[0].arrival_ms <= current_time:
            waiting.append(pending.pop(0))

    while len(finished) < len(reqs):
        admit_arrivals(now)
        if not running and not waiting:
            now = pending[0].arrival_ms
            admit_arrivals(now)

        # 决定本轮新加入 running 的请求
        if policy == "static":
            # 静态批处理：只有当上一批全部完成（running 为空）时，才从 waiting 取下一批
            if not running and waiting:
                take = min(max_batch_size, len(waiting))
                running.extend(waiting[:take])
                del waiting[:take]
        else:
            # 连续批处理：只要 running 有空位且 waiting 非空，每轮都可立刻补入
            while len(running) < max_batch_size and waiting:
                running.append(waiting.pop(0))

        # 为本轮运行中的请求分配 token 预算
        # 优先保证已经在 decode 的请求每轮推进 1 个 token，剩余预算按顺序分给 prefill（支持 chunked prefill）
        budget_left = token_budget
        scheduled_tokens: dict[str, int] = {}
        scheduled_phase: dict[str, str] = {}

        # 1) Decode 阶段请求（已完成 prefill、未完成 decode）
        for req in running:
            if req.finished:
                continue
            if req.prefill_remaining == 0 and req.decode_remaining > 0:
                if budget_left >= 1:
                    scheduled_tokens[req.request_id] = 1
                    scheduled_phase[req.request_id] = "decode"
                    budget_left -= 1

        # 2) Prefill 阶段请求（仍需处理 prompt token，可分块）
        for req in running:
            if req.finished or req.request_id in scheduled_tokens:
                continue
            if req.prefill_remaining > 0 and budget_left > 0:
                chunk = min(req.prefill_remaining, budget_left)
                scheduled_tokens[req.request_id] = chunk
                scheduled_phase[req.request_id] = "prefill"
                budget_left -= chunk

        total_tokens = sum(scheduled_tokens.values())
        if total_tokens <= 0:
            raise RuntimeError("调度器死锁：running 非空但本轮未分配任何 token")
        if total_tokens > token_budget:
            raise AssertionError("本轮 token 数超过 token_budget")

        step_id += 1
        start_ms = now
        duration_ms = _step_duration(total_tokens, step_ms, ms_per_token)
        end_ms = start_ms + duration_ms

        active_slots = sum(1 for req in running if not req.finished)
        newly_finished: list[str] = []

        for req in running:
            tokens = scheduled_tokens.get(req.request_id, 0)
            if tokens == 0:
                continue
            if req.first_scheduled_ms is None:
                req.first_scheduled_ms = start_ms
            if scheduled_phase[req.request_id] == "prefill":
                req.prefill_done += tokens
                # 完成最后一块 prefill 时，产出第 1 个输出 token（与 Day 05 prefill 即产出首 token 一致）
                if req.prefill_remaining == 0:
                    req.decode_done += 1
                    if req.first_token_ms is None:
                        req.first_token_ms = end_ms
            else:
                req.decode_done += tokens
                if req.first_token_ms is None:
                    req.first_token_ms = end_ms

            if req.finished and req.finish_ms is None:
                req.finish_ms = end_ms
                newly_finished.append(req.request_id)
                finished.append(req)

        steps.append(
            {
                "step": step_id,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "running_ids": [req.request_id for req in running],
                "waiting_ids": [req.request_id for req in waiting],
                "scheduled": dict(scheduled_tokens),
                "phases": dict(scheduled_phase),
                "tokens_scheduled": total_tokens,
                "token_budget": token_budget,
                "occupied_slots": len(running),
                "active_slots": active_slots,
                "max_batch_size": max_batch_size,
                "finished_ids": newly_finished,
            }
        )

        now = end_ms

        # 更新 running 队列：
        # - continuous：立刻释放已完成请求的槽位
        # - static：批次内已完成请求继续占槽（空闲等待），直到整批全部完成才清空
        if policy == "continuous":
            running = [req for req in running if not req.finished]
        else:
            if all(req.finished for req in running):
                running = []

    req_records = []
    for req in reqs:
        assert req.first_scheduled_ms is not None
        assert req.first_token_ms is not None
        assert req.finish_ms is not None
        req_records.append(
            {
                "request_id": req.request_id,
                "session_id": req.session_id,
                "arrival_ms": req.arrival_ms,
                "input_tokens": req.prompt_tokens,
                "output_token_budget": req.output_tokens,
                "first_scheduled_ms": req.first_scheduled_ms,
                "first_token_ms": req.first_token_ms,
                "finish_ms": req.finish_ms,
                "queue_wait_ms": req.first_scheduled_ms - req.arrival_ms,
                "ttft_ms": req.first_token_ms - req.arrival_ms,
                "e2e_ms": req.finish_ms - req.arrival_ms,
            }
        )

    makespan_ms = max(r["finish_ms"] for r in req_records) - min(r["arrival_ms"] for r in req_records)
    total_output_tokens = sum(r["output_token_budget"] for r in req_records)
    total_active_slots = sum(s["active_slots"] for s in steps)
    total_occupied_slots = sum(s["occupied_slots"] for s in steps)

    summary = {
        "source": "cpu_simulated",
        "policy": policy,
        "num_requests": len(req_records),
        "num_steps": len(steps),
        "makespan_ms": makespan_ms,
        "mean_queue_wait_ms": sum(r["queue_wait_ms"] for r in req_records) / len(req_records),
        "mean_ttft_ms": sum(r["ttft_ms"] for r in req_records) / len(req_records),
        "mean_e2e_ms": sum(r["e2e_ms"] for r in req_records) / len(req_records),
        "throughput_req_per_s": len(req_records) / (makespan_ms / 1000.0),
        "throughput_tok_per_s": total_output_tokens / (makespan_ms / 1000.0),
        "slot_utilization": total_active_slots / total_occupied_slots if total_occupied_slots else 0.0,
        "mean_batch_active_ratio": total_active_slots / (len(steps) * max_batch_size),
    }

    return {
        "policy": policy,
        "steps": steps,
        "requests": req_records,
        "summary": summary,
    }
