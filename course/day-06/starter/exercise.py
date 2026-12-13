"""Day 06 练习：离散事件批处理调度模拟器。

要求：
1. 实现 load_requests：按 benchmarks/schemas/workload.json 校验 JSONL 并按 (arrival_ms, request_id) 排序。
2. 实现 simulate：支持 static 与 continuous 两种批处理策略，严格遵守 max_batch_size 与 token_budget，
   支持 Chunked Prefill，并输出逐轮调度日志、逐请求指标和汇总统计。
"""

"""
学习如何做static 和 continous的批调度处理
用户的请求通过https或rpc传来，整理为json数据后对数据进行预处理，主要是按照时间和请求顺序排序
对于static和continous策略，核心就是对一批batch数据采取不同策略
static是等到这一批数据全部完成再继续下一批数据处理，continous则是只要队列有空位，则将任务从waiting拉入runnning进行执行
token分配也有说法，decode策略有限，剩余的分配给prefill，prefill每次需要的token可以分块就叫chunked prefill
"""

from dataclasses import dataclass
import json
from pathlib import Path

from jsonschema import validate

SCHEMA_PATH = Path(__file__).resolve().parents[3] / "benchmarks" / "schemas" / "workload.json"


def load_requests(path, default_prompt_tokens=16):
    """读取并校验 JSONL 负载文件，返回按 (arrival_ms, request_id) 排序的请求列表。"""
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("工作负载为空")

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    seen: set[str] = set()
    out: list[dict] = []

    for row in rows:
        validate(row, schema)
        rid = row["request_id"]
        if rid in seen:
            raise ValueError(f"重复的 request_id: {rid}")
        seen.add(rid)

        item = dict(row)
        if "input_tokens" not in item:
            item["input_tokens"] = default_prompt_tokens
        out.append(item)

    out.sort(key=lambda r: (float(r["arrival_ms"]), r["request_id"]))
    return out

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


def _validate_inputs(
    rows,
    *,
    policy,
    max_batch_size,
    token_budget,
    step_ms,
    ms_per_token,
) -> list[SimRequest]:
    if policy not in ("static", "continuous"):
        raise ValueError(f"不支持的调度策略: {policy}")
    if max_batch_size < 1 or token_budget < 1:
        raise ValueError("max_batch_size 与 token_budget 必须 >= 1")
    if step_ms < 0 or ms_per_token < 0 or (step_ms == 0 and ms_per_token == 0):
        raise ValueError("step_ms 与 ms_per_token 不能为负，且至少一项大于 0")
    if not rows:
        raise ValueError("请求列表不能为空")
    """
    row = {
    "request_id": "mix1",              # 请求唯一 ID
    "session_id": "mixed",             # 所属会话 ID
    "arrival_ms": 0,                   # 到达时间（毫秒）
    "prompt": "写一段长回答解释自回归解码与显存带宽瓶颈。",  # 原始提示词（模拟器里不真正分词，仅用于记录/校验）
    "input_tokens": 16,                # 输入长度（Prefill 要算的 token 数）；可选字段，缺省时按 16 处理
    "output_token_budget": 12,         # 计划输出长度（Decode 总共要产出的 token 数）
    }
    """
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


def simulate(
    rows,
    *,
    policy="continuous",
    max_batch_size=4,
    token_budget=64,
    step_ms=10.0,
    ms_per_token=0.0,
):
    """运行批处理调度模拟，返回包含 policy、steps、requests、summary 的字典。"""
    reqs = _validate_inputs(
        rows,
        policy=policy,
        max_batch_size=max_batch_size,
        token_budget=token_budget,
        step_ms=step_ms,
        ms_per_token=ms_per_token,
    )

    pending = list(reqs)     # 未到达的请求，按 (arrival_ms, request_id) 排好序
    waiting: list[SimRequest] = []   # 已到达、在排队等进 batch
    running: list[SimRequest] = []   # 当前占着 batch 槽位
    finished: list[SimRequest] = []  # 已全部完成

    now = 0.0
    step_id = 0
    steps: list[dict] = []

    def admit_arrivals(current_time: float) -> None:
        while pending and pending[0].arrival_ms <= current_time:
            waiting.append(pending.pop(0))

    while len(finished) < len(reqs):
        # 1) 接新到达的请求；如果系统全空但还有未来请求，时钟直接跳到下一条到达时间
        admit_arrivals(now)
        if not running and not waiting:
            now = pending[0].arrival_ms
            admit_arrivals(now)

        # 2) 按策略决定本轮把哪些 waiting 请求放进 running
        if policy == "static":
            if not running and waiting:
                take = min(max_batch_size, len(waiting))
                running.extend(waiting[:take])
                del waiting[:take]
        else:
            while len(running) < max_batch_size and waiting:
                running.append(waiting.pop(0))

        # 3) 按 token_budget 分配本轮计算量：先 Decode（每人 1 token），剩余预算分给 Prefill（支持切块）
        budget_left = token_budget
        scheduled_tokens: dict[str, int] = {}
        scheduled_phase: dict[str, str] = {}

        for req in running:
            if req.finished:
                continue
            # 一个请求可能prefill 和decode都有，prefill完才能decode
            if req.prefill_remaining == 0 and req.decode_remaining > 0:
                if budget_left >= 1:
                    scheduled_tokens[req.request_id] = 1
                    scheduled_phase[req.request_id] = "decode"
                    budget_left -= 1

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

        # 4) 推进虚拟时钟与请求进度，记录本轮调度日志
        step_id += 1
        start_ms = now
        duration_ms = step_ms + ms_per_token * total_tokens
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
                # 最后一块 prefill 完成的同时产出第 1 个输出 token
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

        # 5) 释放槽位：continuous 立刻释放，static 等整批全部完成才清空
        if policy == "continuous":
            running = [req for req in running if not req.finished]
        else:
            if all(req.finished for req in running):
                running = []

    # 6) 汇总逐请求指标与全局统计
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
