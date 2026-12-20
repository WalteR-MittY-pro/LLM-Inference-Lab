import json
import os
import tempfile
import unittest
from typing import TYPE_CHECKING
from pathlib import Path

from benchmarks.lessons import ROOT, lesson

sched = lesson(6, os.getenv("LAB_IMPL", "starter"))
if TYPE_CHECKING:
    from ..starter import exercise as sched


class SchedulerSimTests(unittest.TestCase):
    def test_load_requests_validates_and_sorts(self):
        rows = sched.load_requests(ROOT / "benchmarks/datasets/first-chat.jsonl")
        self.assertEqual([r["request_id"] for r in rows], ["q1", "q2"])
        self.assertTrue(all(r["input_tokens"] > 0 for r in rows))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ties.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "request_id": "b",
                                "session_id": "s1",
                                "arrival_ms": 0,
                                "prompt": "p2",
                                "output_token_budget": 2,
                                "input_tokens": 4,
                            }
                        ),
                        json.dumps(
                            {
                                "request_id": "a",
                                "session_id": "s1",
                                "arrival_ms": 0,
                                "prompt": "p1",
                                "output_token_budget": 2,
                                "input_tokens": 4,
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            loaded = sched.load_requests(path)
            self.assertEqual([r["request_id"] for r in loaded], ["a", "b"])

    def test_hand_worked_mixed_length_static_vs_continuous(self):
        # 与 lesson.md 手算例一致：max_batch_size=2, token_budget=16, step_ms=10
        rows = [
            {"request_id": "r1", "session_id": "s1", "arrival_ms": 0, "prompt": "a", "input_tokens": 4, "output_token_budget": 4},
            {"request_id": "r2", "session_id": "s2", "arrival_ms": 0, "prompt": "b", "input_tokens": 4, "output_token_budget": 1},
            {"request_id": "r3", "session_id": "s3", "arrival_ms": 10, "prompt": "c", "input_tokens": 4, "output_token_budget": 2},
        ]
        static_res = sched.simulate(rows, policy="static", max_batch_size=2, token_budget=16, step_ms=10.0)
        cont_res = sched.simulate(rows, policy="continuous", max_batch_size=2, token_budget=16, step_ms=10.0)

        # 静态批处理：r2 在第 1 步（10ms）结束后仍占槽直到 r1 在第 4 步（40ms）结束，r3 只能 40ms 才进场，60ms 完成
        static_by_id = {r["request_id"]: r for r in static_res["requests"]}
        self.assertEqual(static_by_id["r2"]["finish_ms"], 10.0)
        self.assertEqual(static_by_id["r1"]["finish_ms"], 40.0)
        self.assertEqual(static_by_id["r3"]["first_scheduled_ms"], 40.0)
        self.assertEqual(static_by_id["r3"]["finish_ms"], 60.0)
        self.assertEqual(static_res["summary"]["num_steps"], 6)

        # 连续批处理：r2 在 10ms 立刻腾槽，r3 在 10ms 立刻进场并在 30ms 完成，整批 40ms 结束
        cont_by_id = {r["request_id"]: r for r in cont_res["requests"]}
        self.assertEqual(cont_by_id["r2"]["finish_ms"], 10.0)
        self.assertEqual(cont_by_id["r3"]["first_scheduled_ms"], 10.0)
        self.assertEqual(cont_by_id["r3"]["finish_ms"], 30.0)
        self.assertEqual(cont_by_id["r1"]["finish_ms"], 40.0)
        self.assertEqual(cont_res["summary"]["num_steps"], 4)

        self.assertLess(cont_res["summary"]["mean_queue_wait_ms"], static_res["summary"]["mean_queue_wait_ms"])
        self.assertGreater(cont_res["summary"]["slot_utilization"], static_res["summary"]["slot_utilization"])

    def test_chunked_prefill_respects_token_budget_and_decode_priority(self):
        # r1 已在 decode（每步需 1 token），r2 需要 10 个 prefill token；预算为 5
        rows = [
            {"request_id": "r1", "session_id": "s1", "arrival_ms": 0, "prompt": "short", "input_tokens": 2, "output_token_budget": 4},
            {"request_id": "r2", "session_id": "s2", "arrival_ms": 10, "prompt": "long", "input_tokens": 10, "output_token_budget": 2},
        ]
        res = sched.simulate(rows, policy="continuous", max_batch_size=2, token_budget=5, step_ms=10.0)

        for step in res["steps"]:
            self.assertLessEqual(step["tokens_scheduled"], 5)

        # 第 1 步（0->10ms）：r1 完成 prefill(2) 并产出首 token
        self.assertEqual(res["steps"][0]["scheduled"], {"r1": 2})
        # 第 2 步（10->20ms）：r1 decode(1)，r2 prefill(4)，合计 5
        self.assertEqual(res["steps"][1]["scheduled"], {"r1": 1, "r2": 4})
        # 第 3 步（20->30ms）：r1 decode(1)，r2 prefill(4)，合计 5
        self.assertEqual(res["steps"][2]["scheduled"], {"r1": 1, "r2": 4})
        # 第 4 步（30->40ms）：r1 decode(1) 结束，r2 prefill(2) 完成并产出首 token
        self.assertEqual(res["steps"][3]["scheduled"], {"r1": 1, "r2": 2})
        # 第 5 步（40->50ms）：r2 decode(1) 结束
        self.assertEqual(res["steps"][4]["scheduled"], {"r2": 1})

        # 每条请求仅完成一次
        finished_ids = [rid for step in res["steps"] for rid in step["finished_ids"]]
        self.assertEqual(sorted(finished_ids), ["r1", "r2"])

    def test_burst_and_invalid_inputs(self):
        burst = [
            {
                "request_id": f"b{i}",
                "session_id": "burst",
                "arrival_ms": 0,
                "prompt": f"p{i}",
                "input_tokens": 8,
                "output_token_budget": 1 + (i % 4),
            }
            for i in range(6)
        ]
        res = sched.simulate(burst, policy="continuous", max_batch_size=3, token_budget=12, step_ms=5.0, ms_per_token=0.5)
        self.assertEqual(len(res["requests"]), 6)
        self.assertTrue(all(s["tokens_scheduled"] <= 12 for s in res["steps"]))
        self.assertTrue(all(s["occupied_slots"] <= 3 for s in res["steps"]))

        with self.assertRaises(ValueError):
            sched.simulate(burst, policy="unknown")
        with self.assertRaises(ValueError):
            sched.simulate(burst, max_batch_size=0)
        with self.assertRaises(ValueError):
            sched.simulate(burst, token_budget=0)
