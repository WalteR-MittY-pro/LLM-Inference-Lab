import json
import os
import tempfile
import unittest
from typing import TYPE_CHECKING
from pathlib import Path

from jsonschema import validate

from benchmarks.lessons import ROOT, lesson

pw = lesson(10, os.getenv("LAB_IMPL", "starter"))
if TYPE_CHECKING:
    from ..starter import exercise as pw


class DeterministicMockTokenizer:
    """离线确定性 Tokenizer：模拟 chat template 固定头尾（3 个头 token + 2 个尾 token）与空格分词。"""

    def __init__(self):
        self._vocab = {"<bos>": 1, "<user>": 2, "<nl>": 3, "<eos>": 4, "<assistant>": 5}

    def _id(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = len(self._vocab) + 1
        return self._vocab[piece]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        tokens = [self._id(tok) for tok in text.split() if tok]
        if add_special_tokens:
            return [1] + tokens + [4]
        return tokens

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, enable_thinking=False):
        content = messages[0]["content"]
        body = [self._id(tok) for tok in content.split() if tok]
        head = [1, 2, 3]
        tail = [4, 5] if add_generation_prompt else [4]
        return head + body + tail


class PrefixWorkloadTests(unittest.TestCase):
    def setUp(self):
        self.tok = DeterministicMockTokenizer()

    def test_lcp_and_block_alignment(self):
        self.assertEqual(pw.longest_common_prefix_len([1, 2, 3, 4], [1, 2, 9, 4]), 2)
        self.assertEqual(pw.longest_common_prefix_len([], [1, 2]), 0)
        self.assertEqual(pw.block_aligned_cached_tokens(0, 16), 0)
        self.assertEqual(pw.block_aligned_cached_tokens(15, 16), 0)
        self.assertEqual(pw.block_aligned_cached_tokens(16, 16), 16)
        self.assertEqual(pw.block_aligned_cached_tokens(47, 16), 32)
        with self.assertRaises(ValueError):
            pw.block_aligned_cached_tokens(-1, 16)
        with self.assertRaises(ValueError):
            pw.block_aligned_cached_tokens(16, 0)

    def test_build_five_tier_prefix_workload_and_schema(self):
        rows = pw.build_prefix_workload(
            self.tok,
            ratios=(0.0, 0.25, 0.5, 0.75, 0.9),
            target_total_tokens=100,
            output_token_budget=16,
            block_size=16,
            interval_ms=50.0,
        )
        self.assertEqual(len(rows), 6)  # 1 anchor + 5 tiers
        schema = json.loads((ROOT / "benchmarks/schemas/workload.json").read_text(encoding="utf-8"))
        for row in rows:
            validate(row, schema)

        anchor_ids = pw.render_prompt_ids(self.tok, rows[0]["prompt"])
        self.assertEqual(rows[0]["input_tokens"], len(anchor_ids))

        lcps = []
        for row in rows[1:]:
            ids = pw.render_prompt_ids(self.tok, row["prompt"])
            # 确认总输入长度一致，控制变量干净
            self.assertEqual(len(ids), len(anchor_ids))
            self.assertEqual(row["input_tokens"], len(ids))
            actual_lcp = pw.longest_common_prefix_len(anchor_ids, ids)
            self.assertEqual(row["shared_prefix_tokens"], actual_lcp)
            lcps.append(actual_lcp)

        # 五档共享前缀长度严格递增
        self.assertTrue(all(lcps[i] < lcps[i + 1] for i in range(len(lcps) - 1)), f"LCP 未严格递增: {lcps}")
        # 0% 档仅共享 chat template 自身 3 个头 token，小于 1 个 block（16）
        self.assertEqual(pw.block_aligned_cached_tokens(lcps[0], 16), 0)
        # 90% 档至少覆盖绝大多数整块
        self.assertGreaterEqual(pw.block_aligned_cached_tokens(lcps[-1], 16), 80)

    def test_write_workload_jsonl_roundtrip(self):
        rows = pw.build_prefix_workload(self.tok, target_total_tokens=64, output_token_budget=8)
        with tempfile.TemporaryDirectory() as tmp:
            out = pw.write_workload_jsonl(rows, Path(tmp) / "day10.jsonl")
            loaded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(loaded), len(rows))
            self.assertEqual([r["request_id"] for r in loaded], [r["request_id"] for r in rows])
