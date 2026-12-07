"""Day 10 参考实现：按应用 chat template 后的精确 token ID 最长公共前缀构造五档负载。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jsonschema import validate

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "schemas" / "workload.json"
DEFAULT_RATIOS = (0.0, 0.25, 0.5, 0.75, 0.9)


def render_prompt_ids(tokenizer: Any, prompt: str, *, enable_thinking: bool = False) -> list[int]:
    """把单条用户消息套用 chat template 并编码为精确 token ID 列表。"""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt 必须是非空字符串")
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )
        if hasattr(rendered, "input_ids"):
            rendered = rendered.input_ids
        if isinstance(rendered, list) and rendered and isinstance(rendered[0], list):
            rendered = rendered[0]
        return [int(t) for t in rendered]
    ids = tokenizer.encode(prompt, add_special_tokens=True)
    return [int(t) for t in ids]


def longest_common_prefix_len(ids_a: list[int], ids_b: list[int]) -> int:
    """计算两个 token ID 序列的最长公共前缀长度。"""
    n = 0
    for a, b in zip(ids_a, ids_b):
        if a != b:
            break
        n += 1
    return n


def block_aligned_cached_tokens(lcp_tokens: int, block_size: int) -> int:
    """给定精确公共前缀长度与引擎 block_size，计算理论上可命中的整块缓存 token 数。"""
    if lcp_tokens < 0 or block_size < 1:
        raise ValueError("lcp_tokens 必须 >= 0 且 block_size >= 1")
    return (lcp_tokens // block_size) * block_size


def _build_fixed_length_prompt(
    tokenizer: Any,
    *,
    anchor_text: str,
    target_tokens: int,
    suffix_label: str,
    enable_thinking: bool = False,
) -> tuple[str, list[int]]:
    """在固定前缀文本后追加独立后缀，尽量逼近并精确对齐 target_tokens。"""
    text = anchor_text
    ids = render_prompt_ids(tokenizer, text, enable_thinking=enable_thinking)
    idx = 0
    # 先粗加独立词元直到达到或超过目标长度
    while len(ids) < target_tokens:
        need = target_tokens - len(ids)
        step = max(1, need // 2)
        chunk = "".join(f" {suffix_label}{idx + k:03d}" for k in range(step))
        idx += step
        candidate = text + chunk
        cand_ids = render_prompt_ids(tokenizer, candidate, enable_thinking=enable_thinking)
        if len(cand_ids) <= target_tokens:
            text, ids = candidate, cand_ids
        else:
            # 退回逐词元追加
            break
    while len(ids) < target_tokens:
        unit = f" {suffix_label}{idx:03d}"
        idx += 1
        candidate = text + unit
        cand_ids = render_prompt_ids(tokenizer, candidate, enable_thinking=enable_thinking)
        if len(cand_ids) > target_tokens:
            # 尝试更短的单字符填充以精确命中 target_tokens
            single_added = False
            for filler in (" a", " b", " c", " x", " y", " z", " 1", " 2", " 3"):
                cand2 = text + filler
                ids2 = render_prompt_ids(tokenizer, cand2, enable_thinking=enable_thinking)
                if len(ids) < len(ids2) <= target_tokens:
                    text, ids = cand2, ids2
                    single_added = True
                    break
            if not single_added:
                # 若单个 unit 超出目标长度，直接接受最接近结果并停止，由调用方核对
                text, ids = candidate, cand_ids
                break
        else:
            text, ids = candidate, cand_ids
    return text, ids


def build_prefix_workload(
    tokenizer: Any,
    *,
    ratios: tuple[float, ...] | list[float] = DEFAULT_RATIOS,
    target_total_tokens: int = 128,
    output_token_budget: int = 32,
    block_size: int = 16,
    interval_ms: float = 100.0,
    enable_thinking: bool = False,
) -> list[dict]:
    """构造五档共享前缀负载（含 1 条基准预热请求 + 每档 1 条对照请求）。

    每条记录严格符合 benchmarks/schemas/workload.json，并记录真实的
    `input_tokens` 与 `shared_prefix_tokens`（按应用 chat template 后的精确 LCP 计算）。
    """
    if target_total_tokens < 16 or output_token_budget < 1 or block_size < 1 or interval_ms < 0:
        raise ValueError("参数非法：检查 target_total_tokens / output_token_budget / block_size / interval_ms")
    ratios_list = [float(r) for r in ratios]
    if not ratios_list or any(r < 0.0 or r > 1.0 for r in ratios_list):
        raise ValueError("ratios 中的每个比例必须位于 [0.0, 1.0]")

    # 1. 构造参考基准请求（anchor）：由确定性单元组成，长度对齐 target_total_tokens
    base_prefix = "P000"
    anchor_text, anchor_ids = _build_fixed_length_prompt(
        tokenizer,
        anchor_text=base_prefix,
        target_tokens=target_total_tokens,
        suffix_label="pfx",
        enable_thinking=enable_thinking,
    )
    # 同时记录按单元切分的文本前缀表，便于按目标 LCP 精确截断
    prefix_candidates: list[tuple[str, list[int]]] = [("", render_prompt_ids(tokenizer, "Q000", enable_thinking=enable_thinking))]
    running_text = base_prefix
    running_ids = render_prompt_ids(tokenizer, running_text, enable_thinking=enable_thinking)
    prefix_candidates.append((running_text, running_ids))
    # 拆解 anchor_text 的空格分词片段，逐词累积建立长度索引
    parts = anchor_text.split(" ")
    cur = parts[0]
    prefix_candidates = [(cur, render_prompt_ids(tokenizer, cur, enable_thinking=enable_thinking))]
    for part in parts[1:]:
        cur = cur + " " + part
        prefix_candidates.append((cur, render_prompt_ids(tokenizer, cur, enable_thinking=enable_thinking)))

    # 估算 chat template 自身固定的前置 token 数（两条完全不同 prompt 的公共头部）
    probe_other_ids = render_prompt_ids(tokenizer, "ZZZ999", enable_thinking=enable_thinking)
    template_head_tokens = longest_common_prefix_len(anchor_ids, probe_other_ids)
    usable_span = max(1, len(anchor_ids) - template_head_tokens)

    rows: list[dict] = [
        {
            "request_id": "anchor-base",
            "session_id": "day10-prefix",
            "arrival_ms": 0.0,
            "prompt": anchor_text,
            "output_token_budget": int(output_token_budget),
            "input_tokens": len(anchor_ids),
            "shared_prefix_tokens": len(anchor_ids),
            "prefix_id": "anchor",
        }
    ]

    for idx, ratio in enumerate(ratios_list, start=1):
        pct = int(round(ratio * 100))
        if ratio == 0.0:
            # 0% 共享：完全不同的起始词元，确保只共享 chat template 自身头部
            prompt_text, prompt_ids = _build_fixed_length_prompt(
                tokenizer,
                anchor_text=f"DIF{idx:02d}",
                target_tokens=len(anchor_ids),
                suffix_label=f"u{idx}",
                enable_thinking=enable_thinking,
            )
        else:
            desired_lcp = template_head_tokens + int(round(usable_span * ratio))
            # 在 anchor 的词元前缀候选中，找与 anchor_ids 的 LCP 最接近 desired_lcp 的前缀文本
            best_text = prefix_candidates[0][0]
            best_diff = abs(longest_common_prefix_len(anchor_ids, prefix_candidates[0][1]) - desired_lcp)
            for cand_text, cand_ids in prefix_candidates:
                # 排除模板尾部的 1~3 个结束符影响：直接用完整文本加独立后缀测真实 LCP
                lcp = longest_common_prefix_len(anchor_ids, cand_ids)
                diff = abs(lcp - desired_lcp)
                if diff < best_diff:
                    best_diff = diff
                    best_text = cand_text
            prompt_text, prompt_ids = _build_fixed_length_prompt(
                tokenizer,
                anchor_text=best_text,
                target_tokens=len(anchor_ids),
                suffix_label=f"v{idx}",
                enable_thinking=enable_thinking,
            )

        exact_lcp = longest_common_prefix_len(anchor_ids, prompt_ids)
        rows.append(
            {
                "request_id": f"prefix-{pct:02d}",
                "session_id": "day10-prefix",
                "arrival_ms": float(idx * interval_ms),
                "prompt": prompt_text,
                "output_token_budget": int(output_token_budget),
                "input_tokens": len(prompt_ids),
                "shared_prefix_tokens": exact_lcp,
                "prefix_id": f"ratio-{pct:02d}",
            }
        )

    # 校验每一条输出都符合共享 workload schema
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    for row in rows:
        validate(row, schema)
    return rows


def write_workload_jsonl(rows: list[dict], output_path: str | Path) -> Path:
    """将负载写入 JSONL 文件并校验 schema。"""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    for row in rows:
        validate(row, schema)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return out
