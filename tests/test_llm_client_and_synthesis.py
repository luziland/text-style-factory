"""Unit tests for AsyncLLMClient, line-hash checkpointing, and reverse synthesis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest

from src.common.config import LLMConfig, load_profile_config
from src.common.llm_client import (
    AsyncLLMClient,
    DatasetSynthesizer,
    JSONLCheckpointer,
    LLMConnectionBlockedError,
    strip_thinking_artifacts,
)
from src.common.mask_guard import MaskGuard
from src.common.schema import InterimChunk, StyleTransferSample


def _make_chat_response(content: str) -> httpx2.Response:
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1730000000,
        "model": "qwen3:14b",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
    return httpx2.Response(200, json=payload)


def _make_chunk(idx: int, chosen: str) -> InterimChunk:
    cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(cfg)
    ctx = guard.mask(chosen)
    return InterimChunk(
        chunk_id=f"academic_test_{idx:03d}",
        profile="academic",
        tag="【学术改写：实验现象与误差归因】",
        chosen=chosen,
        masked_chosen=ctx.masked_text,
        mask_map=ctx.mapping,
        meta={"source_file": f"doc_{idx}.md", "heading_path": "实验"},
    )


@pytest.mark.asyncio
async def test_thinking_chain_suppression_and_artifact_stripping() -> None:
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return _make_chat_response(
            "<think>\nLet me analyze step by step...\n</think>\n"
            "值得注意的是，实验采样带宽稳定在 12.50 MHz。"
        )

    cfg = LLMConfig(
        base_url="http://mock.local/v1",
        api_key="test-key",
        model="qwen3:14b",
        disable_thinking=True,
        append_no_think_soft_switch=True,
        requests_per_minute=0,
    )
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        client = AsyncLLMClient(cfg, http_client=http_client)
        try:
            result = await client.complete("sys", "user text")
        finally:
            await client.close()

    assert len(captured_bodies) == 1
    body = captured_bodies[0]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][1]["content"].endswith("/no_think")
    assert result == "值得注意的是，实验采样带宽稳定在 12.50 MHz。"
    assert "<think>" not in result


def test_strip_thinking_artifacts_handles_fences_and_unclosed_tags() -> None:
    assert strip_thinking_artifacts("<think>abc</think>\n```\n正文内容\n```") == "正文内容"
    assert strip_thinking_artifacts("先保留？<think>未闭合思考") == "先保留？"


@pytest.mark.asyncio
async def test_proxy_403_raises_blocked_error_immediately() -> None:
    call_count = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal call_count
        call_count += 1
        return httpx2.Response(403, text="Port 11434 not allowed for HTTP")

    cfg = LLMConfig(
        base_url="http://localhost:11434/v1",
        max_retries=3,
        requests_per_minute=0,
    )
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        client = AsyncLLMClient(cfg, http_client=http_client)
        try:
            with pytest.raises(LLMConnectionBlockedError):
                await client.complete("sys", "user")
        finally:
            await client.close()

    assert call_count == 1


@pytest.mark.asyncio
async def test_line_hash_checkpointing_and_crash_recovery(tmp_path: Path) -> None:
    profile_cfg = load_profile_config("academic")
    chunks = [
        _make_chunk(i, f"实验测试 #{i} 测得采样频率为 $f_{i} = 10.0\\,\\mathrm{{kHz}}$，误差为 0.05 mm。")
        for i in range(5)
    ]
    interim_path = tmp_path / "interim.jsonl"
    interim_lines = [c.model_dump_json() for c in chunks]
    interim_path.write_text("\n".join(interim_lines) + "\n", encoding="utf-8")

    output_path = tmp_path / "processed.jsonl"
    pre_samples = []
    for i in range(2):
        lhash = JSONLCheckpointer.compute_line_hash(interim_lines[i])
        pre_samples.append(
            StyleTransferSample(
                instruction="inst",
                input="in",
                chosen=chunks[i].chosen,
                rejected="bad",
                meta={"line_hash": lhash, "chunk_id": chunks[i].chunk_id},
            ).model_dump_json()
        )
    # Simulate trailing crash-corrupted partial JSON line
    output_path.write_text(
        "\n".join(pre_samples) + '\n{"instruction": "truncated_crash...\n',
        encoding="utf-8",
    )

    http_calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal http_calls
        http_calls += 1
        req_json = json.loads(request.content.decode("utf-8"))
        user_msg = req_json["messages"][1]["content"]
        # Both synth_input and synth_rejected need the ⟪MATH_0⟫ token preserved
        if "用力过猛" in user_msg:
            return _make_chat_response("极其震撼地赋能了 ⟪MATH_0⟫ 与 0.05 mm 的飞跃。")
        return _make_chat_response("值得注意的是，本测试记录了 ⟪MATH_0⟫，误差为 0.05 mm。")

    llm_cfg = LLMConfig(
        base_url="http://mock.local/v1",
        max_concurrency=1,
        requests_per_minute=0,
    )
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        client = AsyncLLMClient(llm_cfg, http_client=http_client)
        try:
            synth = DatasetSynthesizer(
                client, profile_cfg, llm_cfg=llm_cfg, programmatic_bad_ratio=0.0
            )
            stats1 = await synth.run_file(interim_path, output_path)
            assert stats1.total_seen == 5
            assert stats1.skipped_checkpoint == 2
            assert stats1.synthesized == 3
            assert stats1.dropped_guard_failures == 0
            # 3 remaining chunks * 2 calls (input + rejected) = 6 HTTP calls
            assert http_calls == 6

            lines = output_path.read_text(encoding="utf-8").strip().splitlines()
            assert len(lines) == 5
            for line in lines:
                StyleTransferSample.model_validate(json.loads(line))

            # Second run must skip all 5 completed chunks with 0 HTTP calls
            stats2 = await synth.run_file(interim_path, output_path)
            assert stats2.skipped_checkpoint == 5
            assert stats2.synthesized == 0
            assert http_calls == 6
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_mask_guard_retry_drop_and_rejected_sanitization(tmp_path: Path) -> None:
    profile_cfg = load_profile_config("academic")
    chunk_recover = _make_chunk(
        0, "实测FPGA采样带宽为 12.50 MHz，状态方程如 $x_{k+1} = Ax_k$ 所示。"
    )
    chunk_drop = _make_chunk(
        1, "关节控制率满足 $u = -Kx$，重复定位误差优于 0.005 mm。"
    )
    interim_path = tmp_path / "interim.jsonl"
    interim_path.write_text(
        chunk_recover.model_dump_json() + "\n" + chunk_drop.model_dump_json() + "\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "out.jsonl"

    recover_attempts = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal recover_attempts
        req_json = json.loads(request.content.decode("utf-8"))
        user_msg = req_json["messages"][1]["content"]

        if "用力过猛" in user_msg:
            # Include a mangled leftover token ⟪MATH_99 alongside valid ⟪MATH_0⟫
            return _make_chat_response(
                "极其高端地赋能了 12.50 MHz 带宽与 ⟪MATH_0⟫ 及 ⟪MATH_99 架构基石。"
            )

        if "12.50 MHz" in user_msg:
            recover_attempts += 1
            if recover_attempts == 1:
                # Tamper trailing zero on first try -> Guard must reject and trigger retry
                return _make_chat_response(
                    "值得注意的是，实测带宽为 12.5 MHz，方程如 ⟪MATH_0⟫ 所示。"
                )
            return _make_chat_response(
                "值得注意的是，实测带宽为 12.50 MHz，方程如 ⟪MATH_0⟫ 所示。"
            )

        # Persistent failure for chunk_drop: omit ⟪MATH_0⟫ on every attempt
        return _make_chat_response("值得注意的是，重复定位误差优于 0.005 mm。")

    llm_cfg = LLMConfig(
        base_url="http://mock.local/v1",
        max_concurrency=1,
        requests_per_minute=0,
    )
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        client = AsyncLLMClient(llm_cfg, http_client=http_client)
        try:
            synth = DatasetSynthesizer(
                client, profile_cfg, llm_cfg=llm_cfg, programmatic_bad_ratio=0.0
            )
            stats = await synth.run_file(interim_path, output_path)
        finally:
            await client.close()

    assert stats.synthesized == 1
    assert stats.dropped_guard_failures == 1
    assert recover_attempts == 2

    sample = stats.samples[0]
    assert sample.meta["input_attempts"] == 2
    assert "12.50 MHz" in sample.input
    assert "$x_{k+1} = Ax_k$" in sample.input
    assert "$x_{k+1} = Ax_k$" in sample.rejected
    assert "⟪" not in sample.rejected and "⟫" not in sample.rejected

    written = output_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(written) == 1
