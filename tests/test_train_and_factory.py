"""Unit tests for Unsloth trainer helpers, LLaMA-Factory exporter, sliding-context rewriter, and decoupling."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import httpx2
import pytest
import yaml

from src.common.config import DEFAULT_PROJECT_ROOT, LLMConfig, load_profile_config
from src.common.docx_io import NS, rewrite_docx_document
from src.common.llm_client import (
    AsyncLLMClient,
    DatasetSynthesizer,
    MockSynthesisClient,
    OllamaCLIClient,
)
from src.common.mask_guard import MaskGuard
from src.common.schema import InterimChunk, StyleTransferSample
from src.factory.register_ollama import QWEN3_NOTHINK_TEMPLATE, generate_modelfile
from src.factory.rewriter_cli import DocumentRewriter, MockRewriterClient
from src.pipelines.fetch_pre2022_papers import (
    ArticleMetadata,
    convert_aas_html_to_markdown,
    parse_article_metadata,
)
from src.train.export_llamafactory import export_llamafactory_bundle
from src.train.train_unsloth import (
    _filter_supported_kwargs,
    _import_orpo_classes,
    _tokenizer_kwarg,
    build_orpo_records,
    build_sft_records,
    format_chat_messages,
    resolve_precision,
)


def _sample_records(n: int = 10) -> list[StyleTransferSample]:
    return [
        StyleTransferSample(
            instruction="【学术改写：实验现象与误差归因】\n请去除 AI 套话。",
            input=f"值得注意的是，实验 #{i} 测得采样带宽为 12.50 MHz，公式 $x_{i}=1$。",
            chosen=f"实验 #{i} 测得采样带宽为 12.50 MHz，公式 $x_{i}=1$。",
            rejected=f"在当今极具意义的语境下，实验 #{i} 赋能了 12.50 MHz 与 $x_{i}=1$。",
            meta={"chunk_id": f"c_{i}"},
        )
        for i in range(n)
    ]


def _make_chat_response(content: str) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "chatcmpl-rewriter",
            "object": "chat.completion",
            "created": 1730000000,
            "model": "qwen3:8b",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        },
    )


# ---------------------------------------------------------------------------
# 1. train_unsloth.py Pure-Python Helpers & Dry-Run CLI
# ---------------------------------------------------------------------------


def test_sft_strict_fidelity_mix_and_orpo_records() -> None:
    profile_cfg = load_profile_config("academic")
    assert profile_cfg.training.strict_fidelity_ratio == pytest.approx(0.0)
    samples = _sample_records(10)

    # Profile with strict_fidelity_ratio == 0.0 and no strict_fidelity_instruction works cleanly
    sft_v3 = build_sft_records(samples, profile_cfg, seed=42)
    assert len(sft_v3) == 10
    assert all(not r["is_strict_fidelity"] for r in sft_v3)

    # Explicit strict_fidelity_ratio (used by profiles like pm_trilogy) mixes identity anchors
    fidelity_cfg = profile_cfg.model_copy(
        update={
            "prompts": {**profile_cfg.prompts, "strict_fidelity_instruction": "【严格保真】原样输出："},
            "training": profile_cfg.training.model_copy(update={"strict_fidelity_ratio": 0.1}),
        }
    )
    sft = build_sft_records(samples, fidelity_cfg, seed=42)
    fidelity = [r for r in sft if r["is_strict_fidelity"]]
    assert len(fidelity) == 1
    assert len(sft) == 11
    assert fidelity[0]["messages"][2]["content"] in {s.chosen for s in samples}
    assert fidelity[0]["messages"][1]["content"].endswith(
        fidelity[0]["messages"][2]["content"]
    )
    rendered = format_chat_messages(fidelity[0]["messages"])
    assert "<|im_start|>system" in rendered
    assert "<|im_start|>assistant" in rendered

    orpo = build_orpo_records(samples, profile_cfg)
    assert len(orpo) == 10
    assert all(r["chosen"] != r["rejected"] for r in orpo)


def test_resolve_precision_for_t4_and_ampere() -> None:
    # Colab T4 (sm_75) has bf16_supported=False -> must select fp16=True, bf16=False
    assert resolve_precision("auto", bf16_supported=False) == (True, False)
    # Ampere / Blackwell (sm_80+) has bf16_supported=True -> selects fp16=False, bf16=True
    assert resolve_precision("auto", bf16_supported=True) == (False, True)
    assert resolve_precision("fp16", bf16_supported=True) == (True, False)
    assert resolve_precision("bf16", bf16_supported=False) == (False, True)


def test_train_unsloth_cli_dry_run(tmp_path: Path) -> None:
    ds_path = tmp_path / "train.jsonl"
    ds_path.write_text(
        "\n".join(s.model_dump_json() for s in _sample_records(5)) + "\n",
        encoding="utf-8",
    )
    for stage in ("sft", "orpo"):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.train.train_unsloth",
                "--profile",
                "academic",
                "--stage",
                stage,
                "--dataset",
                str(ds_path),
                "--dry-run",
            ],
            cwd=DEFAULT_PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert f"academic / {stage}" in proc.stdout


# ---------------------------------------------------------------------------
# 2. export_llamafactory.py Tests
# ---------------------------------------------------------------------------


def test_export_llamafactory_bundle(tmp_path: Path) -> None:
    profile_cfg = load_profile_config("academic")
    ds_path = tmp_path / "train.jsonl"
    ds_path.write_text(
        "\n".join(s.model_dump_json() for s in _sample_records(10)) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "lf_out"
    paths = export_llamafactory_bundle(
        profile_cfg=profile_cfg,
        dataset_path=ds_path,
        output_dir=out_dir,
        model_name="unsloth/Qwen3-8B-unsloth-bnb-4bit",
        precision="fp16",
    )
    assert all(p.exists() for p in paths.values())

    info = json.loads(paths["dataset_info"].read_text(encoding="utf-8"))
    assert "academic_sft" in info
    assert info["academic_orpo"]["ranking"] is True
    assert info["academic_orpo"]["columns"]["chosen"] == "chosen"
    assert info["academic_orpo"]["columns"]["rejected"] == "rejected"

    sft_lines = paths["sft_data"].read_text(encoding="utf-8").strip().splitlines()
    orpo_lines = paths["orpo_data"].read_text(encoding="utf-8").strip().splitlines()
    assert len(sft_lines) == 10
    assert len(orpo_lines) == 10

    sft_yaml = yaml.safe_load(paths["sft_yaml"].read_text(encoding="utf-8"))
    orpo_yaml = yaml.safe_load(paths["orpo_yaml"].read_text(encoding="utf-8"))
    assert sft_yaml["lora_rank"] == 32
    assert sft_yaml["lora_alpha"] == 64
    assert sft_yaml["fp16"] is True
    assert sft_yaml["bf16"] is False
    assert orpo_yaml["stage"] == "orpo"
    assert orpo_yaml["pref_beta"] == 0.18


# ---------------------------------------------------------------------------
# 3. rewriter_cli.py Sampling, Sliding Context & MaskGuard Fallback Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rewriter_sampling_sliding_context_and_passthrough() -> None:
    profile_cfg = load_profile_config("academic")
    raw_doc = (
        "---\ntitle: Test\n---\n\n"
        "# 1. 引言\n"
        "第一段原始草稿包含公式 $a=1$ 与冗余连接词。\n\n"
        "$$\nE = mc^2\n$$\n\n"
        "```python\nx = 1\n```\n\n"
        "![测试图](fig/test.png)\n\n"
        "同节第二段原始草稿测得频率为 50.0 Hz。\n\n"
        "# 3. 实验结果与误差分析\n"
        "跨节第三段原始草稿实测采样带宽为 12.50 MHz。"
    )

    captured_requests: list[dict[str, Any]] = []
    rewritten_para_1 = "第一段已润色定稿（精简版，不含冗余词），保留公式 ⟪MATH_0⟫。" + "尾句上下文，" * 8

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        user_msg = body["messages"][1]["content"]
        if "第一段原始草稿" in user_msg:
            return _make_chat_response(rewritten_para_1)
        if "同节第二段原始草稿" in user_msg:
            return _make_chat_response("同节第二段润色定稿测得频率稳定在 50.0 Hz。")
        return _make_chat_response("跨节第三段润色定稿实测采样带宽稳定于 12.50 MHz。")

    llm_cfg = LLMConfig(
        base_url="http://mock.local/v1",
        max_concurrency=1,
        requests_per_minute=0,
    )
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        client = AsyncLLMClient(llm_cfg, http_client=http_client)
        try:
            rewriter = DocumentRewriter(
                client=client, profile_cfg=profile_cfg, candidates=1
            )
            rendered, stats = await rewriter.rewrite_document(raw_doc, ".md")
        finally:
            await client.close()

    assert stats.total_prose_blocks == 3
    assert stats.rewritten_blocks == 3
    assert stats.fallback_blocks == 0
    assert len(captured_requests) == 3

    # Check academic profile sampling isolation
    for req in captured_requests:
        assert req["temperature"] == pytest.approx(0.55)
        assert req["top_p"] == pytest.approx(0.9)
        assert req["repetition_penalty"] == pytest.approx(1.04)
        assert req["min_p"] == pytest.approx(0.05)
        assert req["chat_template_kwargs"] == {"enable_thinking": False}

    # 1) Same-section paragraph #2 receives rewritten paragraph #1 tail (<=200 chars),
    #    NOT paragraph #1's raw draft text
    second_user_prompt = captured_requests[1]["messages"][1]["content"]
    expected_unmasked_tail = (
        "第一段已润色定稿（精简版，不含冗余词），保留公式 $a=1$。" + "尾句上下文，" * 8
    )[-200:]
    assert expected_unmasked_tail in second_user_prompt
    assert "第一段原始草稿" not in second_user_prompt

    # 2) Heading `# 3. 实验结果与误差分析` immediately resets `prev_context` to ""
    third_user_prompt = captured_requests[2]["messages"][1]["content"]
    assert "[上文语境参考" not in third_user_prompt
    assert "同节第二段润色定稿" not in third_user_prompt
    assert expected_unmasked_tail not in third_user_prompt

    # Verify passthrough structures remained intact
    assert "---\ntitle: Test\n---" in rendered
    assert "$$\nE = mc^2\n$$" in rendered
    assert "```python\nx = 1\n```" in rendered
    assert "![测试图](fig/test.png)" in rendered
    assert "$a=1$" in rendered
    assert "12.50 MHz" in rendered


@pytest.mark.asyncio
async def test_rewriter_guard_retry_and_original_fallback() -> None:
    profile_cfg = load_profile_config("academic")
    raw_doc = (
        "## 3. 实验测试\n"
        "第一段实测带宽为 12.50 MHz。\n\n"
        "第二段状态满足 $u = -Kx$，误差为 0.005 mm。"
    )

    para1_calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal para1_calls
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][1]["content"]
        if "第一段实测带宽" in user_msg:
            para1_calls += 1
            if para1_calls == 1:
                # Corrupt sig-fig trailing zero -> triggers Guard retry
                return _make_chat_response("第一段润色后带宽为 12.5 MHz。")
            return _make_chat_response("第一段润色后带宽稳定在 12.50 MHz。")

        # Always omit ⟪MATH_0⟫ for paragraph 2 -> must fall back to original prose
        return _make_chat_response("第二段润色后丢失了公式，仅剩误差 0.005 mm。")

    llm_cfg = LLMConfig(
        base_url="http://mock.local/v1",
        max_concurrency=1,
        requests_per_minute=0,
    )
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
        client = AsyncLLMClient(llm_cfg, http_client=http_client)
        try:
            rewriter = DocumentRewriter(
                client=client, profile_cfg=profile_cfg, candidates=1
            )
            rendered, stats = await rewriter.rewrite_document(raw_doc, ".md")
        finally:
            await client.close()

    assert para1_calls == 2
    assert stats.rewritten_blocks == 1
    assert stats.fallback_blocks == 1
    assert stats.guard_retries >= 1
    assert "第一段润色后带宽稳定在 12.50 MHz。" in rendered
    # Original paragraph 2 preserved untouched due to fallback
    assert "第二段状态满足 $u = -Kx$，误差为 0.005 mm。" in rendered


# ---------------------------------------------------------------------------
# 4. Notebook & Cross-Module Decoupling Tests
# ---------------------------------------------------------------------------


def test_colab_notebook_valid_nbformat() -> None:
    nb_path = DEFAULT_PROJECT_ROOT / "notebooks" / "colab_t4_train.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6


def test_train_and_factory_have_no_hardcoded_domain_logic() -> None:
    forbidden = ["academic", "学术改写", "script_builder", "边狱", "Unity"]
    for folder in ("common", "train", "factory"):
        target_dir = DEFAULT_PROJECT_ROOT / "src" / folder
        for py_file in target_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for token in forbidden:
                assert token not in content, (
                    f"Hardcoded domain token '{token}' found in src/{folder}/{py_file.name}"
                )


def test_convert_aas_html_normalizes_formulas_and_dedups_comments() -> None:
    html_fragment = """
    <!-- 重复注释段落，必须被剥离 -->
    <p>系统状态更新方程如公式所示<sup>[<span class="xref">1</span>-<span class="xref">3</span>]</sup>，参数为 $x_k$。</p>
    <table class="formula"><tr><td>$$ \\begin{equation} x_{k+1} = A x_k + B u_k \\end{equation} $$</td><td>(1)</td></tr></table>
    <h3>1. 实验分析</h3>
    <p>""" + ("测试结果表明控制误差收敛至 0.05 mm，满足实际工程指标。" * 130) + "</p>"

    meta = ArticleMetadata(
        title="测试预2022论文",
        year=2021,
        doi="10.16383/j.aas.c200001",
        url="https://www.aas.net.cn/cn/article/doi/10.16383/j.aas.c200001",
        article_id="00000000-0000-0000-0000-000000000001",
    )
    md = convert_aas_html_to_markdown(html_fragment, meta)
    assert md is not None
    assert "重复注释段落" not in md
    assert "[1-3]" in md
    assert "$$ \\begin{equation}" not in md
    assert "$$\nx_{k+1} = A x_k + B u_k\n$$" in md

    profile_cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(profile_cfg)
    ctx = guard.mask(md)
    assert guard.unmask(ctx.masked_text, ctx) == md

    # Pre-2022 gate rejects >= 2022 papers
    future_html = (
        '<meta name="citation_title" content="Future">'
        '<meta name="citation_year" content="2023">'
        '<input id="articleId" value="00000000-0000-0000-0000-000000000002"/>'
    )
    assert parse_article_metadata(future_html, "10.16383/j.aas.c220001") is None


def test_register_ollama_generates_valid_modelfile(tmp_path: Path) -> None:
    profile_cfg = load_profile_config("academic")
    gguf_path = tmp_path / "model-q5_k_m.gguf"
    gguf_path.write_bytes(b"GGUF")

    modelfile_txt = generate_modelfile(gguf_path, profile_cfg, num_ctx=4096)
    assert f"FROM {gguf_path.resolve()}" in modelfile_txt
    assert "PARAMETER temperature 0.55" in modelfile_txt
    assert "PARAMETER top_p 0.9" in modelfile_txt
    assert "PARAMETER min_p 0.05" in modelfile_txt
    assert "PARAMETER repeat_penalty 1.04" in modelfile_txt
    assert 'TEMPLATE """' in modelfile_txt
    assert 'SYSTEM """' in modelfile_txt

    out_mf = tmp_path / "out.Modelfile"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.factory.register_ollama",
            "--profile",
            "academic",
            "--model-name",
            "academic-rewriter",
            "--gguf",
            str(gguf_path),
            "--modelfile-out",
            str(out_mf),
            "--dry-run",
        ],
        cwd=DEFAULT_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_mf.exists()


def test_local_unsloth_synth_dry_run(tmp_path: Path) -> None:
    interim_path = tmp_path / "chunks.jsonl"
    out_path = tmp_path / "dataset.jsonl"
    chunk = InterimChunk(
        chunk_id="c_0",
        profile="academic",
        tag="【学术改写：引言背景】",
        chosen="测试人类原文。",
        masked_chosen="测试人类原文。",
        mask_map={},
    )
    interim_path.write_text(chunk.model_dump_json() + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.common.local_unsloth_synth",
            "--profile",
            "academic",
            "--interim",
            str(interim_path),
            "--output",
            str(out_path),
            "--dtype",
            "fp16",
            "--dry-run",
        ],
        cwd=DEFAULT_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert '"pending": 1' in proc.stdout


def test_trl_kwargs_routing_and_export_only_dry_run(tmp_path: Path) -> None:
    class _LegacyTrainer:
        def __init__(self, model: Any, tokenizer: Any, packing: bool = False) -> None:
            pass

    class _ModernTrainer:
        def __init__(self, model: Any, processing_class: Any) -> None:
            pass

    assert _tokenizer_kwarg(_LegacyTrainer, "tok") == {"tokenizer": "tok"}
    assert _tokenizer_kwarg(_ModernTrainer, "tok") == {"processing_class": "tok"}
    filtered = _filter_supported_kwargs(
        _ModernTrainer, {"model": "m", "processing_class": "tok", "packing": False}
    )
    assert filtered == {"model": "m", "processing_class": "tok"}

    adapter_dir = tmp_path / "lora_adapter"
    adapter_dir.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train.train_unsloth",
            "--profile",
            "academic",
            "--stage",
            "orpo",
            "--resume-adapter",
            str(adapter_dir),
            "--export-only",
            "--export",
            "gguf_q5_k_m",
            "--dry-run",
        ],
        cwd=DEFAULT_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "export_only=True" in proc.stdout


def test_register_ollama_with_lora_adapter(tmp_path: Path) -> None:
    profile_cfg = load_profile_config("academic")
    adapter_dir = tmp_path / "academic_orpo_lora"
    adapter_dir.mkdir()

    modelfile_txt = generate_modelfile(
        None,
        profile_cfg,
        num_ctx=4096,
        lora_adapter_path=adapter_dir,
        base_ollama_model="qwen3:8b",
    )
    assert "FROM qwen3:8b" in modelfile_txt
    assert f"ADAPTER {adapter_dir.resolve()}" in modelfile_txt
    assert "PARAMETER temperature 0.5" in modelfile_txt


@pytest.mark.asyncio
async def test_synthesizer_progress_callback_and_max_mask_tokens(tmp_path: Path) -> None:
    profile_cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(profile_cfg)
    c_ok = InterimChunk(
        chunk_id="ok_0",
        profile="academic",
        tag="【学术改写：引言背景】",
        chosen="系统状态方程如 $x=1$ 所示。",
        masked_chosen=guard.mask("系统状态方程如 $x=1$ 所示。").masked_text,
        mask_map=guard.mask("系统状态方程如 $x=1$ 所示。").mapping,
    )
    heavy_text = "公式 " + " ".join(f"$x_{i}={i}$" for i in range(6)) + " 结束。"
    heavy_ctx = guard.mask(heavy_text)
    c_heavy = InterimChunk(
        chunk_id="heavy_1",
        profile="academic",
        tag="【学术改写：系统与算法原理】",
        chosen=heavy_text,
        masked_chosen=heavy_ctx.masked_text,
        mask_map=heavy_ctx.mapping,
    )
    interim_path = tmp_path / "interim.jsonl"
    interim_path.write_text(
        c_ok.model_dump_json() + "\n" + c_heavy.model_dump_json() + "\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "out.jsonl"

    progress_events: list[tuple[int, int, int]] = []
    synth = DatasetSynthesizer(
        MockSynthesisClient(profile_cfg.ai_cliche_blacklist),
        profile_cfg,
        guard=guard,
        is_mock=True,
    )
    stats = await synth.run_file(
        interim_path,
        out_path,
        max_mask_tokens=2,
        progress_callback=lambda done, tot, st: progress_events.append(
            (done, tot, st.synthesized)
        ),
    )
    assert stats.synthesized == 1
    assert stats.dropped_guard_failures == 1
    assert progress_events == [(1, 1, 1)]


def test_import_orpo_classes_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    fake_trl = types.ModuleType("trl")
    fake_exp = types.ModuleType("trl.experimental")
    fake_orpo = types.ModuleType("trl.experimental.orpo")

    class _ExpORPOConfig:
        pass

    class _ExpORPOTrainer:
        pass

    fake_orpo.ORPOConfig = _ExpORPOConfig
    fake_orpo.ORPOTrainer = _ExpORPOTrainer

    monkeypatch.setitem(sys.modules, "trl", fake_trl)
    monkeypatch.setitem(sys.modules, "trl.experimental", fake_exp)
    monkeypatch.setitem(sys.modules, "trl.experimental.orpo", fake_orpo)

    cfg_cls, trainer_cls, impl = _import_orpo_classes()
    assert cfg_cls is _ExpORPOConfig
    assert trainer_cls is _ExpORPOTrainer
    assert impl == "trl.experimental.orpo.ORPOTrainer"


def test_dpo_stage_dry_run_and_colab_popen_streaming(tmp_path: Path) -> None:
    ds_path = tmp_path / "train.jsonl"
    ds_path.write_text(
        "\n".join(s.model_dump_json() for s in _sample_records(4)) + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train.train_unsloth",
            "--profile",
            "academic",
            "--stage",
            "dpo",
            "--dataset",
            str(ds_path),
            "--dry-run",
        ],
        cwd=DEFAULT_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "academic / dpo" in proc.stdout

    nb_text = (DEFAULT_PROJECT_ROOT / "notebooks" / "colab_t4_train.ipynb").read_text(
        encoding="utf-8"
    )
    assert "subprocess.Popen" in nb_text
    assert "capture_output=False" not in nb_text


def test_qwen3_nothink_template_contains_empty_think_tags() -> None:
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\n" in QWEN3_NOTHINK_TEMPLATE


@pytest.mark.asyncio
async def test_ollama_cli_client_positional_prompt_and_ansi_strip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_args: list[tuple[Any, ...]] = []

    class _FakeProc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            payload = (
                "\x1b[?25l\x1b[1G<think>\n</think>\n\n"
                "改写正文保留 12.50 MHz 与 ⟪MATH_0⟫。\x1b[K\r\n"
            ).encode("utf-8")
            return payload, b""

    async def _fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        del kwargs
        captured_args.append(args)
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    client = OllamaCLIClient(model="academic-rewriter", keepalive="15m")
    out = await client.complete("SYS", "第一行\n第二行")
    assert out == "改写正文保留 12.50 MHz 与 ⟪MATH_0⟫。"
    assert captured_args == [
        (
            "ollama",
            "run",
            "--nowordwrap",
            "--keepalive",
            "15m",
            "--think=false",
            "academic-rewriter",
            "第一行\n第二行\n/no_think",
        )
    ]


@pytest.mark.asyncio
async def test_docx_io_preserves_tables_blanks_and_subscripts(tmp_path: Path) -> None:
    profile_cfg = load_profile_config("academic")
    w_ns = NS["w"]
    doc_xml = f"""<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<w:document xmlns:w="{w_ns}">
  <w:body>
    <w:p><w:r><w:t>1  实验目的</w:t></w:r></w:p>
    <w:p>
      <w:r><w:t>值得注意的是，实验中测得向心力 F</w:t></w:r>
      <w:r><w:rPr><w:vertAlign w:val="subscript"/></w:rPr><w:t>n</w:t></w:r>
      <w:r><w:t xml:space="preserve"> 与 9.792 m/s</w:t></w:r>
      <w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:t>2</w:t></w:r>
      <w:r><w:t>，实测留空：δν = ______ Hz。</w:t></w:r>
    </w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>参数</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>记录</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>表格保留</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>______ Hz</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
    src_docx = tmp_path / "in.docx"
    out_docx = tmp_path / "out.docx"
    with zipfile.ZipFile(src_docx, "w") as z:
        z.writestr("word/document.xml", doc_xml.encode("utf-8"))

    rewriter = DocumentRewriter(
        client=MockRewriterClient(profile_cfg.ai_cliche_blacklist),
        profile_cfg=profile_cfg,
    )
    stats, md_preview = await rewrite_docx_document(
        src_docx, out_docx, rewriter, profile_cfg
    )
    assert stats.total_prose_blocks == 1
    assert stats.rewritten_blocks == 1
    assert stats.fallback_blocks == 0
    assert "| 表格保留 |" in md_preview

    with zipfile.ZipFile(out_docx, "r") as z:
        out_root = ET.fromstring(z.read("word/document.xml"))
    body = out_root.find("w:body", NS)
    assert body is not None
    assert len(body.findall("w:tbl", NS)) == 1
    paras = body.findall("w:p", NS)
    rewritten_txt = "".join(paras[1].itertext())
    assert "值得注意的是" not in rewritten_txt
    assert "Fn" in rewritten_txt
    assert "9.792 m/s2" in rewritten_txt
    assert "______" in rewritten_txt
    verts = [
        v.attrib.get(f"{{{w_ns}}}val")
        for v in paras[1].findall(".//w:vertAlign", NS)
    ]
    assert verts == ["subscript", "superscript"]


@pytest.mark.asyncio
async def test_rewriter_canonicalizes_known_tokens_and_strips_echoed_context() -> None:
    profile_cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(profile_cfg)
    rewriter = DocumentRewriter(
        client=MockRewriterClient(),
        profile_cfg=profile_cfg,
        guard=guard,
        candidates=1,
    )

    # 1. Canonicalize known token separator drift (`⟪MATH: 0⟫` -> `⟪MATH_0⟫`)
    #    while rejecting unknown `⟪MATH: 99⟫` or broken `<MATH_0>`.
    p1 = "系统测得向心力 $F_{n}$ 为 12.50 N。"

    class _TokenDriftClient:
        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, user_prompt, kwargs
            return "实测向心力⟪MATH: 0⟫为12.50 N。"

    rewriter.client = _TokenDriftClient()  # type: ignore[assignment]
    out, retries, fell_back = await rewriter.rewrite_paragraph(p1, "【学术改写：实验现象与误差归因】", "")
    assert not fell_back
    assert retries == 0
    assert out == "实测向心力$F_{n}$为 12.50 N。"

    class _BadTokenClient:
        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, user_prompt, kwargs
            return "实测向心力⟪MATH: 99⟫为12.50 N。"

    rewriter.client = _BadTokenClient()  # type: ignore[assignment]
    out_bad, retries_bad, fell_back_bad = await rewriter.rewrite_paragraph(
        p1, "【学术改写：实验现象与误差归因】", ""
    )
    assert fell_back_bad
    assert retries_bad == profile_cfg.inference.max_guard_retries
    assert out_bad == p1

    # 2. Strip verbatim echoed context on attempt 0 and drop context on attempt 1 retry.
    seen_prompts: list[str] = []

    class _EchoThenRetryClient:
        def __init__(self) -> None:
            self.n = 0

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, kwargs
            seen_prompts.append(user_prompt)
            self.n += 1
            if self.n == 1:
                # Echo context + also return valid text -> should strip echoed context immediately
                return "上文结尾保留 50 Hz。\n\n本段测得带宽为 12.50 MHz。"
            return "本段测得带宽为 12.50 MHz。"

    rewriter.client = _EchoThenRetryClient()  # type: ignore[assignment]
    p2 = "本段测得带宽为 12.50 MHz。"
    out_echo, retries_echo, fell_back_echo = await rewriter.rewrite_paragraph(
        p2, "【学术改写：实验现象与误差归因】", "上文结尾保留 50 Hz。"
    )
    assert not fell_back_echo
    assert retries_echo == 0
    assert out_echo == "本段测得带宽为 12.50 MHz。"

    class _FailAttempt0ThenCheckRetryPrompt:
        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, kwargs
            seen_prompts.append(user_prompt)
            if len(seen_prompts) == 2:  # attempt 0 for next test
                return "错误篡改 9.9 MHz。"
            return "本段测得带宽为 12.50 MHz。"

    rewriter.client = _FailAttempt0ThenCheckRetryPrompt()  # type: ignore[assignment]
    out_r, retries_r, fell_back_r = await rewriter.rewrite_paragraph(
        p2, "【学术改写：实验现象与误差归因】", "上文结尾保留 50 Hz。"
    )
    assert not fell_back_r
    assert retries_r == 1
    assert out_r == "本段测得带宽为 12.50 MHz。"
    assert "上文结尾保留 50 Hz。" in seen_prompts[1]
    assert "上文结尾保留 50 Hz。" not in seen_prompts[2]

    # 3. Strip paraphrased echoed context & leaked [待改写正文] header
    class _MidMarkerAndParaphraseClient:
        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, user_prompt, kwargs
            return (
                "上文结尾内容保持一致\n\n"
                "[待改写正文]\n\n"
                "本段测得带宽为 12.50 MHz。"
            )

    rewriter.client = _MidMarkerAndParaphraseClient()  # type: ignore[assignment]
    out_mid, retries_mid, fell_back_mid = await rewriter.rewrite_paragraph(
        p2, "【学术改写：实验现象与误差归因】", "上文结尾内容保持一致："
    )
    assert not fell_back_mid
    assert retries_mid == 0
    assert out_mid == "本段测得带宽为 12.50 MHz。"

    class _ParaphraseEchoOnlyClient:
        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, user_prompt, kwargs
            return (
                "若实测存在明显偏离时应逐级修正\n\n"
                "本段测得带宽为 12.50 MHz。"
            )

    rewriter.client = _ParaphraseEchoOnlyClient()  # type: ignore[assignment]
    out_para, retries_para, fell_back_para = await rewriter.rewrite_paragraph(
        p2, "【学术改写：实验现象与误差归因】", "若实测存在明显偏离时，应逐级修正："
    )
    assert not fell_back_para
    assert retries_para == 0
    assert out_para == "本段测得带宽为 12.50 MHz。"
