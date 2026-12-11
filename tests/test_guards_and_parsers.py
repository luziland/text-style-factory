"""Unit tests for MaskGuard invariants, academic cleaner/chunker, and plugin decoupling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.common.config import DEFAULT_PROJECT_ROOT, load_env_config, load_profile_config
from src.common.mask_guard import MaskGuard
from src.common.schema import InterimChunk
from src.pipelines.academic_builder import AcademicPipelineBuilder
from src.pipelines.base import create_builder

# ---------------------------------------------------------------------------
# 3 Built-in Complex Engineering Paragraphs
# ---------------------------------------------------------------------------

PARA_INTRO = (
    "在高速伺服驱动系统中，基于滑模观测器的无位置传感器控制方法对参数摄动具有较强鲁棒性 [1, 2]。"
    "当电机基频跨越 $f_e \\in [120, 850]\\,\\mathrm{Hz}$ 且预算成本低于 \\$15.50 时，"
    "传统符号函数引入的抖振使稳态转矩脉动超出额定转矩的 98.76\\% 安全阈值 \\cite{zhang2023pmsm}。"
)

PARA_ALGO = (
    "由状态观测器误差动力学方程 \\eqref{eq:1} 可知，系统阻尼特性受固有频率 \\(\\omega_n^2\\) 支配。\n"
    "\\begin{equation}\n"
    "\\label{eq:1}\n"
    "\\dot{x} =\n"
    "\\begin{bmatrix}\n"
    "0 & 1 \\\\\n"
    "-\\omega_n^2 & -2\\zeta\\omega_n\n"
    "\\end{bmatrix} x + B u\n"
    "\\end{equation}\n"
    "进一步构造李雅普诺夫函数 $$V(e) = \\frac{1}{2} e^T P e$$，可在 $t_r < 2.50\\,\\mathrm{ms}$ 内实现有限时间收敛。"
)

PARA_EXP = (
    "![伺服阶跃响应对比图](figures/step_response_v2.png)\n"
    "实验台架实测如图 \\ref{fig:exp} 所示，FPGA 采样带宽为 12.50 MHz，高频谐波衰减达到 -3.0 dB，"
    "转速调节时间控制在 3.14 ± 0.02 ms，关节末端重复定位精度优于 0.005 mm。"
)


@pytest.fixture(scope="module")
def academic_cfg():
    return load_profile_config("academic")


@pytest.fixture(scope="module")
def guard(academic_cfg):
    return MaskGuard.from_profile(academic_cfg)


@pytest.fixture(scope="module")
def builder(academic_cfg):
    return AcademicPipelineBuilder(profile_config=academic_cfg)


# ---------------------------------------------------------------------------
# 1. Masking Round-trip & Valid AI-Flavored Rewrite Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("paragraph", [PARA_INTRO, PARA_ALGO, PARA_EXP])
def test_mask_unmask_exact_roundtrip(guard: MaskGuard, paragraph: str) -> None:
    ctx = guard.mask(paragraph)
    assert len(ctx.mapping) >= 2
    assert guard.unmask(ctx.masked_text, ctx) == paragraph


def test_escaped_dollar_and_percent_not_misclassified(guard: MaskGuard) -> None:
    ctx = guard.mask(PARA_INTRO)
    # Escaped \$15.50 must stay in plain prose rather than forming a math span
    assert "\\$15.50" in ctx.masked_text
    assert "98.76\\%" in ctx.masked_text
    # Real inline math and citations must be masked
    assert any("\\mathrm{Hz}" in v for v in ctx.mapping.values())
    assert any("\\cite{zhang2023pmsm}" in v for v in ctx.mapping.values())
    assert any("[1, 2]" in v for v in ctx.mapping.values())


def test_valid_ai_flavored_rewrite_passes_guard(guard: MaskGuard) -> None:
    ctx = guard.mask(PARA_EXP)
    # Simulate an AI-flavored rewrite preserving all mask tokens and dimensional sig-figs
    masked_ai_rewrite = (
        "⟪FIG_0⟫\n"
        "值得注意的是，正如图 ⟪REF_0⟫ 所呈现的实验台架实测结果那样，"
        "不仅 FPGA 采样带宽达到 12.50 MHz，而且高频谐波衰减达到 -3.0 dB。"
        "与此同时，转速调节时间稳定控制在 3.14 ± 0.02 ms，总而言之，"
        "关节末端重复定位精度依然优于 0.005 mm。"
    )
    tok_report = guard.verify_masked_output(masked_ai_rewrite, ctx)
    assert tok_report.passed, tok_report.errors

    unmasked_rewrite = guard.unmask(masked_ai_rewrite, ctx)
    pair_report = guard.verify_pair(
        PARA_EXP, unmasked_rewrite, ctx=ctx, masked_candidate=masked_ai_rewrite
    )
    assert pair_report.passed, pair_report.errors


# ---------------------------------------------------------------------------
# 2. 100% Zero-Tamper Rejection Tests
# ---------------------------------------------------------------------------


def test_reject_formula_subscript_or_symbol_mutation(guard: MaskGuard) -> None:
    tampered = PARA_ALGO.replace("\\omega_n^2", "\\omega_n", 1)
    report = guard.verify_pair(PARA_ALGO, tampered)
    assert not report.passed
    assert report.span_mismatches


def test_reject_dropped_duplicated_and_corrupted_tokens(guard: MaskGuard) -> None:
    ctx = guard.mask(PARA_ALGO)
    first_tok = next(iter(ctx.mapping.keys()))

    dropped = ctx.masked_text.replace(first_tok, "", 1)
    assert not guard.verify_masked_output(dropped, ctx).passed

    duplicated = ctx.masked_text.replace(first_tok, f"{first_tok} {first_tok}", 1)
    assert not guard.verify_masked_output(duplicated, ctx).passed

    corrupted = ctx.masked_text.replace(first_tok, first_tok.replace("⟪", "<").replace("⟫", ">"), 1)
    assert not guard.verify_masked_output(corrupted, ctx).passed


def test_reject_hallucinated_new_formula(guard: MaskGuard) -> None:
    hallucinated = PARA_INTRO + " 同时满足 $k = 1$。"
    report = guard.verify_pair(PARA_INTRO, hallucinated)
    assert not report.passed
    assert report.span_mismatches


def test_reject_cross_reference_or_citation_tampering(guard: MaskGuard) -> None:
    tampered_ref = PARA_ALGO.replace("\\eqref{eq:1}", "\\eqref{eq:2}")
    assert not guard.verify_pair(PARA_ALGO, tampered_ref).passed

    tampered_cite = PARA_INTRO.replace("[1, 2]", "[1, 3]")
    assert not guard.verify_pair(PARA_INTRO, tampered_cite).passed


def test_reject_figure_placeholder_tampering(guard: MaskGuard) -> None:
    tampered_path = PARA_EXP.replace("step_response_v2.png", "step_response_v1.png")
    assert not guard.verify_pair(PARA_EXP, tampered_path).passed

    tampered_caption = PARA_EXP.replace("伺服阶跃响应对比图", "实验结果图")
    assert not guard.verify_pair(PARA_EXP, tampered_caption).passed


def test_reject_sigfig_trailing_zero_dropped(guard: MaskGuard) -> None:
    dropped_zero_freq = PARA_EXP.replace("12.50 MHz", "12.5 MHz")
    report_freq = guard.verify_pair(PARA_EXP, dropped_zero_freq)
    assert not report_freq.passed
    assert report_freq.numeric_mismatches

    dropped_zero_db = PARA_EXP.replace("-3.0 dB", "-3 dB")
    report_db = guard.verify_pair(PARA_EXP, dropped_zero_db)
    assert not report_db.passed
    assert report_db.numeric_mismatches


def test_reject_unit_or_uncertainty_change(guard: MaskGuard) -> None:
    wrong_unit = PARA_EXP.replace("3.14 ± 0.02 ms", "3.14 ± 0.02 s")
    assert not guard.verify_pair(PARA_EXP, wrong_unit).passed

    wrong_tol = PARA_EXP.replace("3.14 ± 0.02 ms", "3.14 ± 0.05 ms")
    assert not guard.verify_pair(PARA_EXP, wrong_tol).passed


def test_english_words_not_falsely_matched_as_units(guard: MaskGuard) -> None:
    src = "We evaluate 3 models across 5 sections with 2 methods at 12.50 MHz."
    cand = "Across 5 sections, 3 models and 2 methods run at 12.50 MHz."
    # Reordering words without altering 12.50 MHz must pass; '3 m', '5 s' must NOT trigger
    report = guard.verify_pair(src, cand)
    assert report.passed, report.errors

    cand_bad = "We evaluate 3 models across 5 sections with 2 methods at 12.5 MHz."
    assert not guard.verify_pair(src, cand_bad).passed


# ---------------------------------------------------------------------------
# 3. Academic Cleaner, Section Tagger, and Chunker Tests
# ---------------------------------------------------------------------------


def test_tex_cleaner_strips_boilerplate_and_keeps_escaped_percent(
    builder: AcademicPipelineBuilder,
) -> None:
    tex_path = DEFAULT_PROJECT_ROOT / "tests" / "fixtures" / "academic" / "sample_foc_servo_paper.tex"
    chunks = builder.build_file(tex_path)
    assert len(chunks) == 3

    all_text = "\n".join(c.chosen for c in chunks)
    # Stripped artifacts
    assert "\\documentclass" not in all_text
    assert "\\tableofcontents" not in all_text
    assert "内部审稿注释" not in all_text
    assert "第1页" not in all_text
    assert "第 3 页" not in all_text
    assert "感谢实验室" not in all_text
    assert "Zhang W" not in all_text
    # Preserved escaped percent & equations
    assert "98.76\\%" in all_text
    assert "\\begin{equation}" in all_text
    assert "\\begin{figure}" in all_text

    tags = [c.tag for c in chunks]
    assert tags == [
        "【学术改写：理论建模与算法】",
        "【学术改写：理论建模与算法】",
        "【学术改写：实验原理与误差分析】",
    ]


def test_md_cleaner_strips_frontmatter_toc_and_emits_valid_jsonl(
    builder: AcademicPipelineBuilder, tmp_path: Path
) -> None:
    md_path = (
        DEFAULT_PROJECT_ROOT
        / "tests"
        / "fixtures"
        / "academic"
        / "sample_arm_calibration_report.md"
    )
    chunks = builder.build_file(md_path)
    assert len(chunks) == 3
    assert [c.tag for c in chunks] == [
        "【学术改写：理论建模与算法】",
        "【学术改写：理论建模与算法】",
        "【学术改写：实验原理与误差分析】",
    ]

    all_text = "\n".join(c.chosen for c in chunks)
    assert "author:" not in all_text
    assert "[TOC]" not in all_text
    assert "Page 4 of 4" not in all_text
    assert "感谢自动化实验室" not in all_text
    assert "Daniilidis" not in all_text
    assert "![手眼标定重投影误差分布图](assets/hand_eye_reprojection_error.png)" in all_text

    out_jsonl = tmp_path / "academic_chunks.jsonl"
    builder.write_jsonl(chunks, out_jsonl)
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    for line in lines:
        parsed = InterimChunk.model_validate(json.loads(line))
        assert parsed.profile == "academic"
        assert parsed.tag.startswith("【学术改写：")


def test_chunking_keeps_multiline_equation_atomic(
    builder: AcademicPipelineBuilder, tmp_path: Path
) -> None:
    # Build a section > 800 chars containing a multi-line equation in the middle
    filler_a = "本节首先分析六自由度机械臂关节力矩控制器的前馈补偿结构，并通过刚体动力学递推消除重力耦合项的影响。" * 8
    filler_b = "进一步在高频电流环中引入观测器反馈，确保末端在高速轨迹跟踪工况下保持稳定的相位裕度与带宽抑制。" * 8
    md_file = tmp_path / "long_eq.md"
    md_file.write_text(
        f"## 算法推导\n\n{filler_a}\n\n"
        "\\begin{equation}\nM(q)\\ddot{q} + C(q,\\dot{q})\\dot{q} + g(q) = \\tau\n\\end{equation}\n\n"
        f"{filler_b}\n",
        encoding="utf-8",
    )
    chunks = builder.build_file(md_file)
    assert len(chunks) >= 2
    eq_chunks = [c for c in chunks if "\\begin{equation}" in c.chosen]
    assert len(eq_chunks) == 1
    assert "\\end{equation}" in eq_chunks[0].chosen


# ---------------------------------------------------------------------------
# 4. Plugin Architecture & Decoupling Tests
# ---------------------------------------------------------------------------


def test_common_modules_have_no_hardcoded_domain_logic() -> None:
    common_dir = DEFAULT_PROJECT_ROOT / "src" / "common"
    forbidden = ["academic", "学术改写", "script_builder", "边狱", "Unity"]
    for py_file in common_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in content, (
                f"Hardcoded domain token '{token}' found in {py_file.name}"
            )


def test_pipeline_registry_and_env_loader() -> None:
    env_cfg = load_env_config()
    assert env_cfg.llm.base_url == "http://localhost:11434/v1"
    assert env_cfg.llm.disable_thinking is True
    assert env_cfg.train_hardware.base_model == "unsloth/Qwen3-8B-unsloth-bnb-4bit"

    builder = create_builder("academic")
    assert isinstance(builder, AcademicPipelineBuilder)


def test_raw_training_dir_has_no_sample_fixtures() -> None:
    raw_dir = DEFAULT_PROJECT_ROOT / "data" / "raw" / "academic"
    sample_files = list(raw_dir.glob("sample_*"))
    assert sample_files == [], (
        f"Test fixture files must not remain in training data dir: {sample_files}"
    )
