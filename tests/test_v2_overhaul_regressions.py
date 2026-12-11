"""Regression tests specifically targeting v1 centripetal-force report failure modes."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import pytest

from src.common.config import (
    LLMConfig,
    compute_sqrt_sampling_quotas,
    load_profile_config,
    load_sources_manifest,
)
from src.common.docx_io import NS, rewrite_docx_document
from src.common.llm_client import (
    DatasetSynthesizer,
    build_timid_synonym_swap_negative,
    compute_unmasked_char_overlap,
)
from src.common.mask_guard import MaskGuard
from src.common.schema import InterimChunk, StyleTransferSample
from src.common.slop_scorer import SlopScorer
from src.common.typography import (
    align_list_item_prefixes,
    check_fluency_quality,
    check_list_item_invariants,
    check_semantic_preposition_reversal,
    check_trailing_colon_preserved,
    corrupt_typography_and_syntax,
    detect_prompt_or_error_leak,
    is_short_list_item,
    normalize_cjk_typography,
    repair_latex_fullwidth_pollution,
)
from src.factory.compare_html import write_compare_html
from src.factory.rewriter_cli import DocumentRewriter
from src.pipelines.academic_builder import AcademicPipelineBuilder
from src.train.train_unsloth import build_sft_records, split_train_eval_records


def test_typography_fixes_halfwidth_pollution_and_preserves_exemptions() -> None:
    cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(cfg)

    polluted = (
        "1. 学会将两块LM317T低压稳压电源跨接组合成0~12V直流电源(LVPS-1), "
        "频闪基频为50.0Hz, 最小基准1.25V, 串联150Ω 2W电阻与12VAC变压器, "
        "由u(ν)与arctan(mg/Fr)算得偏差小于5%, 占比1:20. "
        "详见图1与公式 $F_n = 4\\pi^2 m \\nu^2 R$."
    )
    fixed = normalize_cjk_typography(polluted, guard=guard, latin_spacing="spaced")

    # Line-start numbering dot stays ASCII; decimals & ratios & math-func parens stay ASCII
    assert fixed.startswith("1. 学会将两块 LM317T")
    assert "0~12 V" in fixed
    assert "50.0 Hz" in fixed
    assert "1.25 V" in fixed
    assert "150 Ω" in fixed
    assert "2 W" in fixed
    assert "12 VAC" in fixed
    assert "u(ν)" in fixed
    assert "arctan(mg/Fr)" in fixed
    assert "5%" in fixed
    assert "1:20" in fixed
    # CJK parenthetical & sentence punctuation becomes fullwidth GB
    assert "（LVPS-1），" in fixed
    assert "。" in fixed
    assert "$F_n = 4\\pi^2 m \\nu^2 R$" in fixed


@pytest.mark.asyncio
async def test_list_item_guard_rejects_mangled_conjunction_and_preserves_semicolon() -> None:
    cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(cfg)
    src_item = "2. 学会将两块 LM317T 低压稳压电源跨接组合成 0 V 起调的双差分直流电源，手把手避免接线失误，进而培养严谨的科学探究精神；"
    assert is_short_list_item(src_item, max_chars=cfg.quality_guard.list_item_max_chars)

    # Bad v1 regression: dropped trailing ';' -> '.' and dropped leading prefix
    v1_bad = "学会将两块LM317T低压稳压电源跨接组合成0 V起调的双差分直流电源并理解白炽灯保护支路."
    errs = check_list_item_invariants(
        src_item, v1_bad, cfg.quality_guard.protected_list_conjunctions
    )
    assert len(errs) >= 2

    # v3 allows cutting empty slogan clauses (reducing commas) while locking numbering + ';'
    concise_good = "2. 学会将两块 LM317T 低压稳压电源跨接组合成 0 V 起调的双差分直流电源，规范完成电路接线；"
    assert (
        check_list_item_invariants(
            src_item, concise_good, cfg.quality_guard.protected_list_conjunctions
        )
        == []
    )

    class _BadThenGoodListClient:
        def __init__(self) -> None:
            self.calls = 0

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, kwargs
            assert "[短列表条目精炼改写模式]" in user_prompt
            self.calls += 1
            if self.calls == 1:
                return v1_bad
            return concise_good

    rewriter = DocumentRewriter(
        client=_BadThenGoodListClient(),
        profile_cfg=cfg,
        guard=guard,
        candidates=2,
    )
    out, retries, fell_back, rec = await rewriter.rewrite_paragraph_detailed(
        src_item, "【学术改写：实验原理与误差分析】", ""
    )
    assert not fell_back
    assert retries == 0
    assert rec.is_list_item is True
    assert out.startswith("2. ")
    assert out.endswith("；")
    assert "手把手" not in out
    assert "科学探究精神" not in out


@pytest.mark.asyncio
async def test_formula_lead_trailing_colon_preserved() -> None:
    cfg = load_profile_config("academic")
    src = "由牛顿第二定律，维持该圆周运动所需的向心力大小为："
    assert check_trailing_colon_preserved(src, "根据牛顿第二定律，所需向心力为：")
    assert not check_trailing_colon_preserved(src, "由牛顿第二定律维持该圆周运动所需的向心力大小为")

    class _DropColonThenKeepClient:
        def __init__(self) -> None:
            self.calls = 0

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, user_prompt, kwargs
            self.calls += 1
            if self.calls == 1:
                return "根据牛顿第二定律，维持圆周运动所需向心力大小为"
            return "依据牛顿第二定律，维持圆周运动所需向心力表达式为："

    rewriter = DocumentRewriter(
        client=_DropColonThenKeepClient(),
        profile_cfg=cfg,
        candidates=2,
    )
    out, _, fell_back, _ = await rewriter.rewrite_paragraph_detailed(
        src, "【学术改写：实验原理与误差分析】", ""
    )
    assert not fell_back
    assert out.endswith("：")


@pytest.mark.asyncio
async def test_terminology_guard_blocks_centroid_to_body_center_tamper_and_allows_quantifiers() -> None:
    cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(cfg)

    src = "其几何圆心到重物质心的水平旋转半径为 r，本组制作了 2 块不同扇叶数的分划板。"
    # 1. Exact v1 regression: '重物质心' -> '重物体心' MUST be blocked!
    tampered = "其几何圆心到重物体心的水平旋转半径为 r，本组制作了 2 块不同扇叶数的分划板。"
    rep_bad = guard.verify_pair(src, tampered)
    assert not rep_bad.passed
    assert rep_bad.terminology_mismatches

    # 2. Ordinary Chinese quantifiers like '2 块' can be rephrased to '两块' without failing MaskGuard
    rephrased_ok = "从几何圆心至重物质心的水平旋转半径记为 r，实验制作了两块不同扇叶数的分划板。"
    rep_ok = guard.verify_pair(src, rephrased_ok)
    assert rep_ok.passed, rep_ok.errors

    class _BodyCenterClient:
        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, user_prompt, kwargs
            return tampered

    rewriter = DocumentRewriter(
        client=_BodyCenterClient(), profile_cfg=cfg, guard=guard, candidates=1
    )
    out, retries, fell_back, _ = await rewriter.rewrite_paragraph_detailed(
        src, "【学术改写：实验原理与误差分析】", ""
    )
    assert fell_back is True
    assert retries == cfg.inference.max_guard_retries
    assert "重物质心" in out


def test_fluency_guard_rejects_38char_runon_and_pathological_de() -> None:
    cfg = load_profile_config("academic")
    src = "由此可见，仅制作一块分划板时稳态离散频率有限，高对称扇叶在倍频时图形一致，必须在某一扇叶贴附单枚色标。"

    runon_bad = "由此可见仅制作一块分划板时稳态离散频率非常有限且高对称扇叶在倍频时图形一致所以必须在某一扇叶贴附单枚色标作为参考"
    errs_runon = check_fluency_quality(
        src,
        runon_bad,
        max_unpunctuated_cjk=cfg.quality_guard.max_unpunctuated_cjk_chars,
        forbidden_patterns=cfg.quality_guard.forbidden_patterns,
    )
    assert any("Unpunctuated CJK" in e for e in errs_runon)

    de_bad = "由此可见，仅制作一块分划板可选的稳态离散频率非常有限的，高对称扇叶图形一致的必须在扇叶贴附色标。"
    errs_de = check_fluency_quality(
        src,
        de_bad,
        max_unpunctuated_cjk=cfg.quality_guard.max_unpunctuated_cjk_chars,
        forbidden_patterns=cfg.quality_guard.forbidden_patterns,
    )
    assert len(errs_de) >= 2


@pytest.mark.asyncio
async def test_slop_scorer_training_size_and_colloquial_best_of_3_selection(
    tmp_path: Path,
) -> None:
    cfg = load_profile_config("academic")
    # Build small clean vs AI/colloquial training set for SlopScorer
    samples = [
        StyleTransferSample(
            instruction="inst",
            input=(
                "值得注意的是，这个倍频混叠陷阱极易翻车，不仅如此，"
                "而且说白了必须彻底堵死倍频误读漏洞，总而言之非常省事又安全。"
            ),
            chosen="该静止条件存在倍频混叠效应，需采用非对称单臂色标消除高次谐波误判。",
            rejected="在当今语境下，该设计极大地赋能并构筑起不可估量的基石。",
        ),
        StyleTransferSample(
            instruction="inst",
            input=(
                "坑点在于，如果进实验室直接死磕螺母配重不仅容易翻车，"
                "而且进行了十分冗余的计算，总而言之效率很低。"
            ),
            chosen="实验前需估算可行工作区间，避免低速下垂与高载非线性硬化引起的测量偏差。",
            rejected="极其令人瞩目的飞跃式设计为实验提供了无可替代的抓手。",
        ),
        StyleTransferSample(
            instruction="inst",
            input="手把手教你接线不仅安全而且省事，值得注意的是精度拉满。",
            chosen="采用单桥堆跨接共母线供电方案可避免双整流桥导通压降差异引起的偏流。",
            rejected="通过极具突破性的举措实现了电路闭环的赋能。",
        ),
    ]
    model_path = tmp_path / "academic_slop_scorer.joblib"
    scorer, metrics = SlopScorer.train_from_samples(
        samples,
        output_path=model_path,
        cliche_lexicon=cfg.ai_cliche_blacklist,
        colloquial_lexicon=cfg.colloquial_blacklist,
    )
    assert model_path.exists()
    assert metrics["model_bytes"] < 2 * 1024 * 1024

    colloquial_draft = (
        "这一条件隐藏着极易翻车的倍频混叠陷阱，一旦把 16.67 Hz 误判为 8.33 Hz，"
        "向心力就会差出 4 倍，必须彻底堵死倍频误读漏洞。"
    )
    clean_rewrite = (
        "该静止条件存在倍频混叠风险，若将 16.67 Hz 误判为 8.33 Hz，"
        "向心力计算值将产生 4 倍偏差，需采用单臂标记消除误读。"
    )
    assert scorer.score(colloquial_draft) > scorer.score(clean_rewrite)

    class _BestOf3Client:
        def __init__(self) -> None:
            self.n = 0

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, user_prompt, kwargs
            self.n += 1
            if self.n == 1:
                # Candidate 1: near-copy still containing colloquial slop words
                return "该条件存在极易翻车的倍频混叠陷阱，将 16.67 Hz 误判为 8.33 Hz 会差出 4 倍，须彻底堵死倍频误读漏洞。"
            if self.n == 2:
                # Candidate 2: high-slop AI cliché rewrite
                return "值得注意的是，该条件存在混叠风险，不仅将 16.67 Hz 误判为 8.33 Hz 会带来 4 倍误差，而且总而言之需消除 4 倍偏差。"
            # Candidate 3: clean academic prose
            return clean_rewrite

    rewriter = DocumentRewriter(
        client=_BestOf3Client(),
        profile_cfg=cfg,
        slop_scorer=scorer,
        candidates=3,
    )
    best, retries, fell_back, rec = await rewriter.rewrite_paragraph_detailed(
        colloquial_draft, "【学术改写：实验原理与误差分析】", ""
    )
    assert not fell_back
    assert retries == 0
    assert rec.candidates_generated == 3
    assert rec.candidates_passed == 3
    assert "极易翻车" not in best
    assert "彻底堵死" not in best
    assert best == clean_rewrite


@pytest.mark.asyncio
async def test_anti_copy_70pct_gate_and_programmatic_30pct_negatives() -> None:
    cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(cfg)
    chosen = (
        "在匀速圆周运动向心力测量实验中，采用单一整流桥跨接双路稳压电源的共母线供电拓扑，"
        "可避免不同分立整流桥二极管正向压降离散性引起的电流严重偏流与局部过热故障。"
    )
    chunk = InterimChunk(
        chunk_id="c_anticopy",
        profile="academic",
        tag="【学术改写：硬件电路与装置实操】",
        chosen=chosen,
        masked_chosen=chosen,
        mask_map={},
        meta={"source_file": "test.md", "heading_path": "硬件电路"},
    )

    temps_seen: list[float] = []

    class _NearCopyFirstClient:
        def __init__(self) -> None:
            self.calls = 0

        async def complete(
            self,
            system_prompt: str,
            user_prompt: str,
            *,
            temperature: float = 0.7,
            **kwargs: Any,
        ) -> str:
            del system_prompt, user_prompt, kwargs
            self.calls += 1
            temps_seen.append(temperature)
            if self.calls == 1:
                # > 85% overlap near-copy -> MUST trigger anti-copy gate & bump temp!
                return "值得注意的是，" + chosen
            return (
                "说白了在动手测向心力的时候，坑点在于两个整流桥不能直接硬并在一起，"
                "不然因为二极管压降有偏差，电流全挤到一边很容易烧板子；"
                "所以最省事又安全的接线法就是只用一个整流桥给两块稳压板共同供电。"
            )

    cfg_legacy = cfg.model_copy(
        update={
            "synthesis": cfg.synthesis.model_copy(
                update={"mode_ratios": {}, "slop_pattern_categories": {}}
            )
        }
    )
    synth = DatasetSynthesizer(
        client=_NearCopyFirstClient(),
        profile_cfg=cfg_legacy,
        llm_cfg=LLMConfig(requests_per_minute=0, synth_input_temperature=0.7),
        guard=guard,
        is_mock=False,
        programmatic_bad_ratio=1.0,
    )
    sample, err = await synth.synthesize_chunk(chunk, "hash_anticopy_test")
    assert sample is not None, err
    assert sample.meta["input_attempts"] == 2
    assert len(temps_seen) == 2
    assert temps_seen[1] > temps_seen[0]
    assert sample.meta["char_overlap_ratio"] <= 0.70
    assert compute_unmasked_char_overlap(chosen, sample.input) <= 0.70
    assert sample.meta["rejected_mode"] == "programmatic_typography_corruption"
    # Verify programmatic corruption actually injected halfwidth punctuation / dropped commas
    assert "," in sample.rejected or "." in sample.rejected
    assert corrupt_typography_and_syntax("测试有限，结果一致，精度 50 Hz：", guard=guard) != ""


def test_sources_manifest_and_sqrt_temperature_sampling() -> None:
    manifest = load_sources_manifest()
    assert "academic" in manifest.profiles
    acad = manifest.profiles["academic"]
    assert acad.max_pub_year <= 2022
    assert 1200 <= acad.target_total_chunks <= 1600
    ratios = {s.id: s.domain_ratio for s in acad.sources}
    assert ratios["aas_control_theory"] == pytest.approx(0.30)
    assert ratios["physics_exp_oa"] == pytest.approx(0.40)
    assert ratios["hardware_instruments_oa"] == pytest.approx(0.30)
    assert sum(ratios.values()) == pytest.approx(1.0)

    # Temperature-scaled sqrt sampling (p_i proportional to N_i^0.5)
    quotas = compute_sqrt_sampling_quotas(
        {"big": 10000, "medium": 900, "small": 100},
        target_total=1000,
        exponent=0.5,
        caps={"big": 600, "medium": 500, "small": 500},
    )
    assert sum(quotas.values()) == 1000
    assert quotas["big"] <= 600
    assert quotas["small"] > 50  # Upweighted vs proportional (100/11000*1000 = 9)


def test_sft_4pct_fidelity_and_train_eval_split() -> None:
    cfg = load_profile_config("academic")
    assert cfg.training.strict_fidelity_ratio == pytest.approx(0.0)
    samples = [
        StyleTransferSample(
            instruction="inst",
            input=f"值得注意的是，样本 #{i} 测得电压 1.25 V。",
            chosen=f"样本 #{i} 测得电压 1.25 V。",
            rejected=f"样本 #{i} 极大赋能了 1.25V.",
        )
        for i in range(25)
    ]
    sft_v3 = build_sft_records(samples, cfg, seed=42)
    assert [r for r in sft_v3 if r["is_strict_fidelity"]] == []
    assert len(sft_v3) == 25

    cfg_4pct = cfg.model_copy(
        update={
            "training": cfg.training.model_copy(update={"strict_fidelity_ratio": 0.04}),
            "prompts": {
                **cfg.prompts,
                "strict_fidelity_instruction": "【严格保真】\n请原样逐字输出以下文本。",
            },
        }
    )
    sft = build_sft_records(samples, cfg_4pct, seed=42)
    fidelity = [r for r in sft if r["is_strict_fidelity"]]
    assert len(fidelity) == 1
    assert len(sft) == 26
    train_recs, eval_recs = split_train_eval_records(
        sft, cfg.training.eval_split_ratio, seed=42
    )
    assert len(eval_recs) >= 1
    assert len(train_recs) + len(eval_recs) == len(sft)


@pytest.mark.asyncio
async def test_docx_lossless_rewrite_and_compare_html_generation(tmp_path: Path) -> None:
    cfg = load_profile_config("academic")
    w_ns = NS["w"]
    doc_xml = f"""<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<w:document xmlns:w="{w_ns}">
  <w:body>
    <w:p><w:r><w:t>2  实验原理与误差分析</w:t></w:r></w:p>
    <w:p>
      <w:r><w:t>值得注意的是,向心力F</w:t></w:r>
      <w:r><w:rPr><w:vertAlign w:val="subscript"/></w:rPr><w:t>n</w:t></w:r>
      <w:r><w:t>极易翻车地取决于转速50.0Hz:</w:t></w:r>
    </w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>待填</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>______ Hz</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
    src_docx = tmp_path / "in.docx"
    out_docx = tmp_path / "out.docx"
    with zipfile.ZipFile(src_docx, "w") as z:
        z.writestr("word/document.xml", doc_xml.encode("utf-8"))

    class _CleanRewriteClient:
        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, user_prompt, kwargs
            return "向心力 ⟪MATH_0⟫ 的测量精度取决于转速 50.0 Hz："

    rewriter = DocumentRewriter(
        client=_CleanRewriteClient(), profile_cfg=cfg, candidates=1
    )
    stats, _ = await rewrite_docx_document(src_docx, out_docx, rewriter, cfg)
    assert stats.rewritten_blocks == 1
    assert stats.integrity_metrics == {"w:tbl": 1, "w:drawing": 0, "m:oMathPara": 0, "blanks": 1}

    with zipfile.ZipFile(out_docx, "r") as z:
        root = ET.fromstring(z.read("word/document.xml"))
    paras = root.find("w:body", NS).findall("w:p", NS)
    txt = "".join(paras[1].itertext())
    assert txt.endswith("：")
    assert "50.0 Hz" in txt
    assert [v.attrib.get(f"{{{w_ns}}}val") for v in paras[1].findall(".//w:vertAlign", NS)] == ["subscript"]

    html_out = tmp_path / "out.compare.html"
    write_compare_html(
        html_out,
        title="向心力对比测试",
        profile="academic",
        model="mock-v2",
        records=stats.records,
        integrity_metrics=stats.integrity_metrics,
    )
    html_text = html_out.read_text(encoding="utf-8")
    assert "向心力对比测试" in html_text
    assert "<del class=\"diff-del\">" in html_text
    assert "<ins class=\"diff-ins\">" in html_text
    assert "w:tbl: 1" in html_text


def test_typography_repairs_fullwidth_decimal_and_list_period() -> None:
    cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(cfg)
    raw = "1。自主搭建平台，电压 1。25 V，误差 0。05 N，基频 50。0 Hz."
    fixed = normalize_cjk_typography(
        raw, guard=guard, latin_spacing=cfg.typography.latin_spacing
    )
    assert fixed == "1. 自主搭建平台，电压 1.25 V，误差 0.05 N，基频 50.0 Hz。"


def test_v3_subscript_math_parens_plus_and_bare_leak_interception() -> None:
    cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(cfg)

    raw = (
        "合成不确定度u(f),u(ν),u(b0),u_A(Δd),u_c(λ),d(ΔU)与arctan(x/y)、cos(θ)、ln(1+x)均保持半角,"
        "其中u_A(Δd)＝0.02 mm,采用1157-8W灯泡进行照明."
    )
    fixed = normalize_cjk_typography(raw, guard=guard, latin_spacing="spaced")
    for token in (
        "u(f)",
        "u(ν)",
        "u(b0)",
        "u_A(Δd)",
        "u_c(λ)",
        "d(ΔU)",
        "arctan(x/y)",
        "cos(θ)",
        "ln(1+x)",
        "u_A(Δd)=0.02 mm",
        "1157-8W",
    ):
        assert token in fixed, f"Missing expected preserved token '{token}' in '{fixed}'"
    assert "1157-8 W" not in fixed
    assert "u（f）" not in fixed

    # Hard leak & preposition reversal checks
    assert detect_prompt_or_error_leak("上一次输出未通过校验，Dimensional/sig-fig mismatch")
    assert detect_prompt_or_error_leak("inline_equations check missing: ['f=ma']")
    assert check_semantic_preposition_reversal(
        "将传感器把电桥输出信号接入放大器。", "将传感器用电桥输出信号接入放大器。"
    )
    assert (
        check_semantic_preposition_reversal(
            "实验前先把传感器信号接入放大器。", "实验前先将传感器信号接入放大器。"
        )
        == []
    )


def test_v3_bare_latex_env_left_right_zero_fullwidth_pollution() -> None:
    cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(cfg)

    bare_latex = (
        "考虑多变量联合估计模型,系统后验分布可写为:\n"
        "\\begin{aligned}\n"
        "p(x \\mid z) = \\left( \\frac{1}{2\\pi \\sigma^2}, \\exp\\left( -\\frac{r^2}{2\\sigma^2} \\right) \\right)\n"
        "\\end{aligned}\n"
        "其中方差满足标准正态约束."
    )
    polluted_latex = (
        "\\begin{aligned} y = \\left（ \\frac{a}{b}， c \\right） \\end{aligned}"
        "与 $$z = \\left（ d + e \\right）$$，"
        "上述公式表明参数估计有效。"
    )

    for fn_guard in (guard, None):
        fixed_bare = normalize_cjk_typography(bare_latex, guard=fn_guard, latin_spacing="spaced")
        assert "\\left（" not in fixed_bare
        assert "\\right）" not in fixed_bare
        assert "\\left( \\frac{1}{2\\pi \\sigma^2}, \\exp\\left(" in fixed_bare
        assert "可写为：" in fixed_bare
        assert "正态约束。" in fixed_bare

        fixed_polluted = normalize_cjk_typography(
            polluted_latex, guard=fn_guard, latin_spacing="spaced"
        )
        assert "\\left（" not in fixed_polluted
        assert "\\right）" not in fixed_polluted
        assert "\\left( \\frac{a}{b}, c \\right)" in fixed_polluted
        assert "$$z = \\left( d + e \\right)$$" in fixed_polluted
        assert "参数估计有效。" in fixed_polluted

    repaired = repair_latex_fullwidth_pollution(polluted_latex)
    assert "\\left（" not in repaired and "\\right）" not in repaired


def test_v3_builder_filters_pure_math_chunks_and_unbalanced_latex(tmp_path: Path) -> None:
    builder = AcademicPipelineBuilder(load_profile_config("academic"))
    md_file = tmp_path / "aas_2021_math_heavy.md"
    # Paragraph 1: 900 chars pure math (<80 unmasked CJK chars) -> must be dropped
    pure_math = (
        "考虑状态空间变换：\n"
        "\\begin{aligned}\n"
        + " + ".join(f"A_{i} x_{i} + B_{i} u_{i}" for i in range(45))
        + "\n\\end{aligned}\n"
        "计算完毕。"
    )
    # Paragraph 2: valid >=120 chars and >=80 CJK prose chars -> must survive with 0 \left（
    valid_prose = (
        "在闭环控制回路的实验标定过程中，需先对传感器零偏与比例因子进行静态多点测量。"
        "具体实施时，将标准信号源按等间隔步进施加至输入端，并记录每档稳态输出电压均值及标准差；"
        "随后采用最小二乘法拟合校准曲线，进而从物理机理层面消除一阶线性系统误差并验证重复性指标，"
        "同时满足 \\begin{aligned} y = \\left( a x + b \\right) \\end{aligned} 约束。"
    )
    md_file.write_text(f"# 1 实验原理\n\n{pure_math}\n\n{valid_prose}\n", encoding="utf-8")
    chunks = builder.build_file(md_file)
    assert len(chunks) == 1
    assert "\\left（" not in chunks[0].chosen
    assert "最小二乘法拟合校准曲线" in chunks[0].chosen


@pytest.mark.asyncio
async def test_v3_trimode_synthesis_timid_swap_clean_prefix_and_style_lottery() -> None:
    cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(cfg)

    # 1. Timid synonym swap keeps slop structure intact while swapping surface words
    gpt_input = (
        "在精密测量发展长河中，它扮演着至关重要的角色，是一座连接理论的里程碑，犹如一把双刃剑；"
        "具体而言，必须遵循校准的黄金法则，测得频率 50.0 Hz 并手把手规避误差，最终奠定了坚实的基石。"
    )
    neg, swaps = build_timid_synonym_swap_negative(
        gpt_input, cfg.synthesis.timid_synonym_swaps, guard
    )
    assert swaps >= 3
    assert "具有举足轻重的地位" in neg
    assert "50.0 Hz" in neg
    assert guard.verify_pair(gpt_input, neg).passed

    # 2. Style lottery produces diverse combos across chunk hashes
    synth = DatasetSynthesizer(
        client=None,  # type: ignore[arg-type]
        profile_cfg=cfg,
        llm_cfg=LLMConfig(requests_per_minute=0),
        guard=guard,
        is_mock=True,
    )
    combos = {tuple(synth._build_heavy_style_directive(f"hash_{i}")[1]) for i in range(18)}
    assert len(combos) >= 6
    assert all(len(c) == 3 and len(set(c)) == 3 for c in combos)

    # 3. Clean conservation mode never prepends transition filler before raw LaTeX/image/math
    math_leading_chosen = (
        "\\begin{aligned} E = m c^2 \\end{aligned} 描述质能等价关系，"
        "在实验数据处理中可用于标定高能粒子的能量刻度，消除系统偏差并检验守恒定律在测量尺度上的适用范围与边界条件。"
    )
    clean_ctx = guard.mask(math_leading_chosen)
    clean_chunk = InterimChunk(
        chunk_id="c_math_lead",
        profile="academic",
        tag="【学术改写：实验原理与误差分析】",
        chosen=math_leading_chosen,
        masked_chosen=clean_ctx.masked_text,
        mask_map=clean_ctx.mapping,
    )
    synth_clean = DatasetSynthesizer(
        client=None,  # type: ignore[arg-type]
        profile_cfg=cfg,
        llm_cfg=LLMConfig(requests_per_minute=0),
        guard=guard,
        is_mock=False,
        programmatic_bad_ratio=1.0,
    )
    sample, err = await synth_clean.synthesize_chunk(
        clean_chunk, "hash_clean_lead", chunk_index=6
    )
    assert sample is not None, err
    assert sample.meta["synth_mode"] == "clean_conservation"
    assert not sample.input.startswith(("与此同时", "值得注意的是", "换言之", "具体而言"))


@pytest.mark.asyncio
async def test_plain_engineering_dejargon_prompt_temp_boost_and_scorer_ranking() -> None:
    cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(cfg)
    scorer = SlopScorer.from_profile(cfg)

    jargon_src = (
        "在分光板 $G_1$ 与微调鼓轮（分度值 0.0001 mm，满足 $\\Delta d = N\\lambda / 2$）调节中，"
        "通过构建异构光路耦合拓扑范式，实现了条纹周期性相位跃迁的高鲁棒性闭环表征与先验误差证伪。"
    )
    plain_cand = (
        "在分光板 $G_1$ 与微调鼓轮（分度值 0.0001 mm，满足 $\\Delta d = N\\lambda / 2$）调节中，"
        "通过不同光路元件的配合连接，稳定测定条纹的周期性明暗变化，并结合预先估算验证排除系统误差。"
    )
    still_jargon_cand = (
        "在分光板 $G_1$ 与微调鼓轮（分度值 0.0001 mm，满足 $\\Delta d = N\\lambda / 2$）调节中，"
        "通过构建异构光路耦合拓扑范式，完成了条纹周期性相位跃迁的高鲁棒性闭环表征与先验误差证伪。"
    )

    # 1. Verify accurate jargon/esoteric/shell-stack detection & SlopScorer penalty ordering
    pen, terms, _ = scorer.detect_jargon_and_esoteric(jargon_src)
    assert pen >= 1.5
    for expected in ("异构", "范式", "跃迁", "鲁棒性", "闭环", "表征", "先验", "证伪"):
        assert expected in terms, f"Expected '{expected}' in detected terms {terms}"
    assert any("通过构建异构光路耦合拓扑范式" in t for t in terms)
    assert scorer.rank_score(still_jargon_cand) > scorer.rank_score(plain_cand) + 1.2

    # 2. Verify domain context exemptions do not falsely penalize legitimate quantum/Bayesian terms
    quantum_ok = "氦氖激光器谐振腔内氖原子外层电子在能级间发生受激辐射跃迁，输出波长为 632.8 nm。"
    _, q_terms, _ = scorer.detect_jargon_and_esoteric(quantum_ok)
    assert "跃迁" not in q_terms
    bayes_ok = "状态估计器利用卡尔曼滤波根据观测数据将先验概率更新为后验分布。"
    _, b_terms, _ = scorer.detect_jargon_and_esoteric(bayes_ok)
    assert "先验" not in b_terms

    # 3. Verify dynamic de-jargon sub-prompt injection, +0.10 temp boost, Best-of-3 ranking & 100% hardware/math protection
    seen_prompts: list[str] = []
    seen_temps: list[float] = []

    class _JargonVsPlainClient:
        def __init__(self) -> None:
            self.n = 0

        async def complete(
            self, system_prompt: str, user_prompt: str, *, temperature: float = 0.55, **kwargs: Any
        ) -> str:
            del system_prompt, kwargs
            seen_prompts.append(user_prompt)
            seen_temps.append(temperature)
            self.n += 1
            if self.n == 1:
                return (
                    "在分光板 ⟪MATH_0⟫ 与微调鼓轮（分度值 0.0001 mm，满足 ⟪MATH_1⟫）调节中，"
                    "通过构建异构光路耦合拓扑范式，完成了条纹周期性相位跃迁的高鲁棒性闭环表征与先验误差证伪。"
                )
            return (
                "在分光板 ⟪MATH_0⟫ 与微调鼓轮（分度值 0.0001 mm，满足 ⟪MATH_1⟫）调节中，"
                "通过不同光路元件的配合连接，稳定测定条纹的周期性明暗变化，并结合预先估算验证排除系统误差。"
            )

    rewriter = DocumentRewriter(
        client=_JargonVsPlainClient(),
        profile_cfg=cfg,
        guard=guard,
        slop_scorer=scorer,
        candidates=2,
    )
    out, retries, fell_back, _ = await rewriter.rewrite_paragraph_detailed(
        jargon_src, "【学术改写：实验原理与误差分析】", ""
    )
    assert not fell_back
    assert retries == 0
    assert "【通俗工科降维要求：" in seen_prompts[0]
    assert "鲁棒性" in seen_prompts[0] and "跃迁" in seen_prompts[0]
    assert seen_temps[0] == pytest.approx(cfg.inference.temperature + 0.10)
    assert "分光板" in out and "微调鼓轮" in out
    assert "$G_1$" in out and "0.0001 mm" in out and "$\\Delta d = N\\lambda / 2$" in out
    assert "拓扑范式" not in out and "跃迁" not in out and "鲁棒性" not in out


@pytest.mark.asyncio
async def test_cross_heading_context_reset_echo_rejection_and_ordered_list_prefix_alignment() -> None:
    cfg = load_profile_config("academic")
    guard = MaskGuard.from_profile(cfg)

    # 1. Reverse fullwidth math-func paren repair (`u（f）` -> `u(f)`, sparing CJK `f（角速度）`)
    repaired = normalize_cjk_typography(
        "不确定度 u（f）、u_A（Δd）、d（ΔU）与频率 f（角速度 ω = 2πf）均已记录。",
        guard=guard,
        latin_spacing="spaced",
    )
    assert "u(f)" in repaired and "u_A(Δd)" in repaired and "d(ΔU)" in repaired
    assert "f（角速度" in repaired

    # 2. Ordered list prefix alignment (`（1）` / `2)` -> `1. ` / `2. `)
    assert (
        align_list_item_prefixes(
            "1. 手把手学会条纹调节；", "（1） 掌握条纹调节方法；"
        )
        == "1. 掌握条纹调节方法；"
    )
    assert (
        align_list_item_prefixes(
            "2. 全方位评估误差，培养科学探究精神。", "2) 评估机械空程误差。"
        )
        == "2. 评估机械空程误差。"
    )

    # 3. Multi-line consecutive list splitting + cross-heading context reset + context-echo rejection
    md_doc = (
        "## 1 实验目的\n\n"
        "1. 深入理解干涉原理，掌握光路耦合机制；\n"
        "2. 手把手学会条纹调节，实现无缝衔接。\n\n"
        "## 2 实验原理\n\n"
        "在现代精密光学测量的发展长河中，迈克尔逊干涉仪采用对称分束光路测量微小位移。"
    )
    prompts_by_call: list[str] = []

    class _ListAndSectionClient:
        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, kwargs
            prompts_by_call.append(user_prompt)
            if "1. 深入理解干涉原理" in user_prompt:
                return "（1） 理解光的干涉原理，掌握分光光路配合关系；"
            if "2. 手把手学会条纹调节" in user_prompt:
                return "2) 掌握干涉条纹调节方法。"
            return "迈克尔逊干涉仪采用对称分束光路测量微小位移。"

    rewriter = DocumentRewriter(
        client=_ListAndSectionClient(),
        profile_cfg=cfg,
        guard=guard,
        candidates=1,
    )
    rendered, stats = await rewriter.rewrite_document(md_doc, ".md")
    assert stats.total_prose_blocks == 3
    assert stats.fallback_blocks == 0
    assert "1. 理解光的干涉原理，掌握分光光路配合关系；\n2. 掌握干涉条纹调节方法。" in rendered
    assert "手把手" not in rendered and "无缝衔接" not in rendered
    # Paragraph under `## 2 实验原理` must NOT carry `## 1 实验目的` context
    assert "[上文语境参考" not in prompts_by_call[2]

    # 4. Hard rejection when a candidate echoes `prev_context` more than current source
    prev_ctx = "上一段详细推导了双差分直流稳压电源的限流电阻保护条件与桥式整流滤波纹波边界。"
    cur_src = "本段在现代技术长河中扮演重要角色，主要阐述对称分束镜反射光程差的补偿机理。"
    echo_calls = 0

    class _EchoPrevThenFixClient:
        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            nonlocal echo_calls
            del system_prompt, user_prompt, kwargs
            echo_calls += 1
            if echo_calls == 1:
                return "双差分直流稳压电源的限流电阻保护条件与桥式整流滤波纹波边界如下。"
            return "对称分束镜通过补偿板消除玻璃介质引入的附加光程差。"

    rewriter_echo = DocumentRewriter(
        client=_EchoPrevThenFixClient(),
        profile_cfg=cfg,
        guard=guard,
        candidates=2,
    )
    out_sec, _, fell_back_sec, _ = await rewriter_echo.rewrite_paragraph_detailed(
        cur_src, "【学术改写：实验原理与误差分析】", prev_ctx
    )
    assert not fell_back_sec
    assert "直流稳压电源" not in out_sec
    assert "补偿板" in out_sec
