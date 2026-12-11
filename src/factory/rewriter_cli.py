"""Sliding-context batch document renderer with profile-isolated sampling and MaskGuard."""

from __future__ import annotations

import argparse
import asyncio
from difflib import SequenceMatcher
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from src.common.config import (
    DEFAULT_PROJECT_ROOT,
    EnvConfig,
    ProfileConfig,
    load_env_config,
    load_profile_config,
)
from src.common.docx_io import rewrite_docx_document
from src.common.pptx_io import rewrite_pptx_document
from src.common.llm_client import (
    AsyncLLMClient,
    CompletionClient,
    LLMConnectionBlockedError,
    OllamaCLIClient,
)
from src.common.mask_guard import TOKEN_PATTERN, MaskGuard
from src.common.schema import GuardReport
from src.common.slop_scorer import SlopScorer
from src.common.typography import (
    align_list_item_prefixes,
    check_fluency_quality,
    check_list_item_invariants,
    check_semantic_preposition_reversal,
    check_trailing_colon_preserved,
    detect_prompt_or_error_leak,
    is_short_list_item,
    normalize_cjk_typography,
)
from src.factory.compare_html import BlockDiffRecord, write_compare_html

_YAML_FRONTMATTER_RE = re.compile(r"\A---\r?\n[\s\S]*?\r?\n---\r?\n?")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_LATEX_HEADING_RE = re.compile(
    r"^\\(part|chapter|section|subsection|subsubsection)\*?\{([^{}]+)\}\s*$"
)
_MD_TOC_RE = re.compile(r"^\s*(?:\[\[?toc\]?\]|<toc\s*/?>)\s*$", re.IGNORECASE)
_PURE_MASK_TOKEN_RE = re.compile(r"^\s*(?:⟪(?:FIG|MATH|ENV)_\d+⟫\s*)+$")
_LOOSE_KNOWN_TOKEN_RE = re.compile(
    r"⟪\s*([A-Z0-9]+(?:_[A-Z0-9]+)*)\s*[:_\-\s]\s*(\d+)\s*⟫"
)
_ORDERED_LIST_LINE_RE = re.compile(
    r"^\s*(?:\d+[.)、]|[（(]\d+[）)]|[①-⑩])\s*\S"
)
_DEFAULT_DE_JARGON_DIRECTIVE = (
    "【通俗工科降维要求：本段检测到晦涩炫技词或空壳黑话（命中项：{hits}）。"
    "请在不丢失任何公式、数值与具体硬件动作的前提下，将这些高深术语全部拆解翻译为通俗直观的工科平实语言"
    "（用“具体器件/物理量 + 直接动作/变化”的完整主谓句表达，禁止留下无动词的孤立器材短语；例如用“稳定性”替“鲁棒性”、"
    "用“明暗变化”替“跃迁”、用“整数分频静止”替“亚谐锁相”、用“配合/连接”替“耦合机制”），严禁保留空洞复合名词串。】"
)
_LATEX_LEVEL_MAP = {
    "part": 0,
    "chapter": 1,
    "section": 2,
    "subsection": 3,
    "subsubsection": 4,
}


@dataclass
class DocumentBlock:
    """Ordered segment of a Markdown/LaTeX file preserving exact separators."""

    kind: Literal["passthrough", "prose"]
    text: str
    tag: str = ""
    separator_before: str = ""
    is_heading: bool = False


@dataclass
class RenderStats:
    """Per-document rendering metrics."""

    total_prose_blocks: int = 0
    rewritten_blocks: int = 0
    guard_retries: int = 0
    fallback_blocks: int = 0
    records: list[BlockDiffRecord] = field(default_factory=list)
    integrity_metrics: dict[str, Any] = field(default_factory=dict)


def _classify_tag(
    heading_stack: list[tuple[int, str]],
    body: str,
    profile_cfg: ProfileConfig,
) -> str:
    heading_path = " > ".join(title for _, title in heading_stack).lower()
    if heading_path:
        for rule in profile_cfg.section_tags.rules:
            if any(kw.lower() in heading_path for kw in rule.keywords):
                return rule.tag

    body_lower = body[:600].lower()
    for rule in profile_cfg.section_tags.rules:
        if any(kw.lower() in body_lower for kw in rule.keywords):
            return rule.tag

    return profile_cfg.section_tags.default_tag


def _parse_heading(
    line: str,
    ext: str,
    compiled_plain_headings: list[re.Pattern[str]] | None = None,
) -> tuple[int, str] | None:
    stripped = line.strip()
    if ext.lower() == ".tex":
        m = _LATEX_HEADING_RE.match(stripped)
        if m:
            return _LATEX_LEVEL_MAP[m.group(1)], m.group(2).strip()
        return None
    m = _MD_HEADING_RE.match(stripped)
    if m:
        return len(m.group(1)), m.group(2).strip()
    if compiled_plain_headings:
        for idx, pat in enumerate(compiled_plain_headings):
            if pat.match(stripped):
                if re.match(r"^\d+\.\d+\.\d+\s+", stripped):
                    return 3, stripped
                if re.match(r"^(?:\d+\.\d+\s+|[（(][一二三四五六七八九十]+[）)])", stripped):
                    return 2, stripped
                return (1 if idx != 0 else 2), stripped
    return None


def split_document_blocks(
    raw_text: str,
    ext: str,
    profile_cfg: ProfileConfig,
    guard: MaskGuard,
) -> list[DocumentBlock]:
    """Split a Markdown/LaTeX document into passthrough structure and prose blocks."""
    blocks: list[DocumentBlock] = []
    remaining = raw_text
    compiled_plain_headings = [
        re.compile(p) for p in profile_cfg.cleaning.plain_heading_patterns
    ]
    compiled_passthrough = [
        re.compile(p) for p in profile_cfg.cleaning.passthrough_line_patterns
    ]

    if ext.lower() != ".tex":
        fm = _YAML_FRONTMATTER_RE.match(remaining)
        if fm:
            blocks.append(
                DocumentBlock(kind="passthrough", text=fm.group(0).rstrip("\r\n"))
            )
            remaining = remaining[fm.end() :]

    # Mask multi-line equations/figures before line scanning so multi-line blocks
    # are never broken across prose boundaries.
    masked_ctx = guard.mask(remaining)
    lines = masked_ctx.masked_text.splitlines()

    heading_stack: list[tuple[int, str]] = []
    prose_buf: list[str] = []
    blank_streak = 0
    pending_sep = ""
    if blocks and remaining.startswith("\n"):
        pending_sep = "\n\n" if remaining.startswith("\n\n") else "\n"

    in_fence = False
    fence_lines: list[str] = []

    def _consume_sep() -> str:
        nonlocal pending_sep, blank_streak
        if blocks or pending_sep:
            sep = pending_sep or ("\n\n" if blank_streak > 0 else "\n")
        else:
            sep = ""
        pending_sep = ""
        blank_streak = 0
        return sep

    def _flush_prose() -> None:
        if not prose_buf:
            return
        masked_para = "\n".join(prose_buf).strip()
        prose_buf.clear()
        if not masked_para:
            return
        sep = _consume_sep()
        unmasked_para = guard.unmask(masked_para, masked_ctx)
        if _PURE_MASK_TOKEN_RE.match(masked_para):
            blocks.append(
                DocumentBlock(
                    kind="passthrough",
                    text=unmasked_para,
                    separator_before=sep,
                )
            )
            return
        tag = _classify_tag(heading_stack, unmasked_para, profile_cfg)
        blocks.append(
            DocumentBlock(
                kind="prose",
                text=unmasked_para,
                tag=tag,
                separator_before=sep,
            )
        )

    for line in lines:
        stripped = line.strip()

        if ext.lower() != ".tex" and stripped.startswith("```"):
            if not in_fence:
                _flush_prose()
                in_fence = True
                fence_lines = [line]
            else:
                fence_lines.append(line)
                blocks.append(
                    DocumentBlock(
                        kind="passthrough",
                        text=guard.unmask("\n".join(fence_lines), masked_ctx),
                        separator_before=_consume_sep(),
                    )
                )
                fence_lines = []
                in_fence = False
            continue

        if in_fence:
            fence_lines.append(line)
            continue

        if not stripped:
            _flush_prose()
            blank_streak += 1
            pending_sep = "\n\n"
            continue

        heading = _parse_heading(line, ext, compiled_plain_headings)
        if heading is not None:
            _flush_prose()
            level, title = heading
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            blocks.append(
                DocumentBlock(
                    kind="passthrough",
                    text=guard.unmask(line, masked_ctx),
                    separator_before=_consume_sep(),
                    is_heading=True,
                )
            )
            continue

        if (
            _MD_TOC_RE.match(line)
            or _PURE_MASK_TOKEN_RE.match(line)
            or any(pat.match(stripped) for pat in compiled_passthrough)
        ):
            _flush_prose()
            blocks.append(
                DocumentBlock(
                    kind="passthrough",
                    text=guard.unmask(line, masked_ctx),
                    separator_before=_consume_sep(),
                )
            )
            continue

        if prose_buf and _ORDERED_LIST_LINE_RE.match(line):
            _flush_prose()
            pending_sep = "\n"

        prose_buf.append(line)

    if fence_lines:
        blocks.append(
            DocumentBlock(
                kind="passthrough",
                text=guard.unmask("\n".join(fence_lines), masked_ctx),
                separator_before=_consume_sep(),
            )
        )
    _flush_prose()

    return blocks


def reassemble_blocks(blocks: list[DocumentBlock]) -> str:
    """Join rendered blocks back together with preserved spacing."""
    parts: list[str] = []
    for idx, block in enumerate(blocks):
        if idx > 0:
            parts.append(block.separator_before or "\n\n")
        parts.append(block.text)
    return "".join(parts).rstrip() + "\n"


class MockRewriterClient:
    """Offline deterministic rewriter used with --mock-llm."""

    def __init__(self, ai_cliche_blacklist: list[str] | None = None) -> None:
        self.cliches = ai_cliche_blacklist or []
        self.calls = 0

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.35,
        top_p: float = 0.9,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
        purpose: str = "generic",
    ) -> str:
        del system_prompt, temperature, top_p, max_tokens, extra_body, purpose
        self.calls += 1
        marker = "[待改写正文]"
        if marker in user_prompt:
            body = user_prompt.split(marker, 1)[1].strip()
        else:
            body = user_prompt.strip()
        # Strip any retry error-feedback footer if present
        body = body.split("\n\n[上一次输出未通过校验", 1)[0].strip()
        for cliche in self.cliches:
            if body.startswith(f"{cliche}，"):
                body = body[len(cliche) + 1 :]
        return body


def _canonicalize_known_tokens(text: str, valid_tokens: set[str]) -> str:
    """Normalize minor separator drift inside mask tokens known to belong to this block."""
    if not valid_tokens:
        return text

    def _replace(match: re.Match[str]) -> str:
        canonical = f"⟪{match.group(1)}_{match.group(2)}⟫"
        return canonical if canonical in valid_tokens else match.group(0)

    return _LOOSE_KNOWN_TOKEN_RE.sub(_replace, text)


def _strip_echoed_context(
    output: str,
    prev_context: str,
    *,
    tag_labels: list[str] | None = None,
    orig_starts_with_tag_bracket: bool = False,
) -> str:
    """Normalize non-breaking spaces and drop accidentally echoed context/header lines."""
    cleaned = output.replace("\xa0", " ").strip()
    if "[待改写正文]" in cleaned:
        _, tail = cleaned.rsplit("[待改写正文]", 1)
        if tail.strip():
            cleaned = tail.strip()

    ctx_clean = prev_context.replace("\xa0", " ").strip()
    if ctx_clean:
        if cleaned.startswith(ctx_clean):
            cleaned = cleaned[len(ctx_clean) :].lstrip()
        elif "\n\n" in cleaned:
            first_para, rest = cleaned.split("\n\n", 1)
            first_stripped = first_para.strip()
            ctx_last_line = ctx_clean.splitlines()[-1].strip()
            sim_full = SequenceMatcher(None, first_stripped, ctx_clean).ratio()
            sim_line = (
                SequenceMatcher(None, first_stripped, ctx_last_line).ratio()
                if ctx_last_line
                else 0.0
            )
            if (
                first_stripped == ctx_clean
                or (ctx_last_line and first_stripped == ctx_last_line)
                or max(sim_full, sim_line) >= 0.55
            ):
                cleaned = rest.lstrip()

    if "[待改写正文]" in cleaned:
        _, tail = cleaned.rsplit("[待改写正文]", 1)
        if tail.strip():
            cleaned = tail.strip()

    if not orig_starts_with_tag_bracket and cleaned.startswith("【"):
        m_tag = re.match(r"^【([^】\n]{2,36})】\s*", cleaned)
        if m_tag:
            bracket_inner = m_tag.group(1)
            known_fragments = tag_labels or []
            if any(frag and frag in bracket_inner for frag in known_fragments) or ":" in bracket_inner or "：" in bracket_inner:
                remainder = cleaned[m_tag.end() :].lstrip()
                if remainder:
                    cleaned = remainder
    return cleaned


def _find_matched_terms(text: str, lexicon: list[str]) -> list[str]:
    """Return deduplicated matched lexicon terms ordered longest-first without substring double-counting."""
    if not text or not lexicon:
        return []
    occupied: list[tuple[int, int]] = []
    matched: list[str] = []
    for term in sorted({t for t in lexicon if t}, key=len, reverse=True):
        start = text.find(term)
        while start != -1:
            end = start + len(term)
            if not any(s <= start and end <= e for s, e in occupied):
                occupied.append((start, end))
                matched.append(term)
                break
            start = text.find(term, start + 1)
    return matched


def _summarize_retry_feedback(errors: list[str]) -> str:
    """Convert raw Guard errors into concise Chinese instructions without leaking Python dicts or field names."""
    hints: list[str] = []
    joined = " | ".join(errors)
    if "leak" in joined.lower():
        hints.append("只输出改写后的纯正文，严禁回显任何校验提示或报错内容")
    if "Semantic voice reversal" in joined:
        hints.append("严禁将“把/将……替代/消除”倒置写成“用……替代/消除”")
    if "Missing mask tokens" in joined or "Protected span mismatch" in joined or "bracket" in joined.lower():
        hints.append("完整保留原文全部 ⟪MATH_*⟫、⟪FIG_*⟫、⟪REF_*⟫、⟪ENV_*⟫ 占位符与 LaTeX 公式")
    if "Dimensional/sig-fig" in joined:
        hints.append("完整保留所有带量纲有效数字、小数精度及等式（不得丢失括号或更改数值）")
    if "Concept substitution" in joined:
        hints.append("严禁篡改物理/工科核心专业术语（如质心、标定、稳态等）")
    if "Trailing lead-in colon" in joined:
        hints.append("必须保留句末全角引导冒号“：”")
    if "Unpunctuated CJK" in joined or "Pathological grammar" in joined:
        hints.append("避免超长无标点长句，并删除句尾冗余的“的”字")
    if "Short list item" in joined:
        hints.append("必须保留短列表条目的行首序号及末尾分号/句号")
    if "口语" in joined or "colloquial" in joined.lower():
        hints.append("将全部口语网感词替换为严谨克制的书面表达")
    if not hints:
        hints.append("严格保留所有占位符、等式、有效数字与末尾冒号后重新输出")
    return "；".join(dict.fromkeys(hints))


class DocumentRewriter:
    """Profile-driven sequential rewriter with Best-of-N SlopScorer selection & quality guards."""

    def __init__(
        self,
        client: CompletionClient,
        profile_cfg: ProfileConfig,
        guard: MaskGuard | None = None,
        slop_scorer: SlopScorer | None = None,
        candidates: int | None = None,
    ) -> None:
        self.client = client
        self.profile_cfg = profile_cfg
        self.guard = guard or MaskGuard.from_profile(profile_cfg)
        self.slop_scorer = slop_scorer or SlopScorer.from_profile(profile_cfg)
        self.candidates = max(
            1,
            candidates if candidates is not None else profile_cfg.inference.candidates,
        )

    def _build_user_prompt(
        self,
        tag: str,
        masked_text: str,
        prev_context: str,
        *,
        is_list_item: bool = False,
        colloquial_hits: list[str] | None = None,
        jargon_hints: list[tuple[str, str]] | None = None,
        retry_hint: str = "",
    ) -> str:
        if is_list_item and "rewrite_instruction_list_item" in self.profile_cfg.prompts:
            tmpl = self.profile_cfg.prompts["rewrite_instruction_list_item"]
            base = tmpl.format(tag=tag, text=masked_text).strip()
        elif prev_context:
            tmpl = self.profile_cfg.prompts["rewrite_instruction_with_context"]
            base = tmpl.format(tag=tag, context=prev_context, text=masked_text).strip()
        else:
            tmpl = self.profile_cfg.prompts["rewrite_instruction_no_context"]
            base = tmpl.format(tag=tag, text=masked_text).strip()

        extra_notes: list[str] = []
        if colloquial_hits:
            terms_str = "、".join(colloquial_hits)
            extra_notes.append(f"【本段待替换口语词：{terms_str} -> 请将其替换为严谨书面表述】")
        if jargon_hints:
            formatted_hits = "、".join(
                f"{term}（→{hint}）" if hint else term for term, hint in jargon_hints
            )
            dj_tmpl = self.profile_cfg.prompts.get(
                "de_jargon_directive", _DEFAULT_DE_JARGON_DIRECTIVE
            ).strip()
            extra_notes.append(dj_tmpl.format(hits=formatted_hits))
        if retry_hint.strip():
            extra_notes.append(f"【校验修正要求：{retry_hint.strip()}】")
        if not extra_notes:
            return base

        inject_block = "\n".join(extra_notes)
        if "[待改写正文]" in base:
            head, tail = base.split("[待改写正文]", 1)
            return f"{head.rstrip()}\n{inject_block}\n\n[待改写正文]{tail}"
        return f"{inject_block}\n\n{base}"

    def _validate_candidate(
        self,
        *,
        masked_out: str,
        norm_source: str,
        ctx: Any,
        valid_tokens: set[str],
        tag_labels: list[str],
        active_context: str,
        list_mode: bool,
    ) -> tuple[str | None, list[str]]:
        typo_cfg = self.profile_cfg.typography
        qg = self.profile_cfg.quality_guard

        cleaned_masked = _strip_echoed_context(
            masked_out,
            active_context,
            tag_labels=tag_labels,
            orig_starts_with_tag_bracket=norm_source.lstrip().startswith("【"),
        )
        cleaned_masked = _canonicalize_known_tokens(cleaned_masked, valid_tokens)
        if not cleaned_masked:
            return None, ["Empty output"]
        raw_leaks = detect_prompt_or_error_leak(cleaned_masked)
        if raw_leaks:
            return None, [f"Prompt/diagnostic error leak rejected: {raw_leaks}"]
        if any(
            marker in cleaned_masked
            for marker in (
                "[待改写正文]",
                "[上文语境参考",
                "请去除以下草稿中的",
                "将以下工科/学术文本改写为严谨",
                "[短列表项轻度词汇润色模式]",
                "[短列表条目精炼改写模式]",
                "通俗工科降维要求",
                "本段待替换口语词",
                "校验修正要求",
            )
        ):
            return None, ["Prompt header leaked into output"]

        unmasked = self.guard.unmask(cleaned_masked, ctx)
        if "⟪" in unmasked or "⟫" in unmasked:
            return None, ["Unresolved mask bracket in unmasked output"]

        candidate = (
            normalize_cjk_typography(
                unmasked,
                guard=self.guard,
                latin_spacing=typo_cfg.latin_spacing,
            )
            if typo_cfg.enabled
            else unmasked
        )
        candidate = align_list_item_prefixes(norm_source, candidate)
        cand_leaks = detect_prompt_or_error_leak(candidate)
        if cand_leaks:
            return None, [f"Prompt/diagnostic error leak rejected: {cand_leaks}"]

        if active_context.strip():
            cand_plain = re.sub(
                r"\s+", "", TOKEN_PATTERN.sub("", self.guard.mask(candidate).masked_text)
            )
            src_plain = re.sub(r"\s+", "", TOKEN_PATTERN.sub("", ctx.masked_text))
            ctx_plain = re.sub(
                r"\s+",
                "",
                TOKEN_PATTERN.sub("", self.guard.mask(active_context).masked_text),
            )
            if cand_plain and ctx_plain:
                sim_ctx = SequenceMatcher(None, cand_plain, ctx_plain).ratio()
                sim_src = (
                    SequenceMatcher(None, cand_plain, src_plain).ratio()
                    if src_plain
                    else 0.0
                )
                if sim_ctx > sim_src:
                    return None, [
                        f"Cross-context echo rejected (sim_context={sim_ctx:.2f} > sim_source={sim_src:.2f})"
                    ]

        report: GuardReport = self.guard.verify_pair(
            norm_source,
            candidate,
            ctx=ctx,
            masked_candidate=cleaned_masked,
        )
        if not report.passed:
            return None, report.errors

        if typo_cfg.preserve_trailing_colon and not check_trailing_colon_preserved(
            norm_source, candidate
        ):
            return None, ["Trailing lead-in colon '：' was dropped"]

        fluency_errs = check_fluency_quality(
            norm_source,
            candidate,
            max_unpunctuated_cjk=qg.max_unpunctuated_cjk_chars,
            forbidden_patterns=qg.forbidden_patterns,
        )
        if fluency_errs:
            return None, fluency_errs

        reversal_errs = check_semantic_preposition_reversal(norm_source, candidate)
        if reversal_errs:
            return None, reversal_errs

        if list_mode:
            list_errs = check_list_item_invariants(
                norm_source, candidate, qg.protected_list_conjunctions
            )
            if list_errs:
                return None, list_errs

        return candidate, []

    async def rewrite_paragraph_detailed(
        self,
        paragraph: str,
        tag: str,
        prev_context: str,
        *,
        block_index: int = 1,
    ) -> tuple[str, int, bool, BlockDiffRecord]:
        """Rewrite one prose paragraph using Best-of-N + SlopScorer + quality/terminology guards."""
        inf = self.profile_cfg.inference
        typo_cfg = self.profile_cfg.typography
        qg = self.profile_cfg.quality_guard
        system_prompt = self.profile_cfg.prompts["system_rewrite"].strip()

        norm_source = (
            normalize_cjk_typography(
                paragraph,
                guard=self.guard,
                latin_spacing=typo_cfg.latin_spacing,
            )
            if typo_cfg.enabled
            else paragraph
        )
        orig_slop = self.slop_scorer.score(norm_source)
        dj_cfg = self.profile_cfg.de_jargon
        list_mode = is_short_list_item(norm_source, max_chars=qg.list_item_max_chars)
        source_colloquial = _find_matched_terms(
            norm_source, self.profile_cfg.colloquial_blacklist
        )
        source_cliches = _find_matched_terms(
            norm_source, self.profile_cfg.ai_cliche_blacklist
        )
        _, source_jargon_terms, source_jargon_hints = (
            self.slop_scorer.detect_jargon_and_esoteric(norm_source)
        )
        # Only concrete hardware / standard basic error & method anchors get existence reference;
        # generic abstract compound nouns receive zero retention bonus.
        source_concrete_anchors = _find_matched_terms(
            norm_source, dj_cfg.concrete_engineering_anchors
        )

        ctx = self.guard.mask(norm_source)
        valid_tokens = set(ctx.mapping.keys())
        tag_labels = [
            part
            for rule_tag in [
                self.profile_cfg.section_tags.default_tag,
                *(r.tag for r in self.profile_cfg.section_tags.rules),
            ]
            for part in (rule_tag.strip("【】"), rule_tag.strip("【】").split("：", 1)[-1])
            if part
        ]

        extra_sampling: dict[str, Any] = {"repetition_penalty": inf.repetition_penalty}
        if inf.min_p > 0:
            extra_sampling["min_p"] = inf.min_p

        # Tuple: (rank_score, raw_slop, rem_bad_terms, candidate_text)
        passing_candidates: list[tuple[float, float, list[str], str]] = []
        last_errors: list[str] = []
        retries_used = 0
        generated_count = 0
        temp_deltas = [0.0, 0.08, -0.08]
        jargon_temp_boost = dj_cfg.rewrite_temp_boost if source_jargon_terms else 0.0

        def _score_passing(cand_txt: str) -> tuple[float, float, list[str], str]:
            raw_slop = self.slop_scorer.score(cand_txt)
            rank_val = self.slop_scorer.rank_score(cand_txt)
            rem_colloq = _find_matched_terms(
                cand_txt, self.profile_cfg.colloquial_blacklist
            )
            rem_cliches = _find_matched_terms(
                cand_txt, self.profile_cfg.ai_cliche_blacklist
            )
            _, rem_jargon, _ = self.slop_scorer.detect_jargon_and_esoteric(cand_txt)
            dropped_anchors = sum(
                1 for anc in source_concrete_anchors if anc not in cand_txt
            )
            rank_score = (
                rank_val
                + 0.25 * len(rem_colloq)
                + 0.10 * len(rem_cliches)
                + dj_cfg.dropped_anchor_penalty * dropped_anchors
            )
            rem_bad = list(dict.fromkeys([*rem_colloq, *rem_jargon]))
            return (rank_score, raw_slop, rem_bad, cand_txt)

        for cand_idx in range(self.candidates):
            delta = temp_deltas[cand_idx % len(temp_deltas)]
            cand_temp = min(
                1.0, max(0.1, round(inf.temperature + jargon_temp_boost + delta, 3))
            )
            active_context = prev_context if not list_mode else ""
            prompt = self._build_user_prompt(
                tag,
                ctx.masked_text,
                active_context,
                is_list_item=list_mode,
                colloquial_hits=source_colloquial,
                jargon_hints=source_jargon_hints,
            )
            generated_count += 1
            raw_out = await self.client.complete(
                system_prompt,
                prompt,
                temperature=cand_temp,
                top_p=inf.top_p,
                max_tokens=inf.max_tokens,
                extra_body=extra_sampling,
                purpose="rewrite",
            )
            cand_txt, errs = self._validate_candidate(
                masked_out=raw_out,
                norm_source=norm_source,
                ctx=ctx,
                valid_tokens=valid_tokens,
                tag_labels=tag_labels,
                active_context=active_context,
                list_mode=list_mode,
            )
            if cand_txt is not None:
                passing_candidates.append(_score_passing(cand_txt))
            else:
                last_errors = errs

        # Feedback-driven repair retries if zero candidates passed initial sampling
        if not passing_candidates:
            for _ in range(inf.max_guard_retries):
                retries_used += 1
                generated_count += 1
                repair_temp = max(
                    0.1, round((inf.temperature + jargon_temp_boost) * 0.75, 3)
                )
                summary_hint = _summarize_retry_feedback(last_errors)
                prompt = self._build_user_prompt(
                    tag,
                    ctx.masked_text,
                    "",
                    is_list_item=list_mode,
                    colloquial_hits=source_colloquial,
                    jargon_hints=source_jargon_hints,
                    retry_hint=summary_hint,
                )
                raw_out = await self.client.complete(
                    system_prompt,
                    prompt,
                    temperature=repair_temp,
                    top_p=inf.top_p,
                    max_tokens=inf.max_tokens,
                    extra_body=extra_sampling,
                    purpose="rewrite",
                )
                cand_txt, errs = self._validate_candidate(
                    masked_out=raw_out,
                    norm_source=norm_source,
                    ctx=ctx,
                    valid_tokens=valid_tokens,
                    tag_labels=tag_labels,
                    active_context="",
                    list_mode=list_mode,
                )
                if cand_txt is not None:
                    passing_candidates.append(_score_passing(cand_txt))
                    break
                last_errors = errs
        elif (
            (source_colloquial or source_jargon_terms)
            and inf.max_guard_retries > 0
            and all(item[2] for item in passing_candidates)
        ):
            retries_used += 1
            generated_count += 1
            best_rem = min(passing_candidates, key=lambda x: len(x[2]))[2]
            rem_jargon_hints = [
                pair for pair in source_jargon_hints if pair[0] in best_rem
            ]
            rem_colloq_only = [
                t for t in best_rem if t in self.profile_cfg.colloquial_blacklist
            ]
            prompt = self._build_user_prompt(
                tag,
                ctx.masked_text,
                "",
                is_list_item=list_mode,
                colloquial_hits=rem_colloq_only,
                jargon_hints=rem_jargon_hints or source_jargon_hints,
                retry_hint=(
                    f"以上候选仍残留口语/黑话或晦涩术语（{'、'.join(best_rem)}），"
                    "必须彻底改写为直白平实的工科书面语言，不得保留原词"
                ),
            )
            raw_out = await self.client.complete(
                system_prompt,
                prompt,
                temperature=min(
                    0.95, round(inf.temperature + jargon_temp_boost + 0.12, 3)
                ),
                top_p=inf.top_p,
                max_tokens=inf.max_tokens,
                extra_body=extra_sampling,
                purpose="rewrite",
            )
            cand_txt, _ = self._validate_candidate(
                masked_out=raw_out,
                norm_source=norm_source,
                ctx=ctx,
                valid_tokens=valid_tokens,
                tag_labels=tag_labels,
                active_context="",
                list_mode=list_mode,
            )
            if cand_txt is not None:
                passing_candidates.append(_score_passing(cand_txt))

        if not passing_candidates:
            rec = BlockDiffRecord(
                block_index=block_index,
                tag=tag,
                original=norm_source,
                rewritten=norm_source,
                orig_slop=orig_slop,
                rewritten_slop=orig_slop,
                candidates_generated=generated_count,
                candidates_passed=0,
                fell_back=True,
                is_list_item=list_mode,
                note=f"Guard fallback: {'; '.join(last_errors[:2])}",
            )
            return norm_source, retries_used, True, rec

        _, best_slop, best_rem_bad, best_cand = min(
            passing_candidates, key=lambda item: item[0]
        )
        source_is_clean = (
            orig_slop <= qg.skip_rewrite_slop_threshold
            and not source_colloquial
            and not source_cliches
            and not source_jargon_terms
        )
        if (
            source_is_clean
            and best_cand != norm_source
            and (best_slop > orig_slop + 0.02 or bool(best_rem_bad))
        ):
            rec = BlockDiffRecord(
                block_index=block_index,
                tag=tag,
                original=norm_source,
                rewritten=norm_source,
                orig_slop=orig_slop,
                rewritten_slop=orig_slop,
                candidates_generated=generated_count,
                candidates_passed=len(passing_candidates),
                fell_back=True,
                is_list_item=list_mode,
                note="Low-intervention conservation: source already clean with no material slop gain",
            )
            return norm_source, retries_used, True, rec

        rec = BlockDiffRecord(
            block_index=block_index,
            tag=tag,
            original=norm_source,
            rewritten=best_cand,
            orig_slop=orig_slop,
            rewritten_slop=best_slop,
            candidates_generated=generated_count,
            candidates_passed=len(passing_candidates),
            fell_back=False,
            is_list_item=list_mode,
        )
        return best_cand, retries_used, False, rec

    async def rewrite_paragraph(
        self,
        paragraph: str,
        tag: str,
        prev_context: str,
    ) -> tuple[str, int, bool]:
        """Rewrite one prose paragraph and return `(text, retries_used, fell_back)`."""
        text, retries, fell_back, _ = await self.rewrite_paragraph_detailed(
            paragraph, tag, prev_context
        )
        return text, retries, fell_back

    async def rewrite_document(
        self,
        raw_text: str,
        ext: str,
        *,
        progress_callback: Callable[[int, int, str, int, bool], None] | None = None,
    ) -> tuple[str, RenderStats]:
        """Rewrite a full Markdown/LaTeX document sequentially with sliding context."""
        blocks = split_document_blocks(raw_text, ext, self.profile_cfg, self.guard)
        stats = RenderStats()
        sliding_chars = self.profile_cfg.inference.sliding_context_chars
        prev_rewritten_tail = ""
        total_prose = sum(1 for b in blocks if b.kind == "prose")

        rendered_blocks: list[DocumentBlock] = []
        prose_idx = 0
        for block in blocks:
            if block.kind != "prose":
                if block.is_heading:
                    prev_rewritten_tail = ""
                rendered_blocks.append(block)
                continue

            prose_idx += 1
            stats.total_prose_blocks += 1
            rewritten, retries, fell_back, rec = await self.rewrite_paragraph_detailed(
                block.text,
                block.tag,
                prev_rewritten_tail,
                block_index=prose_idx,
            )
            stats.guard_retries += retries
            stats.records.append(rec)
            if fell_back:
                stats.fallback_blocks += 1
            else:
                stats.rewritten_blocks += 1

            rendered_blocks.append(
                DocumentBlock(
                    kind="prose",
                    text=rewritten,
                    tag=block.tag,
                    separator_before=block.separator_before,
                )
            )
            if sliding_chars > 0:
                prev_rewritten_tail = rewritten[-sliding_chars:]
            else:
                prev_rewritten_tail = ""

            if progress_callback is not None:
                progress_callback(prose_idx, total_prose, block.tag, retries, fell_back)

        return reassemble_blocks(rendered_blocks), stats


def _resolve_llm_config(
    env_cfg: EnvConfig,
    *,
    model_override: str | None,
    adapter_override: str | None,
    base_url_override: str | None,
) -> EnvConfig:
    if base_url_override:
        env_cfg.llm.base_url = base_url_override
    if model_override:
        env_cfg.llm.model = model_override
    elif adapter_override:
        env_cfg.llm.model = adapter_override
    return env_cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local batch text style rendering factory with sliding context and MaskGuard."
    )
    parser.add_argument(
        "--profile",
        "--task",
        dest="profile",
        type=str,
        required=True,
        help="Profile name (loads configs/<profile>_rules.yaml).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input draft file (.md, .tex, .docx, or .pptx).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output rendered file path.",
    )
    parser.add_argument(
        "--backend",
        choices=["openai", "ollama-cli"],
        default="openai",
        help="Inference backend: OpenAI-compatible HTTP endpoint or local `ollama run` CLI.",
    )
    parser.add_argument(
        "--keepalive",
        type=str,
        default="30m",
        help="Ollama CLI --keepalive duration when --backend ollama-cli is active.",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Optional LoRA adapter name served by the OpenAI-compatible backend.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model/adapter identifier sent to the OpenAI-compatible server.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Override OpenAI-compatible endpoint URL.",
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "configs",
        help="Directory containing <profile>_rules.yaml.",
    )
    parser.add_argument(
        "--env-config",
        type=Path,
        default=None,
        help="Optional path to env.yaml.",
    )
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="Use offline deterministic MockRewriterClient for pipeline smoke testing.",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=None,
        help="Number of Best-of-N candidates sampled per block (defaults to profile config).",
    )
    parser.add_argument(
        "--slop-model",
        type=Path,
        default=None,
        help="Optional trained .joblib SlopScorer path for Best-of-N reranking.",
    )
    parser.add_argument(
        "--compare-html",
        type=Path,
        default=None,
        help="Path for side-by-side HTML diff report (defaults to <output>.compare.html).",
    )
    parser.add_argument(
        "--no-compare-html",
        action="store_true",
        help="Disable automatic <output>.compare.html generation.",
    )
    parser.add_argument(
        "--include-notes",
        action="store_true",
        help="When input is .pptx, also rewrite speaker notes slides.",
    )
    args = parser.parse_args()

    console = Console()
    err_console = Console(stderr=True)
    profile_cfg = load_profile_config(args.profile, configs_dir=args.configs_dir)
    env_cfg = _resolve_llm_config(
        load_env_config(path=args.env_config),
        model_override=args.model,
        adapter_override=args.adapter,
        base_url_override=args.base_url,
    )
    input_ext = args.input.suffix.lower()

    def _on_progress(
        done: int, total: int, tag: str, retries: int, fell_back: bool
    ) -> None:
        status = "fallback" if fell_back else "ok"
        err_console.print(
            f"[dim][{done}/{total}] {tag} | retries={retries} | status={status}[/dim]"
        )

    async def _run() -> tuple[str | None, RenderStats]:
        client_to_close: AsyncLLMClient | None = None
        if args.mock_llm:
            client: CompletionClient = MockRewriterClient(
                ai_cliche_blacklist=profile_cfg.ai_cliche_blacklist
            )
        elif args.backend == "ollama-cli":
            client = OllamaCLIClient(
                model=env_cfg.llm.model,
                timeout_seconds=max(180, env_cfg.llm.timeout_seconds),
                keepalive=args.keepalive,
                disable_thinking=env_cfg.llm.disable_thinking,
                append_no_think_soft_switch=env_cfg.llm.append_no_think_soft_switch,
            )
        else:
            http_client = AsyncLLMClient(env_cfg.llm)
            client = http_client
            client_to_close = http_client

        try:
            scorer = SlopScorer.from_profile(profile_cfg, model_path=args.slop_model)
            rewriter = DocumentRewriter(
                client=client,
                profile_cfg=profile_cfg,
                slop_scorer=scorer,
                candidates=args.candidates,
            )
            if input_ext == ".docx":
                docx_out = args.output if args.output.suffix.lower() == ".docx" else None
                st, md_preview = await rewrite_docx_document(
                    args.input,
                    docx_out,
                    rewriter,
                    profile_cfg,
                    progress_callback=_on_progress,
                )
                return (None if docx_out is not None else md_preview), st
            if input_ext == ".pptx":
                pptx_out = args.output if args.output.suffix.lower() == ".pptx" else None
                st, md_preview = await rewrite_pptx_document(
                    args.input,
                    pptx_out,
                    rewriter,
                    profile_cfg,
                    include_notes=args.include_notes,
                    progress_callback=_on_progress,
                )
                return (None if pptx_out is not None else md_preview), st
            raw_text = args.input.read_text(encoding="utf-8")
            text_out, st = await rewriter.rewrite_document(
                raw_text, args.input.suffix, progress_callback=_on_progress
            )
            return text_out, st
        finally:
            if client_to_close is not None:
                await client_to_close.close()

    try:
        rendered_text, stats = asyncio.run(_run())
    except LLMConnectionBlockedError as exc:
        console.print(
            Panel(
                f"[bold red]Unable to reach inference endpoint:[/bold red] {escape(env_cfg.llm.base_url)}\n"
                f"[yellow]Reason:[/yellow] {escape(str(exc))}\n\n"
                f"[bold]Next steps:[/bold]\n"
                f"1. Run directly from your host terminal against Ollama/vLLM/llama-server:\n"
                f"   [cyan].venv/bin/python -m src.factory.rewriter_cli --profile {escape(args.profile)} "
                f"--input {escape(str(args.input))} --output {escape(str(args.output))}[/cyan]\n"
                f"2. Or use local CLI backend with [cyan]--backend ollama-cli[/cyan] or smoke check with [cyan]--mock-llm[/cyan].",
                title="Inference Endpoint Connection Diagnostic",
                expand=False,
            )
        )
        raise SystemExit(2)

    if rendered_text is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered_text, encoding="utf-8")

    compare_path: Path | None = None
    if not args.no_compare_html and stats.records:
        compare_path = args.compare_html or args.output.with_suffix(".compare.html")
        write_compare_html(
            compare_path,
            title=f"{args.input.name} -> {args.output.name}",
            profile=args.profile,
            model=env_cfg.llm.model if not args.mock_llm else "mock-llm",
            records=stats.records,
            integrity_metrics=stats.integrity_metrics or None,
        )

    inf = profile_cfg.inference
    compare_line = (
        f"\n[bold cyan]Compare HTML:[/bold cyan] {escape(str(compare_path))}"
        if compare_path is not None
        else ""
    )
    console.print(
        Panel(
            f"[bold green]Rendered successfully[/bold green] -> {escape(str(args.output))}"
            f"{compare_line}\n"
            f"[bold cyan]Profile:[/bold cyan] {escape(args.profile)} | "
            f"[bold cyan]Model/Adapter:[/bold cyan] {escape(env_cfg.llm.model if not args.mock_llm else 'mock-llm')}\n"
            f"[bold cyan]Sampling:[/bold cyan] temp={inf.temperature}, top_p={inf.top_p}, "
            f"min_p={inf.min_p}, repetition_penalty={inf.repetition_penalty}, "
            f"candidates={args.candidates or inf.candidates}, sliding_context={inf.sliding_context_chars} chars\n"
            f"[bold cyan]Stats:[/bold cyan] prose_blocks={stats.total_prose_blocks}, "
            f"rewritten={stats.rewritten_blocks}, guard_retries={stats.guard_retries}, "
            f"fallbacks={stats.fallback_blocks}",
            title="Rewriter Factory Summary",
            expand=False,
        )
    )


if __name__ == "__main__":
    main()
