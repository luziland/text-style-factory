"""Academic paper and engineering lab-report cleaning, tagging, and chunking pipeline."""

from __future__ import annotations

import argparse
import hashlib
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from src.common.config import (
    DEFAULT_PROJECT_ROOT,
    ProfileConfig,
    compute_sqrt_sampling_quotas,
    load_profile_config,
    load_sources_manifest,
)
from src.common.mask_guard import MaskGuard
from src.common.schema import InterimChunk
from src.common.typography import normalize_cjk_typography, repair_latex_fullwidth_pollution
from src.pipelines.base import BasePipelineBuilder, register_pipeline, run_profile_synthesis

_CITATION_BRACKET_RE = re.compile(r"\[\d+(?:\s*[-–—,，]\s*\d+)*\]")
_PDF_HYPHEN_WRAP_RE = re.compile(r"(?<=[A-Za-z])-\s*\n\s*(?=[A-Za-z])")
_CJK_SOFT_WRAP_RE = re.compile(r"(?<=[\u4e00-\u9fff，、])\n(?=[\u4e00-\u9fff])")
_DANGLING_DE_RE = re.compile(
    r"(?:有限|一致|明显|显著|准确|合理|重要|基本)的[，。；：！？]|的必须|的可以"
)

_LATEX_DOC_BODY_RE = re.compile(
    r"\\begin\{document\}([\s\S]*?)\\end\{document\}"
)
_LATEX_THEBIB_RE = re.compile(
    r"\\begin\{thebibliography\}[\s\S]*?\\end\{thebibliography\}"
)
_LATEX_COMMENT_RE = re.compile(r"(^|[^\\])((?:\\\\)*)%.*$")
_LATEX_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*\\(?:maketitle|tableofcontents|listoffigures|listoftables|newpage|"
    r"clearpage|cleardoublepage|pagestyle\{[^{}]*\}|thispagestyle\{[^{}]*\}|"
    r"fancyhead(?:\[[^\]]*\])?\{[^{}]*\}|fancyfoot(?:\[[^\]]*\])?\{[^{}]*\}|"
    r"bibliographystyle\{[^{}]*\}|bibliography\{[^{}]*\}|"
    r"printbibliography(?:\[[^\]]*\])?)\s*$"
)
_LATEX_HEADING_RE = re.compile(
    r"^\\(part|chapter|section|subsection|subsubsection)\*?\{([^{}]+)\}\s*$"
)
_LATEX_ABSTRACT_BEGIN_RE = re.compile(r"^\s*\\begin\{abstract\}\s*$")
_LATEX_ABSTRACT_END_RE = re.compile(r"^\s*\\end\{abstract\}\s*$")
_MD_FRONTMATTER_RE = re.compile(r"\A---\r?\n[\s\S]*?\r?\n---\r?\n?")
_MD_TOC_MARKER_RE = re.compile(r"^\s*(?:\[\[?toc\]?\]|<toc\s*/?>)\s*$", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；.!?;])\s*")

_LATEX_LEVEL_MAP = {
    "part": 0,
    "chapter": 1,
    "section": 2,
    "subsection": 3,
    "subsubsection": 4,
}


@dataclass
class _SectionBlock:
    heading_path: str
    tag: str
    body: str


@register_pipeline("academic")
class AcademicPipelineBuilder(BasePipelineBuilder):
    """Cleans .md/.tex academic manuscripts, strips boilerplate, tags sections, and chunks safely."""

    profile = "academic"

    def __init__(
        self,
        profile_config: ProfileConfig,
        guard: MaskGuard | None = None,
    ) -> None:
        super().__init__(profile_config, guard)
        all_strip_patterns = [
            *self.config.cleaning.strip_section_titles,
            *self.config.cleaning.strip_related_work_titles,
        ]
        self._strip_title_res = [
            re.compile(pat, re.IGNORECASE) for pat in all_strip_patterns
        ]
        self._header_footer_res = [
            re.compile(pat, re.IGNORECASE)
            for pat in self.config.cleaning.header_footer_patterns
        ]
        self._boilerplate_inline_res = [
            re.compile(pat, re.IGNORECASE)
            for pat in self.config.cleaning.boilerplate_inline_patterns
        ]

    def _is_header_or_footer(self, line: str) -> bool:
        return any(pat.match(line) for pat in self._header_footer_res)

    def _is_stripped_title(self, title: str) -> bool:
        normalized = re.sub(r"\s+", " ", title).strip()
        # Strip leading section numbering such as "1. ", "第5章 " before checking
        stripped_num = re.sub(
            r"^(?:第\s*[一二三四五六七八九十\d]+\s*[章节部分]\s*|\d+(?:\.\d+)*\.?\s*)",
            "",
            normalized,
        ).strip()
        return any(
            pat.match(normalized) or pat.match(stripped_num)
            for pat in self._strip_title_res
        )

    def _clean_latex(self, raw_text: str) -> str:
        body_match = _LATEX_DOC_BODY_RE.search(raw_text)
        text = body_match.group(1) if body_match else raw_text
        text = _LATEX_THEBIB_RE.sub("", text)

        cleaned_lines: list[str] = []
        for line in text.splitlines():
            if _LATEX_ABSTRACT_BEGIN_RE.match(line):
                cleaned_lines.append("\\section*{摘要}")
                continue
            if _LATEX_ABSTRACT_END_RE.match(line):
                continue

            # Preserve escaped `\%` while stripping real `% ...` comments
            no_comment = _LATEX_COMMENT_RE.sub(r"\1\2", line).rstrip()
            if _LATEX_BOILERPLATE_LINE_RE.match(no_comment):
                continue
            if self._is_header_or_footer(no_comment):
                continue
            cleaned_lines.append(no_comment)

        return "\n".join(cleaned_lines)

    def _clean_markdown(self, raw_text: str) -> str:
        text = _MD_FRONTMATTER_RE.sub("", raw_text, count=1)
        cleaned_lines: list[str] = []
        for line in text.splitlines():
            if _MD_TOC_MARKER_RE.match(line):
                continue
            if self._is_header_or_footer(line):
                continue
            cleaned_lines.append(line.rstrip())
        joined = "\n".join(cleaned_lines)
        if self.config.cleaning.clean_pdf_artifacts:
            joined = _PDF_HYPHEN_WRAP_RE.sub("", joined)
        return joined

    def clean_document(self, raw_text: str, ext: str) -> str:
        """Normalize raw .tex or .md text by removing preambles, comments, and page noise."""
        ext_lower = ext.lower()
        if ext_lower == ".tex":
            cleaned = self._clean_latex(raw_text)
        elif ext_lower == ".md":
            cleaned = self._clean_markdown(raw_text)
        else:
            raise ValueError(f"Unsupported extension for academic pipeline: {ext}")
        cleaned = cleaned.replace("\xa0", " ")
        for pat in self._boilerplate_inline_res:
            cleaned = pat.sub("", cleaned)
        if ext_lower != ".tex":
            cleaned = repair_latex_fullwidth_pollution(cleaned)
        return re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    def _is_dirty_chunk(self, chosen_text: str, prose_only: str) -> bool:
        """Reject pure citation lists, broken PDF columns, or pathological '的' noise."""
        if not prose_only:
            return True
        max_dens = self.config.cleaning.max_citation_density_per_300
        if max_dens > 0 and len(prose_only) >= 80:
            cites = len(_CITATION_BRACKET_RE.findall(chosen_text))
            if (cites * 300.0 / max(1, len(chosen_text))) > max_dens:
                return True
        if self.config.cleaning.clean_pdf_artifacts and _DANGLING_DE_RE.search(prose_only):
            return True
        return False

    def _classify_section(self, heading_path: str, body: str) -> str:
        heading_lower = heading_path.lower()
        for rule in self.config.section_tags.rules:
            if any(kw.lower() in heading_lower for kw in rule.keywords):
                return rule.tag

        body_lower = body[:600].lower()
        for rule in self.config.section_tags.rules:
            if any(kw.lower() in body_lower for kw in rule.keywords):
                return rule.tag

        return self.config.section_tags.default_tag

    @staticmethod
    def _parse_heading(line: str, ext: str) -> tuple[int, str] | None:
        stripped = line.strip()
        if ext.lower() == ".md":
            m = _MD_HEADING_RE.match(stripped)
            if m:
                return len(m.group(1)), m.group(2).strip()
        elif ext.lower() == ".tex":
            m = _LATEX_HEADING_RE.match(stripped)
            if m:
                return _LATEX_LEVEL_MAP[m.group(1)], m.group(2).strip()
        return None

    def _split_sections(self, cleaned_text: str, ext: str) -> list[_SectionBlock]:
        sections: list[_SectionBlock] = []
        heading_stack: list[tuple[int, str]] = []
        current_lines: list[str] = []
        skip_until_level: int | None = None
        in_fenced_code = False

        def _flush() -> None:
            body = "\n".join(current_lines).strip()
            current_lines.clear()
            if not body:
                return
            heading_path = " > ".join(title for _, title in heading_stack)
            tag = self._classify_section(heading_path, body)
            sections.append(_SectionBlock(heading_path=heading_path, tag=tag, body=body))

        for line in cleaned_text.splitlines():
            if ext.lower() == ".md" and line.strip().startswith("```"):
                in_fenced_code = not in_fenced_code

            heading = None if in_fenced_code else self._parse_heading(line, ext)
            if heading is not None:
                level, title = heading
                if skip_until_level is not None and level > skip_until_level:
                    continue
                if skip_until_level is not None and level <= skip_until_level:
                    skip_until_level = None

                if self._is_stripped_title(title):
                    _flush()
                    skip_until_level = level
                    continue

                _flush()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                continue

            if skip_until_level is not None:
                continue
            current_lines.append(line)

        _flush()
        return sections

    def _unmasked_len(self, masked_piece: str, ctx_mapping: dict[str, str]) -> int:
        if not ctx_mapping:
            return len(masked_piece)
        restored = masked_piece
        for tok, raw in ctx_mapping.items():
            if tok in restored:
                restored = restored.replace(tok, raw)
        return len(restored)

    def _split_oversized_paragraph(
        self, masked_para: str, max_chars: int, ctx_mapping: dict[str, str]
    ) -> list[str]:
        if self._unmasked_len(masked_para, ctx_mapping) <= max_chars:
            return [masked_para]

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(masked_para) if s.strip()]
        if len(sentences) <= 1:
            return [masked_para]

        pieces: list[str] = []
        buf = ""
        for sent in sentences:
            candidate = f"{buf} {sent}".strip() if buf else sent
            if buf and self._unmasked_len(candidate, ctx_mapping) > max_chars:
                pieces.append(buf)
                buf = sent
            else:
                buf = candidate
        if buf:
            pieces.append(buf)
        return pieces

    def _chunk_section(self, section: _SectionBlock) -> list[str]:
        min_chars = self.config.cleaning.chunk_min_chars
        max_chars = self.config.cleaning.chunk_max_chars

        # Mask multi-line environments/display math before splitting paragraphs so
        # multi-line equations or figures are never torn across chunk boundaries.
        ctx = self.guard.mask(section.body)
        raw_paras = [
            re.sub(r"[ \t]*\n[ \t]*", " ", p).strip()
            for p in re.split(r"\n\s*\n+", ctx.masked_text)
            if p.strip()
        ]

        atomic_units: list[str] = []
        for para in raw_paras:
            atomic_units.extend(
                self._split_oversized_paragraph(para, max_chars, ctx.mapping)
            )

        grouped: list[str] = []
        buf = ""
        for unit in atomic_units:
            if not buf:
                buf = unit
                continue
            buf_len = self._unmasked_len(buf, ctx.mapping)
            joined = f"{buf}\n\n{unit}"
            joined_len = self._unmasked_len(joined, ctx.mapping)
            if buf_len < min_chars and joined_len <= max_chars:
                buf = joined
            else:
                grouped.append(buf)
                buf = unit

        if buf:
            if (
                grouped
                and self._unmasked_len(buf, ctx.mapping) < min_chars
                and self._unmasked_len(f"{grouped[-1]}\n\n{buf}", ctx.mapping)
                <= max_chars
            ):
                grouped[-1] = f"{grouped[-1]}\n\n{buf}"
            else:
                grouped.append(buf)

        return [self.guard.unmask(chunk_masked, ctx) for chunk_masked in grouped]

    def build_file(self, path: Path) -> list[InterimChunk]:
        """Clean, tag, chunk, and mask a single .md or .tex academic file."""
        raw_text = path.read_text(encoding="utf-8")
        fm_journal = ""
        fm_year: int | None = None
        fm_match = _MD_FRONTMATTER_RE.match(raw_text)
        if fm_match:
            fm_body = fm_match.group(0)
            jm = re.search(r'^journal:\s*"?([^"\n]+)"?\s*$', fm_body, re.MULTILINE)
            ym = re.search(r"^year:\s*(\d{4})\s*$", fm_body, re.MULTILINE)
            if jm:
                fm_journal = jm.group(1).strip()
            if ym:
                fm_year = int(ym.group(1))
        if not fm_journal:
            stem_prefix = path.stem.split("_", 1)[0].lower()
            fm_journal = {
                "aas": "自动化学报",
                "co": "中国光学",
                "jr": "雷达学报",
                "jeit": "电子与信息学报",
            }.get(stem_prefix, "other")

        cleaned = self.clean_document(raw_text, path.suffix)
        sections = self._split_sections(cleaned, path.suffix)

        chunks: list[InterimChunk] = []
        idx = 0
        typo_cfg = self.config.typography
        for sec in sections:
            for raw_chosen in self._chunk_section(sec):
                chosen_text = (
                    normalize_cjk_typography(
                        raw_chosen,
                        guard=self.guard,
                        latin_spacing=typo_cfg.latin_spacing,
                    )
                    if typo_cfg.enabled and path.suffix.lower() != ".tex"
                    else raw_chosen
                )
                mask_ctx = self.guard.mask(chosen_text)
                prose_only = self.guard._strip_tokens(mask_ctx.masked_text).strip()
                cjk_prose_chars = len(re.findall(r"[\u4e00-\u9fff]", prose_only))
                if len(chosen_text) < 120 or len(prose_only) < 80 or cjk_prose_chars < 80:
                    continue
                if (
                    chosen_text.count("$$") % 2 != 0
                    or len(re.findall(r"\\begin\{", chosen_text))
                    != len(re.findall(r"\\end\{", chosen_text))
                    or "\\left（" in chosen_text
                    or "\\right）" in chosen_text
                ):
                    continue
                if self._is_dirty_chunk(chosen_text, prose_only):
                    continue
                digest = hashlib.sha256(
                    f"{path.name}:{idx}:{chosen_text}".encode("utf-8")
                ).hexdigest()[:12]
                chunks.append(
                    InterimChunk(
                        chunk_id=f"{self.profile}_{path.stem}_{idx:03d}_{digest}",
                        profile=self.profile,
                        tag=sec.tag,
                        chosen=chosen_text,
                        masked_chosen=mask_ctx.masked_text,
                        mask_map=mask_ctx.mapping,
                        meta={
                            "source_file": path.name,
                            "source_ext": path.suffix.lower(),
                            "heading_path": sec.heading_path,
                            "char_len": len(chosen_text),
                            "journal": fm_journal,
                            "year": fm_year,
                        },
                    )
                )
                idx += 1
        return chunks

    def build_balanced_from_manifest(
        self,
        raw_root: Path,
        manifest_path: Path | None = None,
        *,
        seed: int = 42,
    ) -> tuple[list[InterimChunk], dict[str, Any]]:
        """Build 3:4:3 balanced corpus across subdomain tags using sqrt-scaled journal quotas."""
        manifest_cfg = load_sources_manifest(manifest_path).profiles.get(self.profile)
        all_chunks = self.build_directory(raw_root)
        if manifest_cfg is None or not manifest_cfg.sources:
            return all_chunks, {"total_available": len(all_chunks), "selected": len(all_chunks)}

        max_year = manifest_cfg.max_pub_year
        eligible = [
            c
            for c in all_chunks
            if (c.meta.get("year") is None or int(c.meta["year"]) < max_year)
        ]

        by_tag_journal: dict[str, dict[str, list[InterimChunk]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for chunk in eligible:
            journal = str(chunk.meta.get("journal") or "other")
            by_tag_journal[chunk.tag][journal].append(chunk)

        target_total = manifest_cfg.target_total_chunks
        rng = random.Random(seed)

        # Compute target count per domain_ratio bucket (e.g., 30% / 40% / 30%)
        tag_ratios = {s.subdomain_tag: s.domain_ratio for s in manifest_cfg.sources}
        ratio_sum = sum(tag_ratios.values()) or 1.0
        bucket_selected: dict[str, list[InterimChunk]] = {}

        for src in manifest_cfg.sources:
            tag = src.subdomain_tag
            bucket_target = min(
                src.max_chunks,
                max(1, round(target_total * (src.domain_ratio / ratio_sum))),
            )
            raw_journal_map = by_tag_journal.get(tag, {})
            if not raw_journal_map:
                bucket_selected[tag] = []
                continue

            # Apply per-bucket manifest cleaning_overrides (survey exclusion & stricter cite density)
            excl_kws = [
                str(kw)
                for kw in src.cleaning_overrides.get("exclude_heading_keywords", [])
                if str(kw).strip()
            ]
            max_cite_override = src.cleaning_overrides.get("max_citation_density_per_300")
            journal_map: dict[str, list[InterimChunk]] = {}
            for j_name, items in raw_journal_map.items():
                filtered_items: list[InterimChunk] = []
                for c in items:
                    hp = str(c.meta.get("heading_path", ""))
                    if excl_kws and any(kw in hp for kw in excl_kws):
                        continue
                    if max_cite_override is not None:
                        cites = len(_CITATION_BRACKET_RE.findall(c.chosen))
                        dens = cites * 300.0 / max(1, len(c.chosen))
                        if dens > float(max_cite_override):
                            continue
                    filtered_items.append(c)
                if filtered_items:
                    journal_map[j_name] = filtered_items

            if not journal_map:
                bucket_selected[tag] = []
                continue

            counts = {j: len(items) for j, items in journal_map.items()}
            # Favor domain-relevant journals over AAS in non-theory buckets when present
            if src.journals:
                preferred = {j: counts[j] for j in src.journals if j in counts}
                other = {j: counts[j] for j in counts if j not in src.journals}
                pref_total = sum(preferred.values())
                if pref_total >= bucket_target:
                    quotas = compute_sqrt_sampling_quotas(
                        preferred,
                        bucket_target,
                        exponent=manifest_cfg.temperature_exponent,
                    )
                else:
                    quotas = dict(preferred)
                    rem = bucket_target - pref_total
                    if other and rem > 0:
                        extra_q = compute_sqrt_sampling_quotas(
                            other, rem, exponent=manifest_cfg.temperature_exponent
                        )
                        quotas.update(extra_q)
            else:
                quotas = compute_sqrt_sampling_quotas(
                    counts,
                    bucket_target,
                    exponent=manifest_cfg.temperature_exponent,
                )

            per_journal_picks: list[list[InterimChunk]] = []
            for j, q in sorted(quotas.items()):
                pool = list(journal_map[j])
                rng.shuffle(pool)
                if q > 0:
                    per_journal_picks.append(pool[:q])

            # Interleave journals round-robin within each bucket so every slice preserves journal diversity
            picked: list[InterimChunk] = []
            max_j_len = max((len(p) for p in per_journal_picks), default=0)
            for idx_j in range(max_j_len):
                for p_list in per_journal_picks:
                    if idx_j < len(p_list):
                        picked.append(p_list[idx_j])
            bucket_selected[tag] = picked

        # Strict 10-slot stratified interleaving matching exact bucket proportions (e.g. 3:4:3 every 10 chunks)
        ordered_tags = [s.subdomain_tag for s in manifest_cfg.sources]
        if ordered_tags == [
            "【学术改写：理论建模与算法】",
            "【学术改写：实验原理与误差分析】",
            "【学术改写：硬件电路与装置实操】",
        ]:
            ten_slot_cycle = [
                ordered_tags[0],
                ordered_tags[1],
                ordered_tags[2],
                ordered_tags[1],
                ordered_tags[0],
                ordered_tags[1],
                ordered_tags[2],
                ordered_tags[0],
                ordered_tags[1],
                ordered_tags[2],
            ]
        else:
            slot_counts = {
                s.subdomain_tag: max(1, round(10 * (s.domain_ratio / ratio_sum)))
                for s in manifest_cfg.sources
            }
            ten_slot_cycle = []
            rem_slots = dict(slot_counts)
            while any(v > 0 for v in rem_slots.values()):
                for t in ordered_tags:
                    if rem_slots.get(t, 0) > 0:
                        ten_slot_cycle.append(t)
                        rem_slots[t] -= 1

        queues: dict[str, list[InterimChunk]] = {
            t: list(bucket_selected.get(t, [])) for t in ordered_tags
        }
        balanced: list[InterimChunk] = []
        seen_ids: set[str] = set()
        while any(queues.values()):
            progressed = False
            for t in ten_slot_cycle:
                q_list = queues.get(t)
                if q_list:
                    cand = q_list.pop(0)
                    if cand.chunk_id not in seen_ids:
                        balanced.append(cand)
                        seen_ids.add(cand.chunk_id)
                    progressed = True
            if not progressed:
                break

        tag_dist = {t: len(v) for t, v in bucket_selected.items()}
        journal_dist: dict[str, int] = defaultdict(int)
        for c in balanced:
            journal_dist[str(c.meta.get("journal", "unknown"))] += 1
        summary = {
            "total_available": len(eligible),
            "selected_total": len(balanced),
            "tag_distribution": tag_dist,
            "journal_distribution": dict(journal_dist),
        }
        return balanced, summary


def _run_demo(
    input_dir: Path,
    output_path: Path,
    configs_dir: Path,
    show_demo: bool,
) -> None:
    console = Console()
    profile_cfg = load_profile_config("academic", configs_dir=configs_dir)
    builder = AcademicPipelineBuilder(profile_config=profile_cfg)
    chunks = builder.build_directory(input_dir)
    builder.write_jsonl(chunks, output_path)

    console.print(
        f"[bold green]Built {len(chunks)} interim chunks[/bold green] -> {output_path}"
    )

    if not show_demo:
        return

    for idx, chunk in enumerate(chunks[:6], start=1):
        source_file = input_dir / chunk.meta["source_file"]
        console.print(
            Panel(
                f"[bold cyan]Source:[/bold cyan] {escape(source_file.name)} | "
                f"[bold magenta]Heading:[/bold magenta] {escape(chunk.meta['heading_path'])}\n"
                f"[bold yellow]Tag:[/bold yellow] {escape(chunk.tag)} | "
                f"[bold]Length:[/bold] {chunk.meta['char_len']} chars\n\n"
                f"[bold green]Cleaned Chosen (Y):[/bold green]\n{escape(chunk.chosen)}\n\n"
                f"[bold blue]Masked (sent to LLM):[/bold blue]\n{escape(chunk.masked_chosen)}\n\n"
                f"[bold white]Mask Map ({len(chunk.mask_map)} tokens):[/bold white]\n"
                + "\n".join(
                    f"  {escape(k)} -> {escape(v)}" for k, v in chunk.mask_map.items()
                ),
                title=f"Sample Chunk #{idx} ({chunk.chunk_id})",
                expand=False,
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Academic pipeline cleaner, section tagger, chunker, and reverse-AI synthesizer."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="academic",
        help="Pipeline profile name (loads configs/<profile>_rules.yaml).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "data" / "raw" / "academic",
        help="Directory containing raw .md / .tex academic manuscripts.",
    )
    parser.add_argument(
        "--output",
        "--interim-output",
        dest="interim_output",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "data" / "interim" / "academic_chunks.jsonl",
        help="Output JSONL path for normalized InterimChunks.",
    )
    parser.add_argument(
        "--processed-output",
        type=Path,
        default=None,
        help="Output JSONL path for synthesized StyleTransferSamples.",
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
        "--model",
        type=str,
        default=None,
        help="Override LLM model name from env config.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Override OpenAI-compatible base URL from env config.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Print before/after cleaning, tagging, and masking samples.",
    )
    parser.add_argument(
        "--synthesize",
        action="store_true",
        help="Run Phase 2 async reverse-AI synthesis to build SFT/ORPO JSONL.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run trial synthesis (defaults to --limit 5) into *_dry_run.jsonl and display samples.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of interim chunks to process during synthesis.",
    )
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="Use offline MockSynthesisClient instead of calling a live LLM server.",
    )
    parser.add_argument(
        "--rebuild-interim",
        action="store_true",
        help="Force rebuilding interim chunks from --input-dir before synthesis.",
    )
    parser.add_argument(
        "--balanced-manifest",
        action="store_true",
        help="Use configs/sources_manifest.yaml 3:4:3 balanced sampling when building interim chunks.",
    )
    parser.add_argument(
        "--backend",
        choices=["openai", "ollama-cli"],
        default="openai",
        help="Inference backend for Phase 2 synthesis.",
    )
    args = parser.parse_args()

    if args.balanced_manifest and not (args.synthesize or args.dry_run):
        cfg = load_profile_config(args.profile, configs_dir=args.configs_dir)
        builder = AcademicPipelineBuilder(profile_config=cfg)
        chunks, summary = builder.build_balanced_from_manifest(args.input_dir)
        builder.write_jsonl(chunks, args.interim_output)
        Console().print(
            Panel(
                f"[bold green]Built balanced 3:4:3 interim corpus[/bold green] -> {args.interim_output}\n"
                f"Total available clean chunks: {summary['total_available']}\n"
                f"Selected balanced chunks: {summary['selected_total']}\n"
                f"Tag distribution: {summary['tag_distribution']}\n"
                f"Journal distribution: {summary['journal_distribution']}",
                title="Balanced Corpus Summary",
                expand=False,
            )
        )
        return

    if args.synthesize or args.dry_run:
        exit_code = run_profile_synthesis(
            profile=args.profile,
            input_dir=args.input_dir,
            interim_output=args.interim_output,
            processed_output=args.processed_output,
            configs_dir=args.configs_dir,
            env_config_path=args.env_config,
            model_override=args.model,
            base_url_override=args.base_url,
            dry_run=args.dry_run,
            limit=args.limit,
            mock_llm=args.mock_llm,
            rebuild_interim=args.rebuild_interim,
            backend=args.backend,
        )
        if exit_code != 0:
            raise SystemExit(exit_code)
        return

    _run_demo(args.input_dir, args.interim_output, args.configs_dir, args.demo)


if __name__ == "__main__":
    main()
