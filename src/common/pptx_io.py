"""Lossless OOXML (.pptx) slide & notes reader/rewriter/Markdown exporter for style pipelines."""

from __future__ import annotations

import copy
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from src.common.config import ProfileConfig
from src.common.mask_guard import MaskGuard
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
from src.factory.compare_html import BlockDiffRecord

if TYPE_CHECKING:
    from src.factory.rewriter_cli import DocumentRewriter, RenderStats

P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
A14_NS = "http://schemas.microsoft.com/office/drawing/2010/main"

PPTX_NS = {"p": P_NS, "a": A_NS, "r": R_NS, "m": M_NS, "a14": A14_NS}

_P_CSLD = f"{{{P_NS}}}cSld"
_P_SPTREE = f"{{{P_NS}}}spTree"
_P_SP = f"{{{P_NS}}}sp"
_P_GRPSP = f"{{{P_NS}}}grpSp"
_P_TXBODY = f"{{{P_NS}}}txBody"
_P_NVSPPR = f"{{{P_NS}}}nvSpPr"
_P_NVPR = f"{{{P_NS}}}nvPr"
_P_PH = f"{{{P_NS}}}ph"

_A_P = f"{{{A_NS}}}p"
_A_PPR = f"{{{A_NS}}}pPr"
_A_ENDPARARPR = f"{{{A_NS}}}endParaRPr"
_A_R = f"{{{A_NS}}}r"
_A_RPR = f"{{{A_NS}}}rPr"
_A_T = f"{{{A_NS}}}t"
_A_BR = f"{{{A_NS}}}br"
_A_FLD = f"{{{A_NS}}}fld"

_M_OMATH = f"{{{M_NS}}}oMath"
_A14_M = f"{{{A14_NS}}}m"

_SLIDE_PATH_RE = re.compile(r"^ppt/slides/slide(\d+)\.xml$")
_NOTES_PATH_RE = re.compile(r"^ppt/notesSlides/notesSlide(\d+)\.xml$")
_XML_DECL_RE = re.compile(r"\A<\?xml[^?]*\?>\s*", re.IGNORECASE)
_ROOT_OPEN_TAG_RE = re.compile(r"<([A-Za-z0-9_:-]+)\b([^>]*)>")
_ROOT_ATTR_RE = re.compile(r'([A-Za-z0-9_:-]+)\s*=\s*"([^"]*)"')
_CJK_OR_ALPHA_RE = re.compile(r"[\u4e00-\u9fffA-Za-z]")
_TRAILING_BASE_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s+[A-Za-zΑ-Ωα-ω°/]+|"
    r"[A-Za-zΑ-Ωα-ωΔδφθωρσπμνΩ0-9°/·-]+)\Z"
)

_SKIP_PH_TYPES = {"sldNum", "ftr", "dt", "hdr"}
_TITLE_PH_TYPES = {"title", "ctrTitle"}


@dataclass
class PptxParagraphPlan:
    """Extracted prose text and XML span map for a single `<a:p>` DrawingML element."""

    block_id: str
    part_name: str
    slide_number: int
    is_notes: bool
    raw_text: str
    masked_ready_text: str
    default_rpr: ET.Element | None
    span_xml_map: dict[str, list[ET.Element]]
    tag: str
    reset_context_before: bool


def _extract_root_namespaces_generic(raw_xml: str) -> dict[str, str]:
    body_xml = _XML_DECL_RE.sub("", raw_xml, count=1)
    m = _ROOT_OPEN_TAG_RE.match(body_xml)
    if not m:
        return {}
    ns_map: dict[str, str] = {}
    for key, val in _ROOT_ATTR_RE.findall(m.group(2)):
        if key == "xmlns":
            ns_map[""] = val
        elif key.startswith("xmlns:"):
            ns_map[key.split(":", 1)[1]] = val
    return ns_map


def _register_namespaces(ns_map: dict[str, str]) -> None:
    for prefix, uri in ns_map.items():
        if prefix and prefix != "xml":
            try:
                ET.register_namespace(prefix, uri)
            except ValueError:
                pass


def _serialize_part_xml(root: ET.Element, original_xml: str) -> bytes:
    """Serialize modified `<p:sld>` or `<p:notes>` while preserving root namespaces and XML decl."""
    ns_map = _extract_root_namespaces_generic(original_xml)
    _register_namespaces(ns_map)

    serialized = ET.tostring(root, encoding="unicode")
    open_match = _ROOT_OPEN_TAG_RE.match(serialized)
    if open_match:
        existing_attrs = open_match.group(2)
        missing_ns: list[str] = []
        for prefix, uri in ns_map.items():
            attr_name = f"xmlns:{prefix}" if prefix else "xmlns"
            if f"{attr_name}=" not in existing_attrs:
                missing_ns.append(f'{attr_name}="{uri}"')
        if missing_ns:
            tag_name = open_match.group(1)
            new_open = f"<{tag_name}{existing_attrs} {' '.join(missing_ns)}>"
            serialized = new_open + serialized[open_match.end() :]

    decl_match = _XML_DECL_RE.match(original_xml)
    decl = (
        decl_match.group(0).strip()
        if decl_match
        else "<?xml version='1.0' encoding='UTF-8' standalone='yes'?>"
    )
    return f"{decl}\r\n{serialized}".encode("utf-8")


def _plain_text(el: ET.Element) -> str:
    parts: list[str] = []
    for node in el.iter():
        if node.tag == _A_T and node.text:
            parts.append(node.text)
        elif node.tag == _A_BR:
            parts.append("\n")
        elif node.tag != _A_T and node.tag.endswith("}t") and node.text:
            parts.append(node.text)
    return "".join(parts)


def _baseline_value(r_el: ET.Element) -> int:
    rpr = r_el.find(_A_RPR)
    if rpr is None:
        return 0
    raw = rpr.attrib.get("baseline", "0").strip()
    if raw.endswith("%"):
        raw = raw[:-1]
    try:
        return int(raw)
    except ValueError:
        return 0


def _make_a_text_runs(text: str, template_rpr: ET.Element | None) -> list[ET.Element]:
    """Build `<a:r>` (and `<a:br>` on internal linebreaks) preserving run formatting."""
    nodes: list[ET.Element] = []
    segments = text.split("\n")
    for idx, seg in enumerate(segments):
        if idx > 0:
            br_el = ET.Element(_A_BR)
            if template_rpr is not None:
                br_el.append(copy.deepcopy(template_rpr))
            nodes.append(br_el)
        if seg or len(segments) == 1:
            r_el = ET.Element(_A_R)
            if template_rpr is not None:
                r_el.append(copy.deepcopy(template_rpr))
            t_el = ET.SubElement(r_el, _A_T)
            t_el.text = seg
            nodes.append(r_el)
    return nodes


def _make_unique_token(
    candidate_body: str,
    xml_nodes: list[ET.Element],
    span_xml_map: dict[str, list[ET.Element]],
) -> str:
    safe_body = (
        candidate_body.replace("$", "").replace("\\", "").replace("\n", " ").strip()
    ) or "expr"
    token = f"${safe_body}$"
    sig = "".join(ET.tostring(n, encoding="unicode") for n in xml_nodes)
    if token in span_xml_map:
        existing_sig = "".join(
            ET.tostring(n, encoding="unicode") for n in span_xml_map[token]
        )
        if existing_sig == sig:
            return token
        suffix = 2
        while f"${safe_body}#{suffix}$" in span_xml_map:
            suffix += 1
        token = f"${safe_body}#{suffix}$"
    span_xml_map[token] = xml_nodes
    return token


def extract_a_paragraph_plan(
    p_el: ET.Element,
    *,
    block_id: str,
    part_name: str,
    slide_number: int,
    is_notes: bool,
    tag: str,
    reset_context_before: bool,
) -> PptxParagraphPlan:
    """Convert one `<a:p>` into maskable text with `$...$` for baseline sub/sup, fields, and math."""
    children = list(p_el)
    plain_chunks: list[tuple[str, ET.Element | None]] = []
    default_rpr: ET.Element | None = None
    span_xml_map: dict[str, list[ET.Element]] = {}

    def _flush_buf(buf: list[tuple[str, ET.Element | None]], out: list[str]) -> None:
        for txt, _ in buf:
            out.append(txt)
        buf.clear()

    def _peel_base(
        buf: list[tuple[str, ET.Element | None]]
    ) -> tuple[str, ET.Element | None]:
        if not buf:
            return "", None
        last_txt, last_rpr = buf[-1]
        if not last_txt:
            return "", last_rpr
        m = _TRAILING_BASE_RE.search(last_txt)
        if not m:
            return "", last_rpr
        base = m.group(0)
        prefix = last_txt[: m.start()]
        if prefix:
            buf[-1] = (prefix, last_rpr)
        else:
            buf.pop()
        return base, last_rpr

    out_parts: list[str] = []
    i = 0
    while i < len(children):
        child = children[i]
        ctag = child.tag
        if ctag in {_A_PPR, _A_ENDPARARPR}:
            i += 1
            continue

        if ctag in {_A14_M, _M_OMATH}:
            _flush_buf(plain_chunks, out_parts)
            math_txt = re.sub(r"\s+", " ", _plain_text(child)).strip()
            tok = _make_unique_token(math_txt, [copy.deepcopy(child)], span_xml_map)
            out_parts.append(tok)
            i += 1
            continue

        if ctag == _A_FLD:
            _flush_buf(plain_chunks, out_parts)
            fld_txt = _plain_text(child).strip()
            if fld_txt:
                tok = _make_unique_token(fld_txt, [copy.deepcopy(child)], span_xml_map)
                out_parts.append(tok)
            i += 1
            continue

        if ctag == _A_BR:
            plain_chunks.append(("\n", default_rpr))
            i += 1
            continue

        if ctag == _A_R:
            bval = _baseline_value(child)
            if bval != 0:
                base_str, base_rpr = _peel_base(plain_chunks)
                _flush_buf(plain_chunks, out_parts)
                xml_nodes: list[ET.Element] = []
                if base_str:
                    xml_nodes.extend(_make_a_text_runs(base_str, base_rpr))

                latex_parts: list[str] = [base_str]
                while i < len(children) and children[i].tag == _A_R:
                    cur = children[i]
                    cur_b = _baseline_value(cur)
                    if cur_b == 0:
                        break
                    cur_t = _plain_text(cur)
                    xml_nodes.append(copy.deepcopy(cur))
                    if cur_b < 0:
                        latex_parts.append(f"_{{{cur_t}}}")
                    else:
                        latex_parts.append(f"^{{{cur_t}}}")
                    i += 1

                tok = _make_unique_token("".join(latex_parts), xml_nodes, span_xml_map)
                out_parts.append(tok)
                continue

            rpr = child.find(_A_RPR)
            if default_rpr is None and rpr is not None:
                default_rpr = copy.deepcopy(rpr)
            plain_chunks.append((_plain_text(child), rpr))
            i += 1
            continue

        inner = _plain_text(child).strip()
        _flush_buf(plain_chunks, out_parts)
        if inner:
            tok = _make_unique_token(inner, [copy.deepcopy(child)], span_xml_map)
            out_parts.append(tok)
        i += 1

    _flush_buf(plain_chunks, out_parts)
    masked_ready = "".join(out_parts)
    return PptxParagraphPlan(
        block_id=block_id,
        part_name=part_name,
        slide_number=slide_number,
        is_notes=is_notes,
        raw_text=_plain_text(p_el),
        masked_ready_text=masked_ready,
        default_rpr=default_rpr,
        span_xml_map=span_xml_map,
        tag=tag,
        reset_context_before=reset_context_before,
    )


def apply_rewritten_to_a_paragraph(
    p_el: ET.Element,
    plan: PptxParagraphPlan,
    rewritten_text: str,
) -> None:
    """Rebuild `<a:p>` preserving `<a:pPr>` (bullets/lvl), `<a:endParaRPr>`, and inline XML nodes."""
    ppr = p_el.find(_A_PPR)
    end_rpr = p_el.find(_A_ENDPARARPR)
    ppr_copy = copy.deepcopy(ppr) if ppr is not None else None
    end_rpr_copy = copy.deepcopy(end_rpr) if end_rpr is not None else None

    for child in list(p_el):
        p_el.remove(child)
    if ppr_copy is not None:
        p_el.append(ppr_copy)

    if not plan.span_xml_map:
        for run_node in _make_a_text_runs(rewritten_text, plan.default_rpr):
            p_el.append(run_node)
    else:
        keys = sorted(plan.span_xml_map.keys(), key=len, reverse=True)
        split_re = re.compile("(" + "|".join(re.escape(k) for k in keys) + ")")
        for part in split_re.split(rewritten_text):
            if not part:
                continue
            if part in plan.span_xml_map:
                for node in plan.span_xml_map[part]:
                    p_el.append(copy.deepcopy(node))
            else:
                for run_node in _make_a_text_runs(part, plan.default_rpr):
                    p_el.append(run_node)

    if end_rpr_copy is not None:
        p_el.append(end_rpr_copy)


def _classify_pptx_tag(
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


def _iter_sp_shapes(container: ET.Element) -> list[ET.Element]:
    """Yield `<p:sp>` text shapes recursively through `<p:grpSp>`, skipping tables/charts/pics."""
    shapes: list[ET.Element] = []
    for child in container:
        if child.tag == _P_SP:
            shapes.append(child)
        elif child.tag == _P_GRPSP:
            shapes.extend(_iter_sp_shapes(child))
    return shapes


def _shape_placeholder_type(sp_el: ET.Element) -> str:
    ph = sp_el.find(f"./{_P_NVSPPR}/{_P_NVPR}/{_P_PH}")
    if ph is None:
        return ""
    return ph.attrib.get("type", "").strip()


def _should_skip_short_label(
    text: str,
    profile_cfg: ProfileConfig,
    scorer: SlopScorer,
) -> bool:
    """Skip short pure-noun labels / slide headers unless they contain slop, colloquial, or jargon."""
    stripped = text.strip()
    if not stripped or not _CJK_OR_ALPHA_RE.search(stripped):
        return True
    if len(stripped) >= 12:
        return False
    if any(w and w in stripped for w in profile_cfg.colloquial_blacklist):
        return False
    if any(w and w in stripped for w in profile_cfg.ai_cliche_blacklist):
        return False
    jargon_pen, _, _ = scorer.detect_jargon_and_esoteric(stripped)
    if jargon_pen > 0:
        return False
    return True


def _compute_pptx_integrity(part_roots: dict[str, ET.Element], slide_count: int) -> dict[str, int]:
    pic_n = 0
    gf_n = 0
    timing_n = 0
    math_n = 0
    blanks_n = 0
    for root in part_roots.values():
        pic_n += len(root.findall(".//p:pic", PPTX_NS))
        gf_n += len(root.findall(".//p:graphicFrame", PPTX_NS))
        timing_n += len(root.findall(".//p:timing", PPTX_NS))
        math_n += len(root.findall(".//a14:m", PPTX_NS)) + len(
            root.findall(".//m:oMath", PPTX_NS)
        )
        blanks_n += len(re.findall(r"_{2,}", _plain_text(root)))
    return {
        "slides": slide_count,
        "p:pic": pic_n,
        "p:graphicFrame": gf_n,
        "p:timing": timing_n,
        "math_nodes": math_n,
        "blanks": blanks_n,
    }


def _collect_pptx_targets(
    part_roots: dict[str, ET.Element],
    ordered_parts: list[tuple[str, int, bool]],
    profile_cfg: ProfileConfig,
    scorer: SlopScorer,
) -> tuple[list[tuple[ET.Element, PptxParagraphPlan]], list[str]]:
    """Collect rewriteable `<a:p>` targets across slides/notes and build a Markdown preview skeleton."""
    compiled_headings = [
        re.compile(p) for p in profile_cfg.cleaning.plain_heading_patterns
    ]
    compiled_passthrough = [
        re.compile(p) for p in profile_cfg.cleaning.passthrough_line_patterns
    ]
    targets: list[tuple[ET.Element, PptxParagraphPlan]] = []
    md_lines: list[str] = []
    seq = 0

    for part_name, slide_num, is_notes in ordered_parts:
        root = part_roots[part_name]
        sp_tree = root.find(f"./{_P_CSLD}/{_P_SPTREE}")
        if sp_tree is None:
            continue

        heading_stack: list[tuple[int, str]] = []
        pending_reset = True
        header_label = (
            f"## Slide {slide_num} (Notes)" if is_notes else f"## Slide {slide_num}"
        )
        md_lines.append(header_label)

        for sp_el in _iter_sp_shapes(sp_tree):
            ph_type = _shape_placeholder_type(sp_el)
            if ph_type in _SKIP_PH_TYPES:
                continue

            tx_body = sp_el.find(_P_TXBODY)
            if tx_body is None:
                continue

            if ph_type in _TITLE_PH_TYPES:
                title_txt = _plain_text(tx_body).strip().replace("\n", " ")
                if title_txt:
                    heading_stack = [(1, title_txt)]
                    pending_reset = True
                    md_lines.append(f"### {title_txt}")
                # Keep standard short slide titles untouched as structural headings
                if len(title_txt) <= 26 and _should_skip_short_label(
                    title_txt[:11], profile_cfg, scorer
                ):
                    continue
                if len(title_txt) <= 26 and "。" not in title_txt and "，" not in title_txt:
                    continue

            for p_el in tx_body.findall(_A_P):
                raw_txt = _plain_text(p_el)
                stripped = raw_txt.strip()
                if not stripped:
                    continue
                # Pure field paragraph (e.g. slide number inside non-placeholder shape)
                non_meta_children = [
                    c for c in p_el if c.tag not in {_A_PPR, _A_ENDPARARPR}
                ]
                if non_meta_children and all(c.tag == _A_FLD for c in non_meta_children):
                    continue
                if any(pat.match(stripped) for pat in compiled_passthrough):
                    md_lines.append(stripped)
                    continue
                if any(pat.match(stripped) for pat in compiled_headings):
                    heading_stack = [(2, stripped)]
                    pending_reset = True
                    md_lines.append(f"#### {stripped}")
                    continue
                if _should_skip_short_label(stripped, profile_cfg, scorer):
                    md_lines.append(stripped)
                    continue

                seq += 1
                block_id = f"s{slide_num}{'n' if is_notes else ''}_b{seq:03d}"
                prelim_tag = _classify_pptx_tag(heading_stack, stripped, profile_cfg)
                plan = extract_a_paragraph_plan(
                    p_el,
                    block_id=block_id,
                    part_name=part_name,
                    slide_number=slide_num,
                    is_notes=is_notes,
                    tag=prelim_tag,
                    reset_context_before=pending_reset,
                )
                plan.tag = _classify_pptx_tag(
                    heading_stack, plan.masked_ready_text, profile_cfg
                )
                pending_reset = False
                targets.append((p_el, plan))
                md_lines.append(plan.masked_ready_text.strip())

    return targets, md_lines


def pptx_to_markdown(
    pptx_path: Path,
    profile_cfg: ProfileConfig,
    *,
    include_notes: bool = False,
) -> str:
    """Convert a `.pptx` deck into structured Markdown for inspection/auditing."""
    scorer = SlopScorer.from_profile(profile_cfg)
    part_roots: dict[str, ET.Element] = {}
    ordered_parts: list[tuple[str, int, bool]] = []

    with zipfile.ZipFile(pptx_path, "r") as zin:
        names = zin.namelist()
        slide_matches = sorted(
            (
                (int(m.group(1)), name)
                for name in names
                if (m := _SLIDE_PATH_RE.match(name)) is not None
            ),
            key=lambda x: x[0],
        )
        for s_num, s_name in slide_matches:
            part_roots[s_name] = ET.fromstring(zin.read(s_name).decode("utf-8"))
            ordered_parts.append((s_name, s_num, False))
            if include_notes:
                n_name = f"ppt/notesSlides/notesSlide{s_num}.xml"
                if n_name in names:
                    part_roots[n_name] = ET.fromstring(zin.read(n_name).decode("utf-8"))
                    ordered_parts.append((n_name, s_num, True))

    _, md_lines = _collect_pptx_targets(part_roots, ordered_parts, profile_cfg, scorer)
    return "\n\n".join(md_lines).rstrip() + "\n"


def extract_pptx_blocks(
    input_pptx: Path,
    profile_cfg: ProfileConfig,
    *,
    include_notes: bool = False,
) -> dict[str, Any]:
    """Extract editable prose blocks and slop diagnostics from `.pptx` for offline/Agent editing."""
    scorer = SlopScorer.from_profile(profile_cfg)
    guard = MaskGuard.from_profile(profile_cfg)
    part_roots: dict[str, ET.Element] = {}
    ordered_parts: list[tuple[str, int, bool]] = []

    with zipfile.ZipFile(input_pptx, "r") as zin:
        names = zin.namelist()
        slide_matches = sorted(
            (
                (int(m.group(1)), name)
                for name in names
                if (m := _SLIDE_PATH_RE.match(name)) is not None
            ),
            key=lambda x: x[0],
        )
        for s_num, s_name in slide_matches:
            part_roots[s_name] = ET.fromstring(zin.read(s_name).decode("utf-8"))
            ordered_parts.append((s_name, s_num, False))
            if include_notes:
                n_name = f"ppt/notesSlides/notesSlide{s_num}.xml"
                if n_name in names:
                    part_roots[n_name] = ET.fromstring(zin.read(n_name).decode("utf-8"))
                    ordered_parts.append((n_name, s_num, True))

    targets, _ = _collect_pptx_targets(part_roots, ordered_parts, profile_cfg, scorer)
    blocks_out: list[dict[str, Any]] = []
    for _, plan in targets:
        norm_src = (
            normalize_cjk_typography(
                plan.masked_ready_text,
                guard=guard,
                latin_spacing=profile_cfg.typography.latin_spacing,
            )
            if profile_cfg.typography.enabled
            else plan.masked_ready_text
        )
        _, j_terms, j_hints = scorer.detect_jargon_and_esoteric(norm_src)
        blocks_out.append(
            {
                "block_id": plan.block_id,
                "slide_number": plan.slide_number,
                "is_notes": plan.is_notes,
                "tag": plan.tag,
                "source_text": norm_src,
                "rewritten_text": norm_src,
                "protected_spans": list(plan.span_xml_map.keys()),
                "orig_slop_score": round(scorer.score(norm_src), 4),
                "orig_rank_score": round(scorer.rank_score(norm_src), 4),
                "jargon_hits": [
                    {"term": t, "plain_hint": h} for t, h in j_hints
                ]
                if j_terms
                else [],
            }
        )
    return {
        "input_file": str(input_pptx),
        "format": ".pptx",
        "include_notes": include_notes,
        "integrity_metrics": _compute_pptx_integrity(
            part_roots, sum(1 for _, _, n in ordered_parts if not n)
        ),
        "total_blocks": len(blocks_out),
        "blocks": blocks_out,
    }


def apply_pptx_rewrites(
    input_pptx: Path,
    output_pptx: Path,
    rewrites_by_id: dict[str, str],
    profile_cfg: ProfileConfig,
    *,
    guard: MaskGuard | None = None,
    slop_scorer: SlopScorer | None = None,
    include_notes: bool = False,
) -> RenderStats:
    """Validate and apply pre-rewritten blocks losslessly back into `.pptx` with MaskGuard."""
    from src.factory.rewriter_cli import RenderStats

    active_guard = guard or MaskGuard.from_profile(profile_cfg)
    scorer = slop_scorer or SlopScorer.from_profile(profile_cfg)
    typo_cfg = profile_cfg.typography
    qg = profile_cfg.quality_guard

    raw_xml_by_part: dict[str, str] = {}
    part_roots: dict[str, ET.Element] = {}
    other_entries: list[tuple[zipfile.ZipInfo, bytes]] = []
    target_infos: dict[str, zipfile.ZipInfo] = {}
    ordered_parts: list[tuple[str, int, bool]] = []

    with zipfile.ZipFile(input_pptx, "r") as zin:
        infos = zin.infolist()
        name_map = {inf.filename: inf for inf in infos}
        slide_matches = sorted(
            (
                (int(m.group(1)), inf.filename)
                for inf in infos
                if (m := _SLIDE_PATH_RE.match(inf.filename)) is not None
            ),
            key=lambda x: x[0],
        )
        active_part_set: set[str] = set()
        for s_num, s_name in slide_matches:
            active_part_set.add(s_name)
            ordered_parts.append((s_name, s_num, False))
            if include_notes:
                n_name = f"ppt/notesSlides/notesSlide{s_num}.xml"
                if n_name in name_map:
                    active_part_set.add(n_name)
                    ordered_parts.append((n_name, s_num, True))

        for inf in infos:
            data = zin.read(inf.filename)
            if inf.filename in active_part_set:
                xml_str = data.decode("utf-8")
                raw_xml_by_part[inf.filename] = xml_str
                part_roots[inf.filename] = ET.fromstring(xml_str)
                target_infos[inf.filename] = inf
            else:
                other_entries.append((inf, data))

    targets, _ = _collect_pptx_targets(part_roots, ordered_parts, profile_cfg, scorer)
    stats = RenderStats()

    for idx, (p_el, plan) in enumerate(targets, start=1):
        stats.total_prose_blocks += 1
        norm_src = (
            normalize_cjk_typography(
                plan.masked_ready_text,
                guard=active_guard,
                latin_spacing=typo_cfg.latin_spacing,
            )
            if typo_cfg.enabled
            else plan.masked_ready_text
        )
        orig_slop = scorer.score(norm_src)
        raw_cand = rewrites_by_id.get(plan.block_id, norm_src)
        cand = (
            normalize_cjk_typography(
                raw_cand,
                guard=active_guard,
                latin_spacing=typo_cfg.latin_spacing,
            )
            if typo_cfg.enabled
            else raw_cand
        )
        cand = align_list_item_prefixes(norm_src, cand)
        list_mode = is_short_list_item(norm_src, max_chars=qg.list_item_max_chars)

        errs: list[str] = []
        leaks = detect_prompt_or_error_leak(cand)
        if leaks:
            errs.append(f"Prompt/diagnostic error leak rejected: {leaks}")
        rep = active_guard.verify_pair(norm_src, cand)
        if not rep.passed:
            errs.extend(rep.errors)
        if typo_cfg.preserve_trailing_colon and not check_trailing_colon_preserved(
            norm_src, cand
        ):
            errs.append("Trailing lead-in colon '：' was dropped")
        errs.extend(
            check_fluency_quality(
                norm_src,
                cand,
                max_unpunctuated_cjk=qg.max_unpunctuated_cjk_chars,
                forbidden_patterns=qg.forbidden_patterns,
            )
        )
        errs.extend(check_semantic_preposition_reversal(norm_src, cand))
        if list_mode:
            errs.extend(
                check_list_item_invariants(
                    norm_src, cand, qg.protected_list_conjunctions
                )
            )
        for req_span in plan.span_xml_map:
            if req_span not in cand:
                errs.append(f"Missing inline PPTX XML span token: {req_span}")

        if errs:
            stats.fallback_blocks += 1
            final_txt = norm_src
            if final_txt.strip() != plan.masked_ready_text.strip():
                apply_rewritten_to_a_paragraph(p_el, plan, final_txt)
            stats.records.append(
                BlockDiffRecord(
                    block_index=idx,
                    tag=plan.tag,
                    original=norm_src,
                    rewritten=final_txt,
                    orig_slop=orig_slop,
                    rewritten_slop=orig_slop,
                    candidates_generated=1,
                    candidates_passed=0,
                    fell_back=True,
                    is_list_item=list_mode,
                    note=f"Guard fallback: {'; '.join(errs[:2])}",
                )
            )
        else:
            stats.rewritten_blocks += 1
            if cand.strip() != plan.masked_ready_text.strip():
                apply_rewritten_to_a_paragraph(p_el, plan, cand)
            stats.records.append(
                BlockDiffRecord(
                    block_index=idx,
                    tag=plan.tag,
                    original=norm_src,
                    rewritten=cand,
                    orig_slop=orig_slop,
                    rewritten_slop=scorer.score(cand),
                    candidates_generated=1,
                    candidates_passed=1,
                    fell_back=False,
                    is_list_item=list_mode,
                )
            )

    slide_count = sum(1 for _, _, n in ordered_parts if not n)
    stats.integrity_metrics = _compute_pptx_integrity(part_roots, slide_count)

    output_pptx.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_pptx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for inf, data in other_entries:
            zout.writestr(inf, data)
        for part_name, _, _ in ordered_parts:
            inf = target_infos[part_name]
            xml_bytes = _serialize_part_xml(
                part_roots[part_name], raw_xml_by_part[part_name]
            )
            zout.writestr(inf, xml_bytes)

    return stats


async def rewrite_pptx_document(
    input_pptx: Path,
    output_pptx: Path | None,
    rewriter: DocumentRewriter,
    profile_cfg: ProfileConfig,
    *,
    include_notes: bool = False,
    progress_callback: Callable[[int, int, str, int, bool], None] | None = None,
) -> tuple[RenderStats, str]:
    """Rewrite slide/notes text frames in `.pptx` losslessly while keeping layouts/media/animations intact."""
    from src.factory.rewriter_cli import RenderStats

    raw_xml_by_part: dict[str, str] = {}
    part_roots: dict[str, ET.Element] = {}
    other_entries: list[tuple[zipfile.ZipInfo, bytes]] = []
    target_infos: dict[str, zipfile.ZipInfo] = {}
    ordered_parts: list[tuple[str, int, bool]] = []

    with zipfile.ZipFile(input_pptx, "r") as zin:
        infos = zin.infolist()
        name_map = {inf.filename: inf for inf in infos}
        slide_matches = sorted(
            (
                (int(m.group(1)), inf.filename)
                for inf in infos
                if (m := _SLIDE_PATH_RE.match(inf.filename)) is not None
            ),
            key=lambda x: x[0],
        )
        active_part_set: set[str] = set()
        for s_num, s_name in slide_matches:
            active_part_set.add(s_name)
            ordered_parts.append((s_name, s_num, False))
            if include_notes:
                n_name = f"ppt/notesSlides/notesSlide{s_num}.xml"
                if n_name in name_map:
                    active_part_set.add(n_name)
                    ordered_parts.append((n_name, s_num, True))

        for inf in infos:
            data = zin.read(inf.filename)
            if inf.filename in active_part_set:
                xml_str = data.decode("utf-8")
                raw_xml_by_part[inf.filename] = xml_str
                part_roots[inf.filename] = ET.fromstring(xml_str)
                target_infos[inf.filename] = inf
            else:
                other_entries.append((inf, data))

    targets, _ = _collect_pptx_targets(
        part_roots, ordered_parts, profile_cfg, rewriter.slop_scorer
    )
    stats = RenderStats()
    sliding_chars = profile_cfg.inference.sliding_context_chars
    prev_rewritten_tail = ""
    total = len(targets)

    for seq_idx, (p_el, plan) in enumerate(targets, start=1):
        if plan.reset_context_before:
            prev_rewritten_tail = ""
        stats.total_prose_blocks += 1
        rewritten, retries, fell_back, rec = await rewriter.rewrite_paragraph_detailed(
            plan.masked_ready_text,
            plan.tag,
            prev_rewritten_tail,
            block_index=seq_idx,
        )
        # Ensure inline XML tokens mapped from sub/sup/math/fields were preserved
        if not fell_back and any(k not in rewritten for k in plan.span_xml_map):
            fell_back = True
            rewritten = rec.original
            rec.rewritten = rec.original
            rec.rewritten_slop = rec.orig_slop
            rec.fell_back = True
            rec.note = "Guard fallback: Missing inline PPTX XML span token"

        stats.guard_retries += retries
        stats.records.append(rec)
        if fell_back:
            stats.fallback_blocks += 1
        else:
            stats.rewritten_blocks += 1

        if rewritten.strip() != plan.masked_ready_text.strip():
            apply_rewritten_to_a_paragraph(p_el, plan, rewritten)

        if sliding_chars > 0:
            prev_rewritten_tail = rewritten[-sliding_chars:]
        else:
            prev_rewritten_tail = ""

        if progress_callback is not None:
            progress_callback(seq_idx, total, plan.tag, retries, fell_back)

    slide_count = sum(1 for _, _, n in ordered_parts if not n)
    stats.integrity_metrics = _compute_pptx_integrity(part_roots, slide_count)

    if output_pptx is not None:
        output_pptx.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output_pptx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for inf, data in other_entries:
                zout.writestr(inf, data)
            for part_name, _, _ in ordered_parts:
                inf = target_infos[part_name]
                xml_bytes = _serialize_part_xml(
                    part_roots[part_name], raw_xml_by_part[part_name]
                )
                zout.writestr(inf, xml_bytes)

    _, updated_md = _collect_pptx_targets(
        part_roots, ordered_parts, profile_cfg, rewriter.slop_scorer
    )
    return stats, "\n\n".join(updated_md).rstrip() + "\n"
