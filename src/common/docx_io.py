"""Lossless OOXML (.docx) reader/rewriter/Markdown exporter for style pipelines."""

from __future__ import annotations

import copy
import re
import shutil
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

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
XML_NS = "http://www.w3.org/XML/1998/namespace"

NS = {"w": W_NS, "m": M_NS}
W_VAL = f"{{{W_NS}}}val"
XML_SPACE = f"{{{XML_NS}}}space"

_P_TAG = f"{{{W_NS}}}p"
_TBL_TAG = f"{{{W_NS}}}tbl"
_R_TAG = f"{{{W_NS}}}r"
_PPR_TAG = f"{{{W_NS}}}pPr"
_RPR_TAG = f"{{{W_NS}}}rPr"
_T_TAG = f"{{{W_NS}}}t"
_TAB_TAG = f"{{{W_NS}}}tab"
_BR_TAG = f"{{{W_NS}}}br"
_OMATH_TAG = f"{{{M_NS}}}oMath"

_TRAILING_BASE_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s+[A-Za-zΑ-Ωα-ω°/]+|"
    r"[A-Za-zΑ-Ωα-ωΔδφθωρσπμνΩ0-9°/·-]+)\Z"
)
_XML_DECL_RE = re.compile(r"\A<\?xml[^?]*\?>\s*", re.IGNORECASE)
_ROOT_ATTR_RE = re.compile(r'([A-Za-z0-9_:-]+)\s*=\s*"([^"]*)"')
_HEADING_STYLE_NUM_RE = re.compile(r"^(?:Heading\s*|标题\s*)?([1-6])$", re.IGNORECASE)


@dataclass
class DocxParagraphPlan:
    """Extracted prose text and XML span map for a single `<w:p>` element."""

    raw_text: str
    masked_ready_text: str
    default_rpr: ET.Element | None
    span_xml_map: dict[str, list[ET.Element]]
    has_rich_xml: bool


def _extract_root_namespaces(raw_xml: str) -> dict[str, str]:
    """Extract all xmlns declarations from the `<w:document ...>` opening tag."""
    m = re.search(r"<w:document\b([^>]*)>", raw_xml)
    if not m:
        return {}
    attrs = _ROOT_ATTR_RE.findall(m.group(1))
    ns_map: dict[str, str] = {}
    for key, val in attrs:
        if key == "xmlns":
            ns_map[""] = val
        elif key.startswith("xmlns:"):
            ns_map[key.split(":", 1)[1]] = val
    return ns_map


def _register_ooxml_namespaces(ns_map: dict[str, str]) -> None:
    for prefix, uri in ns_map.items():
        if prefix and prefix != "xml":
            try:
                ET.register_namespace(prefix, uri)
            except ValueError:
                pass


def _serialize_document_xml(root: ET.Element, original_xml: str) -> bytes:
    """Serialize modified `<w:document>` while preserving root namespaces and XML decl."""
    ns_map = _extract_root_namespaces(original_xml)
    _register_ooxml_namespaces(ns_map)

    serialized = ET.tostring(root, encoding="unicode")
    # Ensure any declared prefixes referenced in attributes (e.g. mc:Ignorable) survive.
    doc_tag_match = re.match(r"<([A-Za-z0-9_:-]+)\b([^>]*)>", serialized)
    if doc_tag_match:
        existing_attrs = doc_tag_match.group(2)
        missing_ns_attrs: list[str] = []
        for prefix, uri in ns_map.items():
            attr_name = f"xmlns:{prefix}" if prefix else "xmlns"
            if f"{attr_name}=" not in existing_attrs:
                missing_ns_attrs.append(f'{attr_name}="{uri}"')
        if missing_ns_attrs:
            tag_name = doc_tag_match.group(1)
            new_open = f"<{tag_name}{existing_attrs} {' '.join(missing_ns_attrs)}>"
            serialized = new_open + serialized[doc_tag_match.end() :]

    decl_match = _XML_DECL_RE.match(original_xml)
    decl = decl_match.group(0).strip() if decl_match else "<?xml version='1.0' encoding='UTF-8' standalone='yes'?>"
    return (f"{decl}\r\n{serialized}").encode("utf-8")


def _paragraph_plain_text(p_el: ET.Element) -> str:
    return "".join(p_el.itertext())


def _extract_omath_text(el: ET.Element) -> str:
    raw = "".join(el.itertext())
    return re.sub(r"\s+", " ", raw).strip()


def _infer_heading_level(
    text: str,
    p_el: ET.Element | None,
    compiled_heading_patterns: list[re.Pattern[str]],
) -> tuple[int, str] | None:
    stripped = text.strip()
    if not stripped:
        return None
    for idx, pat in enumerate(compiled_heading_patterns):
        if pat.match(stripped):
            if re.match(r"^\d+\.\d+\.\d+\s+", stripped):
                return 3, stripped
            if re.match(r"^(?:\d+\.\d+\s+|[（(][一二三四五六七八九十]+[）)])", stripped):
                return 2, stripped
            return (1 if idx != 0 else 2), stripped

    if p_el is not None:
        p_style = p_el.find("./w:pPr/w:pStyle", NS)
        if p_style is not None:
            val = p_style.attrib.get(W_VAL, "")
            m = _HEADING_STYLE_NUM_RE.match(val)
            if m and len(stripped) < 45 and "。" not in stripped and "；" not in stripped:
                return int(m.group(1)), stripped
    return None


def _is_passthrough_paragraph(
    p_el: ET.Element,
    stripped_text: str,
    compiled_passthrough_patterns: list[re.Pattern[str]],
) -> bool:
    if not stripped_text:
        return True
    if p_el.find(".//w:drawing", NS) is not None or p_el.find(".//w:pict", NS) is not None:
        return True
    if p_el.find(".//m:oMathPara", NS) is not None:
        return True
    if stripped_text.startswith("![") and stripped_text.endswith(")"):
        return True
    for pat in compiled_passthrough_patterns:
        if pat.match(stripped_text):
            return True
    return False


def _run_text(r_el: ET.Element) -> str:
    parts: list[str] = []
    for sub in r_el:
        if sub.tag == _T_TAG:
            parts.append(sub.text or "")
        elif sub.tag == _TAB_TAG:
            parts.append("\t")
        elif sub.tag == _BR_TAG:
            parts.append("\n")
    return "".join(parts)


def _make_text_run(text: str, template_rpr: ET.Element | None) -> ET.Element:
    run = ET.Element(_R_TAG)
    if template_rpr is not None:
        run.append(copy.deepcopy(template_rpr))
    t_el = ET.SubElement(run, _T_TAG)
    if text.startswith(" ") or text.endswith(" ") or "  " in text:
        t_el.set(XML_SPACE, "preserve")
    t_el.text = text
    return run


def _make_unique_math_token(
    candidate_body: str,
    xml_nodes: list[ET.Element],
    span_xml_map: dict[str, list[ET.Element]],
) -> str:
    """Wrap candidate_body in `$...$`, avoiding backslashes/newlines inside."""
    safe_body = candidate_body.replace("$", "").replace("\\", "").replace("\n", " ").strip()
    if not safe_body:
        safe_body = "expr"
    token = f"${safe_body}$"
    # If the exact same `$...$` token already exists with the same serialized XML signature,
    # reuse it so duplicate variables (e.g. `$F_{n}$`) stay readable and consistent.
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


def extract_paragraph_plan(p_el: ET.Element) -> DocxParagraphPlan:
    """Convert a prose `<w:p>` into maskable text with `$...$` for sub/sup & inline oMath."""
    children = list(p_el)
    plain_chunks: list[tuple[str, ET.Element | None]] = []
    default_rpr: ET.Element | None = None
    span_xml_map: dict[str, list[ET.Element]] = {}
    has_rich_xml = False

    def _flush_plain_buffer(buf: list[tuple[str, ET.Element | None]], out: list[str]) -> None:
        for txt, _ in buf:
            out.append(txt)
        buf.clear()

    def _peel_trailing_base(buf: list[tuple[str, ET.Element | None]]) -> tuple[str, ET.Element | None]:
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
        tag = child.tag
        if tag == _PPR_TAG:
            i += 1
            continue

        if tag == _OMATH_TAG:
            has_rich_xml = True
            _flush_plain_buffer(plain_chunks, out_parts)
            math_repr = _extract_omath_text(child)
            tok = _make_unique_math_token(
                math_repr, [copy.deepcopy(child)], span_xml_map
            )
            out_parts.append(tok)
            i += 1
            continue

        if tag == _R_TAG:
            va = child.find("./w:rPr/w:vertAlign", NS)
            va_val = va.attrib.get(W_VAL, "") if va is not None else ""
            if va_val in {"subscript", "superscript"}:
                has_rich_xml = True
                base_str, base_rpr = _peel_trailing_base(plain_chunks)
                _flush_plain_buffer(plain_chunks, out_parts)

                xml_nodes: list[ET.Element] = []
                if base_str:
                    xml_nodes.append(_make_text_run(base_str, base_rpr))

                latex_parts: list[str] = [base_str]
                while i < len(children) and children[i].tag == _R_TAG:
                    cur = children[i]
                    c_va = cur.find("./w:rPr/w:vertAlign", NS)
                    c_val = c_va.attrib.get(W_VAL, "") if c_va is not None else ""
                    if c_val not in {"subscript", "superscript"}:
                        break
                    c_txt = _run_text(cur)
                    xml_nodes.append(copy.deepcopy(cur))
                    if c_val == "subscript":
                        latex_parts.append(f"_{{{c_txt}}}")
                    else:
                        latex_parts.append(f"^{{{c_txt}}}")
                    i += 1

                tok = _make_unique_math_token(
                    "".join(latex_parts), xml_nodes, span_xml_map
                )
                out_parts.append(tok)
                continue

            rpr = child.find("./w:rPr", NS)
            if default_rpr is None and rpr is not None:
                default_rpr = copy.deepcopy(rpr)
            plain_chunks.append((_run_text(child), rpr))
            i += 1
            continue

        # Any other inline element (e.g. bookmarkStart/End, hyperlink)
        has_rich_xml = True
        inner_txt = _paragraph_plain_text(child)
        _flush_plain_buffer(plain_chunks, out_parts)
        if inner_txt.strip():
            tok = _make_unique_math_token(
                inner_txt.strip(), [copy.deepcopy(child)], span_xml_map
            )
            out_parts.append(tok)
        else:
            # Invisible XML anchor (bookmarkStart/End, proofErr) - preserve as zero-width if needed
            pass
        i += 1

    _flush_plain_buffer(plain_chunks, out_parts)
    masked_ready = "".join(out_parts)
    return DocxParagraphPlan(
        raw_text=_paragraph_plain_text(p_el),
        masked_ready_text=masked_ready,
        default_rpr=default_rpr,
        span_xml_map=span_xml_map,
        has_rich_xml=has_rich_xml,
    )


def apply_rewritten_to_paragraph(
    p_el: ET.Element,
    plan: DocxParagraphPlan,
    rewritten_text: str,
) -> None:
    """Rebuild `<w:p>` children preserving `<w:pPr>` and all original sub/sup/oMath XML."""
    ppr = p_el.find("./w:pPr", NS)
    ppr_copy = copy.deepcopy(ppr) if ppr is not None else None

    for child in list(p_el):
        p_el.remove(child)
    if ppr_copy is not None:
        p_el.append(ppr_copy)

    if not plan.span_xml_map:
        p_el.append(_make_text_run(rewritten_text, plan.default_rpr))
        return

    keys = sorted(plan.span_xml_map.keys(), key=len, reverse=True)
    split_re = re.compile("(" + "|".join(re.escape(k) for k in keys) + ")")
    for part in split_re.split(rewritten_text):
        if not part:
            continue
        if part in plan.span_xml_map:
            for node in plan.span_xml_map[part]:
                p_el.append(copy.deepcopy(node))
        else:
            p_el.append(_make_text_run(part, plan.default_rpr))


def _classify_docx_tag(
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


def _table_to_markdown(tbl_el: ET.Element) -> str:
    rows: list[list[str]] = []
    for tr in tbl_el.findall("./w:tr", NS):
        cells: list[str] = []
        for tc in tr.findall("./w:tc", NS):
            cell_lines = [
                "".join(p.itertext()).strip() for p in tc.findall("./w:p", NS)
            ]
            cell_txt = "<br>".join(line for line in cell_lines if line)
            cell_txt = cell_txt.replace("|", "\\|")
            cells.append(cell_txt)
        if cells:
            rows.append(cells)
    if not rows:
        return ""
    if len(rows) == 1 and len(rows[0]) == 1:
        return f"> {rows[0][0]}"
    max_cols = max(len(r) for r in rows)
    norm_rows = [r + [""] * (max_cols - len(r)) for r in rows]
    lines = ["| " + " | ".join(norm_rows[0]) + " |"]
    lines.append("| " + " | ".join(["---"] * max_cols) + " |")
    for row in norm_rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def document_xml_to_markdown(
    root: ET.Element,
    profile_cfg: ProfileConfig,
    *,
    rewritten_override: dict[int, str] | None = None,
) -> str:
    """Render an OOXML `<w:document>` body to clean Markdown for inspection/diffing."""
    compiled_headings = [
        re.compile(p) for p in profile_cfg.cleaning.plain_heading_patterns
    ]
    body = root.find("w:body", NS)
    if body is None:
        return ""

    blocks: list[str] = []
    fig_counter = 0

    for idx, el in enumerate(body):
        if el.tag == _TBL_TAG:
            tbl_md = _table_to_markdown(el)
            if tbl_md:
                blocks.append(tbl_md)
            continue
        if el.tag != _P_TAG:
            continue

        if rewritten_override and idx in rewritten_override:
            blocks.append(rewritten_override[idx])
            continue

        if el.find(".//w:drawing", NS) is not None or el.find(".//w:pict", NS) is not None:
            fig_counter += 1
            blocks.append(f"![embedded-figure-{fig_counter}](docx-figure-{fig_counter})")
            continue

        if el.find(".//m:oMathPara", NS) is not None:
            eq_txt = _extract_omath_text(el)
            if eq_txt:
                blocks.append(f"$$\n{eq_txt}\n$$")
            continue

        plan = extract_paragraph_plan(el)
        stripped = plan.masked_ready_text.strip()
        if not stripped:
            continue

        heading = _infer_heading_level(stripped, el, compiled_headings)
        if heading is not None:
            lvl, title = heading
            blocks.append(f"{'#' * max(1, min(6, lvl))} {title}")
            continue

        blocks.append(stripped)

    return "\n\n".join(blocks).rstrip() + "\n"


def docx_to_markdown(docx_path: Path, profile_cfg: ProfileConfig) -> str:
    """Convert any `.docx` file directly to Markdown."""
    with zipfile.ZipFile(docx_path, "r") as zin:
        raw_xml = zin.read("word/document.xml").decode("utf-8")
    root = ET.fromstring(raw_xml)
    return document_xml_to_markdown(root, profile_cfg)


async def rewrite_docx_document(
    input_docx: Path,
    output_docx: Path | None,
    rewriter: DocumentRewriter,
    profile_cfg: ProfileConfig,
    *,
    progress_callback: Callable[[int, int, str, int, bool], None] | None = None,
) -> tuple[RenderStats, str]:
    """Rewrite prose paragraphs in a `.docx` while leaving tables/drawings/equations untouched."""
    from src.factory.rewriter_cli import RenderStats

    with zipfile.ZipFile(input_docx, "r") as zin:
        original_xml_bytes = zin.read("word/document.xml")
        other_entries = [
            (info, zin.read(info.filename))
            for info in zin.infolist()
            if info.filename != "word/document.xml"
        ]

    original_xml = original_xml_bytes.decode("utf-8")
    root = ET.fromstring(original_xml)
    body = root.find("w:body", NS)
    if body is None:
        raise ValueError(f"Invalid .docx missing <w:body>: {input_docx}")

    compiled_headings = [
        re.compile(p) for p in profile_cfg.cleaning.plain_heading_patterns
    ]
    compiled_passthrough = [
        re.compile(p) for p in profile_cfg.cleaning.passthrough_line_patterns
    ]

    heading_stack: list[tuple[int, str]] = []
    targets: list[tuple[int, ET.Element, DocxParagraphPlan, str, bool]] = []
    pending_context_reset = True

    for idx, el in enumerate(body):
        if el.tag != _P_TAG:
            continue
        raw_txt = _paragraph_plain_text(el)
        stripped = raw_txt.strip()
        if _is_passthrough_paragraph(el, stripped, compiled_passthrough):
            continue
        heading = _infer_heading_level(stripped, el, compiled_headings)
        if heading is not None:
            level, title = heading
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            pending_context_reset = True
            continue

        plan = extract_paragraph_plan(el)
        tag = _classify_docx_tag(heading_stack, plan.masked_ready_text, profile_cfg)
        targets.append((idx, el, plan, tag, pending_context_reset))
        pending_context_reset = False

    stats = RenderStats()
    sliding_chars = profile_cfg.inference.sliding_context_chars
    prev_rewritten_tail = ""
    total = len(targets)

    for seq_idx, (_, p_el, plan, tag, reset_ctx) in enumerate(targets, start=1):
        if reset_ctx:
            prev_rewritten_tail = ""
        stats.total_prose_blocks += 1
        rewritten, retries, fell_back, rec = await rewriter.rewrite_paragraph_detailed(
            plan.masked_ready_text,
            tag,
            prev_rewritten_tail,
            block_index=seq_idx,
        )
        stats.guard_retries += retries
        stats.records.append(rec)
        if fell_back:
            stats.fallback_blocks += 1
            if rewritten.strip() != plan.masked_ready_text.strip():
                apply_rewritten_to_paragraph(p_el, plan, rewritten)
        else:
            stats.rewritten_blocks += 1
            if rewritten.strip() != plan.masked_ready_text.strip():
                apply_rewritten_to_paragraph(p_el, plan, rewritten)

        if sliding_chars > 0:
            prev_rewritten_tail = rewritten[-sliding_chars:]
        else:
            prev_rewritten_tail = ""

        if progress_callback is not None:
            progress_callback(seq_idx, total, tag, retries, fell_back)

    stats.integrity_metrics = {
        "w:tbl": len(root.findall(".//w:tbl", NS)),
        "w:drawing": len(root.findall(".//w:drawing", NS)),
        "m:oMathPara": len(root.findall(".//m:oMathPara", NS)),
        "blanks": len(re.findall(r"_{2,}", "".join(root.itertext()))),
    }

    if output_docx is not None:
        output_docx.parent.mkdir(parents=True, exist_ok=True)
        new_xml_bytes = _serialize_document_xml(root, original_xml)
        with zipfile.ZipFile(output_docx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for info, data in other_entries:
                zout.writestr(info, data)
            zout.writestr("word/document.xml", new_xml_bytes)

    markdown_preview = document_xml_to_markdown(root, profile_cfg)
    return stats, markdown_preview


def copy_docx_unchanged(src_docx: Path, dst_docx: Path) -> None:
    """Copy a `.docx` preserving bytes and metadata."""
    dst_docx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_docx, dst_docx)


def extract_docx_blocks(
    input_docx: Path,
    profile_cfg: ProfileConfig,
) -> dict[str, Any]:
    """Extract editable prose blocks and slop diagnostics from `.docx` for offline/Agent editing."""
    scorer = SlopScorer.from_profile(profile_cfg)
    guard = MaskGuard.from_profile(profile_cfg)
    with zipfile.ZipFile(input_docx, "r") as zin:
        raw_xml = zin.read("word/document.xml").decode("utf-8")
    root = ET.fromstring(raw_xml)
    body = root.find("w:body", NS)
    if body is None:
        raise ValueError(f"Invalid .docx missing <w:body>: {input_docx}")

    compiled_headings = [
        re.compile(p) for p in profile_cfg.cleaning.plain_heading_patterns
    ]
    compiled_passthrough = [
        re.compile(p) for p in profile_cfg.cleaning.passthrough_line_patterns
    ]
    heading_stack: list[tuple[int, str]] = []
    blocks_out: list[dict[str, Any]] = []
    seq = 0

    for idx, el in enumerate(body):
        if el.tag != _P_TAG:
            continue
        raw_txt = _paragraph_plain_text(el)
        stripped = raw_txt.strip()
        if _is_passthrough_paragraph(el, stripped, compiled_passthrough):
            continue
        heading = _infer_heading_level(stripped, el, compiled_headings)
        if heading is not None:
            level, title = heading
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            continue

        seq += 1
        plan = extract_paragraph_plan(el)
        tag = _classify_docx_tag(heading_stack, plan.masked_ready_text, profile_cfg)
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
                "block_id": f"p{idx}_b{seq:03d}",
                "xml_index": idx,
                "tag": tag,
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
        "input_file": str(input_docx),
        "format": ".docx",
        "integrity_metrics": {
            "w:tbl": len(root.findall(".//w:tbl", NS)),
            "w:drawing": len(root.findall(".//w:drawing", NS)),
            "m:oMathPara": len(root.findall(".//m:oMathPara", NS)),
            "blanks": len(re.findall(r"_{2,}", "".join(root.itertext()))),
        },
        "total_blocks": len(blocks_out),
        "blocks": blocks_out,
    }


def apply_docx_rewrites(
    input_docx: Path,
    output_docx: Path,
    rewrites_by_id: dict[str, str],
    profile_cfg: ProfileConfig,
    *,
    guard: MaskGuard | None = None,
    slop_scorer: SlopScorer | None = None,
) -> RenderStats:
    """Validate and apply pre-rewritten blocks losslessly back into `.docx` with MaskGuard."""
    from src.factory.rewriter_cli import RenderStats

    active_guard = guard or MaskGuard.from_profile(profile_cfg)
    scorer = slop_scorer or SlopScorer.from_profile(profile_cfg)
    typo_cfg = profile_cfg.typography
    qg = profile_cfg.quality_guard

    with zipfile.ZipFile(input_docx, "r") as zin:
        original_xml_bytes = zin.read("word/document.xml")
        other_entries = [
            (info, zin.read(info.filename))
            for info in zin.infolist()
            if info.filename != "word/document.xml"
        ]

    original_xml = original_xml_bytes.decode("utf-8")
    root = ET.fromstring(original_xml)
    body = root.find("w:body", NS)
    if body is None:
        raise ValueError(f"Invalid .docx missing <w:body>: {input_docx}")

    compiled_headings = [
        re.compile(p) for p in profile_cfg.cleaning.plain_heading_patterns
    ]
    compiled_passthrough = [
        re.compile(p) for p in profile_cfg.cleaning.passthrough_line_patterns
    ]
    heading_stack: list[tuple[int, str]] = []
    stats = RenderStats()
    seq = 0

    for idx, el in enumerate(body):
        if el.tag != _P_TAG:
            continue
        raw_txt = _paragraph_plain_text(el)
        stripped = raw_txt.strip()
        if _is_passthrough_paragraph(el, stripped, compiled_passthrough):
            continue
        heading = _infer_heading_level(stripped, el, compiled_headings)
        if heading is not None:
            level, title = heading
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            continue

        seq += 1
        block_id = f"p{idx}_b{seq:03d}"
        plan = extract_paragraph_plan(el)
        tag = _classify_docx_tag(heading_stack, plan.masked_ready_text, profile_cfg)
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
        raw_cand = rewrites_by_id.get(block_id, norm_src)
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
                errs.append(f"Missing inline DOCX XML span token: {req_span}")

        if errs:
            stats.fallback_blocks += 1
            if norm_src.strip() != plan.masked_ready_text.strip():
                apply_rewritten_to_paragraph(el, plan, norm_src)
            stats.records.append(
                BlockDiffRecord(
                    block_index=seq,
                    tag=tag,
                    original=norm_src,
                    rewritten=norm_src,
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
                apply_rewritten_to_paragraph(el, plan, cand)
            stats.records.append(
                BlockDiffRecord(
                    block_index=seq,
                    tag=tag,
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

    stats.integrity_metrics = {
        "w:tbl": len(root.findall(".//w:tbl", NS)),
        "w:drawing": len(root.findall(".//w:drawing", NS)),
        "m:oMathPara": len(root.findall(".//m:oMathPara", NS)),
        "blanks": len(re.findall(r"_{2,}", "".join(root.itertext()))),
    }

    output_docx.parent.mkdir(parents=True, exist_ok=True)
    new_xml_bytes = _serialize_document_xml(root, original_xml)
    with zipfile.ZipFile(output_docx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info, data in other_entries:
            zout.writestr(info, data)
        zout.writestr("word/document.xml", new_xml_bytes)
    return stats
