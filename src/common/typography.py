"""Bidirectional GB/T CJK typography normalization and fluency/list quality guards."""

from __future__ import annotations

import hashlib
import random
import re
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from src.common.mask_guard import MaskGuard

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# Shield rules applied in priority order before punctuation conversion.
_URL_OR_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)|https?://[^\s<>()]+")
_RAW_DOLLAR_DISPLAY_RE = re.compile(
    r"\$\$(?:(?!\n\s*\n)[\s\S])+?\$\$|\\\[(?:(?!\n\s*\n)[\s\S])+?\\\]"
)
_RAW_DOLLAR_INLINE_RE = re.compile(
    r"\\\([\s\S]+?\\\)|(?<!\\)(?<!\$)\$(?!\$)(?:\\.|[^$\\\n])+?(?<!\\)\$(?!\$)"
)
_RAW_LATEX_MATH_ENV_NAMES = (
    "equation",
    "equation*",
    "align",
    "align*",
    "aligned",
    "aligned*",
    "gather",
    "gather*",
    "multline",
    "multline*",
    "eqnarray",
    "eqnarray*",
    "math",
    "displaymath",
    "cases",
    "bmatrix",
    "pmatrix",
    "vmatrix",
    "Bmatrix",
    "Vmatrix",
    "matrix",
    "smallmatrix",
    "array",
    "split",
    "flalign",
    "flalign*",
    "alignat",
    "alignat*",
    "subequations",
)
_RAW_LATEX_BEGIN_RE = re.compile(
    r"\\begin\{(" + "|".join(re.escape(n) for n in _RAW_LATEX_MATH_ENV_NAMES) + r")\}"
)
_RAW_LATEX_LR_DELIM_RE = re.compile(
    r"\\(?:left|right|(?:[Bb]ig){1,2}[lr]?)\s*(?:\\?[\[\](){}|.]|\\langle|\\rangle|\\lfloor|\\rfloor|\\lceil|\\rceil)"
)
_LATEX_TEXT_CMD_RE = re.compile(
    r"\\(?:text|mbox|textbf|textit|textrm)\{(?:[^{}]|\{[^{}]*\})*\}"
)
_LATEX_FULLWIDTH_OP_TRANS = str.maketrans(
    {
        "（": "(",
        "）": ")",
        "，": ",",
        "；": ";",
        "：": ":",
        "＝": "=",
        "＋": "+",
        "－": "-",
        "／": "/",
    }
)
_RAW_TOKEN_OR_BLANK_RE = re.compile(r"⟪[A-Z0-9_]+_\d+⟫|_{2,}")
_LIST_PREFIX_SPACED_RE = re.compile(r"(?m)^([ \t]*\d+(?:\.\d+)*\.)[ \t]+")
_LIST_PREFIX_COMPACT_RE = re.compile(r"(?m)^([ \t]*\d+(?:\.\d+)*\.)(?=[\u4e00-\u9fffA-Za-z])")
_ELLIPSIS_RE = re.compile(r"\.{3,}")
_DECIMAL_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)+(?![\d.])")
_RATIO_OR_TIME_RE = re.compile(
    r"(?<![A-Za-z0-9_])\d{1,2}:\d{2}(?::\d{2})?(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_])\d+\s*:\s*\d+(?![A-Za-z0-9_])"
)
_ABBREV_RE = re.compile(
    r"(?<![A-Za-z])(?:Fig|Eq|Tab|Ref|No|Dr|Prof|Co|Ltd|vs|e\.g|i\.e|et\s+al)\.",
    re.IGNORECASE,
)
_MATH_FUNC_PARENS_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])(?:sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|sinh|cosh|tanh|ln|log|lg|exp|max|min|arg|det|dim|tr|lim|sgn|abs|df/d)"
    r"|(?<![A-Za-z0-9_])[A-Za-zΔδνωπθφψΩμσρλ](?:_\{[A-Za-z0-9Δδνωπθφ,+\-]+\}|_[A-Za-z0-9Δδνωπθφ]+|[0-9]{0,2}|[+-]))"
    r"\((?:[^()\u4e00-\u9fff\n]|\([^()\u4e00-\u9fff\n]*\)){1,40}\)"
)
_ENGLISH_INNER_PUNCT_RE = re.compile(r"(?<=[A-Za-z])[,;:](?=[ \t]+[A-Za-z])")
_HYPHEN_MODEL_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(?:\d{3,}-\d+[A-Za-z][A-Za-z0-9]*|[A-Za-z][A-Za-z0-9]*-[A-Za-z0-9-]+)"
    r"(?![A-Za-z0-9_])"
)

# Unit spacing patterns
_UNIT_SPACE_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"([+-]?\d+(?:\.\d+)?(?:\s*[~～]\s*[+-]?\d+(?:\.\d+)?)?)"
    r"\s*"
    r"(dBm|dBc|dB|GHz|MHz|kHz|Hz/V|Hz|ms|μs|us|ns|min|km|cm2|cm|mm|μm|um|nm|"
    r"kg/m3|kg|mg|mV|kV|mA|μA|uA|mW|kW|MΩ|kΩ|Ω|μF|nF|pF|mH|μH|GPa|MPa|kPa|Pa|"
    r"bar|kN|N·m|Nm|kJ|°C|℃|rad/s|m/s2|m/s|mm/s|rpm|fps|Gbps|Mbps|kbps|bps|"
    r"TB|GB|MB|KB|mol/L|mol|mM|VAC|VDC|m2|m3|[VsAWFHNJmK])"
    r"(?![A-Za-z0-9_])"
)
_TIGHT_SYMBOL_UNIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(%|‰|°)(?![CFK])")

_CJK_LATIN_RE = re.compile(r"([\u4e00-\u9fff])([A-Za-z0-9])")
_LATIN_CJK_RE = re.compile(r"([A-Za-z0-9%‰°])([\u4e00-\u9fff])")

_HALFWIDTH_PUNCT_MAP = {
    ",": "，",
    ";": "；",
    ":": "：",
    "?": "？",
    "!": "！",
}
_FULLWIDTH_TO_HALFWIDTH = str.maketrans(
    {
        "，": ",",
        "。": ".",
        "；": ";",
        "：": ":",
        "？": "?",
        "！": "!",
        "（": "(",
        "）": ")",
    }
)


def _find_top_level_math_env_spans(text: str) -> list[tuple[int, int]]:
    """Locate balanced top-level bare LaTeX math environments using nesting depth."""
    spans: list[tuple[int, int]] = []
    idx = 0
    n = len(text)
    while idx < n:
        match = _RAW_LATEX_BEGIN_RE.search(text, idx)
        if match is None:
            break
        env_name = match.group(1)
        begin_pat = re.compile(rf"\\begin\{{{re.escape(env_name)}\}}")
        end_pat = re.compile(rf"\\end\{{{re.escape(env_name)}\}}")
        depth = 1
        cursor = match.end()
        end_pos: int | None = None
        while cursor < n and depth > 0:
            next_b = begin_pat.search(text, cursor)
            next_e = end_pat.search(text, cursor)
            if next_e is None:
                break
            if next_b is not None and next_b.start() < next_e.start():
                depth += 1
                cursor = next_b.end()
            else:
                depth -= 1
                cursor = next_e.end()
                if depth == 0:
                    end_pos = next_e.end()
        if end_pos is not None:
            spans.append((match.start(), end_pos))
            idx = end_pos
        else:
            idx = match.end()
    return spans


def _repair_math_span(span_text: str) -> str:
    """Repair fullwidth punctuation inside math delimiters while sparing \\text{...} prose."""
    saved: dict[str, str] = {}

    def _keep_text(m: re.Match[str]) -> str:
        key = f"\uE002T{len(saved)}\uE003"
        saved[key] = m.group(0)
        return key

    work = _LATEX_TEXT_CMD_RE.sub(_keep_text, span_text)
    work = work.translate(_LATEX_FULLWIDTH_OP_TRANS)
    for k, v in saved.items():
        work = work.replace(k, v)
    return work


def repair_latex_fullwidth_pollution(text: str) -> str:
    """Repair polluted LaTeX delimiters (e.g., \\left（) and fullwidth math punctuation."""
    if not text or ("\\" not in text and "$" not in text):
        return text

    work = re.sub(
        r"(\\(?:left|right|(?:[Bb]ig){1,2}[lr]?))\s*（",
        r"\1(",
        text,
    )
    work = re.sub(
        r"(\\(?:left|right|(?:[Bb]ig){1,2}[lr]?))\s*）",
        r"\1)",
        work,
    )
    work = re.sub(
        r"(\\(?:left|right|(?:[Bb]ig){1,2}[lr]?))\s*［",
        r"\1[",
        work,
    )
    work = re.sub(
        r"(\\(?:left|right|(?:[Bb]ig){1,2}[lr]?))\s*］",
        r"\1]",
        work,
    )

    # Clean math environments outside \text{...}.
    env_spans = _find_top_level_math_env_spans(work)
    if env_spans:
        parts: list[str] = []
        last = 0
        for s, e in env_spans:
            parts.append(work[last:s])
            parts.append(_repair_math_span(work[s:e]))
            last = e
        parts.append(work[last:])
        work = "".join(parts)

    for pat in (_RAW_DOLLAR_DISPLAY_RE, _RAW_DOLLAR_INLINE_RE):
        work = pat.sub(lambda m: _repair_math_span(m.group(0)), work)
    return work


def normalize_cjk_typography(
    text: str,
    *,
    guard: MaskGuard | None = None,
    latin_spacing: Literal["spaced", "compact"] = "spaced",
) -> str:
    """Apply consistent GB/T fullwidth punctuation and unit spacing to CJK prose."""
    if not text:
        return text

    working = repair_latex_fullwidth_pollution(text)
    if not _CJK_RE.search(working):
        return working

    protected_sentinels: dict[str, str] = {}
    exempt_sentinels: dict[str, str] = {}
    counter = 0

    def _shield(store: dict[str, str], value: str) -> str:
        nonlocal counter
        key = f"\uE000S{counter}\uE001"
        counter += 1
        store[key] = value
        return key

    # 1. Shield protected MaskGuard spans + bare LaTeX math envs + math/tokens/blanks/URLs.
    if guard is not None:
        ctx = guard.mask(working)
        working = ctx.masked_text
        for tok, raw in ctx.mapping.items():
            key = _shield(protected_sentinels, raw)
            working = working.replace(tok, key)

    env_spans = _find_top_level_math_env_spans(working)
    if env_spans:
        rebuilt: list[str] = []
        last = 0
        for s, e in env_spans:
            rebuilt.append(working[last:s])
            rebuilt.append(_shield(protected_sentinels, working[s:e]))
            last = e
        rebuilt.append(working[last:])
        working = "".join(rebuilt)

    for pat in (
        _URL_OR_IMAGE_RE,
        _RAW_DOLLAR_DISPLAY_RE,
        _RAW_DOLLAR_INLINE_RE,
        _RAW_LATEX_LR_DELIM_RE,
        _RAW_TOKEN_OR_BLANK_RE,
    ):
        working = pat.sub(lambda m: _shield(protected_sentinels, m.group(0)), working)

    # 1.5 Repair model-emitted fullwidth `。` inside decimals/lists, fullwidth math operators,
    #     and model-emitted fullwidth parentheses on math functions / single-letter symbols.
    working = re.sub(r"(?<=\d)。(?=\d)", ".", working)
    working = re.sub(r"(?m)^([ \t]*\d+(?:\.\d+)*)。[ \t]*", r"\1. ", working)
    working = re.sub(
        r"(?<=[A-Za-z0-9ΔδνωπθφΩμσρλ)\]\s])([＝＋－／])(?=[A-Za-z0-9ΔδνωπθφΩμσρλ(\[\s])",
        lambda m: {"＝": "=", "＋": "+", "－": "-", "／": "/"}[m.group(1)],
        working,
    )
    working = re.sub(
        r"((?<![A-Za-z0-9_])(?:sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|sinh|cosh|tanh|ln|log|lg|exp|max|min|arg|det|dim|tr|lim|sgn|abs|df/d)"
        r"|(?<![A-Za-z0-9_])[A-Za-zΔδνωπθφψΩμσρλ](?:_\{[A-Za-z0-9Δδνωπθφ,+\-]+\}|_[A-Za-z0-9Δδνωπθφ]+|[0-9]{0,2}))"
        r"（([^（）()\u4e00-\u9fff\n]{1,32})）",
        r"\1(\2)",
        working,
    )

    # 2. Temporarily shield legitimate halfwidth dots/colons/math-function parentheses
    #    during punctuation conversion, then restore before unit/CJK-Latin spacing.
    working = _LIST_PREFIX_SPACED_RE.sub(
        lambda m: _shield(exempt_sentinels, f"{m.group(1)} "), working
    )
    working = _LIST_PREFIX_COMPACT_RE.sub(
        lambda m: _shield(exempt_sentinels, f"{m.group(1)} "), working
    )
    for pat in (
        _ELLIPSIS_RE,
        _ABBREV_RE,
        _DECIMAL_RE,
        _RATIO_OR_TIME_RE,
        _MATH_FUNC_PARENS_RE,
        _ENGLISH_INNER_PUNCT_RE,
    ):
        working = pat.sub(lambda m: _shield(exempt_sentinels, m.group(0)), working)

    # 3. Convert CJK-context halfwidth punctuation into fullwidth equivalents.
    working = re.sub(
        r"[,;:?!]", lambda m: _HALFWIDTH_PUNCT_MAP[m.group(0)], working
    )
    working = working.replace("(", "（").replace(")", "）")

    # Convert sentence-ending or CJK-adjacent halfwidth periods to fullwidth `。`.
    working = re.sub(
        r"(?<=[\u4e00-\u9fff0-9A-Za-z）\]”\"'⟫\uE001])\.(?=\s*(?:$|[\n\r\u4e00-\u9fff\uE000A-Z（【「“\d]))",
        "。",
        working,
    )
    working = re.sub(r"(?<=[\u4e00-\u9fff])\.(?!\.)", "。", working)

    # Restore Phase-2 punctuation exemptions so decimals/math-funcs take unit & CJK spacing cleanly.
    for key in reversed(list(exempt_sentinels.keys())):
        working = working.replace(key, exempt_sentinels[key])

    # 4. Enforce single ASCII space before physical units & compact `%`/`‰`/`°`,
    #    while sparing hyphenated part/model codes (e.g., `1157-8W`, `LM317-ADJ`).
    unit_exempt: dict[str, str] = {}
    working = _HYPHEN_MODEL_CODE_RE.sub(
        lambda m: _shield(unit_exempt, m.group(0)), working
    )
    working = _UNIT_SPACE_RE.sub(
        lambda m: f"{re.sub(r'\\s+', '', m.group(1))} {m.group(2)}", working
    )
    working = _TIGHT_SYMBOL_UNIT_RE.sub(r"\1\2", working)
    for key in reversed(list(unit_exempt.keys())):
        working = working.replace(key, unit_exempt[key])

    # 5. Normalize CJK <-> Latin/digit boundary spacing (while MaskGuard spans stay shielded).
    if latin_spacing == "spaced":
        working = _CJK_LATIN_RE.sub(r"\1 \2", working)
        working = _LATIN_CJK_RE.sub(r"\1 \2", working)
    else:
        working = _CJK_LATIN_RE.sub(r"\1\2", working)
        working = _LATIN_CJK_RE.sub(r"\1\2", working)

    # 6. Strip stray horizontal spaces immediately touching fullwidth punctuation.
    working = re.sub(r"[ \t]+([，。；：？！、）】》」”])", r"\1", working)
    working = re.sub(r"([，。；：？！、（【《「“])[ \t]+", r"\1", working)

    # Restore Phase-1 protected sentinels in reverse order.
    for key in reversed(list(protected_sentinels.keys())):
        working = working.replace(key, protected_sentinels[key])

    # Re-tighten spaces adjoining fullwidth punctuation after sentinel restoration.
    working = re.sub(r"[ \t]+([，。；：？！、）】》」”])", r"\1", working)
    working = re.sub(r"([，。；：？！、（【《「“])[ \t]+", r"\1", working)
    working = re.sub(r"[ \t]{2,}", " ", working)
    return working.strip()


def check_trailing_colon_preserved(source_text: str, candidate_text: str) -> bool:
    """Verify formula/list lead-in sentences keep their trailing colon."""
    src_tail = source_text.rstrip()
    if src_tail.endswith(("：", ":")):
        return candidate_text.rstrip().endswith(("：", ":"))
    return True


def check_fluency_quality(
    source_text: str,
    candidate_text: str,
    *,
    max_unpunctuated_cjk: int = 38,
    forbidden_patterns: list[str] | None = None,
) -> list[str]:
    """Detect run-on unpunctuated CJK walls and pathological grammar artifacts."""
    errors: list[str] = []
    # Strip masked/math tokens before counting contiguous Chinese characters.
    plain_cand = re.sub(r"⟪[A-Z0-9_]+_\d+⟫|\$[^$\n]+\$", "", candidate_text)
    plain_src = re.sub(r"⟪[A-Z0-9_]+_\d+⟫|\$[^$\n]+\$", "", source_text)

    if max_unpunctuated_cjk > 0:
        wall_re = re.compile(rf"[\u4e00-\u9fff]{{{max_unpunctuated_cjk + 1},}}")
        cand_walls = wall_re.findall(plain_cand)
        src_walls = set(wall_re.findall(plain_src))
        new_walls = [w for w in cand_walls if w not in src_walls]
        if new_walls:
            errors.append(
                f"Unpunctuated CJK run-on wall > {max_unpunctuated_cjk} chars: '{new_walls[0][:24]}...'"
            )

    for pat_str in forbidden_patterns or []:
        pat = re.compile(pat_str)
        cand_hits = pat.findall(plain_cand)
        src_hits = pat.findall(plain_src)
        if len(cand_hits) > len(src_hits):
            errors.append(f"Pathological grammar artifact matched: '{cand_hits[-1]}'")

    src_end = source_text.rstrip()
    cand_end = candidate_text.rstrip()
    if (
        src_end
        and src_end[-1] in "。！？；：.!?;:"
        and (not cand_end or re.search(r"[\u4e00-\u9fffA-Za-z0-9]$", cand_end) is not None)
    ):
        errors.append(
            f"Incomplete truncated sentence missing terminal punctuation: '...{cand_end[-10:]}'"
        )

    return errors


_LIST_ITEM_START_RE = re.compile(r"^\s*(\d+(?:\.\d+)*\.|[（(]\d+[）)]|[①-⑩])\s*")

_LEAK_SUBSTRINGS = (
    "上一次输出未通过校验",
    "上一次重试未通过",
    "Dimensional/sig-fig",
    "inline_equations",
    "dimensional_quantities",
    "figure_table_refs",
    "Protected span mismatch",
    "Missing mask tokens",
    "Extra/duplicated/malformed mask tokens",
    "Unpunctuated CJK run-on wall",
    "Pathological grammar artifact",
    "Concept substitution between confusion terms",
    "短列表条目精炼改写模式",
    "短列表项轻度词汇润色模式",
    "通俗工科降维要求",
    "[待改写正文]",
    "[上文语境参考",
    "请去除以下草稿中的",
    "将以下工科/学术文本改写为严谨",
    "校验修正要求",
)
_LEAK_MISSING_RE = re.compile(r"(?<![A-Za-z0-9_])missing(?![A-Za-z0-9_])")


def detect_prompt_or_error_leak(text: str) -> list[str]:
    """Detect retry-diagnostic or prompt-header leakage inside candidate text."""
    hits: list[str] = []
    for phrase in _LEAK_SUBSTRINGS:
        if phrase in text:
            hits.append(phrase)
    if _LEAK_MISSING_RE.search(text):
        hits.append("missing")
    return hits


def check_semantic_preposition_reversal(
    source_text: str, candidate_text: str
) -> list[str]:
    """Catch accidental object/instrument preposition flips such as '把 X' -> '用 X'."""
    errors: list[str] = []
    # 1. Exact noun-head flip check (`把<noun>` -> `用<noun>` without `将<noun>`).
    for m in re.finditer(r"把([\u4e00-\u9fffA-Za-z0-9]{1,4})", source_text):
        obj = m.group(1)
        if (
            f"把{obj}" not in candidate_text
            and f"将{obj}" not in candidate_text
            and f"用{obj}" in candidate_text
            and f"用{obj}" not in source_text
        ):
            errors.append(
                f"Semantic preposition reversal detected: '把{obj}' -> '用{obj}'"
            )

    for m in re.finditer(
        r"(?<![采利使作适通实常选])用([\u4e00-\u9fffA-Za-z0-9]{1,4})", source_text
    ):
        obj = m.group(1)
        if (
            f"用{obj}" not in candidate_text
            and f"使用{obj}" not in candidate_text
            and f"采用{obj}" not in candidate_text
            and f"利用{obj}" not in candidate_text
            and f"把{obj}" in candidate_text
            and f"把{obj}" not in source_text
        ):
            errors.append(
                f"Semantic preposition reversal detected: '用{obj}' -> '把{obj}'"
            )

    # 2. Aggregate fallback check when phrasing was slightly reworded (`把` -> `用` without `将`).
    if not errors:
        src_ba = len(re.findall(r"把(?=[\u4e00-\u9fffA-Za-z0-9])", source_text))
        cand_ba = len(re.findall(r"把(?=[\u4e00-\u9fffA-Za-z0-9])", candidate_text))
        src_jiang = len(re.findall(r"将(?=[\u4e00-\u9fffA-Za-z0-9])", source_text))
        cand_jiang = len(re.findall(r"将(?=[\u4e00-\u9fffA-Za-z0-9])", candidate_text))
        src_yong = len(
            re.findall(
                r"(?<![采利使作适通实常选])用(?=[\u4e00-\u9fffA-Za-z0-9])",
                source_text,
            )
        )
        cand_yong = len(
            re.findall(
                r"(?<![采利使作适通实常选])用(?=[\u4e00-\u9fffA-Za-z0-9])",
                candidate_text,
            )
        )
        if (
            cand_ba < src_ba
            and cand_yong > src_yong
            and (cand_jiang - src_jiang) < (src_ba - cand_ba)
        ):
            errors.append(
                "Semantic preposition reversal detected: patient marker '把' flipped to '用'"
            )
    return errors


_CIRCLED_NUM_MAP = {ch: idx for idx, ch in enumerate("①②③④⑤⑥⑦⑧⑨⑩", start=1)}
_ORDERED_PREFIX_DOT_RE = re.compile(r"^([ \t]*\d+\s*[.．。][ \t]*)")
_ORDERED_PREFIX_PAREN_BOTH_RE = re.compile(r"^([ \t]*[（(]\s*(\d+)\s*[）)][ \t]*)")
_ORDERED_PREFIX_RPAREN_RE = re.compile(r"^([ \t]*(\d+)\s*[)）][ \t]*)")
_ORDERED_PREFIX_PAUSE_RE = re.compile(r"^([ \t]*(\d+)\s*、[ \t]*)")
_ORDERED_PREFIX_CIRCLED_RE = re.compile(r"^([ \t]*([①-⑩])[ \t]*)")


def _parse_ordered_line_prefix(line: str) -> tuple[int, str, str] | None:
    """Parse `(ordinal_int, canonical_or_raw_prefix, body)` from an ordered list line."""
    m = _ORDERED_PREFIX_DOT_RE.match(line)
    if m:
        raw = m.group(1)
        num_m = re.search(r"\d+", raw)
        if num_m:
            indent = re.match(r"^[ \t]*", raw).group(0)  # type: ignore[union-attr]
            num = int(num_m.group(0))
            return num, f"{indent}{num}. ", line[m.end() :]
    m = _ORDERED_PREFIX_PAREN_BOTH_RE.match(line)
    if m:
        return int(m.group(2)), m.group(1), line[m.end() :]
    m = _ORDERED_PREFIX_RPAREN_RE.match(line)
    if m:
        return int(m.group(2)), m.group(1), line[m.end() :]
    m = _ORDERED_PREFIX_PAUSE_RE.match(line)
    if m:
        return int(m.group(2)), m.group(1), line[m.end() :]
    m = _ORDERED_PREFIX_CIRCLED_RE.match(line)
    if m:
        return _CIRCLED_NUM_MAP[m.group(2)], m.group(1), line[m.end() :]
    return None


def align_list_item_prefixes(source_text: str, candidate_text: str) -> str:
    """Restore source ordered-list marker format when model outputs equivalent markers like （1） or 1)."""
    if not source_text.strip() or not candidate_text.strip():
        return candidate_text

    src_nonempty = [ln for ln in source_text.splitlines() if ln.strip()]
    cand_nonempty = [ln for ln in candidate_text.splitlines() if ln.strip()]

    if len(src_nonempty) == 1 and len(cand_nonempty) == 1:
        sp = _parse_ordered_line_prefix(src_nonempty[0])
        cp = _parse_ordered_line_prefix(cand_nonempty[0])
        if sp is not None and cp is not None and sp[0] == cp[0]:
            body = cp[2].lstrip()
            src_tail = src_nonempty[0].rstrip()
            body_tail = body.rstrip()
            if src_tail.endswith(("；", ";")) and body_tail.endswith(("。", ".")):
                body = body_tail[:-1] + "；"
            return f"{sp[1]}{body}"
        return candidate_text

    if len(src_nonempty) >= 2 and len(src_nonempty) == len(cand_nonempty):
        src_parsed = [_parse_ordered_line_prefix(ln) for ln in src_nonempty]
        cand_parsed = [_parse_ordered_line_prefix(ln) for ln in cand_nonempty]
        if all(p is not None for p in src_parsed) and all(
            p is not None for p in cand_parsed
        ):
            if all(
                sp[0] == cp[0]  # type: ignore[index]
                for sp, cp in zip(src_parsed, cand_parsed)
            ):
                rebuilt = [
                    f"{sp[1]}{cp[2].lstrip()}"  # type: ignore[index]
                    for sp, cp in zip(src_parsed, cand_parsed)
                ]
                joiner = "\n\n" if "\n\n" in source_text else "\n"
                return joiner.join(rebuilt)
    return candidate_text


def is_short_list_item(text: str, max_chars: int = 70) -> bool:
    """Identify short single-sentence numbered list items (e.g., lab objectives)."""
    stripped = text.strip()
    if not stripped or len(stripped) > max_chars or "\n" in stripped:
        return False
    if not _LIST_ITEM_START_RE.match(stripped):
        return False
    # Exclude multi-sentence paragraphs
    sentence_ends = len(re.findall(r"[。！？]", stripped))
    return sentence_ends <= 1


def check_list_item_invariants(
    source_text: str,
    candidate_text: str,
    protected_conjunctions: list[str] | None = None,
) -> list[str]:
    """Lock list numbering prefix and trailing semicolon/period while allowing slogan excision."""
    del protected_conjunctions  # Intentionally relaxed in v3 so hollow slogans can be excised cleanly.
    errors: list[str] = []
    src_match = _LIST_ITEM_START_RE.match(source_text.strip())
    cand_match = _LIST_ITEM_START_RE.match(candidate_text.strip())
    if src_match is not None:
        if cand_match is None:
            errors.append(
                f"Short list item dropped leading prefix '{src_match.group(1)}'"
            )
        else:
            src_prefix = src_match.group(1).replace("(", "（").replace(")", "）")
            cand_prefix = cand_match.group(1).replace("(", "（").replace(")", "）")
            if src_prefix != cand_prefix:
                errors.append(
                    f"Short list item altered leading prefix '{src_prefix}' -> '{cand_prefix}'"
                )

    src_tail = source_text.rstrip()
    cand_tail = candidate_text.rstrip()
    if src_tail.endswith(("；", ";")) and not cand_tail.endswith(("；", ";")):
        errors.append("Short list item dropped trailing semicolon '；'")
    if src_tail.endswith("。") and not cand_tail.endswith(("。", ".")):
        errors.append("Short list item dropped trailing period '。'")
    return errors


def corrupt_typography_and_syntax(
    text: str,
    guard: MaskGuard | None = None,
    *,
    seed: int = 0,
) -> str:
    """Synthesize typography/punctuation/grammar corruption negatives for preference training."""
    rng = random.Random(
        seed or int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
    )
    working = text
    sentinels: dict[str, str] = {}
    if guard is not None:
        ctx = guard.mask(working)
        working = ctx.masked_text
        for tok, raw in ctx.mapping.items():
            key = f"\uE000M{len(sentinels)}\uE001"
            sentinels[key] = raw
            working = working.replace(tok, key)

    # 1. Smash GB fullwidth punctuation to ASCII halfwidth
    working = working.translate(_FULLWIDTH_TO_HALFWIDTH)
    # 2. Tighten physical unit spaces (e.g., `50 Hz` -> `50Hz`)
    working = re.sub(
        r"(\d+(?:\.\d+)?)\s+(Hz|MHz|kHz|ms|V|A|W|Ω|mm|cm|m/s)\b",
        r"\1\2",
        working,
    )
    # 3. Inject v2-observed math-function fullwidth paren (`u(f)` -> `u（f）`) or `的/地` typo
    working = re.sub(r"\bu\(([A-Za-z0-9Δδν]+)\)", r"u（\1）", working)
    working = re.sub(r"(简单|快速|明显|直接)地(?=[\u4e00-\u9fff])", r"\1的", working)
    working = working.replace("整个有效", "整有效").replace("整个过程", "整过程")
    # 4. Drop ~50% of internal commas to create unpunctuated walls
    comma_parts = working.split(",")
    if len(comma_parts) > 2:
        rebuilt = [comma_parts[0]]
        for idx, part in enumerate(comma_parts[1:], start=1):
            if idx % 2 == 1 or rng.random() < 0.5:
                rebuilt[-1] = rebuilt[-1] + part.lstrip()
            else:
                rebuilt.append(", " + part.lstrip())
        working = "".join(rebuilt)
    # 5. Inject pathological `的` or drop trailing colon
    working = re.sub(r"(有限|一致|明显|显著)(?=[,.;:])", r"\1的", working)
    if working.rstrip().endswith(":"):
        working = working.rstrip()[:-1]

    for key, raw in sentinels.items():
        working = working.replace(key, raw)
    return working
