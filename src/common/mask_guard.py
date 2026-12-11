"""Rule-driven span masking, restoration, and 100% invariant hard validator."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from src.common.config import InvariantRuleSpec, MaskRuleSpec, ProfileConfig
from src.common.schema import GuardReport
from src.common.typography import detect_prompt_or_error_leak

TOKEN_LEFT = "⟪"
TOKEN_RIGHT = "⟫"
TOKEN_PATTERN = re.compile(r"⟪([A-Z0-9_]+)_(\d+)⟫")
LOOSE_TOKEN_PATTERN = re.compile(r"⟪[^⟫\n]*⟫?")
BEGIN_ENV_PATTERN = re.compile(r"\\begin\{([a-zA-Z0-9_*]+)\}")


@dataclass(frozen=True)
class _Segment:
    masked: bool
    category: str
    text: str


@dataclass
class MaskContext:
    """Holds masked text and bidirectional metadata for deterministic restoration."""

    source_text: str
    masked_text: str
    mapping: dict[str, str] = field(default_factory=dict)
    categories: dict[str, str] = field(default_factory=dict)


def _find_latex_env_spans(text: str, env_names: set[str]) -> list[tuple[int, int]]:
    """Find outermost balanced `\\begin{env}...\\end{env}` spans for target env names."""
    if not env_names:
        return []

    spans: list[tuple[int, int]] = []
    pos = 0
    text_len = len(text)

    while pos < text_len:
        match = BEGIN_ENV_PATTERN.search(text, pos)
        if not match:
            break
        env_name = match.group(1)
        if env_name not in env_names:
            pos = match.end()
            continue

        # Track nesting depth only for the matched outer environment name so inner
        # sub-environments (e.g. bmatrix inside equation) stay encapsulated.
        depth = 1
        scan_pos = match.end()
        pair_pattern = re.compile(
            rf"\\(begin|end)\{{{re.escape(env_name)}\}}"
        )
        end_pos: int | None = None
        for tag_match in pair_pattern.finditer(text, scan_pos):
            if tag_match.group(1) == "begin":
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    end_pos = tag_match.end()
                    break

        if end_pos is not None:
            spans.append((match.start(), end_pos))
            pos = end_pos
        else:
            pos = match.end()

    return spans


def _merge_non_overlapping(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort spans by start asc, length desc and drop any overlapping sub-spans."""
    ordered = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    selected: list[tuple[int, int]] = []
    cursor = 0
    for start, end in ordered:
        if end <= start or start < cursor:
            continue
        selected.append((start, end))
        cursor = end
    return selected


class MaskGuard:
    """Declarative masker and invariant checker driven purely by YAML rules."""

    def __init__(
        self,
        mask_rules: list[MaskRuleSpec],
        invariant_rules: list[InvariantRuleSpec] | None = None,
        terminology_confusion_groups: list[list[str]] | None = None,
    ) -> None:
        self.mask_rules = mask_rules
        self.invariant_rules = invariant_rules or []
        self.terminology_confusion_groups = [
            [term for term in grp if term]
            for grp in (terminology_confusion_groups or [])
            if len([term for term in grp if term]) >= 2
        ]
        self._compiled_mask_regexes: dict[str, list[re.Pattern[str]]] = {
            rule.name: [re.compile(pat) for pat in rule.patterns]
            for rule in self.mask_rules
            if rule.kind == "regex"
        }
        self._compiled_invariants: list[
            tuple[InvariantRuleSpec, list[re.Pattern[str]]]
        ] = [
            (rule, [re.compile(pat) for pat in rule.patterns])
            for rule in self.invariant_rules
        ]

    @classmethod
    def from_profile(cls, profile_cfg: ProfileConfig) -> MaskGuard:
        """Instantiate MaskGuard from any ProfileConfig."""
        return cls(
            mask_rules=profile_cfg.mask_rules,
            invariant_rules=profile_cfg.invariant_rules,
            terminology_confusion_groups=profile_cfg.terminology_confusion_groups,
        )

    def _apply_rule_to_segment(
        self, seg: _Segment, rule: MaskRuleSpec
    ) -> list[_Segment]:
        if seg.masked or not seg.text:
            return [seg]

        raw_spans: list[tuple[int, int]] = []
        if rule.kind == "latex_env":
            raw_spans.extend(_find_latex_env_spans(seg.text, set(rule.env_names)))
        else:
            for pattern in self._compiled_mask_regexes.get(rule.name, []):
                for m in pattern.finditer(seg.text):
                    raw_spans.append((m.start(), m.end()))

        spans = _merge_non_overlapping(raw_spans)
        if not spans:
            return [seg]

        out: list[_Segment] = []
        cursor = 0
        for start, end in spans:
            if start > cursor:
                out.append(_Segment(masked=False, category="", text=seg.text[cursor:start]))
            out.append(
                _Segment(masked=True, category=rule.category, text=seg.text[start:end])
            )
            cursor = end
        if cursor < len(seg.text):
            out.append(_Segment(masked=False, category="", text=seg.text[cursor:]))
        return out

    def mask(self, text: str) -> MaskContext:
        """Replace protected spans with immutable sequential tokens."""
        segments = [_Segment(masked=False, category="", text=text)]
        for rule in self.mask_rules:
            next_segments: list[_Segment] = []
            for seg in segments:
                next_segments.extend(self._apply_rule_to_segment(seg, rule))
            segments = next_segments

        cat_counters: dict[str, int] = {}
        mapping: dict[str, str] = {}
        categories: dict[str, str] = {}
        parts: list[str] = []

        for seg in segments:
            if not seg.masked:
                parts.append(seg.text)
                continue
            idx = cat_counters.get(seg.category, 0)
            cat_counters[seg.category] = idx + 1
            token = f"{TOKEN_LEFT}{seg.category}_{idx}{TOKEN_RIGHT}"
            mapping[token] = seg.text
            categories[token] = seg.category
            parts.append(token)

        return MaskContext(
            source_text=text,
            masked_text="".join(parts),
            mapping=mapping,
            categories=categories,
        )

    @staticmethod
    def unmask(masked_text: str, ctx: MaskContext) -> str:
        """Restore masked tokens back to their exact original spans."""
        if not ctx.mapping:
            return masked_text

        def _replace(match: re.Match[str]) -> str:
            token = match.group(0)
            return ctx.mapping.get(token, token)

        return TOKEN_PATTERN.sub(_replace, masked_text)

    @staticmethod
    def _extract_token_counts(text: str) -> tuple[Counter[str], list[str]]:
        """Extract well-formed tokens and detect any malformed bracket remnants."""
        well_formed: Counter[str] = Counter()
        malformed: list[str] = []
        for match in LOOSE_TOKEN_PATTERN.finditer(text):
            raw = match.group(0)
            if TOKEN_PATTERN.fullmatch(raw):
                well_formed[raw] += 1
            else:
                malformed.append(raw)
        return well_formed, malformed

    def verify_masked_output(
        self, masked_candidate: str, ctx: MaskContext
    ) -> GuardReport:
        """Verify that every original mask token survives intact in masked_candidate."""
        cand_counts, malformed = self._extract_token_counts(masked_candidate)
        expected_tokens = set(ctx.mapping.keys())

        missing_tokens: list[str] = []
        extra_tokens: list[str] = []
        errors: list[str] = []

        for tok in sorted(expected_tokens):
            count = cand_counts.get(tok, 0)
            if count == 0:
                missing_tokens.append(tok)
            elif count > 1:
                extra_tokens.append(f"{tok} (count={count})")

        for tok, count in sorted(cand_counts.items()):
            if tok not in expected_tokens:
                extra_tokens.append(f"{tok} (unknown, count={count})")

        for bad in malformed:
            extra_tokens.append(f"{bad} (malformed)")

        if missing_tokens:
            errors.append(f"Missing mask tokens: {missing_tokens}")
        if extra_tokens:
            errors.append(f"Extra/duplicated/malformed mask tokens: {extra_tokens}")

        return GuardReport(
            passed=not errors,
            errors=errors,
            missing_tokens=missing_tokens,
            extra_tokens=extra_tokens,
        )

    def _extract_invariant_quantities(self, unmasked_prose: str) -> Counter[str]:
        """Extract exact significant-figure + unit quantities from unmasked prose."""
        counts: Counter[str] = Counter()
        for rule, patterns in self._compiled_invariants:
            for pattern in patterns:
                for match in pattern.finditer(unmasked_prose):
                    val = match.group(0)
                    if rule.normalize_whitespace:
                        val = re.sub(r"\s+", "", val)
                    counts[f"{rule.name}:{val}"] += 1
        return counts

    def _check_terminology_confusions(
        self, src_prose: str, cand_prose: str
    ) -> list[str]:
        """Detect cross-concept swaps inside protected terminology confusion groups."""
        mismatches: list[str] = []
        for group in self.terminology_confusion_groups:
            src_counts = {term: src_prose.count(term) for term in group}
            cand_counts = {term: cand_prose.count(term) for term in group}
            dropped = [t for t in group if cand_counts[t] < src_counts[t]]
            gained = [t for t in group if cand_counts[t] > src_counts[t]]
            if dropped and gained:
                mismatches.append(
                    f"Concept substitution between confusion terms: {dropped} -> {gained}"
                )
        return mismatches

    @staticmethod
    def _strip_tokens(masked_text: str) -> str:
        """Replace mask tokens with space so adjacent prose tokens never merge."""
        return TOKEN_PATTERN.sub(" ", masked_text)

    @staticmethod
    def _counter_diff(
        expected: Counter[str], actual: Counter[str]
    ) -> dict[str, list[str]]:
        missing = list((expected - actual).elements())
        extra = list((actual - expected).elements())
        if not missing and not extra:
            return {}
        return {"missing": missing, "extra": extra}

    def verify_pair(
        self,
        source_text: str,
        candidate_text: str,
        ctx: MaskContext | None = None,
        masked_candidate: str | None = None,
    ) -> GuardReport:
        """Enforce 100% invariance across protected spans and dimensional numbers."""
        errors: list[str] = []
        missing_tokens: list[str] = []
        extra_tokens: list[str] = []

        if ctx is not None and masked_candidate is not None:
            tok_report = self.verify_masked_output(masked_candidate, ctx)
            errors.extend(tok_report.errors)
            missing_tokens.extend(tok_report.missing_tokens)
            extra_tokens.extend(tok_report.extra_tokens)

        src_ctx = ctx if (ctx is not None and ctx.source_text == source_text) else self.mask(source_text)
        cand_ctx = self.mask(candidate_text)

        src_spans = Counter(
            (src_ctx.categories[tok], raw) for tok, raw in src_ctx.mapping.items()
        )
        cand_spans = Counter(
            (cand_ctx.categories[tok], raw) for tok, raw in cand_ctx.mapping.items()
        )

        span_mismatches: dict[str, object] = {}
        if src_spans != cand_spans:
            missing_spans = [f"[{cat}] {raw}" for cat, raw in (src_spans - cand_spans).elements()]
            extra_spans = [f"[{cat}] {raw}" for cat, raw in (cand_spans - src_spans).elements()]
            span_mismatches = {"missing": missing_spans, "extra": extra_spans}
            errors.append(
                f"Protected span mismatch (missing={len(missing_spans)}, extra={len(extra_spans)})"
            )

        src_plain = self._strip_tokens(src_ctx.masked_text)
        cand_plain = self._strip_tokens(cand_ctx.masked_text)

        src_nums = self._extract_invariant_quantities(src_plain)
        cand_nums = self._extract_invariant_quantities(cand_plain)
        numeric_mismatches = self._counter_diff(src_nums, cand_nums)
        if numeric_mismatches:
            errors.append(
                f"Dimensional/sig-fig mismatch: {numeric_mismatches}"
            )

        terminology_mismatches = self._check_terminology_confusions(
            src_plain, cand_plain
        )
        if terminology_mismatches:
            errors.extend(terminology_mismatches)

        leak_hits = detect_prompt_or_error_leak(candidate_text)
        if leak_hits:
            errors.append(f"Prompt/diagnostic error leak rejected: {leak_hits}")

        return GuardReport(
            passed=not errors,
            errors=errors,
            missing_tokens=missing_tokens,
            extra_tokens=extra_tokens,
            span_mismatches=span_mismatches,
            numeric_mismatches=numeric_mismatches,
            terminology_mismatches=terminology_mismatches,
        )
