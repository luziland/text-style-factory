"""Lightweight offline AI-slop & colloquialism scorer using char n-gram TF-IDF + LR."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

import joblib
from rich.console import Console
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.common.config import (
    DEFAULT_PROJECT_ROOT,
    DeJargonConfig,
    EsotericTermRule,
    ProfileConfig,
    load_profile_config,
)
from src.common.schema import StyleTransferSample

_TRANSLATIONESE_PATTERNS = (
    re.compile(r"被[^，。；\n]{1,16}所"),
    re.compile(r"进行了[^，。；\n]{1,16}的"),
    re.compile(r"起到了[^，。；\n]{1,14}的作用"),
    re.compile(r"扮演着[^，。；\n]{1,14}角色"),
    re.compile(r"在[^，。；\n]{1,16}的情况下"),
)
_PASSIVE_PUNCT_RE = re.compile(r"[\u4e00-\u9fff]{39,}")


class SlopScorer:
    """Millisecond offline scorer estimating AI cliché + colloquialism probability in [0, 1]."""

    def __init__(
        self,
        pipeline: Pipeline | None = None,
        *,
        cliche_lexicon: list[str] | None = None,
        colloquial_lexicon: list[str] | None = None,
        explicit_slop_patterns: list[str] | None = None,
        de_jargon_cfg: DeJargonConfig | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.cliche_lexicon = [w for w in (cliche_lexicon or []) if w]
        self.colloquial_lexicon = [w for w in (colloquial_lexicon or []) if w]
        self.explicit_slop_patterns = [p for p in (explicit_slop_patterns or []) if p]
        self.de_jargon_cfg = de_jargon_cfg or DeJargonConfig()
        self._compiled_explicit_res: list[tuple[str, re.Pattern[str]]] = []
        seen_pats: set[str] = set()
        for pat in self.explicit_slop_patterns:
            if pat in seen_pats:
                continue
            seen_pats.add(pat)
            try:
                self._compiled_explicit_res.append((pat, re.compile(pat)))
            except re.error:
                self._compiled_explicit_res.append((pat, re.compile(re.escape(pat))))
        for term in [*self.cliche_lexicon, *self.colloquial_lexicon]:
            if term and term not in seen_pats:
                seen_pats.add(term)
                self._compiled_explicit_res.append((term, re.compile(re.escape(term))))

        self._sorted_corp_jargon = sorted(
            {w for w in self.de_jargon_cfg.corporate_and_grant_jargon if w},
            key=len,
            reverse=True,
        )
        self._sorted_esoteric_rules: list[EsotericTermRule] = sorted(
            [r for r in self.de_jargon_cfg.overkill_esoteric_terms if r.term],
            key=lambda r: len(r.term),
            reverse=True,
        )
        self._compiled_shell_res: list[tuple[str, re.Pattern[str]]] = []
        for pat in self.de_jargon_cfg.abstract_shell_patterns:
            if not pat:
                continue
            try:
                self._compiled_shell_res.append((pat, re.compile(pat)))
            except re.error:
                self._compiled_shell_res.append((pat, re.compile(re.escape(pat))))

    @staticmethod
    def _gather_explicit_patterns(profile_cfg: ProfileConfig) -> list[str]:
        patterns: list[str] = []
        for pat_list in profile_cfg.synthesis.slop_pattern_categories.values():
            patterns.extend(p for p in pat_list if p)
        patterns.extend(w for w in profile_cfg.colloquial_blacklist if w)
        return list(dict.fromkeys(patterns))

    @classmethod
    def from_profile(
        cls,
        profile_cfg: ProfileConfig,
        model_path: Path | None = None,
    ) -> SlopScorer:
        """Load trained `.joblib` model if present, else use calibrated lexicon heuristic."""
        candidate_path = model_path or (
            DEFAULT_PROJECT_ROOT
            / "outputs"
            / "models"
            / f"{profile_cfg.profile}_slop_scorer.joblib"
        )
        explicit_pats = cls._gather_explicit_patterns(profile_cfg)
        if candidate_path.exists():
            return cls.load(
                candidate_path,
                cliche_lexicon=profile_cfg.ai_cliche_blacklist,
                colloquial_lexicon=profile_cfg.colloquial_blacklist,
                explicit_slop_patterns=explicit_pats,
                de_jargon_cfg=profile_cfg.de_jargon,
            )
        return cls(
            pipeline=None,
            cliche_lexicon=profile_cfg.ai_cliche_blacklist,
            colloquial_lexicon=profile_cfg.colloquial_blacklist,
            explicit_slop_patterns=explicit_pats,
            de_jargon_cfg=profile_cfg.de_jargon,
        )

    def detect_jargon_and_esoteric(
        self, text: str
    ) -> tuple[float, list[str], list[tuple[str, str]]]:
        """Detect corporate/grant buzzwords, non-exempt esoteric terms, and shell-noun stacks."""
        if not text.strip():
            return 0.0, [], []

        occupied: list[tuple[int, int]] = []
        penalty = 0.0
        matched_terms: list[str] = []
        matched_hints: list[tuple[str, str]] = []

        def _claim_first(term: str) -> bool:
            start = text.find(term)
            while start != -1:
                end = start + len(term)
                if not any(s <= start and end <= e for s, e in occupied):
                    occupied.append((start, end))
                    return True
                start = text.find(term, start + 1)
            return False

        # Scan longer candidates first across corporate jargon + esoteric terms so e.g.
        # `耦合机制` or `鲁棒性` claims its span before any shorter sub-term.
        combined_candidates: list[tuple[int, str, float, str, list[str]]] = []
        for word in self._sorted_corp_jargon:
            combined_candidates.append(
                (len(word), word, self.de_jargon_cfg.corporate_penalty, "", [])
            )
        for rule in self._sorted_esoteric_rules:
            combined_candidates.append(
                (
                    len(rule.term),
                    rule.term,
                    rule.penalty,
                    rule.plain_hint,
                    rule.exempt_context_keywords,
                )
            )
        combined_candidates.sort(key=lambda item: item[0], reverse=True)

        seen_terms: set[str] = set()
        for _, term, pen, hint, exempt_kws in combined_candidates:
            if term in seen_terms:
                continue
            if exempt_kws and any(kw and kw in text for kw in exempt_kws):
                continue
            if _claim_first(term):
                seen_terms.add(term)
                penalty += pen
                matched_terms.append(term)
                matched_hints.append((term, hint))

        for _, pat in self._compiled_shell_res:
            for m in pat.finditer(text):
                snippet = m.group(0)
                if snippet and snippet not in seen_terms:
                    seen_terms.add(snippet)
                    penalty += self.de_jargon_cfg.shell_pattern_penalty
                    matched_terms.append(snippet)
                    matched_hints.append((snippet, "改为主语+具体器件/直接动作，删去空壳名词"))

        return round(penalty, 4), matched_terms, matched_hints

    def count_explicit_slop(self, text: str) -> tuple[int, list[str]]:
        """Count explicit high-confidence AI slop skeletons and colloquialisms in text."""
        if not text.strip():
            return 0, []
        matched: list[str] = []
        for label, compiled in self._compiled_explicit_res:
            if compiled.search(text):
                matched.append(label)
        return len(matched), matched

    def heuristic_score(self, text: str) -> float:
        """Deterministic rule-based slop/colloquial score in [0.0, 1.0]."""
        if not text.strip():
            return 0.0
        norm_len = max(1.0, len(text) / 120.0)
        jargon_pen, jargon_terms, _ = self.detect_jargon_and_esoteric(text)
        jargon_set = set(jargon_terms)
        cliche_hits = sum(text.count(w) for w in self.cliche_lexicon if w not in jargon_set)
        colloq_hits = sum(text.count(w) for w in self.colloquial_lexicon if w not in jargon_set)
        trans_hits = sum(len(p.findall(text)) for p in _TRANSLATIONESE_PATTERNS)
        runon_hits = len(_PASSIVE_PUNCT_RE.findall(text))

        weighted = (
            cliche_hits * 0.22
            + colloq_hits * 0.34
            + trans_hits * 0.18
            + runon_hits * 0.25
            + jargon_pen
        )
        # Saturate smoothly in [0, 1]
        raw = weighted / (0.6 + 0.4 * norm_len)
        return float(min(1.0, max(0.0, raw)))

    def rank_score(self, text: str) -> float:
        """Unclamped ranking score combining model probability, heuristic, slop, and de-jargon penalties."""
        heur = self.heuristic_score(text)
        if self.pipeline is None:
            base = heur
        else:
            prob = float(self.pipeline.predict_proba([text])[0][1])
            base = 0.65 * prob + 0.35 * heur
        _, exp_matched = self.count_explicit_slop(text)
        jargon_pen, jargon_terms, _ = self.detect_jargon_and_esoteric(text)
        jargon_set = set(jargon_terms)
        non_overlapping_exp_hits = sum(1 for lbl in exp_matched if lbl not in jargon_set)
        return float(max(0.0, base + 0.25 * non_overlapping_exp_hits + jargon_pen))

    def score(self, text: str) -> float:
        """Score text slop/colloquiality in [0.0, 1.0] (lower is cleaner prose)."""
        return float(min(1.0, max(0.0, self.rank_score(text))))

    def save(self, output_path: Path) -> Path:
        if self.pipeline is None:
            raise ValueError("Cannot save SlopScorer without a trained sklearn pipeline.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pipeline": self.pipeline,
            "cliche_lexicon": self.cliche_lexicon,
            "colloquial_lexicon": self.colloquial_lexicon,
            "explicit_slop_patterns": self.explicit_slop_patterns,
        }
        joblib.dump(payload, output_path, compress=3)
        return output_path

    @classmethod
    def load(
        cls,
        model_path: Path,
        *,
        cliche_lexicon: list[str] | None = None,
        colloquial_lexicon: list[str] | None = None,
        explicit_slop_patterns: list[str] | None = None,
        de_jargon_cfg: DeJargonConfig | None = None,
    ) -> SlopScorer:
        payload = joblib.load(model_path)
        return cls(
            pipeline=payload["pipeline"],
            cliche_lexicon=cliche_lexicon or payload.get("cliche_lexicon", []),
            colloquial_lexicon=colloquial_lexicon or payload.get("colloquial_lexicon", []),
            explicit_slop_patterns=explicit_slop_patterns
            or payload.get("explicit_slop_patterns", []),
            de_jargon_cfg=de_jargon_cfg,
        )

    @classmethod
    def train_from_samples(
        cls,
        samples: Iterable[StyleTransferSample],
        *,
        output_path: Path | None = None,
        cliche_lexicon: list[str] | None = None,
        colloquial_lexicon: list[str] | None = None,
        explicit_slop_patterns: list[str] | None = None,
    ) -> tuple[SlopScorer, dict[str, float]]:
        """Train binary classifier distinguishing sloppy input/rejected (1) from clean chosen (0)."""
        texts: list[str] = []
        labels: list[int] = []
        for s in samples:
            if s.chosen.strip():
                texts.append(s.chosen.strip())
                labels.append(0)
            if s.input.strip() and s.input.strip() != s.chosen.strip():
                texts.append(s.input.strip())
                labels.append(1)
            if s.rejected.strip() and s.rejected.strip() != s.chosen.strip():
                texts.append(s.rejected.strip())
                labels.append(1)

        if len(set(labels)) < 2 or len(texts) < 4:
            raise ValueError(
                f"Need both positive and negative samples to train SlopScorer (got n={len(texts)})."
            )

        def _make_pipeline() -> Pipeline:
            return Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            analyzer="char_wb",
                            ngram_range=(1, 3),
                            min_df=1,
                            max_features=30000,
                            sublinear_tf=True,
                        ),
                    ),
                    (
                        "clf",
                        LogisticRegression(
                            C=2.0,
                            max_iter=500,
                            class_weight="balanced",
                            random_state=42,
                        ),
                    ),
                ]
            )

        val_auc = 0.0
        val_acc = 0.0
        if len(texts) >= 20:
            from sklearn.metrics import roc_auc_score
            from sklearn.model_selection import train_test_split

            x_tr, x_val, y_tr, y_val = train_test_split(
                texts,
                labels,
                test_size=0.2,
                random_state=42,
                stratify=labels,
            )
            val_pipe = _make_pipeline()
            val_pipe.fit(x_tr, y_tr)
            val_probs = val_pipe.predict_proba(x_val)[:, 1]
            val_auc = float(roc_auc_score(y_val, val_probs))
            val_acc = float(val_pipe.score(x_val, y_val))

        pipeline = _make_pipeline()
        pipeline.fit(texts, labels)
        acc = float(pipeline.score(texts, labels))
        scorer = cls(
            pipeline=pipeline,
            cliche_lexicon=cliche_lexicon,
            colloquial_lexicon=colloquial_lexicon,
            explicit_slop_patterns=explicit_slop_patterns,
        )
        metrics: dict[str, float] = {
            "num_examples": float(len(texts)),
            "train_accuracy": acc,
            "val_accuracy": val_acc,
            "val_roc_auc": val_auc,
        }
        if output_path is not None:
            scorer.save(output_path)
            metrics["model_bytes"] = float(output_path.stat().st_size)
        return scorer, metrics

    @classmethod
    def train_from_jsonl(
        cls,
        dataset_path: Path,
        output_path: Path,
        *,
        profile_cfg: ProfileConfig | None = None,
    ) -> tuple[SlopScorer, dict[str, float]]:
        """Load StyleTransferSample JSONL and fit + persist a SlopScorer."""
        samples = [
            StyleTransferSample.model_validate(json.loads(line))
            for line in dataset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls.train_from_samples(
            samples,
            output_path=output_path,
            cliche_lexicon=profile_cfg.ai_cliche_blacklist if profile_cfg else None,
            colloquial_lexicon=profile_cfg.colloquial_blacklist if profile_cfg else None,
            explicit_slop_patterns=(
                cls._gather_explicit_patterns(profile_cfg) if profile_cfg else None
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or run the lightweight offline SlopScorer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train SlopScorer from processed dataset JSONL.")
    p_train.add_argument("--profile", type=str, required=True)
    p_train.add_argument("--dataset", type=Path, required=True)
    p_train.add_argument("--output", type=Path, default=None)
    p_train.add_argument(
        "--configs-dir",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "configs",
    )

    p_score = sub.add_parser("score", help="Score a single text snippet.")
    p_score.add_argument("--profile", type=str, required=True)
    p_score.add_argument("--text", type=str, required=True)
    p_score.add_argument("--model", type=Path, default=None)
    p_score.add_argument(
        "--configs-dir",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "configs",
    )

    args = parser.parse_args()
    console = Console()
    cfg = load_profile_config(args.profile, configs_dir=args.configs_dir)

    if args.cmd == "train":
        out = args.output or (
            DEFAULT_PROJECT_ROOT / "outputs" / "models" / f"{args.profile}_slop_scorer.joblib"
        )
        _, metrics = SlopScorer.train_from_jsonl(args.dataset, out, profile_cfg=cfg)
        console.print(
            f"[bold green]Trained SlopScorer[/bold green] -> {out} | "
            f"examples={int(metrics['num_examples'])}, train_acc={metrics['train_accuracy']:.3f}, "
            f"val_acc={metrics['val_accuracy']:.3f}, val_auc={metrics['val_roc_auc']:.4f}, "
            f"size={metrics['model_bytes'] / 1024:.1f} KB"
        )
    else:
        scorer = SlopScorer.from_profile(cfg, model_path=args.model)
        val = scorer.score(args.text)
        console.print(f"slop_score={val:.4f}")


if __name__ == "__main__":
    main()
