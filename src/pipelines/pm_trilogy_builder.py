"""Project Moon trilogy anonymization, synchronous lexicon scrubbing, and 50/50 dual-mode synthesizer."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from src.common.config import (
    DEFAULT_PROJECT_ROOT,
    LLMConfig,
    ProfileConfig,
    load_env_config,
    load_profile_config,
    load_yaml,
)
from src.common.llm_client import (
    AsyncLLMClient,
    CompletionClient,
    JSONLCheckpointer,
    LLMConnectionBlockedError,
    OllamaCLIClient,
    SynthesisStats,
    compute_unmasked_char_overlap,
)
from src.common.mask_guard import MaskGuard
from src.common.schema import InterimChunk, StyleTransferSample
from src.pipelines.base import BasePipelineBuilder, register_pipeline
from src.pipelines.pm_extractors import (
    TAG_ARCHIVE,
    TAG_ENSEMBLE,
    TAG_NARRATIVE,
    RawSceneChunk,
    extract_pm_file,
    has_broken_sentence_ending,
    normalize_script_typography,
    normalize_stage_script_format,
)

class TrilogyCorpusIncompleteError(RuntimeError):
    """Raised when required trilogy source games/sections are missing."""


_V3_INTERLEAVED_CYCLE = [
    "ruina_book",
    "ruina_scenario",
    "lobotomy_story",
    "limbus_personality",
    "ruina_book",
    "limbus_main_story",
    "lobotomy_archive",
    "ruina_scenario",
    "limbus_personality",
    "ruina_book",
    "lobotomy_story",
    "limbus_main_story",
    "ruina_scenario",
    "ruina_book",
    "lobotomy_archive",
    "limbus_personality",
    "ruina_book",
    "limbus_main_story",
    "lobotomy_story",
    "ruina_scenario",
]

# 20-item 65% draft_to_scene / 35% beat_to_scene synthesis schedule
_V3_BEAT_MODE_SLOTS = {1, 4, 7, 10, 13, 16, 19}


def select_v3_synthesis_mode(index: int) -> str:
    """Return 'beat_to_scene' (35%) or 'draft_to_scene' (65%) deterministically."""
    return "beat_to_scene" if (index % 20) in _V3_BEAT_MODE_SLOTS else "draft_to_scene"


def format_v3_training_input(
    *,
    voiceprint_card: str,
    body: str,
    mode: str,
    prev_context: str = "",
) -> str:
    """Build 1:1 Stage-2 isomorphic XML-wrapped training input."""
    blocks: list[str] = []
    if prev_context.strip():
        blocks.append(
            f"<readonly_previous_scene>\n{prev_context.strip()}\n</readonly_previous_scene>"
        )
    blocks.append(f"<character_cards>\n{voiceprint_card.strip()}\n</character_cards>")
    body_tag = "scene_beats" if mode == "beat_to_scene" else "draft_to_polish"
    blocks.append(f"<{body_tag}>\n{body.strip()}\n</{body_tag}>")
    return "\n\n".join(blocks).strip()

_ROLE_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_ROLE_TOKEN_RE = re.compile(r"\[角色[A-Z]\]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_GENERIC_SPEAKER_PREFIX_ONLY = {
    "他", "她", "它", "我", "你", "您", "人", "员工", "市民", "研究员", "路人",
    "声音", "广播", "旁白", "众人", "士兵", "警卫", "男子", "女子", "男人", "女人",
    "孩子", "老人", "医生", "护士", "学生", "同事", "职员", "保安", "兔子", "队长",
    "助手", "主管", "经理", "部长", "老板", "先生", "小姐", "女士", "未知", "???", "？？？",
}


@dataclass
class VoiceprintSlot:
    """Reusable persona and prose rhythm slot mapped from PM voiceprints YAML."""

    slot_name: str
    slot_id: str
    style_anchor: str
    default_micro_persona: str
    sentence_rhythm: str
    representative_characters: list[str] = field(default_factory=list)


class VoiceprintRegistry:
    """Loads configs/pm_voiceprints.yaml and maps characters to 8 canonical slots."""

    def __init__(self, yaml_path: Path) -> None:
        data = load_yaml(yaml_path)
        self.fallback_rotation: list[str] = [
            str(s) for s in data.get("fallback_rotation", []) if str(s).strip()
        ]
        narrator_cfg = data.get("default_narrator", {}) or {}
        self.default_narrator_slot: str = str(
            narrator_cfg.get("slot", "压抑受难纪实")
        )
        self.default_narrator_persona: str = str(
            narrator_cfg.get(
                "micro_persona",
                "现场见证视角，保持冷静生理感知与克制白描",
            )
        )
        self.slots: dict[str, VoiceprintSlot] = {}
        self.char_to_slot: dict[str, str] = {}

        raw_slots = data.get("slots", {}) or {}
        for slot_name, spec in raw_slots.items():
            if not isinstance(spec, dict):
                continue
            reps = [str(c).strip() for c in spec.get("representative_characters", []) if str(c).strip()]
            slot = VoiceprintSlot(
                slot_name=str(slot_name),
                slot_id=str(spec.get("id", slot_name)),
                style_anchor=str(spec.get("style_anchor", "")),
                default_micro_persona=str(spec.get("default_micro_persona", "")),
                sentence_rhythm=str(spec.get("sentence_rhythm", "")),
                representative_characters=reps,
            )
            self.slots[str(slot_name)] = slot
            for rep in reps:
                self.char_to_slot[rep.lower()] = str(slot_name)

        if not self.fallback_rotation:
            self.fallback_rotation = list(self.slots.keys()) or ["极简汇报"]

    def resolve_slot(self, speaker_name: str) -> VoiceprintSlot:
        """Resolve speaker to a canonical slot or deterministic hash fallback."""
        key = speaker_name.strip().lower()
        slot_name = self.char_to_slot.get(key)
        if slot_name is None:
            for rep_lower, mapped in self.char_to_slot.items():
                if rep_lower and (rep_lower == key or (len(rep_lower) >= 2 and rep_lower in key)):
                    slot_name = mapped
                    break
        if slot_name is None:
            digest = int.from_bytes(
                hashlib.sha256(speaker_name.encode("utf-8")).digest()[:4], "big"
            )
            slot_name = self.fallback_rotation[digest % len(self.fallback_rotation)]
        return self.slots[slot_name]

    def anonymize_chunk(
        self, raw_chunk: RawSceneChunk
    ) -> tuple[str, dict[str, str], dict[str, str], str]:
        """Map speakers -> [角色A..Z], replace names, and build [出场人设与声纹卡]."""
        ordered_speakers = list(dict.fromkeys(s.strip() for s in raw_chunk.speakers if s.strip()))
        speaker_map: dict[str, str] = {}
        role_voiceprints: dict[str, str] = {}
        card_lines = ["[出场人设与声纹卡]"]

        for idx, spk in enumerate(ordered_speakers):
            suffix = _ROLE_LABELS[idx] if idx < len(_ROLE_LABELS) else f"_{idx + 1}"
            alias = f"[角色{suffix}]"
            speaker_map[spk] = alias
            slot = self.resolve_slot(spk)
            role_voiceprints[alias] = slot.slot_name
            card_lines.append(
                f"- {alias}｜声纹：{slot.slot_name}（{slot.style_anchor}）｜微人设：{slot.default_micro_persona}"
            )

        if not ordered_speakers:
            narr_slot = self.slots.get(self.default_narrator_slot)
            anchor = f"（{narr_slot.style_anchor}）" if narr_slot else ""
            role_voiceprints["[叙述视角]"] = self.default_narrator_slot
            card_lines.append(
                f"- [叙述视角]｜声纹：{self.default_narrator_slot}{anchor}｜微人设：{self.default_narrator_persona}"
            )

        anonymized_text = self.apply_speaker_map(raw_chunk.text, speaker_map)
        return anonymized_text, speaker_map, role_voiceprints, "\n".join(card_lines)

    @staticmethod
    def apply_speaker_map(text: str, speaker_map: dict[str, str]) -> str:
        """Replace concrete speaker names with [角色X] longest-name-first."""
        if not speaker_map:
            return text
        out = text
        for name in sorted(speaker_map.keys(), key=len, reverse=True):
            alias = speaker_map[name]
            if re.fullmatch(r"[A-Za-z0-9_ .-]+", name):
                out = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", alias, out)
            elif len(name) <= 1 or name in _GENERIC_SPEAKER_PREFIX_ONLY or "?" in name or "？" in name:
                out = re.sub(rf"^[ \t]*{re.escape(name)}：", f"{alias}：", out, flags=re.MULTILINE)
            else:
                out = re.sub(rf"^[ \t]*{re.escape(name)}：", f"{alias}：", out, flags=re.MULTILINE)
                out = re.sub(rf"(?<!其){re.escape(name)}", alias, out)
        return out


class LexiconScrubber:
    """Multi-set synchronous worldbuilding scrubber for PM terminology."""

    def __init__(self, yaml_path: Path) -> None:
        data = load_yaml(yaml_path)
        self.forbidden_raw_terms: list[str] = sorted(
            {str(t).strip() for t in data.get("forbidden_raw_terms", []) if str(t).strip()},
            key=len,
            reverse=True,
        )
        self.replacement_sets: dict[str, dict[str, str]] = {}
        raw_sets = data.get("replacement_sets", {}) or {}
        for set_id, mapping in raw_sets.items():
            if isinstance(mapping, dict):
                self.replacement_sets[str(set_id)] = {
                    str(k): str(v) for k, v in mapping.items() if str(k).strip()
                }
        self.set_ids: list[str] = sorted(self.replacement_sets.keys())
        if not self.set_ids:
            raise ValueError(f"No replacement_sets defined in {yaml_path}")

        self._compiled_set_patterns: dict[str, tuple[re.Pattern[str], dict[str, str]]] = {}
        for set_id, mapping in self.replacement_sets.items():
            ordered_keys = sorted(mapping.keys(), key=len, reverse=True)
            alts = []
            for k in ordered_keys:
                if re.fullmatch(r"[A-Za-z0-9_.-]+", k):
                    alts.append(rf"(?<![A-Za-z0-9_]){re.escape(k)}(?![A-Za-z0-9_])")
                else:
                    alts.append(re.escape(k))
            pat = re.compile("|".join(alts)) if alts else re.compile(r"(?!)")
            self._compiled_set_patterns[set_id] = (pat, mapping)

        # Standalone raw-term leak detector (respects Latin boundaries & single-char terms)
        leak_alts: list[str] = []
        for term in self.forbidden_raw_terms:
            if re.fullmatch(r"[A-Za-z0-9_.-]+", term):
                leak_alts.append(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])")
            else:
                leak_alts.append(re.escape(term))
        self._leak_pattern = re.compile("|".join(leak_alts)) if leak_alts else None

    def pick_set_id(self, raw_id: str, *, seed: int = 42) -> str:
        """Deterministically choose one neutral lexicon replacement set for a chunk."""
        digest = int.from_bytes(
            hashlib.sha256(f"{seed}:{raw_id}".encode("utf-8")).digest()[:4], "big"
        )
        return self.set_ids[digest % len(self.set_ids)]

    def scrub_text(self, text: str, set_id: str) -> str:
        """Apply single-pass longest-match replacement from set_id without cascading."""
        if not text:
            return ""
        pat, mapping = self._compiled_set_patterns[set_id]
        return pat.sub(lambda m: mapping[m.group(0)], text)

    def scrub_with_set(
        self, text: str, set_id: str, speaker_map: dict[str, str] | None = None
    ) -> str:
        """Synchronously replace speaker names then PM world terms using exact set_id."""
        out = VoiceprintRegistry.apply_speaker_map(text, speaker_map or {})
        return self.scrub_text(out, set_id)

    def find_leaked_terms(self, text: str) -> list[str]:
        """Return any un-scrubbed Project Moon proper nouns still present in text."""
        if not text or self._leak_pattern is None:
            return []
        return sorted(set(self._leak_pattern.findall(text)))


@register_pipeline("pm_trilogy")
class PMTrilogyPipelineBuilder(BasePipelineBuilder):
    """Builds anonymized, scrubbed InterimChunks from Lobotomy/Ruina/Limbus files."""

    profile = "pm_trilogy"

    def __init__(
        self,
        profile_config: ProfileConfig,
        guard: MaskGuard | None = None,
        *,
        configs_dir: Path | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__(profile_config, guard)
        cfg_dir = configs_dir or (DEFAULT_PROJECT_ROOT / "configs")
        self.voiceprints = VoiceprintRegistry(cfg_dir / "pm_voiceprints.yaml")
        self.scrubber = LexiconScrubber(cfg_dir / "pm_lexicon_scrub.yaml")
        self.seed = seed

    def clean_document(self, raw_text: str, ext: str) -> str:
        """Normalize script rich text and protect dramatic pauses (……, ——, ？！)."""
        del ext
        return normalize_script_typography(raw_text)

    def build_file(self, path: Path) -> list[InterimChunk]:
        """Extract, anonymize speakers -> [角色X], scrub lexicon, and mask stage cues."""
        min_chars = min(100, self.config.cleaning.chunk_min_chars)
        raw_chunks = extract_pm_file(
            path,
            min_chars=min_chars,
            max_chars=self.config.cleaning.chunk_max_chars,
        )
        interim: list[InterimChunk] = []
        for raw_chunk in raw_chunks:
            anon_text, speaker_map, role_voiceprints, vp_card = (
                self.voiceprints.anonymize_chunk(raw_chunk)
            )
            set_id = self.scrubber.pick_set_id(raw_chunk.raw_id, seed=self.seed)
            modality = str(
                raw_chunk.meta.get("modality")
                or ("stage_script" if raw_chunk.tag == TAG_ENSEMBLE else "archive_monologue")
            )
            scrubbed_text = normalize_script_typography(
                self.scrubber.scrub_text(anon_text, set_id)
            )
            if modality == "stage_script" and scrubbed_text:
                scrubbed_text = normalize_stage_script_format(scrubbed_text)
            if not scrubbed_text:
                continue

            prev_context = ""
            raw_prev = str(raw_chunk.meta.get("prev_chunk_raw_text") or "").strip()
            if raw_prev:
                prev_speaker_map = dict(speaker_map)
                next_idx = len(prev_speaker_map)
                for p_spk in raw_chunk.meta.get("prev_chunk_speakers") or []:
                    clean_p = str(p_spk).strip()
                    if clean_p and clean_p not in prev_speaker_map:
                        suffix = _ROLE_LABELS[next_idx] if next_idx < len(_ROLE_LABELS) else f"_{next_idx + 1}"
                        prev_speaker_map[clean_p] = f"[角色{suffix}]"
                        next_idx += 1
                prev_clean = normalize_script_typography(
                    self.scrubber.scrub_with_set(raw_prev, set_id, prev_speaker_map)
                )
                if modality == "stage_script" and prev_clean:
                    prev_clean = normalize_stage_script_format(prev_clean)
                if (
                    prev_clean
                    and not self.scrubber.find_leaked_terms(prev_clean)
                    and not _HANGUL_RE.search(prev_clean)
                    and not re.search(r"其\[角色[A-Z]\]", prev_clean)
                ):
                    prev_context = prev_clean[-250:]

            mask_ctx = self.guard.mask(scrubbed_text)
            role_tokens = sorted(set(_ROLE_TOKEN_RE.findall(scrubbed_text)))
            interim.append(
                InterimChunk(
                    chunk_id=raw_chunk.raw_id,
                    profile=self.profile,
                    tag=raw_chunk.tag,
                    chosen=scrubbed_text,
                    masked_chosen=mask_ctx.masked_text,
                    mask_map=mask_ctx.mapping,
                    meta={
                        "source_game": raw_chunk.source_game,
                        "source_file": raw_chunk.source_file,
                        "source_subtype": raw_chunk.meta.get("source_subtype", ""),
                        "modality": modality,
                        "avg_turn_chars": raw_chunk.meta.get("avg_turn_chars", 0.0),
                        "short_exclamation_ratio": raw_chunk.meta.get("short_exclamation_ratio", 0.0),
                        "prev_context": prev_context,
                        "title": raw_chunk.title,
                        "turn_count": raw_chunk.turn_count,
                        "scrub_set_id": set_id,
                        "speaker_map": speaker_map,
                        "role_tokens": role_tokens,
                        "voiceprints": role_voiceprints,
                        "voiceprint_card": vp_card,
                        "char_len": len(scrubbed_text),
                    },
                )
            )
        return interim

    def _is_clean_chunk(self, chunk: InterimChunk) -> bool:
        if _HANGUL_RE.search(chunk.chosen):
            return False
        if "→" in chunk.chosen or re.search(r"其\[角色[A-Z]\]", chunk.chosen):
            return False
        if has_broken_sentence_ending(chunk.chosen):
            return False
        if self.scrubber.find_leaked_terms(chunk.chosen):
            return False
        return True

    def inspect_trilogy_corpus(self, input_dir: Path) -> dict[str, Any]:
        """Inspect raw file counts and clean extracted chunks across the 3 trilogy games."""
        raw_file_counts: dict[str, int] = {}
        for game in ("ruina_cn", "lobotomy_cn", "limbus_zero"):
            game_dir = input_dir / game
            if game_dir.exists():
                raw_file_counts[game] = sum(
                    1
                    for p in game_dir.rglob("*")
                    if p.is_file() and p.suffix.lower() in {".xml", ".json"}
                )
            else:
                raw_file_counts[game] = 0

        subtype_counts: dict[str, int] = {
            "ruina_book": 0,
            "ruina_scenario": 0,
            "lobotomy_archive": 0,
            "lobotomy_story": 0,
            "limbus_personality": 0,
            "limbus_main_story": 0,
            "limbus_abnormality": 0,
        }
        game_chunk_counts: dict[str, int] = {"ruina_cn": 0, "lobotomy_cn": 0, "limbus_zero": 0}
        modality_counts: dict[str, int] = {"stage_script": 0, "archive_monologue": 0}

        for chunk in self.build_directory(input_dir):
            if not self._is_clean_chunk(chunk):
                continue
            g = str(chunk.meta.get("source_game") or "")
            st = str(chunk.meta.get("source_subtype") or "")
            mod = str(chunk.meta.get("modality") or "")
            if g in game_chunk_counts:
                game_chunk_counts[g] += 1
            if st in subtype_counts:
                subtype_counts[st] += 1
            if mod in modality_counts:
                modality_counts[mod] += 1

        missing_dirs: list[str] = []
        if raw_file_counts["ruina_cn"] == 0 or subtype_counts["ruina_book"] == 0:
            missing_dirs.append(str(input_dir / "ruina_cn"))
        if raw_file_counts["lobotomy_cn"] == 0 or game_chunk_counts["lobotomy_cn"] == 0:
            missing_dirs.append(str(input_dir / "lobotomy_cn"))
        if raw_file_counts["limbus_zero"] == 0 or game_chunk_counts["limbus_zero"] == 0:
            missing_dirs.append(str(input_dir / "limbus_zero"))

        return {
            "input_dir": str(input_dir),
            "raw_file_counts": raw_file_counts,
            "clean_game_chunks": game_chunk_counts,
            "clean_subtype_chunks": subtype_counts,
            "modality_chunks": modality_counts,
            "missing_required_dirs": missing_dirs,
            "ready_for_v3": len(missing_dirs) == 0,
        }

    def build_v3_trilogy_chunks(
        self,
        input_dir: Path,
        *,
        target_total: int = 960,
        seed: int = 42,
        allow_partial: bool = False,
    ) -> list[InterimChunk]:
        """Build 45:25:30 Ruina:Lobotomy:Limbus literary corpus with Hard Corpus Gate."""
        import random

        all_chunks = [c for c in self.build_directory(input_dir) if self._is_clean_chunk(c)]
        by_subtype: dict[str, list[InterimChunk]] = {
            st: []
            for st in (
                "ruina_book",
                "ruina_scenario",
                "lobotomy_archive",
                "lobotomy_story",
                "limbus_personality",
                "limbus_main_story",
                "limbus_abnormality",
            )
        }
        raw_limbus_main: list[InterimChunk] = []
        for chunk in all_chunks:
            st = str(chunk.meta.get("source_subtype") or "")
            if st == "limbus_main_story":
                avg_len = float(chunk.meta.get("avg_turn_chars") or 0.0)
                excl_ratio = float(chunk.meta.get("short_exclamation_ratio") or 0.0)
                raw_limbus_main.append(chunk)
                if avg_len >= 18.0 and excl_ratio <= 0.35:
                    by_subtype[st].append(chunk)
            elif st in by_subtype:
                by_subtype[st].append(chunk)

        if allow_partial and not by_subtype["limbus_main_story"] and raw_limbus_main:
            by_subtype["limbus_main_story"].extend(raw_limbus_main)

        ruina_total = len(by_subtype["ruina_book"]) + len(by_subtype["ruina_scenario"])
        lob_total = len(by_subtype["lobotomy_archive"]) + len(by_subtype["lobotomy_story"])
        limbus_total = (
            len(by_subtype["limbus_personality"])
            + len(by_subtype["limbus_main_story"])
            + len(by_subtype["limbus_abnormality"])
        )

        if not allow_partial:
            missing: list[str] = []
            if len(by_subtype["ruina_book"]) == 0 or ruina_total == 0:
                missing.append(str(input_dir / "ruina_cn") + " (需要 Books 核心书页与剧场 XML)")
            if lob_total == 0:
                missing.append(str(input_dir / "lobotomy_cn") + " (需要异想体档案与主线剧情 XML)")
            if limbus_total == 0:
                missing.append(str(input_dir / "limbus_zero"))
            if missing:
                raise TrilogyCorpusIncompleteError(
                    "Hard Corpus Gate blocked v3 build! Missing required trilogy source(s):\n- "
                    + "\n- ".join(missing)
                )

        rng = random.Random(seed)
        for bucket in by_subtype.values():
            rng.shuffle(bucket)

        # Target 45% Ruina (~27% Books + ~18% Scenarios), 25% Lobotomy (~10% Archive + ~15% Story), 30% Limbus (>=15% P*)
        ruina_target = round(target_total * 0.45)
        ruina_book_target = round(target_total * 0.27)
        ruina_scen_target = max(0, ruina_target - ruina_book_target)

        lob_target = round(target_total * 0.25)
        lob_story_target = round(lob_target * 0.60)
        lob_arch_target = max(0, lob_target - lob_story_target)

        limbus_target = max(0, target_total - ruina_target - lob_target)
        limbus_p_target = max(round(limbus_target * 0.55), round(target_total * 0.15))
        limbus_p_target = min(limbus_p_target, limbus_target)
        limbus_main_target = max(0, limbus_target - limbus_p_target)

        desired: dict[str, int] = {
            "ruina_book": ruina_book_target,
            "ruina_scenario": ruina_scen_target,
            "lobotomy_story": lob_story_target,
            "lobotomy_archive": lob_arch_target,
            "limbus_personality": limbus_p_target,
            "limbus_main_story": limbus_main_target,
            "limbus_abnormality": 0,
        }

        picked: dict[str, list[InterimChunk]] = {k: [] for k in by_subtype}

        def _take(subtype: str, n: int) -> int:
            pool = by_subtype[subtype]
            cnt = min(max(0, n), len(pool))
            if cnt > 0:
                picked[subtype].extend(pool[:cnt])
                del pool[:cnt]
            return cnt

        # Phase 1: primary subtype quotas
        for st, tgt in desired.items():
            _take(st, tgt)

        # Phase 2: intra-game fallback preserving exact 45:25:30 game ratios
        def _fill_game_gap(game_target: int, game_subtypes: tuple[str, ...]) -> None:
            have = sum(len(picked[s]) for s in game_subtypes)
            need = game_target - have
            for s in game_subtypes:
                if need <= 0:
                    break
                got = _take(s, need)
                need -= got

        _fill_game_gap(ruina_target, ("ruina_book", "ruina_scenario"))
        _fill_game_gap(lob_target, ("lobotomy_story", "lobotomy_archive"))
        _fill_game_gap(limbus_target, ("limbus_personality", "limbus_main_story", "limbus_abnormality"))

        # Phase 3: if allow_partial and still below target_total, fill from remaining clean chunks
        total_picked = sum(len(v) for v in picked.values())
        if allow_partial and total_picked < target_total:
            for st in (
                "ruina_book",
                "ruina_scenario",
                "lobotomy_story",
                "lobotomy_archive",
                "limbus_personality",
                "limbus_main_story",
                "limbus_abnormality",
            ):
                if total_picked >= target_total:
                    break
                got = _take(st, target_total - total_picked)
                total_picked += got

        # Interleave deterministically across games and modalities
        ordered: list[InterimChunk] = []
        while any(picked.values()):
            progressed = False
            for st in _V3_INTERLEAVED_CYCLE:
                if picked[st]:
                    ordered.append(picked[st].pop(0))
                    progressed = True
            if not progressed:
                for st in sorted(picked.keys()):
                    while picked[st]:
                        ordered.append(picked[st].pop(0))
                        progressed = True
            if not progressed:
                break
        return ordered

    def build_balanced_chunks(
        self,
        input_dir: Path,
        *,
        target_total: int = 1000,
        seed: int = 42,
    ) -> list[InterimChunk]:
        """Build 5:3:2 stratified chunks filtered against Hangul & leaked raw terms."""
        import random

        all_chunks = self.build_directory(input_dir)
        clean_chunks: list[InterimChunk] = []
        for chunk in all_chunks:
            if _HANGUL_RE.search(chunk.chosen):
                continue
            if "→" in chunk.chosen or re.search(r"其\[角色[A-Z]\]", chunk.chosen):
                continue
            if has_broken_sentence_ending(chunk.chosen):
                continue
            if self.scrubber.find_leaked_terms(chunk.chosen):
                continue
            clean_chunks.append(chunk)

        by_tag: dict[str, list[InterimChunk]] = {}
        for chunk in clean_chunks:
            by_tag.setdefault(chunk.tag, []).append(chunk)

        rng = random.Random(seed)
        for tag_list in by_tag.values():
            rng.shuffle(tag_list)

        # Exact 5:3:2 cycle every 10 items (5 ensemble, 3 narrative, 2 archive)
        cycle = [
            TAG_ENSEMBLE,
            TAG_NARRATIVE,
            TAG_ENSEMBLE,
            TAG_ARCHIVE,
            TAG_ENSEMBLE,
            TAG_NARRATIVE,
            TAG_ENSEMBLE,
            TAG_ARCHIVE,
            TAG_ENSEMBLE,
            TAG_NARRATIVE,
        ]

        selected: list[InterimChunk] = []
        while len(selected) < target_total and any(by_tag.values()):
            progressed = False
            for t in cycle:
                if len(selected) >= target_total:
                    break
                bucket = by_tag.get(t)
                if bucket:
                    selected.append(bucket.pop(0))
                    progressed = True
            if not progressed:
                for t in sorted(by_tag.keys()):
                    while by_tag[t] and len(selected) < target_total:
                        selected.append(by_tag[t].pop(0))
                        progressed = True
            if not progressed:
                break
        return selected

    def build_voiceprint_exemplars(
        self,
        input_dir: Path,
        output_path: Path,
        *,
        per_slot: int = 6,
    ) -> dict[str, list[dict[str, Any]]]:
        """Select clean high-literary golden snippets (90~280 chars) for each of the 8 voiceprints."""
        all_chunks = self.build_directory(input_dir)
        exemplars: dict[str, list[dict[str, Any]]] = {
            slot: [] for slot in self.voiceprints.slots
        }
        seen_prefixes: set[str] = set()

        def _extract_window(text: str) -> str:
            lines = [
                ln.strip()
                for ln in text.splitlines()
                if ln.strip() and not ln.startswith("[场景：") and not ln.startswith("（场景：")
            ]
            buf: list[str] = []
            cur_len = 0
            for ln in lines:
                if cur_len + len(ln) > 280 and cur_len >= 90:
                    break
                buf.append(ln)
                cur_len += len(ln) + 1
            cand = "\n".join(buf).strip()
            if 80 <= len(cand) <= 320 and not has_broken_sentence_ending(cand):
                return cand
            return ""

        for chunk in all_chunks:
            if (
                _HANGUL_RE.search(chunk.chosen)
                or "→" in chunk.chosen
                or re.search(r"其\[角色[A-Z]\]", chunk.chosen)
                or self.scrubber.find_leaked_terms(chunk.chosen)
                or has_broken_sentence_ending(chunk.chosen)
            ):
                continue

            snippet = _extract_window(chunk.chosen)
            if not snippet:
                continue
            pref = snippet[:32]
            if pref in seen_prefixes:
                continue

            role_vps: dict[str, str] = dict(chunk.meta.get("voiceprints") or {})
            for role_tok, vp_slot in role_vps.items():
                if vp_slot not in exemplars or len(exemplars[vp_slot]) >= per_slot:
                    continue
                if role_tok != "[叙述视角]" and f"{role_tok}：" not in snippet:
                    continue
                exemplars[vp_slot].append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "tag": chunk.tag,
                        "role_token": role_tok,
                        "text": snippet,
                    }
                )
                seen_prefixes.add(pref)
                break

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(exemplars, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return exemplars


class PMMockSynthesisClient:
    """Pure-CPU deterministic mock LLM producing Mode A beats, Mode B flat drafts, and bad negatives."""

    def __init__(self) -> None:
        self.calls = 0

    @staticmethod
    def _extract_after(marker: str, text: str) -> str:
        if marker in text:
            return text.split(marker, 1)[1].strip()
        parts = text.strip().split("\n\n")
        return parts[-1].strip()

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
        purpose: str = "generic",
    ) -> str:
        del system_prompt, temperature, top_p, max_tokens, extra_body
        self.calls += 1
        body = self._extract_after("：", user_prompt) if "：\n\n" in user_prompt else self._extract_after("\n\n", user_prompt)
        roles = sorted(set(_ROLE_TOKEN_RE.findall(user_prompt)))
        r0 = roles[0] if roles else "[叙述视角]"
        r1 = roles[1] if len(roles) > 1 else r0
        cue_tokens = re.findall(r"⟪CUE_\d+⟫", user_prompt)
        cue_tail = f"\n{cue_tokens[0]}" if cue_tokens else ""

        lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.startswith("[出场")]
        snippet_a = lines[0][:28] if lines else body[:28]
        snippet_b = lines[-1][:28] if len(lines) > 1 else body[-28:]
        extra_roles = "、".join(roles[2:]) if len(roles) > 2 else ""

        if purpose == "synth_mode_a":
            extra_flow = f"\n- {extra_roles}在旁侧插话复核，进一步放大了现场隔阂。" if extra_roles else ""
            return (
                "[本场核心流程]\n"
                f"- {r0}在封锁记录点核对样本状态，引出「{snippet_a}」的异常节点。\n"
                f"- {r1}与{r0}围绕「{snippet_b}」完成短暂对峙并各自退让。{extra_flow}\n"
                "[细碎动作与潜台词细节]\n"
                f"- 细碎细节：{r0}说话前刻意停顿半拍，指尖敲了敲桌面边缘。\n"
                f"- 道具与环境：灯光泛白，报告纸页边缘有轻微折痕。\n"
                f"- 潜台词：{r1}没有正面回应核心质疑，只用冷淡口吻掩盖真正动机。{cue_tail}"
            )
        if purpose == "synth_mode_b":
            extra_draft = (
                "\n" + "\n".join(f"{r}也在一旁心绪翻涌地附和，把原本没挑明的顾虑直接讲了出来。" for r in roles[2:])
                if extra_roles
                else ""
            )
            return (
                f"空气仿佛凝固了下来。{r0}站在原地，嘴角勾起一抹苦涩的弧度，心中五味杂陈地说道：\n"
                f"{r0}：“我其实早就察觉到了不对劲，现在直接告诉你吧——{snippet_a}。”\n"
                f"{r1}眼神中闪过一丝震惊，不由自主地握紧了拳头，情绪激动地回怼：{snippet_b}！{extra_draft}{cue_tail}"
            )
        # purpose == "synth_pm_rejected"
        extra_rej = (
            "\n" + "\n".join(f"{r}也用一模一样直白的口吻把心里话当场宣布了出来。" for r in roles[2:])
            if extra_roles
            else ""
        )
        return (
            f"空气仿佛凝固。{r0}嘴角勾起一抹冰冷的弧度，一字一顿地说道：“我心里非常紧张，所以才故意转移话题。”\n"
            f"{r1}也立刻用完全一样的语气回应，眼神中闪过一丝不易察觉的波动：“没错，我其实早就看穿了你的全部打算，咱们明人不说暗话！”\n"
            f"两人心中的防线彻底暴露在明面上……{extra_rej}{cue_tail}"
        )


def corrupt_script_to_slop(
    chosen_text: str, role_tokens: list[str], seed: int
) -> str:
    """Build a strong-contrast OOC/cliche-filled negative with low literal overlap vs chosen."""
    del seed
    r0 = role_tokens[0] if role_tokens else "[叙述视角]"
    r1 = role_tokens[1] if len(role_tokens) > 1 else r0

    # Flatten pauses and drop ~55% of source clauses while wrapping in homogenized OOC slop
    flat = chosen_text.replace("……", "，").replace("——", "，").replace("？！", "！")
    raw_lines = [ln.strip() for ln in flat.splitlines() if ln.strip()]
    summary_bits: list[str] = []
    for idx, ln in enumerate(raw_lines):
        if idx % 2 == 0 and len(summary_bits) < 3:
            clean_bit = re.sub(r"^\[角色[A-Z]\]：", "", ln)
            clean_bit = re.sub(r"[，。！？；：]+", "，", clean_bit).strip("，")
            if clean_bit:
                summary_bits.append(clean_bit[:24])

    core_a = summary_bits[0] if summary_bits else "眼下的异样局面"
    core_b = summary_bits[-1] if len(summary_bits) > 1 else core_a

    slop_lines = [
        f"此时此刻，空气仿佛凝固了下来，压抑的气氛瞬间降到冰点，众人都感到一股难以言说的紧张。",
        f"{r0}眼神中闪过一丝复杂的情绪，嘴角勾起一抹苦涩的弧度，心中五味杂陈地主动把话彻底说破：“关于「{core_a}」这件事，我心里其实早就清清楚楚了，根本不需要再互相试探和隐瞒。”",
        f"{r1}听完也不由自主地握紧了拳头，一字一顿地用完全相同的浮夸语气开口回应：“没错，我也早就看穿了「{core_b}」背后的全部动机，既然话都说到这份上了，不如把真实想法一次性摊开讲清楚吧！”",
        f"紧接着两人又在原地互相对视着感慨了几句心里话，把原本暗藏在细节里的所有顾虑和盘算像说明书一样直白地交代了个底朝天。",
    ]
    cand = "\n".join(slop_lines)
    # Pad gently if chosen was very long so length ratio stays within [0.80, 1.50]
    while len(cand) < int(len(chosen_text) * 0.85):
        cand += (
            f"\n{r0}与{r1}随后又各自表露了一番内心真实的想法，情绪激动得难以自持，让人一眼就看穿了全部心思。"
        )
    if len(cand) > int(len(chosen_text) * 1.45):
        cand = cand[: int(len(chosen_text) * 1.35)].rstrip("，、") + "。"
    return cand


def corrupt_script_v3_negative(
    chosen_text: str,
    role_tokens: list[str],
    *,
    prev_context: str = "",
    seed: int = 42,
    modality: str = "stage_script",
) -> tuple[str, str]:
    """Generate targeted v3 ORPO negative: context echo, repetition loop/adverbs, or homogenized slop."""
    del modality
    roles = role_tokens or ["[叙述视角]"]
    mode_bucket = seed % 3

    # Mode A: Echo <readonly_previous_scene> / leading prior line
    if mode_bucket == 0 and prev_context.strip():
        prev_lines = [ln.strip() for ln in prev_context.splitlines() if ln.strip()]
        echo_head = prev_lines[0] if prev_lines else prev_context.strip()[:60]
        echoed = (
            f"<readonly_previous_scene>\n{prev_context.strip()}\n</readonly_previous_scene>\n"
            f"{echo_head}\n{chosen_text}"
        )
        return echoed.strip(), "programmatic_echo_context"

    # Mode B: Inline emotion adverb crutches + 3x consecutive line repetition loop + cliché ending
    if mode_bucket == 1 or (mode_bucket == 0 and seed % 2 == 0):
        src_lines = [ln.strip() for ln in chosen_text.splitlines() if ln.strip()]
        mutated: list[str] = []
        repeated_once = False
        adverbs = ["（语气平淡）", "（目光冷淡）", "（声音压低）"]
        for i, ln in enumerate(src_lines):
            spk_m = re.match(r"^(\[角色[A-Z]\])：(.*)$", ln)
            if spk_m:
                cur = f"{spk_m.group(1)}{adverbs[i % len(adverbs)]}：{spk_m.group(2)}"
            else:
                cur = ln
            mutated.append(cur)
            if not repeated_once and len(cur) >= 8:
                mutated.append(cur)
                mutated.append(cur)
                repeated_once = True
        if not repeated_once and src_lines:
            mutated.extend([src_lines[-1], src_lines[-1]])
        mutated.append("（仿佛刚才的一切不过是例行公事，像是一道被刻意掩盖的裂痕。）")
        return "\n".join(mutated).strip(), "programmatic_repetition_loop"

    # Mode C: Homogenized 60-point web-novel slop preserving all role tokens
    base_slop = corrupt_script_to_slop(chosen_text, roles, seed)
    missing_roles = [r for r in roles if r not in base_slop]
    if missing_roles:
        base_slop += "\n" + "、".join(missing_roles) + "也在旁露出一丝不易察觉的迟疑，眼神锐利地扫过四周。"
    base_slop += "\n仿佛刚才的一切不过是例行公事，那道痕迹像是一道被刻意掩盖的裂痕。"
    return base_slop.strip(), "programmatic_voice_homogenization"


class PMDualModeSynthesizer:
    """Produces 65/35 dual-mode XML-aligned training triples with 35% sliding-window anti-echo."""

    def __init__(
        self,
        client: CompletionClient,
        profile_cfg: ProfileConfig,
        scrubber: LexiconScrubber,
        *,
        llm_cfg: LLMConfig | None = None,
        guard: MaskGuard | None = None,
        is_mock: bool = False,
    ) -> None:
        self.client = client
        self.profile_cfg = profile_cfg
        self.scrubber = scrubber
        self.llm_cfg = llm_cfg or LLMConfig()
        self.guard = guard or MaskGuard.from_profile(profile_cfg)
        self.is_mock = is_mock

    def _render_prompt(self, key: str, **kwargs: Any) -> str:
        tmpl = self.profile_cfg.prompts.get(key)
        if not tmpl:
            raise KeyError(f"Prompt '{key}' missing in profile '{self.profile_cfg.profile}'")
        return tmpl.format(**kwargs).strip()

    @staticmethod
    def _strip_leading_vp_card(text: str) -> str:
        """Remove any accidental echoed [出场人设与声纹卡] header from LLM body."""
        cleaned = re.sub(
            r"(?ms)^\[出场人设与声纹卡\](?:\r?\n-\s*[^\n]+)*\s*",
            "",
            text.strip(),
        )
        return cleaned.strip()

    def _use_programmatic_negative(self, line_hash: str, ratio: float) -> bool:
        if ratio <= 0.0:
            return False
        if ratio >= 1.0:
            return True
        bucket = (
            int.from_bytes(
                hashlib.sha256(f"pm_v3_neg:{line_hash}".encode("utf-8")).digest()[:4], "big"
            )
            / 2**32
        )
        return bucket < ratio

    async def synthesize_chunk(
        self,
        chunk: InterimChunk,
        line_hash: str,
        *,
        mode: str,
        use_sliding_context: bool = False,
    ) -> tuple[StyleTransferSample | None, str]:
        """Generate 1:1 Stage-2 XML-aligned (instruction, input X, chosen Y, rejected Y_bad)."""
        set_id = str(chunk.meta.get("scrub_set_id") or self.scrubber.set_ids[0])
        speaker_map = dict(chunk.meta.get("speaker_map") or {})
        vp_card = str(chunk.meta.get("voiceprint_card") or "[出场人设与声纹卡]\n- [叙述视角]")
        expected_roles = list(chunk.meta.get("role_tokens") or [])
        modality = str(
            chunk.meta.get("modality")
            or ("stage_script" if chunk.tag == TAG_ENSEMBLE else "archive_monologue")
        )

        chosen_text = normalize_script_typography(
            self.scrubber.scrub_with_set(chunk.chosen, set_id, speaker_map)
        )
        if modality == "stage_script" and chosen_text:
            chosen_text = normalize_stage_script_format(chosen_text)
        ctx = self.guard.mask(chosen_text)

        raw_prev = str(chunk.meta.get("prev_context") or "").strip()
        active_prev_context = ""
        if use_sliding_context and raw_prev:
            scrubbed_prev = normalize_script_typography(
                self.scrubber.scrub_with_set(raw_prev, set_id, speaker_map)
            )
            if (
                scrubbed_prev
                and not self.scrubber.find_leaked_terms(scrubbed_prev)
                and not _HANGUL_RE.search(scrubbed_prev)
                and not re.search(r"其\[角色[A-Z]\]", scrubbed_prev)
            ):
                active_prev_context = scrubbed_prev[-250:]

        if mode == "beat_to_scene":
            sys_prompt = self._render_prompt("synth_mode_a_beat_system")
            usr_prompt = self._render_prompt(
                "synth_mode_a_beat_user",
                tag=chunk.tag,
                voiceprint_card=vp_card,
                text=ctx.masked_text,
            )
            inst_key = "dataset_instruction_beat_to_scene"
            purpose = "synth_mode_a"
        else:
            sys_prompt = self._render_prompt("synth_mode_b_draft_system")
            usr_prompt = self._render_prompt(
                "synth_mode_b_draft_user",
                tag=chunk.tag,
                voiceprint_card=vp_card,
                text=ctx.masked_text,
            )
            inst_key = "dataset_instruction_draft_to_scene"
            purpose = "synth_mode_b"

        syn_cfg = self.profile_cfg.synthesis
        max_attempts = max(1, syn_cfg.max_synth_attempts)
        accepted_x = ""
        overlap = 0.0
        last_err = ""

        for attempt in range(max_attempts):
            attempt_usr = usr_prompt
            if attempt > 0 and last_err:
                min_ov = getattr(syn_cfg, "anti_copy_min_similarity", 0.0)
                attempt_usr = (
                    f"{usr_prompt}\n\n"
                    f"【返工强制要求】上一版不合格（原因：{last_err}）。"
                    f"请严格控制字面重合度在 {min_ov:.0%}~{syn_cfg.anti_copy_max_similarity:.0%} 之间，"
                    f"保持所有物理动作道具与 {', '.join(expected_roles[:2]) or '原有视角'} 不变。"
                )
            raw_x = await self.client.complete(
                sys_prompt,
                attempt_usr,
                temperature=self.llm_cfg.synth_input_temperature + attempt * syn_cfg.anti_copy_temp_step,
                max_tokens=self.llm_cfg.max_tokens,
                purpose=purpose,
            )
            masked_x = raw_x.strip()
            unmasked_x = self.guard.unmask(masked_x, ctx)
            unmasked_x = normalize_script_typography(
                self.scrubber.scrub_with_set(unmasked_x, set_id, speaker_map)
            )
            report = self.guard.verify_masked_output(masked_x, ctx)
            if not report.passed:
                last_err = "; ".join(report.errors)
                continue

            body_x = self._strip_leading_vp_card(unmasked_x)
            if not body_x:
                last_err = "Empty synthesized body"
                continue

            # Require primary roles ([角色A], [角色B]) while not failing ensemble scenes over 1-line extras
            required_roles = expected_roles if self.is_mock else expected_roles[:2]
            if any(role not in body_x for role in required_roles):
                last_err = f"Missing expected role placeholder from {required_roles}"
                continue

            leaked_in = self.scrubber.find_leaked_terms(body_x)
            if leaked_in:
                last_err = f"Raw PM terms leaked into input: {leaked_in}"
                continue

            overlap = compute_unmasked_char_overlap(chosen_text, body_x)
            min_ov = getattr(syn_cfg, "anti_copy_min_similarity", 0.0)
            if not self.is_mock and len(chosen_text) >= syn_cfg.anti_copy_min_chars:
                if overlap > syn_cfg.anti_copy_max_similarity:
                    last_err = f"Anti-copy overlap too high ({overlap:.2%})"
                    continue
                if mode == "draft_to_scene" and min_ov > 0.0 and overlap < min_ov:
                    last_err = f"Draft drift too far ({overlap:.2%} < {min_ov:.0%}); retain core events"
                    continue

            accepted_x = format_v3_training_input(
                voiceprint_card=vp_card,
                body=body_x,
                mode=mode,
                prev_context=active_prev_context,
            )
            break

        if not accepted_x:
            return None, last_err or "Failed input synthesis"

        rejected_text = ""
        rejected_mode = "llm_overstyled"
        rej_overlap = 1.0
        neg_seed = int.from_bytes(
            hashlib.sha256(f"pm_v3:{line_hash}".encode("utf-8")).digest()[:4], "big"
        )
        prog_ratio = syn_cfg.programmatic_bad_ratio
        if prog_ratio > 0.0 and self._use_programmatic_negative(line_hash, prog_ratio):
            cand_prog, prog_mode = corrupt_script_v3_negative(
                chosen_text,
                expected_roles,
                prev_context=active_prev_context,
                seed=neg_seed,
                modality=modality,
            )
            cand_prog = normalize_script_typography(
                self.scrubber.scrub_with_set(cand_prog, set_id, speaker_map)
            )
            if cand_prog and cand_prog != chosen_text and not self.scrubber.find_leaked_terms(cand_prog):
                rejected_text = cand_prog
                rejected_mode = prog_mode
                rej_overlap = compute_unmasked_char_overlap(chosen_text, rejected_text)

        if not rejected_text:
            rej_sys = self._render_prompt("synth_pm_rejected_system")
            rej_usr = self._render_prompt(
                "synth_pm_rejected_user",
                tag=chunk.tag,
                voiceprint_card=vp_card,
                text=ctx.masked_text,
            )
            min_rej_len = int(len(chosen_text) * syn_cfg.rejected_min_len_ratio)
            max_rej_len = int(len(chosen_text) * syn_cfg.rejected_max_len_ratio)

            for rej_attempt in range(2):
                attempt_rej_usr = rej_usr
                if rej_attempt > 0 and not self.is_mock:
                    attempt_rej_usr = (
                        f"{rej_usr}\n\n"
                        f"【返工强制要求】上一版与原文过于雷同（重合度 {rej_overlap:.2%}）。严禁照抄原句或仅加前缀，"
                        f"必须彻底重写成网文神态副词泛滥、结尾强行升华点题、直白摊牌的劣质版本，字数控制在 {min_rej_len}~{max_rej_len} 字。"
                    )
                raw_rej = await self.client.complete(
                    rej_sys,
                    attempt_rej_usr,
                    temperature=self.llm_cfg.synth_rejected_temperature + rej_attempt * 0.1,
                    max_tokens=min(self.llm_cfg.max_tokens, max(384, int(len(chosen_text) * 1.6))),
                    purpose="synth_pm_rejected",
                )
                cand_rej = normalize_script_typography(
                    self.scrubber.scrub_with_set(
                        self.guard.unmask(raw_rej.strip(), ctx), set_id, speaker_map
                    )
                )
                if not cand_rej or cand_rej == chosen_text:
                    continue
                cand_ov = compute_unmasked_char_overlap(chosen_text, cand_rej)
                rej_overlap = cand_ov
                if self.is_mock:
                    rejected_text = cand_rej
                    break
                if cand_ov <= 0.65 and min_rej_len <= len(cand_rej) <= max_rej_len:
                    rejected_text = cand_rej
                    break

        if not rejected_text and not self.is_mock:
            cand_prog, prog_mode = corrupt_script_v3_negative(
                chosen_text,
                expected_roles,
                prev_context=active_prev_context,
                seed=neg_seed + 1,
                modality=modality,
            )
            rejected_text = normalize_script_typography(
                self.scrubber.scrub_with_set(cand_prog, set_id, speaker_map)
            )
            rejected_mode = f"{prog_mode}_fallback"
            rej_overlap = compute_unmasked_char_overlap(chosen_text, rejected_text)

        if not rejected_text or rejected_text == chosen_text:
            return None, "Rejected negative matched chosen or was empty"

        leaked_chosen = self.scrubber.find_leaked_terms(chosen_text)
        leaked_rej = self.scrubber.find_leaked_terms(rejected_text)
        if leaked_chosen or leaked_rej:
            return None, f"Raw PM terms leaked (chosen={leaked_chosen}, rejected={leaked_rej})"

        instruction = self._render_prompt(inst_key, tag=chunk.tag)
        return (
            StyleTransferSample(
                instruction=instruction,
                input=accepted_x,
                chosen=chosen_text,
                rejected=rejected_text,
                meta={
                    **chunk.meta,
                    "chunk_id": chunk.chunk_id,
                    "profile": chunk.profile,
                    "tag": chunk.tag,
                    "modality": modality,
                    "has_sliding_context": bool(active_prev_context),
                    "line_hash": line_hash,
                    "synthesis_mode": mode,
                    "char_overlap_ratio": round(overlap, 4),
                    "rejected_overlap_ratio": round(rej_overlap, 4),
                    "rejected_mode": rejected_mode,
                    "mock_llm": self.is_mock,
                },
            ),
            "",
        )

    async def run_file(
        self,
        interim_jsonl: Path,
        output_jsonl: Path,
        *,
        limit: int | None = None,
    ) -> SynthesisStats:
        """Synthesize 65/35 Mode-B/Mode-A dataset with 35% sliding-window anti-echo training."""
        import time

        raw_lines = [
            ln for ln in interim_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        if limit is not None:
            raw_lines = raw_lines[: max(0, limit)]

        checkpointer = JSONLCheckpointer(output_jsonl)
        stats = SynthesisStats(total_seen=len(raw_lines))

        pending: list[tuple[int, InterimChunk, str]] = []
        for idx, raw_line in enumerate(raw_lines):
            line_hash = checkpointer.compute_line_hash(raw_line)
            if checkpointer.is_seen(line_hash):
                stats.skipped_checkpoint += 1
                continue
            pending.append((idx, InterimChunk.model_validate(json.loads(raw_line)), line_hash))

        total_pending = len(pending)
        if not pending:
            return stats

        start_ts = time.monotonic()
        mode_a_ok = 0
        mode_b_ok = 0
        sliding_used = 0
        for done_idx, (idx, chunk, line_hash) in enumerate(pending, start=1):
            mode = select_v3_synthesis_mode(idx)
            has_prev = bool(str(chunk.meta.get("prev_context") or "").strip())
            use_sliding = has_prev and (sliding_used < max(1, round(done_idx * 0.35)))
            try:
                sample, reason = await self.synthesize_chunk(
                    chunk, line_hash, mode=mode, use_sliding_context=use_sliding
                )
            except LLMConnectionBlockedError:
                raise
            except Exception as exc:
                sample = None
                reason = str(exc) or exc.__class__.__name__

            if sample is not None:
                await checkpointer.append(sample)
                stats.synthesized += 1
                stats.samples.append(sample)
                if sample.meta.get("has_sliding_context"):
                    sliding_used += 1
                if mode == "beat_to_scene":
                    mode_a_ok += 1
                else:
                    mode_b_ok += 1
            else:
                stats.dropped_guard_failures += 1
                await checkpointer.record_drop(line_hash, reason or "dropped")

            if done_idx == total_pending or done_idx % 5 == 0:
                elapsed = time.monotonic() - start_ts
                rate = done_idx / max(0.001, elapsed)
                eta = (total_pending - done_idx) / max(1e-6, rate)
                print(
                    f"[pm-v3-synth] {done_idx}/{total_pending} | ok={stats.synthesized} "
                    f"(A={mode_a_ok} B={mode_b_ok} ctx={sliding_used}) drop={stats.dropped_guard_failures} | "
                    f"elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m",
                    flush=True,
                )
        return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract Project Moon trilogy scripts and synthesize 65/35 v3 training triples."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "data" / "raw" / "pm_trilogy",
    )
    parser.add_argument(
        "--interim-output",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "data" / "interim" / "pm_trilogy_chunks.jsonl",
    )
    parser.add_argument(
        "--processed-output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "configs",
    )
    parser.add_argument("--check-corpus", action="store_true")
    parser.add_argument("--rebuild-interim", action="store_true")
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--v3-trilogy", action="store_true")
    parser.add_argument("--allow-partial-corpus", action="store_true")
    parser.add_argument("--target-total", type=int, default=960)
    parser.add_argument("--build-exemplars", action="store_true")
    parser.add_argument(
        "--exemplars-output",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "data" / "interim" / "pm_voiceprint_exemplars.json",
    )
    parser.add_argument("--synthesize", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument(
        "--backend",
        type=str,
        default="openai",
        choices=["openai", "ollama-cli"],
    )
    parser.add_argument("--model", type=str, default=None)

    args = parser.parse_args()
    console = Console()

    profile_cfg = load_profile_config("pm_trilogy", configs_dir=args.configs_dir)
    builder = PMTrilogyPipelineBuilder(profile_cfg, configs_dir=args.configs_dir)

    if args.check_corpus:
        inv = builder.inspect_trilogy_corpus(args.input_dir)
        console.print(Panel(json.dumps(inv, ensure_ascii=False, indent=2), title="Trilogy Corpus Inventory"))
        if not inv["ready_for_v3"]:
            console.print(
                "[bold red]Hard Corpus Gate BLOCKED:[/bold red] Please populate missing directories:\n- "
                + "\n- ".join(inv["missing_required_dirs"])
            )
            raise SystemExit(2)
        return

    if args.rebuild_interim or not args.interim_output.exists():
        if args.v3_trilogy:
            chunks = builder.build_v3_trilogy_chunks(
                args.input_dir,
                target_total=args.target_total,
                allow_partial=args.allow_partial_corpus,
            )
        elif args.balanced:
            chunks = builder.build_balanced_chunks(
                args.input_dir, target_total=args.target_total
            )
        else:
            chunks = builder.build_directory(args.input_dir)
        builder.write_jsonl(chunks, args.interim_output)
        console.print(
            f"[bold green]Built {len(chunks)} interim PM trilogy chunks[/bold green] -> {args.interim_output}"
        )

    if args.build_exemplars:
        ex_map = builder.build_voiceprint_exemplars(
            args.input_dir, args.exemplars_output
        )
        counts = {k: len(v) for k, v in ex_map.items()}
        console.print(
            f"[bold green]Built voiceprint exemplars[/bold green] -> {args.exemplars_output} | {counts}"
        )

    if not args.synthesize and not args.dry_run:
        return

    env_cfg = load_env_config()
    if args.model:
        env_cfg.llm.model = args.model

    effective_limit = 6 if (args.dry_run and args.limit is None) else args.limit
    out_path = args.processed_output or (
        DEFAULT_PROJECT_ROOT
        / env_cfg.paths.processed_dir
        / ("pm_trilogy_dry_run.jsonl" if args.dry_run else "pm_trilogy_v3_dataset.jsonl")
    )

    async def _run() -> SynthesisStats:
        if args.mock_llm:
            client: CompletionClient = PMMockSynthesisClient()
            synth = PMDualModeSynthesizer(
                client=client,
                profile_cfg=profile_cfg,
                scrubber=builder.scrubber,
                llm_cfg=env_cfg.llm,
                guard=builder.guard,
                is_mock=True,
            )
            return await synth.run_file(
                args.interim_output, out_path, limit=effective_limit
            )

        if args.backend == "ollama-cli":
            client = OllamaCLIClient(
                model=env_cfg.llm.model,
                disable_thinking=env_cfg.llm.disable_thinking,
                append_no_think_soft_switch=env_cfg.llm.append_no_think_soft_switch,
                include_system_in_prompt=True,
            )
            synth = PMDualModeSynthesizer(
                client=client,
                profile_cfg=profile_cfg,
                scrubber=builder.scrubber,
                llm_cfg=env_cfg.llm,
                guard=builder.guard,
                is_mock=False,
            )
            return await synth.run_file(
                args.interim_output, out_path, limit=effective_limit
            )

        client_http = AsyncLLMClient(env_cfg.llm)
        try:
            synth = PMDualModeSynthesizer(
                client=client_http,
                profile_cfg=profile_cfg,
                scrubber=builder.scrubber,
                llm_cfg=env_cfg.llm,
                guard=builder.guard,
                is_mock=False,
            )
            return await synth.run_file(
                args.interim_output, out_path, limit=effective_limit
            )
        finally:
            await client_http.close()

    try:
        stats = asyncio.run(_run())
    except LLMConnectionBlockedError as exc:
        console.print(f"[bold red]LLM endpoint blocked:[/bold red] {escape(str(exc))}")
        raise SystemExit(2) from exc

    console.print(
        f"[bold green]PM synthesis complete[/bold green] -> {out_path} | "
        f"seen={stats.total_seen}, skipped={stats.skipped_checkpoint}, "
        f"ok={stats.synthesized}, dropped={stats.dropped_guard_failures}"
    )
    if args.dry_run:
        for idx, s in enumerate(stats.samples, start=1):
            console.print(
                Panel(
                    f"[bold yellow]Mode:[/bold yellow] {escape(str(s.meta.get('synthesis_mode')))} | "
                    f"Scrub: {escape(str(s.meta.get('scrub_set_id')))}\n\n"
                    f"[bold cyan]Input:[/bold cyan]\n{escape(s.input)}\n\n"
                    f"[bold green]Chosen:[/bold green]\n{escape(s.chosen)}\n\n"
                    f"[bold red]Rejected:[/bold red]\n{escape(s.rejected)}",
                    title=f"PM Sample #{idx}",
                    expand=False,
                )
            )


if __name__ == "__main__":
    main()
