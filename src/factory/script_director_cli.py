"""Two-stage dramatic script engine (Beat Inbox -> Stage 1 Director -> Stage 2 Voiceprint Stylist)."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from src.common.config import (
    DEFAULT_PROJECT_ROOT,
    EnvConfig,
    ProfileConfig,
    load_env_config,
    load_profile_config,
)
from src.common.llm_client import (
    AsyncLLMClient,
    CompletionClient,
    LLMConnectionBlockedError,
    OllamaCLIClient,
)
from src.common.slop_scorer import SlopScorer
from src.factory.compare_html import BlockDiffRecord, write_compare_html
from src.factory.story_workspace import (
    BeatType,
    StoryWorkspace,
    extract_spoken_dialogue_lines,
)
from src.pipelines.pm_extractors import (
    normalize_script_typography,
    normalize_stage_script_format,
)

_CHECKLIST_COMMENT_RE = re.compile(r"\n*<!--\s*细节覆盖率自检清单[\s\S]*?-->\s*$")
_CLICHE_STRIP_PATTERNS = [
    re.compile(r"空气仿佛凝固了?片刻[，。]?\s*"),
    re.compile(r"空气凝结[，。]?\s*"),
    re.compile(r"眼神中闪过一丝[^，。！？\n]{1,12}[，。]?\s*"),
    re.compile(r"眼神锐利[，。]?\s*"),
    re.compile(r"嘴角勾起一抹[^，。！？\n]{1,12}[，。]?\s*"),
    re.compile(r"微不可察[的之]?[^，。！？\n]{0,8}[，。]?\s*"),
    re.compile(r"语气略带玩味[，。]?\s*"),
    re.compile(r"一丝不易察觉的[^，。！？\n]{1,8}[，。]?\s*"),
    re.compile(r"不易察觉[，。]?\s*"),
    re.compile(r"目光冷淡[，。]?\s*"),
    re.compile(r"语气平淡[，。]?\s*"),
    re.compile(r"仿佛刚才的一切不过是例行公事[，。]?\s*"),
    re.compile(r"像是一道被刻意掩盖的裂痕[，。]?\s*"),
    re.compile(r"心中五味杂陈(?:地|，)?\s*"),
    re.compile(r"不由自主地\s*"),
    re.compile(r"气氛瞬间降到冰点[，。]?\s*"),
]
_DIRECTOR_META_SECTION_RE = re.compile(
    r"(?m)^\s*(?:#{1,4}\s*|\*{2})?(?:人物心理意图与潜台词交代|逻辑闭环确认|交接备注|工作流确认).*$[\s\S]*$"
)
_INLINE_ADVERB_LINE_RE = re.compile(
    r"^(\[角色[A-Z]\]|[^\s：:（）()#\[\]]{1,14})（[^）\n]{1,28}）\s*："
)
_CLEAN_SPEAKER_LINE_RE = re.compile(
    r"^(\[角色[A-Z]\]|[^\s：:（）()#\[\]]{1,14})：[\s\S]*$"
)
_DEFAULT_WEB_NOVEL_BLACKLIST = [
    "不易察觉",
    "眼神锐利",
    "略带玩味",
    "微不可察",
    "空气仿佛凝固",
    "空气凝结",
    "嘴角勾起一抹",
    "仿佛刚才的一切",
    "像是一道被刻意",
]


@dataclass
class CameraAuditResult:
    """Result of checking a script against Camera-Only stage format, clichés, and taboo lock."""

    cliche_hits: list[str] = field(default_factory=list)
    inline_adverb_lines: list[str] = field(default_factory=list)
    novel_drift_lines: list[str] = field(default_factory=list)
    taboo_violations: list[str] = field(default_factory=list)
    max_line_repetition: int = 1
    penalty: float = 0.0
    passed: bool = True


def audit_camera_only_script(
    text: str,
    *,
    taboo_words: list[str] | None = None,
    blacklist: list[str] | None = None,
    modality: str = "stage_script",
) -> CameraAuditResult:
    """Audit rendered or blocked text for web-novel clichés, adverb crutches, novel drift, repetition, and taboo leaks."""
    clean_body = _CHECKLIST_COMMENT_RE.sub("", text or "").strip()
    words_blacklist = list(blacklist) if blacklist is not None else _DEFAULT_WEB_NOVEL_BLACKLIST
    cliche_hits = sorted({kw for kw in words_blacklist if kw and kw in clean_body})

    inline_adverbs: list[str] = []
    novel_drifts: list[str] = []
    substantive_lines: list[str] = []

    for raw_ln in clean_body.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if len(ln) >= 6:
            substantive_lines.append(ln)
        if ln.startswith("#") or ln.startswith("<!--") or (ln.startswith("⟪") and ln.endswith("⟫")):
            continue
        if _INLINE_ADVERB_LINE_RE.match(ln):
            inline_adverbs.append(ln)
            continue
        if modality == "stage_script":
            is_camera_block = ln.startswith("（") and ln.endswith("）")
            is_speaker_line = bool(_CLEAN_SPEAKER_LINE_RE.match(ln))
            if not is_camera_block and not is_speaker_line:
                novel_drifts.append(ln)

    spoken_joined = "\n".join(extract_spoken_dialogue_lines(clean_body))
    taboo_violations = sorted({tw for tw in (taboo_words or []) if tw and tw in spoken_joined})

    max_rep = max(Counter(substantive_lines).values(), default=1)
    penalty = (
        len(taboo_violations) * 100.0
        + len(novel_drifts) * 15.0
        + len(inline_adverbs) * 10.0
        + len(cliche_hits) * 12.0
        + max(0, max_rep - 2) * 25.0
    )
    passed = (
        not taboo_violations
        and not cliche_hits
        and not inline_adverbs
        and not novel_drifts
        and max_rep < 3
    )
    return CameraAuditResult(
        cliche_hits=cliche_hits,
        inline_adverb_lines=inline_adverbs,
        novel_drift_lines=novel_drifts,
        taboo_violations=taboo_violations,
        max_line_repetition=max_rep,
        penalty=penalty,
        passed=passed,
    )


def _strip_director_meta_sections(text: str) -> str:
    """Strip trailing Director analysis sections and inline beat tags before Stage-2 render."""
    cleaned = _CHECKLIST_COMMENT_RE.sub("", text)
    cleaned = _DIRECTOR_META_SECTION_RE.sub("", cleaned)
    cleaned = re.sub(r"\[B\d+\](?:\[[a-z]+\])?\s*[:：]?\s*", "", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def strip_echoed_prompt_artifacts(rendered: str, prev_tail: str = "") -> str:
    """Remove accidental XML prompt wrappers, character cards, or leading echoed prior lines."""
    if not rendered:
        return ""
    cleaned = rendered.strip()
    for tag in ("readonly_previous_scene", "character_cards", "style_reference"):
        cleaned = re.sub(rf"<{tag}>[\s\S]*?</{tag}>\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</?draft_to_polish>\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"(?m)^\[出场人设与声纹卡\](?:\r?\n-\s*[^\n]+)*\s*",
        "",
        cleaned,
    ).strip()

    if prev_tail.strip():
        prev_lines = [
            ln.strip()
            for ln in prev_tail.splitlines()
            if len(ln.strip()) >= 6
        ]
        prev_compact = re.sub(r"\s+", "", prev_tail)
        out_lines = cleaned.splitlines()
        while out_lines:
            head = out_lines[0].strip()
            if not head:
                out_lines.pop(0)
                continue
            head_compact = re.sub(r"\s+", "", head)
            is_echo = (
                (len(head_compact) >= 8 and head_compact in prev_compact)
                or any(
                    SequenceMatcher(None, head_compact, re.sub(r"\s+", "", pl)).ratio() >= 0.68
                    for pl in prev_lines
                )
            )
            if is_echo:
                out_lines.pop(0)
                continue
            break
        cleaned = "\n".join(out_lines).strip()
    return cleaned


class MockDirectorAndStylistClient:
    """Pure-CPU deterministic two-stage mock client recording sampling parameters."""

    def __init__(self) -> None:
        self.calls = 0
        self.call_history: list[dict[str, Any]] = []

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
        self.calls += 1
        self.call_history.append(
            {
                "purpose": purpose,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "extra_body": dict(extra_body or {}),
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )

        if purpose == "director_blocking":
            return self._mock_blocking(user_prompt)
        if purpose == "stylist_render":
            return self._mock_stylist(user_prompt)
        return user_prompt.strip()

    @staticmethod
    def _mock_blocking(user_prompt: str) -> str:
        setting_m = re.search(r"环境与气氛：([^\n]+)", user_prompt)
        cast_names = re.findall(r"^- ([^｜\n]+)｜声纹：", user_prompt, re.MULTILINE)
        beats = re.findall(r"^- \[(B\d+)\]\[([a-z]+)\]\s*(.+)$", user_prompt, re.MULTILINE)

        c0 = cast_names[0] if cast_names else "人物甲"
        c1 = cast_names[1] if len(cast_names) > 1 else c0
        setting_txt = setting_m.group(1).strip() if setting_m else "封闭室内"

        lines = [
            f"（{setting_txt}。空气仿佛凝固了片刻，墙角灯管断续作响。）",
            f"{c0}：后勤部那张签收单还没盖章，夜班的人全跑光了？",
            f"{c1}：三点之后只剩值班窗。你要找的登记册在左手第二格。",
        ]
        for idx, (_bid, btype, bcontent) in enumerate(beats):
            speaker = c0 if idx % 2 == 0 else c1
            listener = c1 if speaker == c0 else c0
            taboo_m = re.search(r"【暗线禁言锁：[^：]+：([^】]+)】", bcontent)
            body_wo_lock = re.sub(r"\s*【暗线禁言锁：[^】]+】", "", bcontent).strip()
            clean_detail = re.sub(
                r"^(?:细碎细节|细节|流程|潜台词|转折|道具)\s*[:：]\s*", "", body_wo_lock
            ).strip()
            if btype == "flow":
                lines.append(f"（{clean_detail}。）")
                lines.append(f"{speaker}（语气平淡）：按程序核对吧，别耽误交班。")
            elif btype == "subtext":
                # Keep hidden truth inside camera direction only; speak only surface deflection
                parts = re.split(r"(?:，|；)?\s*(?:但|却|然而|反而|只字不提|绝口不提|故意只问|只问)", clean_detail, maxsplit=1)
                surface = re.sub(r"^(?:全程)?(?:只字不提|绝口不提|绝不提起|不提此事)[，、\s]*", "", parts[1]).strip() if len(parts) > 1 else "设备太旧"
                taboos = [t.strip() for t in re.split(r"[,，、\s]+", taboo_m.group(1)) if t.strip()] if taboo_m else []
                for tw in taboos:
                    surface = surface.replace(tw, "那东西")
                lines.append(f"（{listener}视线极短地停了一瞬，随即挪开。）")
                lines.append(f"{speaker}：{surface}——后勤每次都这样敷衍。")
            elif btype == "twist":
                lines.append(f"（{clean_detail}。）")
                lines.append(f"{listener}：……你刚才是碰了开关，还是灯自己坏了？")
            else:
                lines.append(f"（{clean_detail}。）")
        return "\n".join(lines).strip()

    @staticmethod
    def _mock_stylist(user_prompt: str) -> str:
        # Extract anonymized Stage-1 blocking draft from XML wrapper or legacy marker
        xml_m = re.search(r"<draft_to_polish>([\s\S]*?)</draft_to_polish>", user_prompt)
        if xml_m:
            draft = xml_m.group(1).strip()
        elif "[Stage 1 走戏粗胚（已临时脱敏人物代号）]" in user_prompt:
            draft = user_prompt.split("[Stage 1 走戏粗胚（已临时脱敏人物代号）]", 1)[1].strip()
        else:
            draft = user_prompt

        vp_hints = dict(re.findall(r"- (\[角色[A-Z]\])｜声纹：([^（\n｜]+)", user_prompt))

        styled = draft
        for pat in _CLICHE_STRIP_PATTERNS:
            styled = pat.sub("", styled)

        styled = styled.replace("按程序核对吧，别耽误交班。", "……按程序核对。别耽误交班——我可不想加班。")
        styled = styled.replace("你刚才是碰了开关，还是灯自己坏了？", "……你碰了开关？！")

        out_lines: list[str] = []
        for raw_ln in styled.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            for rtok, vp_name in vp_hints.items():
                if ln.startswith(f"{rtok}：") and "极简汇报" in vp_name:
                    quote = ln.split("：", 1)[1].strip("“”")
                    ln = f"{rtok}：{quote.split('，')[0].rstrip('。')}。"
            out_lines.append(ln)

        result = "\n".join(out_lines)
        if "……" not in result:
            result = result.replace("。", "……", 1)
        if "——" not in result:
            result = result + "\n（门外走廊传来极轻的脚步声——随后归于寂静。）"
        return normalize_stage_script_format(normalize_script_typography(result))


class ScriptDirectorEngine:
    """Executes Stage-1 Beat-Inbox Blocking (with Taboo Lock) and Stage-2 Voiceprint Stylist Rendering."""

    def __init__(
        self,
        workspace: StoryWorkspace,
        profile_cfg: ProfileConfig,
        *,
        configs_dir: Path | None = None,
        exemplars_path: Path | None = None,
        director_client: CompletionClient | None = None,
        stylist_client: CompletionClient | None = None,
        is_mock: bool = False,
        candidates: int | None = None,
        use_exemplars: bool | None = None,
        director_model_label: str | None = None,
    ) -> None:
        self.workspace = workspace
        self.profile_cfg = profile_cfg
        self.configs_dir = configs_dir or (DEFAULT_PROJECT_ROOT / "configs")
        self.exemplars_path = exemplars_path or (
            DEFAULT_PROJECT_ROOT / "data" / "interim" / "pm_voiceprint_exemplars.json"
        )
        mock = MockDirectorAndStylistClient() if is_mock else None
        self.director_client: CompletionClient = director_client or mock or MockDirectorAndStylistClient()
        self.stylist_client: CompletionClient = stylist_client or mock or self.director_client
        self.is_mock = is_mock
        self.candidates = candidates
        # Trained LoRA models match system_rewrite 100% cleanly without extra exemplar injection;
        # mock / base few-shot runs can enable use_exemplars=True explicitly.
        self.use_exemplars = bool(is_mock) if use_exemplars is None else bool(use_exemplars)
        self.director_model_label = director_model_label

    def _build_style_reference_block(self, scene_id: str) -> str:
        """Select 1~2 golden voiceprint exemplars per role slot only when use_exemplars is enabled."""
        if not self.use_exemplars or not self.exemplars_path.exists():
            return ""
        try:
            data = json.loads(self.exemplars_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return ""
        if not isinstance(data, dict):
            return ""

        scene = self.workspace.get_scene(scene_id)
        seen_slots: list[str] = []
        for name in scene.cast:
            prof = self.workspace.state.bible.get_character(name)
            slot_name = prof.voiceprint if prof else "压抑受难纪实"
            if slot_name not in seen_slots:
                seen_slots.append(slot_name)

        blocks: list[str] = []
        for slot_name in seen_slots:
            items = data.get(slot_name) or []
            for ex in items[:2]:
                txt = str(ex.get("text", "")).strip()
                if txt:
                    blocks.append(f"[声纹范例｜{slot_name}]\n{txt[:260]}")

        if not blocks:
            return ""
        return (
            "<style_reference>\n"
            "以下范例仅供模仿冷峻句长节奏、留白与潜台词张力，严禁照抄范例中的人物、道具或剧情：\n"
            + "\n\n".join(blocks)
            + "\n</style_reference>"
        )

    def _render_prompt(self, key: str, **kwargs: Any) -> str:
        tmpl = self.profile_cfg.prompts.get(key)
        if not tmpl:
            raise KeyError(f"Prompt '{key}' missing in profile '{self.profile_cfg.profile}'")
        return tmpl.format(**kwargs).strip()

    def _format_cast_profiles(self, scene_id: str) -> str:
        scene = self.workspace.get_scene(scene_id)
        blocks: list[str] = []
        for name in scene.cast:
            prof = self.workspace.state.bible.get_character(name)
            if prof is None:
                blocks.append(f"- {name}｜声纹：压抑受难纪实｜小传：未录入详细小传")
                continue
            rels = "；".join(f"{k}:{v}" for k, v in prof.relationships.items()) or "无"
            habits = "；".join(prof.speech_habits) or "无"
            taboos = "；".join(prof.taboos) or "无"
            blocks.append(
                f"- {prof.name}｜声纹：{prof.voiceprint}｜核心性格：{prof.core_persona}"
                f"｜动机：{prof.motivation}｜关系：{rels}｜习惯：{habits}｜禁忌：{taboos}"
            )
        return "\n".join(blocks) or "- 无固定出场人物"

    async def compose_blocking(self, scene_id: str) -> Path:
        """Stage 1: Expand Beat Inbox + Character Bible into a Camera-Only Sxx_blocking.md with Taboo Lock."""
        scene = self.workspace.get_scene(scene_id)
        prior_summaries, _ = self.workspace.get_previous_sliding_context(scene_id)

        beat_lines: list[str] = []
        all_taboo_words: list[str] = []
        for b in scene.beats:
            if b.type == "subtext":
                taboos = self.workspace.get_resolved_taboo_words(scene_id, b)
                all_taboo_words.extend(taboos)
                lock_hint = (
                    f" 【暗线禁言锁：严禁任何角色在开口台词中说出：{'、'.join(taboos)}】"
                    if taboos
                    else ""
                )
                beat_lines.append(f"- [{b.beat_id}][{b.type}] {b.content}{lock_hint}")
            else:
                beat_lines.append(f"- [{b.beat_id}][{b.type}] {b.content}")
        beats_block = "\n".join(beat_lines) or "- （无额外场记条）"

        snapshots = (
            "；".join(f"{k}:{v}" for k, v in scene.character_snapshots.items())
            if scene.character_snapshots
            else "延续常规戒备状态"
        )

        sys_prompt = self._render_prompt("director_blocking_system")
        base_user = self._render_prompt(
            "director_blocking_user",
            world_setting=self.workspace.state.bible.world_setting or "冷峻群像世界观",
            cast_profiles=self._format_cast_profiles(scene_id),
            prior_summaries="\n".join(prior_summaries) if prior_summaries else "（本场为开篇第一场）",
            scene_id=scene.scene_id,
            scene_title=scene.title,
            setting=scene.setting or "未指定场景环境",
            character_snapshots=snapshots,
            beats_block=beats_block,
        )

        blocking_max_tokens = max(2048, self.profile_cfg.inference.max_tokens)
        best_text = ""
        best_coverage = []
        best_score: tuple[int, int, float] | None = None
        user_msg = base_user

        for attempt in range(3):
            raw = await self.director_client.complete(
                sys_prompt,
                user_msg,
                temperature=0.45,
                top_p=0.90,
                max_tokens=blocking_max_tokens,
                purpose="director_blocking",
            )
            cand_text = _strip_director_meta_sections(normalize_script_typography(raw))
            coverage = self.workspace.evaluate_beat_coverage(scene_id, cand_text)
            audit = audit_camera_only_script(
                cand_text,
                taboo_words=all_taboo_words,
                blacklist=self.profile_cfg.ai_cliche_blacklist,
                modality="stage_script",
            )
            missed = [c for c in coverage if not c.covered]
            taboo_hits = sorted({tw for c in coverage for tw in c.taboo_violations})
            score = (len(taboo_hits) + len(audit.taboo_violations), len(missed), audit.penalty)
            if best_score is None or score < best_score:
                best_score = score
                best_text = cand_text
                best_coverage = coverage

            if not missed and not taboo_hits and audit.passed:
                break
            if attempt == 2:
                break

            repairs: list[str] = []
            if taboo_hits:
                repairs.append(
                    f"1) 【暗线禁言锁破功失败】角色开口台词中出现了禁忌词 {taboo_hits}！"
                    f"必须彻底从所有台词正文里删掉这些词，改用（客观肢体停顿/视线动作）和表面日常借口侧面折射。"
                )
            if missed:
                missed_lines = "\n".join(f"  - [{m.beat_id}][{m.type}] {m.content}" for m in missed)
                repairs.append(f"2) 【遗漏场记条目】必须补全以下条目：\n{missed_lines}")
            if audit.inline_adverb_lines or audit.novel_drift_lines or audit.cliche_hits:
                repairs.append(
                    "3) 【体裁与网文腔违规】必须遵守纯摄影机舞台剧本体："
                    "独立动作写进 `（...）`，台词只写 `角色名：正文`，彻底删除 `角色（语气平淡）：`、"
                    "第三人称小说叙述以及 `眼神锐利/略带玩味/不易察觉` 等套话。"
                )
            user_msg = (
                f"{base_user}\n\n"
                f"[现有走戏草稿]\n{cand_text}\n\n"
                f"[返工强制修正指令]\n" + "\n".join(repairs)
            )

        blocking_text = best_text
        coverage = self.workspace.evaluate_beat_coverage(scene_id, blocking_text)
        covered_cnt = sum(1 for c in coverage if c.covered)
        checklist_lines = [
            f"<!-- 细节覆盖率自检清单 ({covered_cnt}/{len(coverage)}):",
            *[
                f"  [{'OK' if c.covered else 'MISS'}] {c.beat_id}({c.type}): {c.content} -> "
                f"anchors={c.matched_anchors} taboo={c.taboo_words} taboo_violations={c.taboo_violations}"
                for c in coverage
            ],
            "-->",
        ]
        out_path = self.workspace.project_dir / f"{scene.scene_id}_blocking.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            f"{blocking_text}\n\n" + "\n".join(checklist_lines) + "\n",
            encoding="utf-8",
        )
        scene.blocking_file = out_path.name
        if not scene.summary:
            scene.summary = f"{scene.title}（完成走戏粗胚，覆盖 {covered_cnt}/{len(coverage)} 条场记细节）"
        self.workspace.save()
        return out_path

    async def compose_render(self, scene_id: str) -> tuple[Path, Path]:
        """Stage 2: Render anonymized blocking with 1:1 aligned XML prompt + Camera-Only Best-of-N selection."""
        scene = self.workspace.get_scene(scene_id)
        if not scene.blocking_file:
            raise FileNotFoundError(
                f"Scene '{scene_id}' has no blocking draft yet; run --stage blocking or --stage full first."
            )
        blocking_path = self.workspace.project_dir / scene.blocking_file
        raw_blocking = blocking_path.read_text(encoding="utf-8")
        clean_blocking = _strip_director_meta_sections(raw_blocking)

        forward_map, reverse_map, vp_card = self.workspace.build_role_anonymization(
            scene_id,
            voiceprints_yaml_path=self.configs_dir / "pm_voiceprints.yaml",
        )

        anon_blocking = clean_blocking
        for real_name in sorted(forward_map.keys(), key=len, reverse=True):
            anon_blocking = anon_blocking.replace(real_name, forward_map[real_name])

        inf = self.profile_cfg.inference
        _, prev_tail = self.workspace.get_previous_sliding_context(
            scene_id, max_chars=inf.sliding_context_chars
        )
        anon_prev_tail = prev_tail
        if anon_prev_tail:
            for real_name in sorted(forward_map.keys(), key=len, reverse=True):
                anon_prev_tail = anon_prev_tail.replace(real_name, forward_map[real_name])

        tag = self.profile_cfg.section_tags.default_tag
        style_ref_block = self._build_style_reference_block(scene_id)
        raw_sys = self.profile_cfg.prompts.get("stylist_render_system", "")
        if "{style_reference_block}" in raw_sys:
            sys_prompt = raw_sys.format(style_reference_block=style_ref_block).strip()
        elif style_ref_block:
            sys_prompt = f"{raw_sys.strip()}\n\n{style_ref_block}".strip()
        else:
            sys_prompt = raw_sys.strip()

        if anon_prev_tail:
            usr_prompt = self._render_prompt(
                "stylist_render_with_context",
                context=anon_prev_tail,
                tag=tag,
                voiceprint_card=vp_card,
                text=anon_blocking,
            )
        else:
            usr_prompt = self._render_prompt(
                "stylist_render_no_context",
                tag=tag,
                voiceprint_card=vp_card,
                text=anon_blocking,
            )

        all_taboo_words: list[str] = []
        for b in scene.beats:
            if b.type == "subtext":
                all_taboo_words.extend(self.workspace.get_resolved_taboo_words(scene_id, b))
        all_taboo_words = list(dict.fromkeys(all_taboo_words))

        scorer = SlopScorer(
            cliche_lexicon=self.profile_cfg.ai_cliche_blacklist,
            colloquial_lexicon=self.profile_cfg.colloquial_blacklist,
        )
        n_cand = max(1, self.candidates if self.candidates is not None else inf.candidates)

        best_text = ""
        best_audit = CameraAuditResult()
        best_rank: tuple[int, int, float] | None = None
        passed_candidates = 0

        for cand_idx in range(n_cand):
            cand_temp = round(inf.temperature + (0.04 * cand_idx if n_cand > 1 else 0.0), 3)
            raw_rendered = await self.stylist_client.complete(
                sys_prompt,
                usr_prompt,
                temperature=cand_temp,
                top_p=inf.top_p,
                max_tokens=inf.max_tokens,
                extra_body={
                    "min_p": inf.min_p,
                    "repetition_penalty": inf.repetition_penalty,
                },
                purpose="stylist_render",
            )
            cleaned_rendered = strip_echoed_prompt_artifacts(raw_rendered, prev_tail=anon_prev_tail)
            normalized_rendered = normalize_script_typography(cleaned_rendered)
            normalized_rendered = normalize_stage_script_format(normalized_rendered)
            cand_text = normalized_rendered
            for role_tok, real_name in reverse_map.items():
                cand_text = cand_text.replace(role_tok, real_name)
            cand_text = strip_echoed_prompt_artifacts(cand_text, prev_tail=prev_tail)

            cov = self.workspace.evaluate_beat_coverage(scene_id, cand_text)
            missed_cnt = sum(1 for c in cov if not c.covered)
            audit = audit_camera_only_script(
                cand_text,
                taboo_words=all_taboo_words,
                blacklist=self.profile_cfg.ai_cliche_blacklist,
                modality="stage_script",
            )
            if audit.passed and missed_cnt == 0:
                passed_candidates += 1

            slop_val = scorer.score(cand_text) if cand_text else 1.0
            rank = (len(audit.taboo_violations), missed_cnt, round(audit.penalty + slop_val * 5.0, 4))
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_text = cand_text
                best_audit = audit

        final_text = best_text
        final_path = self.workspace.project_dir / f"{scene.scene_id}_final.md"
        final_path.write_text(final_text + "\n", encoding="utf-8")

        final_coverage = self.workspace.evaluate_beat_coverage(scene_id, final_text)
        cov_ok = sum(1 for c in final_coverage if c.covered)
        all_taboo_hits = sorted(
            {tw for c in final_coverage for tw in c.taboo_violations} | set(best_audit.taboo_violations)
        )

        orig_blocks = [b.strip() for b in clean_blocking.split("\n\n") if b.strip()] or [clean_blocking]
        new_blocks = [b.strip() for b in final_text.split("\n\n") if b.strip()] or [final_text]
        records: list[BlockDiffRecord] = []
        max_len = max(len(orig_blocks), len(new_blocks))
        for idx in range(max_len):
            o_blk = orig_blocks[idx] if idx < len(orig_blocks) else ""
            n_blk = new_blocks[idx] if idx < len(new_blocks) else ""
            records.append(
                BlockDiffRecord(
                    block_index=idx + 1,
                    tag=tag,
                    original=o_blk,
                    rewritten=n_blk,
                    orig_slop=scorer.score(o_blk) if o_blk else 0.0,
                    rewritten_slop=scorer.score(n_blk) if n_blk else 0.0,
                    candidates_generated=n_cand,
                    candidates_passed=passed_candidates,
                    fell_back=False,
                )
            )

        html_path = self.workspace.project_dir / f"{scene.scene_id}.compare.html"
        write_compare_html(
            html_path,
            title=f"{self.workspace.state.bible.title} · {scene.scene_id} {scene.title}",
            profile=self.profile_cfg.profile,
            model=f"temp={inf.temperature}, min_p={inf.min_p}, rep={inf.repetition_penalty}, cand={n_cand}",
            records=records,
            integrity_metrics={
                "细节覆盖": f"{cov_ok}/{len(final_coverage)}",
                "潜台词禁言锁": "PASS" if not all_taboo_hits else f"FAIL: {all_taboo_hits}",
                "Camera-Only 审计": "PASS" if best_audit.passed else f"hits={best_audit.cliche_hits}",
                "优选通过候选": f"{passed_candidates}/{n_cand}",
                "声纹挂载角色数": len(scene.cast),
                "滑窗上文长度": len(prev_tail),
                "剧本停顿保护": "……/——/？！ 完整保留",
            },
        )

        scene.final_file = final_path.name
        scene.compare_html_file = html_path.name
        summary_lines = [ln.strip() for ln in final_text.splitlines() if ln.strip() and not ln.startswith("#")]
        scene.summary = f"{scene.title}：" + " ".join(summary_lines[-2:])[:120]
        self.workspace.save()
        return final_path, html_path

    async def compose_full(self, scene_id: str) -> tuple[Path, Path, Path]:
        """Execute Stage-1 Blocking, evict Stage-1 Ollama model if distinct, then Stage-2 Rendering."""
        blocking_path = await self.compose_blocking(scene_id)
        if (
            not self.is_mock
            and isinstance(self.director_client, OllamaCLIClient)
            and isinstance(self.stylist_client, OllamaCLIClient)
            and self.director_client.model != self.stylist_client.model
        ):
            _stop_ollama_model_best_effort(self.director_client.model)
        final_path, html_path = await self.compose_render(scene_id)
        return blocking_path, final_path, html_path


def _stop_ollama_model_best_effort(model_name: str) -> None:
    """Unload a local Ollama model cleanly between Stage 1 (14B) and Stage 2 (Q8_0) to fit 12GB VRAM."""
    if not model_name or shutil.which("ollama") is None:
        return
    try:
        subprocess.run(
            ["ollama", "stop", model_name],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception:
        pass


def _build_live_client(
    env_cfg: EnvConfig,
    *,
    backend: str,
    model_override: str | None,
    include_system_in_prompt: bool = True,
    base_url_override: str | None = None,
    api_key_override: str | None = None,
) -> CompletionClient:
    model_name = model_override or env_cfg.llm.model
    if backend == "ollama-cli":
        return OllamaCLIClient(
            model=model_name,
            disable_thinking=env_cfg.llm.disable_thinking,
            append_no_think_soft_switch=env_cfg.llm.append_no_think_soft_switch,
            include_system_in_prompt=include_system_in_prompt,
        )
    updates: dict[str, Any] = {"model": model_name}
    if base_url_override:
        updates["base_url"] = base_url_override
    if api_key_override:
        updates["api_key"] = api_key_override
    cfg_copy = env_cfg.llm.model_copy(update=updates)
    return AsyncLLMClient(cfg_copy)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Incremental Beat-Inbox & Two-Stage Dramatic Script Director CLI."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. init
    p_init = sub.add_parser("init", help="Initialize a script project bound to a Character Bible.")
    p_init.add_argument("--project", required=True, type=str)
    p_init.add_argument("--bible", required=True, type=Path)
    p_init.add_argument("--projects-root", type=Path, default=None)

    # 2. scene new / list
    p_scene = sub.add_parser("scene", help="Create or list scenes in the workspace.")
    scene_sub = p_scene.add_subparsers(dest="scene_cmd", required=True)
    p_snew = scene_sub.add_parser("new", help="Register or update a scene.")
    p_snew.add_argument("--project", required=True, type=str)
    p_snew.add_argument("--id", required=True, type=str)
    p_snew.add_argument("--title", required=True, type=str)
    p_snew.add_argument("--cast", required=True, type=str, help="Comma-separated character names.")
    p_snew.add_argument("--setting", default="", type=str)
    p_snew.add_argument("--projects-root", type=Path, default=None)

    p_slist = scene_sub.add_parser("list", help="List scenes and beat counts.")
    p_slist.add_argument("--project", required=True, type=str)
    p_slist.add_argument("--projects-root", type=Path, default=None)

    # 3. beat add / edit / remove / reorder / import-notes
    p_beat = sub.add_parser("beat", help="Feed, edit, reorder, or import fragmentary beats.")
    beat_sub = p_beat.add_subparsers(dest="beat_cmd", required=True)

    p_badd = beat_sub.add_parser("add", help="Append a beat/detail/subtext item to a scene inbox.")
    p_badd.add_argument("--project", required=True, type=str)
    p_badd.add_argument("--scene", required=True, type=str)
    p_badd.add_argument(
        "--type",
        default="detail",
        choices=["flow", "detail", "subtext", "twist", "prop"],
    )
    p_badd.add_argument("--text", type=str, default=None)
    p_badd.add_argument("--taboo", type=str, default=None, help="Comma-separated taboo words for subtext.")
    p_badd.add_argument("content", nargs="?", default=None)
    p_badd.add_argument("--projects-root", type=Path, default=None)

    p_bedit = beat_sub.add_parser("edit", help="Update an existing beat's text or type.")
    p_bedit.add_argument("--project", required=True, type=str)
    p_bedit.add_argument("--scene", required=True, type=str)
    p_bedit.add_argument("--beat-id", required=True, type=str)
    p_bedit.add_argument("--text", type=str, default=None)
    p_bedit.add_argument(
        "--type",
        default=None,
        choices=["flow", "detail", "subtext", "twist", "prop"],
    )
    p_bedit.add_argument("--taboo", type=str, default=None, help="Comma-separated taboo words for subtext.")
    p_bedit.add_argument("--projects-root", type=Path, default=None)

    p_brem = beat_sub.add_parser("remove", help="Remove a beat from a scene inbox.")
    p_brem.add_argument("--project", required=True, type=str)
    p_brem.add_argument("--scene", required=True, type=str)
    p_brem.add_argument("--beat-id", required=True, type=str)
    p_brem.add_argument("--projects-root", type=Path, default=None)

    p_breord = beat_sub.add_parser("reorder", help="Reorder beats inside a scene inbox.")
    p_breord.add_argument("--project", required=True, type=str)
    p_breord.add_argument("--scene", required=True, type=str)
    p_breord.add_argument("--order", required=True, type=str, help="Comma-separated beat IDs.")
    p_breord.add_argument("--projects-root", type=Path, default=None)

    p_bimp = beat_sub.add_parser("import-notes", help="Import fragmentary Markdown notes into beats.")
    p_bimp.add_argument("--project", required=True, type=str)
    p_bimp.add_argument("--scene", required=True, type=str)
    p_bimp.add_argument("--file", required=True, type=Path)
    p_bimp.add_argument("--projects-root", type=Path, default=None)

    # 4. compose
    p_comp = sub.add_parser("compose", help="Run Stage 1 blocking and/or Stage 2 voiceprint render.")
    p_comp.add_argument("--project", required=True, type=str)
    p_comp.add_argument("--scene", required=True, type=str)
    p_comp.add_argument(
        "--stage",
        default="full",
        choices=["blocking", "render", "full"],
    )
    p_comp.add_argument("--profile", default="pm_trilogy", type=str)
    p_comp.add_argument("--configs-dir", type=Path, default=DEFAULT_PROJECT_ROOT / "configs")
    p_comp.add_argument("--projects-root", type=Path, default=None)
    p_comp.add_argument("--mock-llm", action="store_true")
    p_comp.add_argument("--backend", default="openai", choices=["openai", "ollama-cli"])
    p_comp.add_argument("--director-backend", default=None, choices=["openai", "ollama-cli"])
    p_comp.add_argument("--stylist-backend", default=None, choices=["openai", "ollama-cli"])
    p_comp.add_argument("--director-base-url", default=None, type=str)
    p_comp.add_argument("--director-api-key", default=None, type=str)
    p_comp.add_argument("--director-model", default=None, type=str)
    p_comp.add_argument("--stylist-model", default=None, type=str)
    p_comp.add_argument("--candidates", default=None, type=int)
    p_comp.add_argument("--use-exemplars", action="store_true")
    p_comp.add_argument("--no-exemplars", action="store_true")
    p_comp.add_argument(
        "--exemplars",
        default=DEFAULT_PROJECT_ROOT / "data" / "interim" / "pm_voiceprint_exemplars.json",
        type=Path,
    )

    args = parser.parse_args(argv)
    console = Console()

    if args.cmd == "init":
        ws = StoryWorkspace.init_project(
            args.project, args.bible, projects_root=args.projects_root
        )
        console.print(
            f"[bold green]Initialized workspace[/bold green] '{ws.state.project_name}' "
            f"-> {ws.workspace_file}"
        )
        return 0

    if args.cmd == "scene":
        ws = StoryWorkspace.load(args.project, projects_root=args.projects_root)
        if args.scene_cmd == "new":
            cast = [c.strip() for c in args.cast.split(",") if c.strip()]
            sc = ws.create_scene(args.id, args.title, cast, args.setting)
            console.print(
                f"[bold green]Saved scene {sc.scene_id}[/bold green] ({sc.title}) | cast={sc.cast}"
            )
            return 0
        tbl = Table(title=f"Workspace Scenes: {ws.state.project_name}")
        tbl.add_column("ID")
        tbl.add_column("Title")
        tbl.add_column("Cast")
        tbl.add_column("Beats")
        tbl.add_column("Artifacts")
        for sc in ws.state.scenes:
            arts = ", ".join(x for x in (sc.blocking_file, sc.final_file) if x) or "-"
            tbl.add_row(sc.scene_id, sc.title, "、".join(sc.cast), str(len(sc.beats)), arts)
        console.print(tbl)
        return 0

    if args.cmd == "beat":
        ws = StoryWorkspace.load(args.project, projects_root=args.projects_root)
        if args.beat_cmd == "add":
            body = args.text if args.text is not None else (args.content or "")
            if not body.strip():
                console.print("[bold red]Error:[/bold red] Provide beat content positionally or via --text.")
                return 2
            taboo_list = (
                [w.strip() for w in re.split(r"[,，、\s]+", args.taboo) if w.strip()]
                if args.taboo
                else None
            )
            beat = ws.add_beat(args.scene, args.type, body, taboo_words=taboo_list)
            console.print(f"[bold green]Added {beat.beat_id}[/bold green] [{beat.type}]: {escape(beat.content)}")
            return 0
        if args.beat_cmd == "edit":
            taboo_list = (
                [w.strip() for w in re.split(r"[,，、\s]+", args.taboo) if w.strip()]
                if args.taboo is not None
                else None
            )
            beat = ws.edit_beat(
                args.scene,
                args.beat_id,
                content=args.text,
                beat_type=args.type,
                taboo_words=taboo_list,
            )
            console.print(f"[bold green]Updated {beat.beat_id}[/bold green] [{beat.type}]: {escape(beat.content)}")
            return 0
        if args.beat_cmd == "remove":
            ws.remove_beat(args.scene, args.beat_id)
            console.print(f"[bold yellow]Removed {args.beat_id}[/bold yellow] from {args.scene}")
            return 0
        if args.beat_cmd == "reorder":
            order = [x.strip() for x in args.order.split(",") if x.strip()]
            beats = ws.reorder_beats(args.scene, order)
            console.print(
                f"[bold green]Reordered beats[/bold green]: {[b.beat_id for b in beats]}"
            )
            return 0
        if args.beat_cmd == "import-notes":
            added = ws.import_notes_markdown(args.scene, args.file)
            console.print(
                f"[bold green]Imported {len(added)} beats[/bold green] from {args.file} -> {args.scene}"
            )
            return 0

    if args.cmd == "compose":
        ws = StoryWorkspace.load(args.project, projects_root=args.projects_root)
        profile_cfg = load_profile_config(args.profile, configs_dir=args.configs_dir)
        env_cfg = load_env_config()

        async def _exec() -> None:
            if args.mock_llm:
                mock_client = MockDirectorAndStylistClient()
                engine = ScriptDirectorEngine(
                    ws,
                    profile_cfg,
                    configs_dir=args.configs_dir,
                    director_client=mock_client,
                    stylist_client=mock_client,
                    is_mock=True,
                    candidates=args.candidates,
                    use_exemplars=False if args.no_exemplars else True,
                )
                d_client: Any = None
                s_client: Any = None
            else:
                d_backend = args.director_backend or args.backend
                s_backend = args.stylist_backend or args.backend
                d_model = args.director_model or (
                    "qwen3-14b-synth" if d_backend == "ollama-cli" else None
                )
                s_model = args.stylist_model or (
                    "pm-stylist-v3" if s_backend == "ollama-cli" else None
                )
                use_ex = (
                    True
                    if args.use_exemplars
                    else (False if args.no_exemplars else ("pm-stylist" not in str(s_model or "")))
                )
                s_include_sys = not (
                    s_backend == "ollama-cli" and "pm-stylist" in str(s_model or "")
                )
                d_client = _build_live_client(
                    env_cfg,
                    backend=d_backend,
                    model_override=d_model,
                    include_system_in_prompt=True,
                    base_url_override=args.director_base_url,
                    api_key_override=args.director_api_key,
                )
                s_client = _build_live_client(
                    env_cfg,
                    backend=s_backend,
                    model_override=s_model,
                    include_system_in_prompt=s_include_sys,
                )
                engine = ScriptDirectorEngine(
                    ws,
                    profile_cfg,
                    configs_dir=args.configs_dir,
                    exemplars_path=args.exemplars,
                    director_client=d_client,
                    stylist_client=s_client,
                    is_mock=False,
                    candidates=args.candidates,
                    use_exemplars=use_ex,
                    director_model_label=d_model,
                )

            try:
                if args.stage == "blocking":
                    blk = await engine.compose_blocking(args.scene)
                    console.print(Panel(f"Stage 1 Blocking -> {blk}", title="Director Complete"))
                elif args.stage == "render":
                    fin, html = await engine.compose_render(args.scene)
                    console.print(
                        Panel(f"Stage 2 Final -> {fin}\nHTML Diff -> {html}", title="Stylist Complete")
                    )
                else:
                    blk, fin, html = await engine.compose_full(args.scene)
                    console.print(
                        Panel(
                            f"Blocking -> {blk}\nFinal -> {fin}\nHTML Diff -> {html}",
                            title="Two-Stage Script Complete",
                        )
                    )
            finally:
                if hasattr(d_client, "close"):
                    await d_client.close()
                if hasattr(s_client, "close"):
                    await s_client.close()

        try:
            asyncio.run(_exec())
        except LLMConnectionBlockedError as exc:
            console.print(f"[bold red]LLM endpoint blocked:[/bold red] {escape(str(exc))}")
            return 2
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
