"""Incremental beat-inbox workspace, character bible loader, and sliding scene context manager."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.common.config import DEFAULT_PROJECT_ROOT, load_yaml

BeatType = Literal["flow", "detail", "subtext", "twist", "prop"]

_ROLE_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_META_PREFIX_RE = re.compile(
    r"^\s*(?:\[(flow|detail|subtext|twist|prop)\]\s*|"
    r"(?:核心流程|流程|细碎细节|细节|潜台词|转折|道具)\s*[:：]\s*)",
    re.IGNORECASE,
)
_STOP_PARTICLES_RE = re.compile(
    r"[，。；：！？、“”‘’（）()\[\]\s,.;:?!]+|"
    r"(?:因为|所以|但是|然而|表面上|表面|实则|其实|故意|刻意|全程|只字不提|反而|时候|一直|没有|已经|开始|正在|自己|对方|然后|接着|如果|的话|的时候|着|了|过|把|被|将|向|从|在|于|与|和|及|的|地|得)"
)


class CharacterProfile(BaseModel):
    """Single original character entry in the user's Character Bible."""

    name: str
    aliases: list[str] = Field(default_factory=list)
    core_persona: str = ""
    motivation: str = ""
    relationships: dict[str, str] = Field(default_factory=dict)
    speech_habits: list[str] = Field(default_factory=list)
    taboos: list[str] = Field(default_factory=list)
    voiceprint: str = "压抑受难纪实"


class CharacterBible(BaseModel):
    """Project-wide character bible and setting specification."""

    title: str
    world_setting: str = ""
    characters: list[CharacterProfile] = Field(default_factory=list)

    def get_character(self, name_or_alias: str) -> CharacterProfile | None:
        key = name_or_alias.strip()
        for char in self.characters:
            if char.name == key or key in char.aliases:
                return char
        return None


def load_character_bible(path: Path) -> CharacterBible:
    """Load a Character Bible YAML file into validated Pydantic models."""
    return CharacterBible.model_validate(load_yaml(path))


class BeatItem(BaseModel):
    """Single fragmentary story beat, prop micro-detail, twist, or subtext note."""

    beat_id: str
    type: BeatType = "detail"
    content: str
    order: int = 0
    taboo_words: list[str] = Field(default_factory=list)


class BeatCoverageItem(BaseModel):
    """Verification entry confirming whether a beat was landed in Stage-1 blocking."""

    beat_id: str
    type: str
    content: str
    covered: bool
    matched_anchors: list[str] = Field(default_factory=list)
    taboo_words: list[str] = Field(default_factory=list)
    taboo_violations: list[str] = Field(default_factory=list)


class SceneRecord(BaseModel):
    """Persistent state and generated file artifacts for a single scene."""

    scene_id: str
    title: str
    cast: list[str] = Field(default_factory=list)
    setting: str = ""
    beats: list[BeatItem] = Field(default_factory=list)
    character_snapshots: dict[str, str] = Field(default_factory=dict)
    summary: str = ""
    blocking_file: str | None = None
    final_file: str | None = None
    compare_html_file: str | None = None
    coverage_report: list[BeatCoverageItem] = Field(default_factory=list)


class WorkspaceState(BaseModel):
    """Root persistent workspace state saved at projects/<project>/workspace.json."""

    project_name: str
    bible: CharacterBible
    scenes: list[SceneRecord] = Field(default_factory=list)


def _extract_clause_anchor_groups(content: str, cast_names: list[str]) -> list[list[str]]:
    """Extract per-clause 2~3 char concrete anchors so omitted details are caught accurately."""
    stripped = _META_PREFIX_RE.sub("", content).strip()
    cast_set = {c.strip() for c in cast_names if c.strip()}
    cleaned = stripped
    for cname in sorted(cast_set, key=len, reverse=True):
        cleaned = cleaned.replace(cname, " ")

    raw_clauses = [c.strip() for c in re.split(r"[，。；、]+", cleaned) if c.strip()]
    if not raw_clauses:
        raw_clauses = [cleaned] if cleaned else []

    clause_groups: list[list[str]] = []
    for clause in raw_clauses:
        tokens = [t.strip() for t in _STOP_PARTICLES_RE.split(clause) if t.strip()]
        anchors: list[str] = []
        for tok in tokens:
            if len(tok) <= 1:
                continue
            if len(tok) <= 3:
                anchors.append(tok)
            else:
                for idx in range(0, len(tok) - 1):
                    anchors.append(tok[idx : idx + 2])
                for idx in range(0, len(tok) - 2, 2):
                    anchors.append(tok[idx : idx + 3])
        deduped = list(dict.fromkeys(anchors))
        if deduped:
            clause_groups.append(deduped)

    if not clause_groups and stripped:
        clause_groups.append([stripped[: min(4, len(stripped))]])
    return clause_groups[:3]


def _extract_beat_anchors(content: str, cast_names: list[str]) -> list[str]:
    """Flatten per-clause anchors into a single deduplicated anchor list."""
    flat: list[str] = []
    for grp in _extract_clause_anchor_groups(content, cast_names):
        flat.extend(grp)
    return list(dict.fromkeys(flat))


_DIALOGUE_SPEAKER_RE = re.compile(
    r"^\s*(?:\[角色[A-Z]\]|[^\s：:（）()#\[\]]{1,14})(?:（[^）\n]{1,28}）)?\s*[:：]\s*(.+)$"
)
_QUOTED_SPEECH_RE = re.compile(r"“([^”\n]+)”")
_EXPLICIT_TABOO_BRACKET_RE = re.compile(r"\[taboo\s*[:：]\s*([^\]\n]+)\]", re.IGNORECASE)
_EXPLICIT_TABOO_LABEL_RE = re.compile(r"(?:禁言词?|禁词)\s*[:：]\s*([^；。\n]+)")
_SUBTEXT_PIVOT_RE = re.compile(
    r"(?:，|；)?\s*(?:但|却|然而|反而|全程只字不提|只字不提|绝口不提|绝不提起|故意只问|只问)"
)
_TABOO_STOP_WORDS = {
    "已经", "早已", "其实", "认出", "注意到", "注意", "发现", "看见", "看到", "察觉",
    "知道", "藏着", "记住", "死者", "对方", "那枚", "那道", "那个", "边缘", "二次",
    "粘合", "东西", "事情", "真实", "线索", "细节",
}


def extract_spoken_dialogue_lines(text: str) -> list[str]:
    """Extract only spoken dialogue text from a script or draft, ignoring pure camera directions."""
    if not text:
        return []
    spoken: list[str] = []
    cleaned = re.sub(r"<!--[\s\S]*?-->", "", text)
    for raw_line in cleaned.splitlines():
        ln = raw_line.strip()
        if not ln or ln.startswith("#"):
            continue
        if (ln.startswith("（") and ln.endswith("）")) or (ln.startswith("[") and ln.endswith("]")):
            # Ignore pure camera-direction or cue bracket lines
            if not _DIALOGUE_SPEAKER_RE.match(ln):
                continue
        m = _DIALOGUE_SPEAKER_RE.match(ln)
        if m:
            spoken.append(m.group(1).strip())
            continue
        quotes = _QUOTED_SPEECH_RE.findall(ln)
        if quotes:
            spoken.extend(q.strip() for q in quotes if q.strip())
    return spoken


def extract_subtext_taboo_words(
    content: str,
    cast_names: list[str],
    *,
    excluded_anchors: set[str] | None = None,
) -> list[str]:
    """Extract concrete hidden-clue nouns that characters must NOT speak aloud in dialogue."""
    if not content:
        return []

    explicit_m = _EXPLICIT_TABOO_BRACKET_RE.search(content) or _EXPLICIT_TABOO_LABEL_RE.search(content)
    if explicit_m:
        raw_items = re.split(r"[,，、/|\s]+", explicit_m.group(1).strip())
        return list(dict.fromkeys(w.strip() for w in raw_items if len(w.strip()) >= 2))

    body = _META_PREFIX_RE.sub("", _EXPLICIT_TABOO_BRACKET_RE.sub("", content)).strip()
    for cname in sorted({c.strip() for c in cast_names if c.strip()}, key=len, reverse=True):
        body = body.replace(cname, " ")

    parts = _SUBTEXT_PIVOT_RE.split(body, maxsplit=1)
    hidden_clause = parts[0].strip() if parts else body
    if not hidden_clause:
        return []

    excl = set(excluded_anchors or set())
    candidates: list[str] = []

    for pat in (
        r"(?:死者|对方)([\u4e00-\u9fff]{2,3})",
        r"的([\u4e00-\u9fff]{2,3})(?:$|，|。|；|\s)",
    ):
        for m in re.finditer(pat, hidden_clause):
            tok = m.group(1).strip()
            if tok and tok not in _TABOO_STOP_WORDS and tok not in excl:
                candidates.append(tok)

    if candidates:
        return list(dict.fromkeys(candidates[:3]))

    # Fallback: scan cleaned tokens in hidden_clause from right to left for concrete nouns
    raw_toks = [t.strip() for t in _STOP_PARTICLES_RE.split(hidden_clause) if t.strip()]
    for tok in reversed(raw_toks):
        cleaned_tok = tok
        for sw in sorted(_TABOO_STOP_WORDS, key=len, reverse=True):
            cleaned_tok = cleaned_tok.replace(sw, " ").strip()
        for piece in re.split(r"\s+", cleaned_tok):
            if 2 <= len(piece) <= 4 and piece not in _TABOO_STOP_WORDS and piece not in excl:
                candidates.append(piece)
                break
        if candidates:
            break
    return list(dict.fromkeys(candidates[:3]))


def _extract_subtext_surface_clause(content: str) -> str:
    """Extract the deflection / surface-behavior clause after contrast pivots in a subtext beat."""
    body = _META_PREFIX_RE.sub("", _EXPLICIT_TABOO_BRACKET_RE.sub("", content)).strip()
    parts = _SUBTEXT_PIVOT_RE.split(body)
    if len(parts) < 2:
        return ""
    tail = "，".join(p.strip() for p in parts[1:] if p.strip())
    tail = re.sub(r"^(?:全程只字不提|只字不提|绝口不提|绝不提起|不提此事)[，、\s]*", "", tail).strip()
    return tail


class StoryWorkspace:
    """Manages incremental beat intake, scene ordering, and persistent project state."""

    def __init__(self, project_dir: Path, state: WorkspaceState) -> None:
        self.project_dir = project_dir
        self.state = state
        self.workspace_file = project_dir / "workspace.json"

    def save(self) -> Path:
        self.project_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.workspace_file.with_suffix(".json.tmp")
        tmp_path.write_text(
            self.state.model_dump_json(indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(self.workspace_file)
        return self.workspace_file

    @classmethod
    def init_project(
        cls,
        project_name: str,
        bible_path: Path,
        *,
        projects_root: Path | None = None,
    ) -> StoryWorkspace:
        root = projects_root or (DEFAULT_PROJECT_ROOT / "projects")
        project_dir = root / project_name
        bible = load_character_bible(bible_path)
        state = WorkspaceState(project_name=project_name, bible=bible, scenes=[])
        ws = cls(project_dir=project_dir, state=state)
        ws.save()
        return ws

    @classmethod
    def load(
        cls,
        project_name: str,
        *,
        projects_root: Path | None = None,
    ) -> StoryWorkspace:
        root = projects_root or (DEFAULT_PROJECT_ROOT / "projects")
        project_dir = root / project_name
        ws_file = project_dir / "workspace.json"
        if not ws_file.exists():
            raise FileNotFoundError(f"Workspace not found: {ws_file}")
        state = WorkspaceState.model_validate_json(ws_file.read_text(encoding="utf-8"))
        return cls(project_dir=project_dir, state=state)

    def get_scene(self, scene_id: str) -> SceneRecord:
        for scene in self.state.scenes:
            if scene.scene_id == scene_id:
                return scene
        raise KeyError(f"Scene '{scene_id}' not found in project '{self.state.project_name}'")

    def create_scene(
        self,
        scene_id: str,
        title: str,
        cast: list[str],
        setting: str,
        *,
        character_snapshots: dict[str, str] | None = None,
    ) -> SceneRecord:
        clean_cast = [c.strip() for c in cast if c.strip()]
        for existing in self.state.scenes:
            if existing.scene_id == scene_id:
                existing.title = title
                existing.cast = clean_cast
                existing.setting = setting
                if character_snapshots:
                    existing.character_snapshots.update(character_snapshots)
                self.save()
                return existing

        scene = SceneRecord(
            scene_id=scene_id,
            title=title,
            cast=clean_cast,
            setting=setting,
            character_snapshots=character_snapshots or {},
        )
        self.state.scenes.append(scene)
        self.save()
        return scene

    def _next_beat_id(self, scene: SceneRecord) -> str:
        existing_nums = []
        for b in scene.beats:
            m = re.match(r"^B(\d+)$", b.beat_id)
            if m:
                existing_nums.append(int(m.group(1)))
        nxt = (max(existing_nums) + 1) if existing_nums else (len(scene.beats) + 1)
        return f"B{nxt:02d}"

    def add_beat(
        self,
        scene_id: str,
        beat_type: BeatType,
        content: str,
        *,
        taboo_words: list[str] | None = None,
    ) -> BeatItem:
        scene = self.get_scene(scene_id)
        item = BeatItem(
            beat_id=self._next_beat_id(scene),
            type=beat_type,
            content=content.strip(),
            order=len(scene.beats),
            taboo_words=[w.strip() for w in (taboo_words or []) if w.strip()],
        )
        scene.beats.append(item)
        self.save()
        return item

    def edit_beat(
        self,
        scene_id: str,
        beat_id: str,
        *,
        content: str | None = None,
        beat_type: BeatType | None = None,
        taboo_words: list[str] | None = None,
    ) -> BeatItem:
        scene = self.get_scene(scene_id)
        for beat in scene.beats:
            if beat.beat_id == beat_id:
                if content is not None:
                    beat.content = content.strip()
                if beat_type is not None:
                    beat.type = beat_type
                if taboo_words is not None:
                    beat.taboo_words = [w.strip() for w in taboo_words if w.strip()]
                self.save()
                return beat
        raise KeyError(f"Beat '{beat_id}' not found in scene '{scene_id}'")

    def remove_beat(self, scene_id: str, beat_id: str) -> None:
        scene = self.get_scene(scene_id)
        before = len(scene.beats)
        scene.beats = [b for b in scene.beats if b.beat_id != beat_id]
        if len(scene.beats) == before:
            raise KeyError(f"Beat '{beat_id}' not found in scene '{scene_id}'")
        for idx, b in enumerate(scene.beats):
            b.order = idx
        self.save()

    def reorder_beats(self, scene_id: str, ordered_beat_ids: list[str]) -> list[BeatItem]:
        scene = self.get_scene(scene_id)
        by_id = {b.beat_id: b for b in scene.beats}
        reordered: list[BeatItem] = []
        seen: set[str] = set()
        for bid in ordered_beat_ids:
            clean_id = bid.strip()
            if clean_id not in by_id:
                raise KeyError(f"Unknown beat_id '{clean_id}' in scene '{scene_id}'")
            if clean_id not in seen:
                reordered.append(by_id[clean_id])
                seen.add(clean_id)
        for b in scene.beats:
            if b.beat_id not in seen:
                reordered.append(b)
        for idx, b in enumerate(reordered):
            b.order = idx
        scene.beats = reordered
        self.save()
        return scene.beats

    def import_notes_markdown(self, scene_id: str, notes_path: Path) -> list[BeatItem]:
        """Parse fragmentary Markdown notes/bullets into typed BeatItems in the scene inbox."""
        scene = self.get_scene(scene_id)
        raw_lines = notes_path.read_text(encoding="utf-8").splitlines()
        current_section_type: BeatType = "detail"
        added: list[BeatItem] = []

        heading_type_map: list[tuple[tuple[str, ...], BeatType]] = [
            (("流程", "flow", "剧情"), "flow"),
            (("潜台词", "subtext", "暗线"), "subtext"),
            (("转折", "twist", "突变"), "twist"),
            (("道具", "prop", "物品"), "prop"),
            (("细节", "detail", "动作", "神态"), "detail"),
        ]
        prefix_type_map: dict[str, BeatType] = {
            "flow": "flow",
            "detail": "detail",
            "subtext": "subtext",
            "twist": "twist",
            "prop": "prop",
            "核心流程": "flow",
            "流程": "flow",
            "细碎细节": "detail",
            "细节": "detail",
            "潜台词": "subtext",
            "转折": "twist",
            "道具": "prop",
        }

        for raw_line in raw_lines:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                lowered = line.lstrip("#").strip().lower()
                for kws, btype in heading_type_map:
                    if any(kw in lowered for kw in kws):
                        current_section_type = btype
                        break
                continue

            # Strip markdown list markers
            item_text = re.sub(r"^(?:[-*+]|\d+\.)\s+", "", line).strip()
            if not item_text:
                continue

            chosen_type: BeatType = current_section_type
            parsed_taboos: list[str] = []
            tab_m = _EXPLICIT_TABOO_BRACKET_RE.search(item_text)
            if tab_m:
                parsed_taboos = [
                    w.strip() for w in re.split(r"[,，、/|\s]+", tab_m.group(1).strip()) if w.strip()
                ]
                item_text = _EXPLICIT_TABOO_BRACKET_RE.sub("", item_text).strip()

            bracket_m = re.match(r"^\[(flow|detail|subtext|twist|prop)\]\s*(.+)$", item_text, re.IGNORECASE)
            cn_m = re.match(r"^(核心流程|流程|细碎细节|细节|潜台词|转折|道具)\s*[:：]\s*(.+)$", item_text)
            if bracket_m:
                chosen_type = prefix_type_map[bracket_m.group(1).lower()]
                item_text = bracket_m.group(2).strip()
            elif cn_m:
                chosen_type = prefix_type_map[cn_m.group(1)]
                item_text = item_text

            beat = BeatItem(
                beat_id=self._next_beat_id(scene),
                type=chosen_type,
                content=item_text,
                order=len(scene.beats),
                taboo_words=parsed_taboos,
            )
            scene.beats.append(beat)
            added.append(beat)

        self.save()
        return added

    def get_resolved_taboo_words(self, scene_id: str, beat: BeatItem) -> list[str]:
        """Resolve explicit or auto-inferred subtext taboo words for a beat."""
        scene = self.get_scene(scene_id)
        if beat.type != "subtext":
            return list(beat.taboo_words)
        if beat.taboo_words:
            return list(beat.taboo_words)
        non_subtext_anchors: set[str] = set()
        for other in scene.beats:
            if other.type != "subtext":
                non_subtext_anchors.update(_extract_beat_anchors(other.content, scene.cast))
        return extract_subtext_taboo_words(
            beat.content, scene.cast, excluded_anchors=non_subtext_anchors
        )

    def evaluate_beat_coverage(
        self, scene_id: str, draft_text: str
    ) -> list[BeatCoverageItem]:
        """Verify flow/detail/prop/twist clause grounding AND subtext Taboo Lock."""
        scene = self.get_scene(scene_id)
        non_subtext_anchors: set[str] = set()
        for other in scene.beats:
            if other.type != "subtext":
                non_subtext_anchors.update(_extract_beat_anchors(other.content, scene.cast))

        spoken_text = "\n".join(extract_spoken_dialogue_lines(draft_text))
        report: list[BeatCoverageItem] = []

        for beat in scene.beats:
            explicit_tag = f"[{beat.beat_id}]" in draft_text
            if beat.type == "subtext":
                eff_taboos = (
                    list(beat.taboo_words)
                    if beat.taboo_words
                    else extract_subtext_taboo_words(
                        beat.content, scene.cast, excluded_anchors=non_subtext_anchors
                    )
                )
                violations = [tw for tw in eff_taboos if tw and tw in spoken_text]
                surface_clause = _extract_subtext_surface_clause(beat.content)
                matched: list[str] = []
                if surface_clause:
                    surface_groups = _extract_clause_anchor_groups(surface_clause, scene.cast)
                    surface_ok = bool(surface_groups)
                    for grp in surface_groups:
                        hits = [a for a in grp if a in draft_text]
                        if not hits:
                            surface_ok = False
                        else:
                            matched.extend(hits[:3])
                else:
                    surface_ok = True
                if explicit_tag and beat.beat_id not in matched:
                    matched.append(beat.beat_id)

                covered = (len(violations) == 0) and (explicit_tag or surface_ok)
                report.append(
                    BeatCoverageItem(
                        beat_id=beat.beat_id,
                        type=beat.type,
                        content=beat.content,
                        covered=covered,
                        matched_anchors=list(dict.fromkeys(matched)),
                        taboo_words=eff_taboos,
                        taboo_violations=violations,
                    )
                )
                continue

            clause_groups = _extract_clause_anchor_groups(beat.content, scene.cast)
            matched = []
            clauses_ok = bool(clause_groups)
            for grp in clause_groups:
                grp_hits = [a for a in grp if a in draft_text]
                if not grp_hits:
                    clauses_ok = False
                else:
                    matched.extend(grp_hits[:3])

            if explicit_tag and beat.beat_id not in matched:
                matched.append(beat.beat_id)

            report.append(
                BeatCoverageItem(
                    beat_id=beat.beat_id,
                    type=beat.type,
                    content=beat.content,
                    covered=explicit_tag or clauses_ok,
                    matched_anchors=list(dict.fromkeys(matched)),
                )
            )
        scene.coverage_report = report
        self.save()
        return report

    def build_role_anonymization(
        self,
        scene_id: str,
        voiceprints_yaml_path: Path | None = None,
    ) -> tuple[dict[str, str], dict[str, str], str]:
        """Temporarily map original cast -> [角色A..Z] and render [出场人设与声纹卡]."""
        scene = self.get_scene(scene_id)
        vp_path = voiceprints_yaml_path or (DEFAULT_PROJECT_ROOT / "configs" / "pm_voiceprints.yaml")
        vp_data = load_yaml(vp_path) if vp_path.exists() else {}
        slots: dict[str, Any] = vp_data.get("slots", {}) or {}

        forward_map: dict[str, str] = {}
        reverse_map: dict[str, str] = {}
        for idx, name in enumerate(scene.cast):
            suffix = _ROLE_LABELS[idx] if idx < len(_ROLE_LABELS) else f"_{idx + 1}"
            alias = f"[角色{suffix}]"
            forward_map[name] = alias
            reverse_map[alias] = name

        # Also map any character aliases when swapping names back or forward
        alias_forward = dict(forward_map)
        for name, role_tok in forward_map.items():
            char_prof = self.state.bible.get_character(name)
            if char_prof:
                for al in char_prof.aliases:
                    if al.strip():
                        alias_forward[al.strip()] = role_tok

        def _anonymize_str(txt: str) -> str:
            res = txt
            for real_name in sorted(alias_forward.keys(), key=len, reverse=True):
                res = res.replace(real_name, alias_forward[real_name])
            return res

        card_lines = ["[出场人设与声纹卡]"]
        for name in scene.cast:
            role_tok = forward_map[name]
            prof = self.state.bible.get_character(name)
            vp_name = prof.voiceprint if prof else "压抑受难纪实"
            slot_spec = slots.get(vp_name, {}) if isinstance(slots, dict) else {}
            anchor = str(slot_spec.get("style_anchor", ""))
            micro = _anonymize_str(prof.core_persona) if (prof and prof.core_persona) else str(
                slot_spec.get("default_micro_persona", "保持克制冷静质感")
            )
            habits = "；".join(_anonymize_str(h) for h in prof.speech_habits) if prof else ""
            habit_seg = f"｜习惯：{habits}" if habits else ""
            anchor_seg = f"（{anchor}）" if anchor else ""
            card_lines.append(f"- {role_tok}｜声纹：{vp_name}{anchor_seg}｜微人设：{micro}{habit_seg}")

        return alias_forward, reverse_map, "\n".join(card_lines)

    def get_previous_sliding_context(
        self, scene_id: str, *, max_chars: int = 250
    ) -> tuple[list[str], str]:
        """Collect summaries of prior scenes and the last max_chars of the immediate predecessor."""
        prior_summaries: list[str] = []
        prev_scene: SceneRecord | None = None
        for sc in self.state.scenes:
            if sc.scene_id == scene_id:
                break
            summary_txt = sc.summary.strip() or f"{sc.title}（{'、'.join(sc.cast)}）"
            prior_summaries.append(f"{sc.scene_id} {sc.title}：{summary_txt}")
            prev_scene = sc

        prev_tail = ""
        if prev_scene is not None:
            candidate_file = prev_scene.final_file or prev_scene.blocking_file
            if candidate_file:
                p = Path(candidate_file)
                if not p.is_absolute():
                    p = self.project_dir / p
                if p.exists():
                    text = re.sub(r"<!--[\s\S]*?-->\s*$", "", p.read_text(encoding="utf-8")).strip()
                    if text and max_chars > 0:
                        prev_tail = text[-max_chars:]
        return prior_summaries, prev_tail
