"""Heterogeneous corpus extractors and dramatic punctuation normalizers for Project Moon trilogy."""

from __future__ import annotations

import hashlib
import html
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TAG_MONOLOGUE_PREFIX = "【档案与独白书页】"
TAG_ARCHIVE = "【档案与独白书页】冷峻观察档案"
TAG_NARRATIVE = "【档案与独白书页】深层独白书页"
TAG_ENSEMBLE = "【剧本渲染：箱庭群像交锋】"

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_ANNOTATION_ARROW_RE = re.compile(r"(?m)^[ \t]*[→➔➜➤]+\s*")
_PURE_INTERJECTION_CHARS_RE = re.compile(
    r"[唔呜呼咕呃哈啊哦嗯嘿咳咿呀哇唉嘶啧滴答布隆~～…—。，、？！!?\.\-\s]+"
)
_HARD_GRUNT_RE = re.compile(r"(?:唔唔|咕哇|呼呼呼|嗯~|咿呀|呜呜呜)")
_DANGLING_BAD_ENDING_RE = re.compile(r"(?:的|的……|的。|在|着|了，|：)$")

_KOREAN_MODEL_MAP: list[tuple[str, str]] = [
    ("베르길리우스", "维吉里乌斯"),
    ("이상", "李箱"),
    ("파우스트", "浮士德"),
    ("돈키호테", "堂吉诃德"),
    ("료슈", "良秀"),
    ("뫼르소", "默尔索"),
    ("홍루", "鸿璐"),
    ("히스클리프", "希斯克利夫"),
    ("이스마엘", "以实玛利"),
    ("로쟈", "罗佳"),
    ("싱클레어", "辛克莱"),
    ("오티스", "奥提斯"),
    ("그레고르", "格里高尔"),
    ("단테", "但丁"),
    ("카론", "卡戎"),
]


def _resolve_limbus_speaker(raw_teller: str, raw_model: str) -> str | None:
    """Resolve Chinese speaker name from teller or Korean model key without leaking Hangul."""
    teller = clean_rich_text(raw_teller).strip()
    if teller and teller not in {"旁白", "Narrator", "none", "null", "???"}:
        if not _HANGUL_RE.search(teller):
            return teller
    model = clean_rich_text(raw_model).strip()
    if model and model not in {"旁白", "Narrator", "none", "null"}:
        for kr_prefix, cn_name in _KOREAN_MODEL_MAP:
            if model.startswith(kr_prefix):
                return cn_name
        if not _HANGUL_RE.search(model):
            return model
    return None

# Rich-text / Unity TMP / XML control tags cleanup
_RUBY_RT_RP_RE = re.compile(r"<(?:rt|rp)\b[^>]*>[\s\S]*?</(?:rt|rp)>", re.IGNORECASE)
_RUBY_WRAP_RE = re.compile(r"</?(?:ruby|rb)(?:=[^<>]*)?\s*/?>", re.IGNORECASE)
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_UNITY_TMP_TAG_RE = re.compile(
    r"</?(?:color|size|i|b|u|s|mark|alpha|cspace|font|indent|line-height|"
    r"margin|mspace|nobr|page|pos|space|sprite|style|sub|sup|voffset|width|"
    r"align|allcaps|lowercase|smallcaps|uppercase)(?:=[^<>]*)?\s*/?>",
    re.IGNORECASE,
)
_HEX_COLOR_SHORTHAND_RE = re.compile(r"</?#[0-9A-Fa-f]{3,8}>")

# Dramatic punctuation helpers
_PROTECTED_SPAN_RE = re.compile(
    r"【[^】\n]+】|\[(?:角色[A-Z]|场景：[^\]\n]+|叙述视角)\]|⟪[A-Z0-9_]+_\d+⟫"
)
_LEADING_PAUSE_RE = re.compile(r"(?m)^([ \t]*)(……+|——+)")
_DOUBLE_ELLIPSIS_RUN_RE = re.compile(r"(?:\.\s*){3,}|…{2,}")
_SINGLE_ELLIPSIS_RE = re.compile(r"(?<!…)…(?!…)")
_DOUBLE_DASH_RE = re.compile(r"--+")
_DECIMAL_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)+(?![\d.])")
_TIME_OR_RATIO_RE = re.compile(r"(?<![A-Za-z0-9_])\d{1,2}:\d{2}(?::\d{2})?(?![A-Za-z0-9_])")
_HALFWIDTH_PUNCT_MAP = {
    ",": "，",
    ";": "；",
    ":": "：",
    "?": "？",
    "!": "！",
}

# Lobotomy & Ruina combat/stat mechanic filters
_LOBOTOMY_MECHANIC_PATTERNS = [
    re.compile(r"逆卡巴拉计数器"),
    re.compile(r"工作成功率"),
    re.compile(r"工作结果(?:为|处于)?[“\"']?(?:优|良|差)"),
    re.compile(r"\bPE-?Box\b", re.IGNORECASE),
    re.compile(r"造成\s*[\d~～\-]+\s*点?(?:物理|精神|侵蚀|灵魂)?伤害"),
    re.compile(r"(?:物理|精神|侵蚀|灵魂)伤害\s*[:：]?\s*\d+"),
    re.compile(r"(?:勇气|谨慎|自律|正义)等级\s*(?:达到|低于|高于|[≤≥<>]\s*\d+)"),
    re.compile(r"移动速度(?:提高|降低)\s*\d+%"),
    re.compile(r"E\.?G\.?O(?:武器|护甲|饰品)"),
    re.compile(r"(?:攻击|移动)速度"),
    re.compile(r"工作时间(?:减少|增加)"),
    re.compile(r"融毁等级"),
    re.compile(r"镇压奖励"),
    re.compile(r"防御抗性"),
]

_LOBOTOMY_SKIP_FILENAME_PREFIXES = (
    "ui",
    "tutorial",
    "manual",
    "system",
    "agent",
    "tooltip",
    "equipment",
)

_RUINA_COMBAT_ROOT_TAGS = {
    "BattleCardAbilityDescRoot",
    "BattleCardDescRoot",
    "PassiveDescRoot",
    "AbnormalityCardDescRoot",
    "CombatDialogRoot",
    "EffectTextRoot",
    "StageNameRoot",
    "DropBookNameRoot",
    "CardDropTableRoot",
    "TipRoot",
    "UIRoot",
    "CharacterNameRoot",
}
_RUINA_COMBAT_ROOT_TAGS_LOWER = {t.lower() for t in _RUINA_COMBAT_ROOT_TAGS}

_RUINA_MECHANIC_PATTERNS = [
    re.compile(r"拼点(?:胜利|失败)"),
    re.compile(r"(?:进攻|防御|反击|闪避|招架)型?骰子"),
    re.compile(r"\[(?:使用时|战斗开始|命中时|拼点开始|回合结束|装备时)\]"),
    re.compile(
        r"(?:施加|获得|赋予)\s*\d+\s*层(?:流血|烧伤|麻痹|易损|虚弱|破绽|束缚|妖灵|腐蚀|震颤|沉沦|破裂|充能|强壮|忍耐|守护)"
    ),
    re.compile(r"光芒回复|回复\s*\d+\s*点光芒"),
    re.compile(r"抽取\s*\d+\s*张书页"),
    re.compile(r"混乱抗性|体力回复\s*\d+"),
]


@dataclass
class RawSceneChunk:
    """Unified intermediate representation extracted from any Project Moon trilogy source file."""

    raw_id: str
    source_game: str
    source_file: str
    tag: str
    title: str
    speakers: list[str] = field(default_factory=list)
    text: str = ""
    turn_count: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


def strip_annotation_arrows(text: str) -> str:
    """Remove leading observation-log annotation arrows such as '→ '."""
    return _ANNOTATION_ARROW_RE.sub("", text) if text else ""


def is_onomatopoeia_or_junk_line(text: str) -> bool:
    """Return True if line consists mostly of grunts/onomatopoeia/punctuation noise."""
    stripped = text.strip()
    if not stripped:
        return True
    if _HARD_GRUNT_RE.search(stripped):
        return True
    core = _PURE_INTERJECTION_CHARS_RE.sub("", stripped)
    # Require >= 2 substantive non-interjection chars (keeps '……是吗。' with '是吗', drops '……嗯。')
    return len(core) < 2


def has_broken_sentence_ending(text: str) -> bool:
    """Return True if chunk ends mid-clause or has unbalanced Chinese dialogue quotes."""
    stripped = text.strip()
    if not stripped:
        return True
    if _DANGLING_BAD_ENDING_RE.search(stripped):
        return True
    return stripped.count("“") != stripped.count("”")


def clean_rich_text(text: str) -> str:
    """Strip Unity TMP/XML rich-text markup (<color>, <i>, <size>, <ruby>) cleanly."""
    if not text:
        return ""
    cleaned = html.unescape(text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _BR_RE.sub("\n", cleaned)
    cleaned = _RUBY_RT_RP_RE.sub("", cleaned)
    cleaned = _RUBY_WRAP_RE.sub("", cleaned)
    cleaned = _UNITY_TMP_TAG_RE.sub("", cleaned)
    cleaned = _HEX_COLOR_SHORTHAND_RE.sub("", cleaned)
    cleaned = strip_annotation_arrows(cleaned)
    # Collapse excess spaces inside lines while preserving leading indents/newlines
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln != "" or False).strip()


def normalize_script_typography(text: str) -> str:
    """Normalize script text to clean Chinese punctuation while preserving ……, ——, ？！, and line-leading pauses."""
    if not text:
        return ""

    working = clean_rich_text(text)
    if not working:
        return ""

    sentinels: dict[str, str] = {}
    counter = 0

    def _shield(value: str) -> str:
        nonlocal counter
        tok = f"\uE010P{counter}\uE011"
        counter += 1
        sentinels[tok] = value
        return tok

    # Normalize multi-dot/multi-dash forms first, then shield dramatic pauses verbatim.
    working = _DOUBLE_ELLIPSIS_RUN_RE.sub("……", working)
    working = _SINGLE_ELLIPSIS_RE.sub("……", working)
    working = _DOUBLE_DASH_RE.sub("——", working)

    working = _PROTECTED_SPAN_RE.sub(lambda m: _shield(m.group(0)), working)
    working = re.sub(r"……+|——+", lambda m: _shield(m.group(0)), working)
    working = _DECIMAL_RE.sub(lambda m: _shield(m.group(0)), working)
    working = _TIME_OR_RATIO_RE.sub(lambda m: _shield(m.group(0)), working)

    # Preserve combo gasps consistently in fullwidth form.
    working = working.replace("?!", "？！").replace("!?", "！？")

    if _CJK_RE.search(working):
        working = re.sub(
            r"[,;:?!]", lambda m: _HALFWIDTH_PUNCT_MAP[m.group(0)], working
        )
        working = working.replace("(", "（").replace(")", "）")
        working = re.sub(
            r"(?<=[\u4e00-\u9fff）】」”\uE011])\.(?=\s*(?:$|[\n\r\u4e00-\u9fff\uE010（【「“]))",
            "。",
            working,
        )
        working = re.sub(r"(?<=[\u4e00-\u9fff])\.(?!\.)", "。", working)

    # Restore protected pauses/tags in reverse insertion order.
    for tok in reversed(list(sentinels.keys())):
        working = working.replace(tok, sentinels[tok])

    # Tidy spaces touching standard Chinese punctuation WITHOUT touching …… or ——.
    working = re.sub(r"[ \t]+([，。；：？！）】」”])", r"\1", working)
    working = re.sub(r"([，。；：？！（【「“])[ \t]+", r"\1", working)
    return "\n".join(line.strip() for line in working.splitlines() if line.strip()).strip()


def is_lobotomy_mechanic_line(text: str) -> bool:
    """Return True if text is a Lobotomy Corp mechanic/stat rule rather than narrative prose."""
    return any(pat.search(text) for pat in _LOBOTOMY_MECHANIC_PATTERNS)


def is_ruina_combat_mechanic(text: str) -> bool:
    """Return True if text describes Library of Ruina combat dice/status mechanics."""
    return any(pat.search(text) for pat in _RUINA_MECHANIC_PATTERNS)


_STAGE_SPEAKER_LINE_RE = re.compile(r"^(\[角色[A-Z]\]|[^\s：:（）()]{1,14})：([\s\S]*)$")
_STAGE_SPEAKER_ADVERB_RE = re.compile(
    r"^(\[角色[A-Z]\]|[^\s：:（）()]{1,14})（[^）\n]{1,28}）\s*："
)
_SCENE_BRACKET_RE = re.compile(r"^\[场景：([^\]]+)\]$")


def normalize_stage_script_format(text: str) -> str:
    """Normalize ensemble dialogue into canonical Camera-Only stage script format."""
    if not text:
        return ""
    out_lines: list[str] = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        scene_m = _SCENE_BRACKET_RE.match(ln)
        if scene_m:
            out_lines.append(f"（场景：{scene_m.group(1).strip()}）")
            continue
        if ln.startswith("#") or (ln.startswith("⟪") and ln.endswith("⟫")):
            out_lines.append(ln)
            continue

        ln = _STAGE_SPEAKER_ADVERB_RE.sub(r"\1：", ln)
        spk_m = _STAGE_SPEAKER_LINE_RE.match(ln)
        if spk_m:
            speaker = spk_m.group(1).strip()
            body = spk_m.group(2).strip()
            if (
                len(body) >= 2
                and body.startswith("“")
                and body.endswith("”")
                and "“" not in body[1:-1]
                and "”" not in body[1:-1]
            ):
                body = body[1:-1].strip()
            out_lines.append(f"{speaker}：{body}")
        elif ln.startswith("（") and ln.endswith("）"):
            out_lines.append(ln)
        else:
            stripped = ln.strip("（）")
            out_lines.append(f"（{stripped}）")
    return "\n".join(out_lines).strip()


def compute_dialogue_literary_metrics(text: str) -> dict[str, float]:
    """Compute average turn length, short exclamation ratio, and dialogue turn ratio."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return {
            "avg_turn_chars": 0.0,
            "short_exclamation_ratio": 1.0,
            "dialogue_turn_ratio": 0.0,
        }
    total_chars = 0
    short_excl = 0
    speaker_lines = 0
    for ln in lines:
        m = _STAGE_SPEAKER_LINE_RE.match(ln)
        if m:
            speaker_lines += 1
            body = m.group(2).strip()
        else:
            body = ln.strip("（）")
        total_chars += len(body)
        if len(body) < 12 and (body.endswith("！") or body.endswith("？！") or body.endswith("！？")):
            short_excl += 1
    n = len(lines)
    return {
        "avg_turn_chars": round(total_chars / n, 2),
        "short_exclamation_ratio": round(short_excl / n, 4),
        "dialogue_turn_ratio": round(speaker_lines / n, 4),
    }


def _attach_prev_context(
    chunks: list[RawSceneChunk], *, max_chars: int = 250
) -> list[RawSceneChunk]:
    """Attach immediate predecessor tail text/speakers for sliding-window anti-echo training."""
    for idx in range(1, len(chunks)):
        prev = chunks[idx - 1]
        if prev.text.strip():
            chunks[idx].meta["prev_chunk_raw_text"] = prev.text.strip()[-max_chars:]
            chunks[idx].meta["prev_chunk_speakers"] = list(prev.speakers)
    return chunks


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _node_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return "".join(elem.itertext()).strip()


def _find_child_text(elem: ET.Element, names: set[str]) -> str:
    """Case-insensitive lookup of the first matching direct child element's text."""
    for child in elem:
        if _strip_ns(child.tag).lower() in names:
            txt = _node_text(child)
            if txt:
                return txt
    return ""


def _find_attr_ci(elem: ET.Element, names: set[str]) -> str:
    """Case-insensitive attribute lookup on an XML element."""
    for k, v in elem.attrib.items():
        if k.lower() in names and str(v).strip():
            return str(v).strip()
    return ""


def _detect_source_game(path: Path) -> str:
    lower_parts = [p.lower() for p in path.parts]
    if "lobotomy_cn" in lower_parts or "lobotomy" in lower_parts:
        return "lobotomy_cn"
    if "ruina_cn" in lower_parts or "ruina" in lower_parts:
        return "ruina_cn"
    if "limbus_zero" in lower_parts or "limbus" in lower_parts:
        return "limbus_zero"
    if path.suffix.lower() == ".json":
        return "limbus_zero"
    try:
        root = ET.parse(path).getroot()
        root_tag = _strip_ns(root.tag).lower()
        if root_tag in {"bookdescroot", "scenarioroot", "battlecardabilitydescroot"}:
            return "ruina_cn"
        if root.find(".//BookDesc") is not None or root.find(".//TextList") is not None:
            return "ruina_cn"
    except ET.ParseError:
        pass
    return "lobotomy_cn"


def _make_raw_id(game: str, path: Path, idx: int, text: str) -> str:
    digest = hashlib.sha256(f"{game}:{path.name}:{idx}:{text}".encode("utf-8")).hexdigest()[:10]
    return f"{game}_{path.stem}_{idx:03d}_{digest}"


def _group_turns(
    turns: list[tuple[str | None, str]],
    *,
    min_turns: int = 8,
    max_turns: int = 16,
    max_chars: int = 900,
    min_chars: int = 80,
    stage_script_format: bool = True,
) -> list[tuple[list[str], str, int]]:
    """Group dialogue/narration lines into natural 8~16 turn scene chunks."""
    if not turns:
        return []

    groups: list[tuple[list[str], str, int]] = []
    cur_lines: list[str] = []
    cur_speakers: list[str] = []
    cur_len = 0

    def _flush() -> None:
        nonlocal cur_lines, cur_speakers, cur_len
        if not cur_lines:
            return
        body = "\n".join(cur_lines).strip()
        if stage_script_format:
            body = normalize_stage_script_format(body)
        if len(body) >= min_chars or not groups:
            groups.append((list(dict.fromkeys(cur_speakers)), body, len(cur_lines)))
        else:
            prev_spk, prev_body, prev_cnt = groups[-1]
            merged_spk = list(dict.fromkeys([*prev_spk, *cur_speakers]))
            combined = f"{prev_body}\n{body}"
            if stage_script_format:
                combined = normalize_stage_script_format(combined)
            groups[-1] = (merged_spk, combined, prev_cnt + len(cur_lines))
        cur_lines = []
        cur_speakers = []
        cur_len = 0

    for speaker, content in turns:
        if is_onomatopoeia_or_junk_line(content):
            continue
        if speaker:
            formatted = f"{speaker}：{content}"
        elif stage_script_format:
            scene_m = _SCENE_BRACKET_RE.match(content)
            if scene_m:
                formatted = f"（场景：{scene_m.group(1).strip()}）"
            elif content.startswith("（") and content.endswith("）"):
                formatted = content
            else:
                formatted = f"（{content.strip('（）')}）"
        else:
            formatted = content
        added_len = len(formatted) + (1 if cur_lines else 0)
        if cur_lines and (
            len(cur_lines) >= max_turns or (cur_len + added_len > max_chars and len(cur_lines) >= min_turns)
        ):
            _flush()
        elif cur_lines and cur_len + added_len > max_chars:
            _flush()

        cur_lines.append(formatted)
        if speaker:
            cur_speakers.append(speaker)
        cur_len += added_len

    _flush()
    return [g for g in groups if len(g[1]) >= min_chars]


def _merge_prose_paragraphs(
    paragraphs: list[str],
    *,
    min_chars: int = 100,
    max_chars: int = 900,
) -> list[str]:
    """Merge short adjacent narrative paragraphs up to max_chars."""
    clean_paras = [p.strip() for p in paragraphs if p.strip()]
    if not clean_paras:
        return []
    merged: list[str] = []
    buf = ""
    for para in clean_paras:
        if len(para) > max_chars:
            if buf:
                merged.append(buf)
                buf = ""
            # Split extra-long prose along sentence boundaries
            sents = [s for s in re.split(r"(?<=[。！？\n])", para) if s]
            sub_buf = ""
            for sent in sents:
                if sub_buf and len(sub_buf) + len(sent) > max_chars:
                    merged.append(sub_buf.strip())
                    sub_buf = sent
                else:
                    sub_buf += sent
            if sub_buf.strip():
                buf = sub_buf.strip()
            continue

        candidate = f"{buf}\n\n{para}" if buf else para
        if buf and len(candidate) > max_chars:
            merged.append(buf)
            buf = para
        else:
            buf = candidate

    if buf:
        if merged and len(buf) < min_chars and len(f"{merged[-1]}\n\n{buf}") <= max_chars:
            merged[-1] = f"{merged[-1]}\n\n{buf}"
        else:
            merged.append(buf)
    return [m for m in merged if len(m) >= min_chars]


def extract_lobotomy_xml(path: Path, *, min_chars: int = 80, max_chars: int = 900) -> list[RawSceneChunk]:
    """Extract Abnormality observation logs and Story dialogues from Lobotomy Corp CN XML."""
    stem_lower = path.stem.lower()
    if any(stem_lower.startswith(pref) for pref in _LOBOTOMY_SKIP_FILENAME_PREFIXES):
        return []

    root = ET.parse(path).getroot()
    chunks: list[RawSceneChunk] = []
    root_tag = _strip_ns(root.tag).lower()

    # Branch A: Story dialogue XML (dialogue/line/speech nodes with speaker attribution)
    dialogue_nodes = [
        el
        for el in root.iter()
        if _strip_ns(el.tag).lower() in {"dialogue", "dialog", "line", "speech", "say", "node"}
        and (
            bool(_find_attr_ci(el, {"speaker", "teller", "character", "name"}))
            or bool(_find_child_text(el, {"speaker", "teller", "text", "content", "dialog"}))
        )
    ]
    if dialogue_nodes and root_tag not in {"creature", "abnormality"}:
        turns: list[tuple[str | None, str]] = []
        for el in dialogue_nodes:
            spk = (
                _find_attr_ci(el, {"speaker", "teller", "character", "name"})
                or _find_child_text(el, {"speaker", "teller", "character", "name"})
            ).strip()
            body_raw = (
                _find_child_text(el, {"text", "content", "dialog"})
                or (_node_text(el) if len(list(el)) == 0 else "")
            )
            body = normalize_script_typography(body_raw)
            if not body or is_onomatopoeia_or_junk_line(body) or is_lobotomy_mechanic_line(body):
                continue
            speaker_norm = spk if spk and spk not in {"旁白", "None", "null", "???"} else None
            turns.append((speaker_norm, body))

        title_el = root.find(".//title")
        if title_el is None:
            title_el = root.find(".//Title")
        doc_title = _node_text(title_el) or path.stem
        for idx, (spks, body, turn_cnt) in enumerate(
            _group_turns(turns, min_chars=min_chars, max_chars=max_chars, stage_script_format=True)
        ):
            metrics = compute_dialogue_literary_metrics(body)
            chunks.append(
                RawSceneChunk(
                    raw_id=_make_raw_id("lobotomy_cn", path, idx, body),
                    source_game="lobotomy_cn",
                    source_file=path.name,
                    tag=TAG_ENSEMBLE,
                    title=doc_title,
                    speakers=spks,
                    text=body,
                    turn_count=turn_cnt,
                    meta={
                        "source_type": "lobotomy_story_xml",
                        "source_subtype": "lobotomy_story",
                        "modality": "stage_script",
                        **metrics,
                    },
                )
            )
        if chunks:
            return _attach_prev_context(chunks)

    # Branch B: Abnormality Archive / Observation XML
    archive_title = (
        _find_attr_ci(root, {"name", "title"})
        or _find_child_text(root, {"name", "title"})
        or _node_text(root.find(".//name"))
        or _node_text(root.find(".//title"))
        or path.stem
    )
    paras: list[str] = []
    narrative_tags = {
        "observe",
        "observation",
        "story",
        "narration",
        "desc",
        "record",
        "log",
        "specialtip",
        "management",
        "flavor",
        "text",
    }
    for el in root.iter():
        tname = _strip_ns(el.tag).lower()
        if tname in narrative_tags and len(list(el)) == 0:
            cleaned = normalize_script_typography(_node_text(el))
            if not cleaned or is_lobotomy_mechanic_line(cleaned) or is_onomatopoeia_or_junk_line(cleaned):
                continue
            if len(cleaned) >= 12:
                paras.append(cleaned)

    for idx, body in enumerate(
        _merge_prose_paragraphs(paras, min_chars=min_chars, max_chars=max_chars)
    ):
        metrics = compute_dialogue_literary_metrics(body)
        chunks.append(
            RawSceneChunk(
                raw_id=_make_raw_id("lobotomy_cn", path, idx, body),
                source_game="lobotomy_cn",
                source_file=path.name,
                tag=TAG_ARCHIVE,
                title=archive_title,
                speakers=[],
                text=body,
                turn_count=0,
                meta={
                    "source_type": "lobotomy_archive_xml",
                    "source_subtype": "lobotomy_archive",
                    "modality": "archive_monologue",
                    **metrics,
                },
            )
        )
    return _attach_prev_context(chunks)


def extract_ruina_xml(path: Path, *, min_chars: int = 80, max_chars: int = 900) -> list[RawSceneChunk]:
    """Extract Core Page Books and Reception Scenarios from Library of Ruina CN XML."""
    root = ET.parse(path).getroot()
    root_tag = _strip_ns(root.tag)
    if root_tag.lower() in _RUINA_COMBAT_ROOT_TAGS_LOWER:
        return []

    chunks: list[RawSceneChunk] = []

    # Branch A: Core Book Pages (<BookDescRoot> / <BookDesc>)
    book_nodes = [el for el in root.iter() if _strip_ns(el.tag).lower() == "bookdesc"]
    if book_nodes or root_tag.lower() == "bookdescroot":
        targets = book_nodes or [root]
        chunk_idx = 0
        book_max_chars = min(max_chars, 750)
        for book in targets:
            book_name = _find_child_text(book, {"bookname", "title", "name"}) or path.stem
            descs: list[str] = []
            for d_el in book.iter():
                if _strip_ns(d_el.tag).lower() == "desc":
                    cleaned = normalize_script_typography(_node_text(d_el))
                    if not cleaned or is_ruina_combat_mechanic(cleaned) or is_onomatopoeia_or_junk_line(cleaned):
                        continue
                    descs.append(cleaned)
            book_chunks: list[RawSceneChunk] = []
            for body in _merge_prose_paragraphs(descs, min_chars=min_chars, max_chars=book_max_chars):
                metrics = compute_dialogue_literary_metrics(body)
                book_chunks.append(
                    RawSceneChunk(
                        raw_id=_make_raw_id("ruina_cn", path, chunk_idx, body),
                        source_game="ruina_cn",
                        source_file=path.name,
                        tag=TAG_NARRATIVE,
                        title=book_name,
                        speakers=[],
                        text=body,
                        turn_count=0,
                        meta={
                            "source_type": "ruina_book_xml",
                            "source_subtype": "ruina_book",
                            "modality": "archive_monologue",
                            **metrics,
                        },
                    )
                )
                chunk_idx += 1
            chunks.extend(_attach_prev_context(book_chunks))
        return chunks

    # Branch B: StageChapter / Scenario Theater XML (supports lowercase & PascalCase XML nodes)
    turns: list[tuple[str | None, str]] = []
    for el in root.iter():
        tname = _strip_ns(el.tag).lower()
        if tname in {"dlg", "dialog", "line"}:
            teller = (
                _find_child_text(el, {"teller", "speaker", "writer", "character"})
                or _find_attr_ci(el, {"teller", "speaker", "writer", "character"})
            ).strip()
            content_raw = (
                _find_child_text(el, {"content", "dialog", "text"})
                or (_node_text(el) if len(list(el)) == 0 else "")
            )
            content = normalize_script_typography(content_raw)
            if not content or is_ruina_combat_mechanic(content) or is_onomatopoeia_or_junk_line(content):
                continue
            spk = teller if teller and teller not in {"旁白", "???", "？？？"} else None
            turns.append((spk, content))

    scene_title = (
        _find_child_text(root, {"title", "name"})
        or _node_text(root.find(".//title"))
        or _node_text(root.find(".//Title"))
        or path.stem
    )
    for idx, (spks, body, turn_cnt) in enumerate(
        _group_turns(turns, min_chars=min_chars, max_chars=max_chars, stage_script_format=True)
    ):
        metrics = compute_dialogue_literary_metrics(body)
        chunks.append(
            RawSceneChunk(
                raw_id=_make_raw_id("ruina_cn", path, idx, body),
                source_game="ruina_cn",
                source_file=path.name,
                tag=TAG_ENSEMBLE,
                title=scene_title,
                speakers=spks,
                text=body,
                turn_count=turn_cnt,
                meta={
                    "source_type": "ruina_scenario_xml",
                    "source_subtype": "ruina_scenario",
                    "modality": "stage_script",
                    **metrics,
                },
            )
        )
    return _attach_prev_context(chunks)


def extract_limbus_json(path: Path, *, min_chars: int = 80, max_chars: int = 900) -> list[RawSceneChunk]:
    """Extract StoryData AVG dialogues, P*.json identity stories, and AbnormalityGuides JSON logs."""
    fname_lower = path.name.lower()
    lower_parts = [p.lower() for p in path.parts]
    is_story_file = (
        "storydata" in lower_parts
        or "personalities" in lower_parts
        or bool(re.match(r"^[sep]\d+", fname_lower))
    )
    is_abno_name = fname_lower.startswith("abnormalityguides") or "abnormality" in fname_lower
    if not (is_story_file or is_abno_name):
        return []

    payload = json.loads(path.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = []
    if isinstance(payload, dict) and isinstance(payload.get("dataList"), list):
        entries = [e for e in payload["dataList"] if isinstance(e, dict)]
    elif isinstance(payload, list):
        entries = [e for e in payload if isinstance(e, dict)]

    if not entries:
        return []

    chunks: list[RawSceneChunk] = []

    # Branch A: AbnormalityGuides observation logs
    is_abno_guide = is_abno_name or any(
        "storylist" in {str(k).lower() for k in e.keys()} or "clue" in {str(k).lower() for k in e.keys()}
        for e in entries
    )
    if is_abno_guide:
        idx = 0
        for item in entries:
            title = str(item.get("codeName") or item.get("name") or path.stem).strip()
            story_items = item.get("storyList") or item.get("stories") or []
            paras: list[str] = []
            if isinstance(story_items, list):
                for s_entry in story_items:
                    if isinstance(s_entry, dict):
                        writer = _resolve_limbus_speaker(
                            str(s_entry.get("teller") or s_entry.get("writer") or ""),
                            str(s_entry.get("model") or ""),
                        )
                        txt = normalize_script_typography(
                            str(s_entry.get("story") or s_entry.get("content") or "")
                        )
                        if (
                            txt
                            and not _HANGUL_RE.search(txt)
                            and not is_onomatopoeia_or_junk_line(txt)
                            and not is_lobotomy_mechanic_line(txt)
                            and not is_ruina_combat_mechanic(txt)
                        ):
                            paras.append(f"{writer}：{txt}" if writer else txt)
                    elif isinstance(s_entry, str):
                        txt = normalize_script_typography(s_entry)
                        if txt and not _HANGUL_RE.search(txt) and not is_lobotomy_mechanic_line(txt):
                            paras.append(txt)
            clue = normalize_script_typography(str(item.get("clue") or item.get("desc") or ""))
            if clue and len(clue) >= 12 and not _HANGUL_RE.search(clue) and not is_lobotomy_mechanic_line(clue):
                paras.append(clue)

            item_chunks: list[RawSceneChunk] = []
            for body in _merge_prose_paragraphs(paras, min_chars=min_chars, max_chars=max_chars):
                metrics = compute_dialogue_literary_metrics(body)
                item_chunks.append(
                    RawSceneChunk(
                        raw_id=_make_raw_id("limbus_zero", path, idx, body),
                        source_game="limbus_zero",
                        source_file=path.name,
                        tag=TAG_ARCHIVE,
                        title=title,
                        speakers=[],
                        text=body,
                        turn_count=0,
                        meta={
                            "source_type": "limbus_abnormality_guide_json",
                            "source_subtype": "limbus_abnormality",
                            "modality": "archive_monologue",
                            **metrics,
                        },
                    )
                )
                idx += 1
            chunks.extend(_attach_prev_context(item_chunks))
        return chunks

    # Branch B: Personality story (P*.json or under Personalities/) vs Main/Event AVG StoryData
    is_personality = bool(re.match(r"^p\d+", fname_lower)) or "personalities" in lower_parts
    turns: list[tuple[str | None, str]] = []
    last_place = ""
    last_title = path.stem

    for item in entries:
        if item.get("id") == -1:
            continue

        place = normalize_script_typography(str(item.get("place") or "")).strip()
        if place and place != last_place and not _HANGUL_RE.search(place):
            turns.append((None, f"[场景：{place}]"))
            last_place = place

        if item.get("title"):
            cand_title = clean_rich_text(str(item["title"]))
            if cand_title and not _HANGUL_RE.search(cand_title):
                last_title = cand_title

        raw_content = item.get("content") or item.get("story") or ""
        content = normalize_script_typography(str(raw_content))
        if (
            not content
            or _HANGUL_RE.search(content)
            or is_onomatopoeia_or_junk_line(content)
            or is_ruina_combat_mechanic(content)
            or is_lobotomy_mechanic_line(content)
        ):
            continue

        speaker = _resolve_limbus_speaker(
            str(item.get("teller") or ""),
            str(item.get("model") or ""),
        )
        turns.append((speaker, content))

    if is_personality:
        # Classify dialogue-heavy identity stories as stage_script vs pure monologue/narration as narrative page
        all_lines = [f"{spk}：{txt}" if spk else txt for spk, txt in turns]
        speakers_seen = list(dict.fromkeys(spk for spk, _ in turns if spk))
        for idx, body in enumerate(
            _merge_prose_paragraphs(all_lines, min_chars=min_chars, max_chars=max_chars)
        ):
            raw_metrics = compute_dialogue_literary_metrics(body)
            spk_hits = [s for s in speakers_seen if f"{s}：" in body or s in body]
            if len(spk_hits) >= 2 and raw_metrics["dialogue_turn_ratio"] >= 0.30:
                final_body = normalize_stage_script_format(body)
                final_tag = TAG_ENSEMBLE
                modality = "stage_script"
                metrics = compute_dialogue_literary_metrics(final_body)
            else:
                final_body = body
                final_tag = TAG_NARRATIVE
                modality = "archive_monologue"
                metrics = raw_metrics
            chunks.append(
                RawSceneChunk(
                    raw_id=_make_raw_id("limbus_zero", path, idx, final_body),
                    source_game="limbus_zero",
                    source_file=path.name,
                    tag=final_tag,
                    title=last_title,
                    speakers=spk_hits,
                    text=final_body,
                    turn_count=len(final_body.splitlines()),
                    meta={
                        "source_type": "limbus_personality_json",
                        "source_subtype": "limbus_personality",
                        "modality": modality,
                        **metrics,
                    },
                )
            )
        return _attach_prev_context(chunks)

    for idx, (spks, body, turn_cnt) in enumerate(
        _group_turns(turns, min_chars=min_chars, max_chars=max_chars, stage_script_format=True)
    ):
        metrics = compute_dialogue_literary_metrics(body)
        chunks.append(
            RawSceneChunk(
                raw_id=_make_raw_id("limbus_zero", path, idx, body),
                source_game="limbus_zero",
                source_file=path.name,
                tag=TAG_ENSEMBLE,
                title=last_title,
                speakers=spks,
                text=body,
                turn_count=turn_cnt,
                meta={
                    "source_type": "limbus_story_json",
                    "source_subtype": "limbus_main_story",
                    "modality": "stage_script",
                    **metrics,
                },
            )
        )
    return _attach_prev_context(chunks)


def extract_pm_file(path: Path, *, min_chars: int = 80, max_chars: int = 900) -> list[RawSceneChunk]:
    """Dispatch extraction based on game directory and XML/JSON structure."""
    ext = path.suffix.lower()
    if ext not in {".xml", ".json"}:
        return []
    game = _detect_source_game(path)
    if ext == ".json":
        return extract_limbus_json(path, min_chars=min_chars, max_chars=max_chars)
    if game == "ruina_cn":
        return extract_ruina_xml(path, min_chars=min_chars, max_chars=max_chars)
    return extract_lobotomy_xml(path, min_chars=min_chars, max_chars=max_chars)


def extract_pm_directory(
    input_dir: Path, *, min_chars: int = 80, max_chars: int = 900
) -> list[RawSceneChunk]:
    """Extract all supported .xml and .json files deterministically from input_dir."""
    files = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".xml", ".json"}
    )
    all_chunks: list[RawSceneChunk] = []
    for path in files:
        all_chunks.extend(extract_pm_file(path, min_chars=min_chars, max_chars=max_chars))
    return all_chunks
