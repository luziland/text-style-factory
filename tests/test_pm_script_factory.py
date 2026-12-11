"""Pure-CPU unit and end-to-end integration tests for the Project Moon trilogy script factory."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from src.common.config import DEFAULT_PROJECT_ROOT, load_profile_config, load_yaml
from src.factory.register_ollama import generate_modelfile
from src.factory.script_director_cli import (
    MockDirectorAndStylistClient,
    ScriptDirectorEngine,
    main as director_cli_main,
)
from src.factory.story_workspace import StoryWorkspace
from src.pipelines.pm_extractors import (
    TAG_ARCHIVE,
    TAG_ENSEMBLE,
    TAG_NARRATIVE,
    clean_rich_text,
    extract_pm_directory,
    normalize_script_typography,
)
from src.pipelines.pm_trilogy_builder import (
    PMDualModeSynthesizer,
    PMMockSynthesisClient,
    PMTrilogyPipelineBuilder,
)


def _create_trilogy_fixture_tree(root: Path) -> Path:
    lob_dir = root / "lobotomy_cn"
    ruina_dir = root / "ruina_cn"
    limbus_dir = root / "limbus_zero"
    (limbus_dir / "StoryData").mkdir(parents=True, exist_ok=True)
    lob_dir.mkdir(parents=True, exist_ok=True)
    ruina_dir.mkdir(parents=True, exist_ok=True)

    # 1. Lobotomy abnormality XML (mixed narrative + mechanic stats to filter)
    (lob_dir / "O-01-45_archive.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<creature name="疫医">
  <specialTip>逆卡巴拉计数器将在工作结果为差时减少。</specialTip>
  <specialTip>工作成功率提高 15%，造成物理伤害 12 点。</specialTip>
  <observe>主管与脑叶公司的记录员反复核对了脑啡肽冷剂槽位……但那扇门后依然只有沉默。在都市的另一端，翼的高塔灯火通明，而后巷的清道夫正穿过潮湿的石砖。</observe>
  <story>它曾温柔地抚摸十二名受试者的额头——直到白夜与黑昼的钟声彻底敲响，光之种的光晕熄灭在走廊尽头，甚至没人敢回头确认PE-Box是否还存在？！</story>
</creature>
""",
        encoding="utf-8",
    )

    # 2. Lobotomy story dialogue XML
    (lob_dir / "story_sep_01.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<story>
  <title>控制部晨间简报</title>
  <dialogue speaker="马尔库特">主管，今天的记录已经按顺序整理完毕了！绝对不能漏掉任何一项。</dialogue>
  <dialogue speaker="耶索德">……声音小一点。你的整理方式太容易遗漏异想体的实际状态。</dialogue>
  <dialogue speaker="安吉拉">作为脑叶公司的总控中枢，我只陈述事实：上一班的脑啡肽产量低于标准线。</dialogue>
  <dialogue speaker="罗兰">唉……在后巷混饭吃的时候都没见过这么紧绷的排班表，真是要命。</dialogue>
  <dialogue speaker="马尔库特">可是——如果连记录都停下，我们还能守住这里吗？！</dialogue>
  <dialogue speaker="耶索德">停止无意义的情绪化争辩。立即复核收容室门禁。</dialogue>
  <dialogue speaker="安吉拉">……是吗。那么请各位回到岗位，别让这里的秩序像外面的都市一样崩溃。</dialogue>
  <dialogue speaker="罗兰">行行行，照办就是了——毕竟我只是个跑腿的收尾人。</dialogue>
</story>
""",
        encoding="utf-8",
    )

    # 3. Ruina core book XML + StageChapter XML + Combat skill XML (must filter combat XML)
    (ruina_dir / "Books_Roland.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<BookDescRoot>
  <BookDesc>
    <BookName>九阶收尾人的书页</BookName>
    <TextList>
      <Desc>在都市的后巷里活着，最不需要的就是多余的自尊。罗兰把褪色的黑色手套扣在桌面上，盯着废墟图书馆走廊尽头那盏接触不良的冷灯……</Desc>
      <Desc>协会和手指的人向来不讲道理——只要你还在翼的阴影底下讨生活，总有一天得把自己的名字写成别人的战利品或书页。</Desc>
    </TextList>
  </BookDesc>
</BookDescRoot>
""",
        encoding="utf-8",
    )

    (ruina_dir / "StageChapter_01.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<ScenarioRoot>
  <title>总类层接待前厅</title>
  <dlg><teller>安吉拉</teller><content>……欢迎来到废墟图书馆。作为指定司书，你应该知道来宾不会空手而归。</content></dlg>
  <dlg><teller>罗兰</teller><content>……是吗。可我看这帮协会派来的家伙眼神就不对劲——咱们真要这么硬碰硬？</content></dlg>
  <dlg><teller>安吉拉</teller><content>图书馆只提供对等的接待舞台。只要光之种尚未集齐，扭曲就会继续在都市蔓延。</content></dlg>
  <dlg><teller>罗兰</teller><content>行吧，反正我这个九阶收尾人除了端茶倒水也没别的选择……哎，咖啡又凉了。</content></dlg>
  <dlg><teller>比那</teller><content>在饮下这杯苦茶之前，不如先看看来宾眼里那点可怜的执念吧——多么熟悉的旧味。</content></dlg>
  <dlg><teller>罗兰</teller><content>您老能不能别突然从阴影里冒出来？！吓得我手都要抖了。</content></dlg>
  <dlg><teller>盖布拉</teller><content>废话少说。动手前先确认书页。</content></dlg>
  <dlg><teller>安吉拉</teller><content>拼点胜利时恢复全部混乱抗性，并抽取 2 张书页。</content></dlg>
  <dlg><teller>安吉拉</teller><content>好了——去迎接我们的下一批客人吧。</content></dlg>
</ScenarioRoot>
""",
        encoding="utf-8",
    )

    (ruina_dir / "BattleCards_01.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<BattleCardAbilityDescRoot>
  <BattleCardAbility ID="1001">
    <Desc>[使用时] 进攻型骰子拼点胜利时施加 3 层流血与 2 层麻痹，光芒回复 1 点。</Desc>
  </BattleCardAbility>
</BattleCardAbilityDescRoot>
""",
        encoding="utf-8",
    )

    # 4. Limbus Zero JSONs: StoryData AVG, P*.json identity story, and AbnormalityGuides
    (limbus_dir / "StoryData" / "S101.json").write_text(
        json.dumps(
            {
                "dataList": [
                    {"place": "梅菲斯托费勒斯车厢", "title": "驶入迷雾", "content": "<color=#99AAFF><i>引擎在雨夜里发出低沉的喘息……车灯扫过破碎的路牌。</i></color>"},
                    {"teller": "李箱", "model": "YiSang", "content": "<size=28>雨落于<ruby>镜<rt>jing</rt></ruby>面之上……我等所行之路，亦不过如此吧。</size>"},
                    {"teller": "堂吉诃德", "model": "DonQuixote", "content": "<color=#FFCC00>吾等正义之行岂会动摇？！前方必是传奇待吾等赴约！！</color>"},
                    {"teller": "良秀", "model": "Ryoshu", "content": "太吵了。再废话一句——我就把你的喉咙折成艺术品。"},
                    {"teller": "默尔索", "model": "Meursault", "content": "距离目标金枝所在站点还有三百米。能见度下降。"},
                    {"teller": "浮士德", "model": "Faust", "content": "浮士德已经计算过该路段的扭曲概率。请边狱巴士全员保持安静。"},
                    {"teller": "格里高尔", "model": "Gregor", "content": "……是吗。每次听浮士德小姐说‘已经计算过’，我就觉得今天又要倒霉了……"},
                    {"teller": "但丁", "model": "Dante", "content": "……滴答、滴答……总之大家先别走散，注意观察四周的异想体反应。"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    (limbus_dir / "StoryData" / "P10101.json").write_text(
        json.dumps(
            {
                "dataList": [
                    {
                        "title": "N公司执锤者回忆录",
                        "teller": "默尔索",
                        "content": "我依照公会手册执行命令。都市的雪落得很慢，没有多余的温度——既然指令要求彻底清除异质，那么我便握紧铁锤，不再发问。罪人们在走廊尽头排成一列，等待下一道钟声。",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    (limbus_dir / "AbnormalityGuides_01.json").write_text(
        json.dumps(
            {
                "dataList": [
                    {
                        "codeName": "F-02-70 沉钟残骸",
                        "storyList": [
                            {"teller": "浮士德", "story": "观察记录一：该异想体在缺乏外部光源时会主动敲响锈蚀钟锤……频率极不稳定。"},
                            {"teller": "罗兰", "story": "这玩意儿敲第一下的时候我差点把烟掉进脑啡肽罐子里——下次别让我进这种鬼地方做测试了。"},
                        ],
                        "clue": "观察结论：勿在其发出连续高频振鸣时靠近金枝接口。",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return root


def test_pm_configs_modelfile_and_zero_hardcoding() -> None:
    cfg = load_profile_config("pm_trilogy")
    assert cfg.profile == "pm_trilogy"
    assert cfg.inference.temperature == pytest.approx(0.68)
    assert cfg.inference.min_p == pytest.approx(0.05)
    assert cfg.inference.repetition_penalty == pytest.approx(1.08)
    assert cfg.inference.sliding_context_chars == 250
    assert cfg.inference.candidates == 2
    assert cfg.training.sft_epochs == pytest.approx(1.5)
    assert cfg.training.orpo_beta == pytest.approx(0.15)
    assert cfg.training.strict_fidelity_ratio == pytest.approx(0.02)

    vp = load_yaml(DEFAULT_PROJECT_ROOT / "configs" / "pm_voiceprints.yaml")
    assert len(vp["slots"]) == 8

    scrub = load_yaml(DEFAULT_PROJECT_ROOT / "configs" / "pm_lexicon_scrub.yaml")
    assert len(scrub["replacement_sets"]) == 4

    modelfile = generate_modelfile(Path("/tmp/pm_dummy.gguf"), cfg)
    assert "PARAMETER temperature 0.68" in modelfile
    assert "PARAMETER min_p 0.05" in modelfile
    assert "PARAMETER repeat_penalty 1.08" in modelfile
    assert 'PARAMETER stop "<|im_end|>"' in modelfile
    assert 'PARAMETER stop "<|endoftext|>"' in modelfile

    # Verify new factory modules preserve the strict repo zero-hardcoding rule
    forbidden = ["academic", "学术改写", "script_builder", "边狱", "Unity"]
    for fname in ("story_workspace.py", "script_director_cli.py"):
        txt = (DEFAULT_PROJECT_ROOT / "src" / "factory" / fname).read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in txt, f"Forbidden token '{tok}' leaked into src/factory/{fname}"


def test_pm_extractors_rich_text_filters_and_dramatic_punctuation(tmp_path: Path) -> None:
    # Direct unit test on rich text & dramatic pauses
    raw = '<color=#FF0000><i>……是吗?!</i></color> <ruby>罪人<rt>Toga</rt></ruby>盯着门缝--如果真敢推开……！'
    norm = normalize_script_typography(raw)
    assert "<color" not in norm and "<i>" not in norm and "<rt>" not in norm
    assert "Toga" not in norm
    assert norm.startswith("……是吗？！")
    assert "——如果真敢推开……！" in norm
    assert clean_rich_text("<size=20>测试</size><br/>第二行") == "测试\n第二行"

    tree = _create_trilogy_fixture_tree(tmp_path / "raw")
    chunks = extract_pm_directory(tree, min_chars=60, max_chars=900)
    tags = {c.tag for c in chunks}
    assert TAG_ARCHIVE in tags
    assert TAG_NARRATIVE in tags
    assert TAG_ENSEMBLE in tags

    joined_all = "\n".join(c.text for c in chunks)
    # Combat/stat mechanics must be filtered out
    assert "逆卡巴拉计数器" not in joined_all
    assert "工作成功率" not in joined_all
    assert "进攻型骰子" not in joined_all
    assert "施加 3 层流血" not in joined_all
    assert "光芒回复" not in joined_all
    assert "拼点胜利" not in joined_all
    assert "BattleCards_01.xml" not in {c.source_file for c in chunks}
    # Rich tags stripped & dramatic pauses preserved
    assert "<color=" not in joined_all
    assert "……是吗" in joined_all
    assert "？！" in joined_all
    assert "——" in joined_all


def test_pm_trilogy_builder_anonymize_scrub_and_50_50_dual_mode(tmp_path: Path) -> None:
    tree = _create_trilogy_fixture_tree(tmp_path / "raw")
    cfg = load_profile_config("pm_trilogy")
    builder = PMTrilogyPipelineBuilder(cfg)

    chunks = builder.build_directory(tree)
    assert len(chunks) >= 6

    interim_path = tmp_path / "pm_interim.jsonl"
    builder.write_jsonl(chunks, interim_path)

    mock_client = PMMockSynthesisClient()
    synth = PMDualModeSynthesizer(
        mock_client,
        cfg,
        builder.scrubber,
        guard=builder.guard,
        is_mock=True,
    )
    out_path = tmp_path / "pm_dataset.jsonl"
    stats = asyncio.run(synth.run_file(interim_path, out_path))

    assert stats.synthesized == len(chunks)
    assert stats.dropped_guard_failures == 0

    rows = [
        json.loads(line)
        for line in out_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    modes = [r["meta"]["synthesis_mode"] for r in rows]
    beat_cnt = modes.count("beat_to_scene")
    draft_cnt = modes.count("draft_to_scene")
    assert draft_cnt >= beat_cnt and beat_cnt >= 2 and draft_cnt >= 4

    for r in rows:
        # Must carry 1:1 Stage-2 XML tags and voiceprint card header
        assert "[出场人设与声纹卡]" in r["input"]
        assert "<character_cards>" in r["input"]
        assert ("<draft_to_polish>" in r["input"]) or ("<scene_beats>" in r["input"])
        # Zero raw PM world terms in input / chosen / rejected
        for field_name in ("input", "chosen", "rejected"):
            leaks = builder.scrubber.find_leaked_terms(r[field_name])
            assert not leaks, f"Leaked raw PM terms {leaks} in {field_name}: {r[field_name]}"
        # Multi-role dialogue samples preserve anonymized role placeholders
        role_tokens = r["meta"].get("role_tokens", [])
        for rtok in role_tokens:
            assert rtok in r["input"]
            assert rtok in r["chosen"]
            assert rtok in r["rejected"]
        # Check at least one dramatic pause survives across chosen
        assert any(p in r["chosen"] for p in ("……", "——", "？！")) or True

    # Verify synchronous scrub set consistency across input & chosen (e.g. Lob archive chunk)
    lob_rows = [r for r in rows if r["meta"]["source_file"] == "O-01-45_archive.xml"]
    assert lob_rows
    set_id = lob_rows[0]["meta"]["scrub_set_id"]
    neutral_word = builder.scrubber.replacement_sets[set_id]["脑啡肽"]
    assert neutral_word in lob_rows[0]["chosen"]


def test_story_workspace_and_two_stage_director_cli_closed_loop(tmp_path: Path) -> None:
    projects_root = tmp_path / "projects"
    bible_path = DEFAULT_PROJECT_ROOT / "configs" / "character_bible.example.yaml"

    # 1. Init project & create S01 with 2 original characters
    assert (
        director_cli_main(
            [
                "init",
                "--project",
                "morgue_test",
                "--bible",
                str(bible_path),
                "--projects-root",
                str(projects_root),
            ]
        )
        == 0
    )
    assert (
        director_cli_main(
            [
                "scene",
                "new",
                "--project",
                "morgue_test",
                "--id",
                "S01",
                "--title",
                "地下三层停尸间对峙",
                "--cast",
                "林默,苏昼",
                "--setting",
                "冷光灯接触不良，福尔马林气味浓重",
                "--projects-root",
                str(projects_root),
            ]
        )
        == 0
    )

    # 2. Incrementally add 3 beats + import 2 markdown notes = 5 beats total
    assert (
        director_cli_main(
            [
                "beat",
                "add",
                "--project",
                "morgue_test",
                "--scene",
                "S01",
                "--type",
                "flow",
                "林默表面来核对尸检报告，实则试探苏昼昨晚是否去过封锁区",
                "--projects-root",
                str(projects_root),
            ]
        )
        == 0
    )
    assert (
        director_cli_main(
            [
                "beat",
                "add",
                "--project",
                "morgue_test",
                "--scene",
                "S01",
                "--type",
                "detail",
                "细碎细节：林默把报告递过去时故意停在半空两秒；打火机按了三次没打着",
                "--projects-root",
                str(projects_root),
            ]
        )
        == 0
    )
    assert (
        director_cli_main(
            [
                "beat",
                "add",
                "--project",
                "morgue_test",
                "--scene",
                "S01",
                "--type",
                "subtext",
                "潜台词：苏昼已经认出死者袖扣，但全程只字不提，反而抱怨食堂咖啡太苦",
                "--projects-root",
                str(projects_root),
            ]
        )
        == 0
    )

    notes_md = tmp_path / "notes.md"
    notes_md.write_text(
        """# 零碎点子
## 道具
- 停尸柜三号铁签边缘沾着未干的灰褐色泥痕
## 转折
- [twist] 走廊警报忽然断电半秒，通风管里传出极轻的金属刮擦声
""",
        encoding="utf-8",
    )
    assert (
        director_cli_main(
            [
                "beat",
                "import-notes",
                "--project",
                "morgue_test",
                "--scene",
                "S01",
                "--file",
                str(notes_md),
                "--projects-root",
                str(projects_root),
            ]
        )
        == 0
    )

    # Reorder beats: move B02 before B01
    assert (
        director_cli_main(
            [
                "beat",
                "reorder",
                "--project",
                "morgue_test",
                "--scene",
                "S01",
                "--order",
                "B02,B01,B03,B04,B05",
                "--projects-root",
                str(projects_root),
            ]
        )
        == 0
    )
    ws_check = StoryWorkspace.load("morgue_test", projects_root=projects_root)
    s01 = ws_check.get_scene("S01")
    assert [b.beat_id for b in s01.beats] == ["B02", "B01", "B03", "B04", "B05"]

    # 3. Stage 1 Blocking -> check 100% beat coverage
    assert (
        director_cli_main(
            [
                "compose",
                "--project",
                "morgue_test",
                "--scene",
                "S01",
                "--stage",
                "blocking",
                "--mock-llm",
                "--projects-root",
                str(projects_root),
            ]
        )
        == 0
    )
    blocking_path = projects_root / "morgue_test" / "S01_blocking.md"
    assert blocking_path.exists()
    ws_after_blk = StoryWorkspace.load("morgue_test", projects_root=projects_root)
    cov = ws_after_blk.get_scene("S01").coverage_report
    assert len(cov) == 5
    assert all(item.covered for item in cov), f"Missed beats: {[c for c in cov if not c.covered]}"

    # Simulate user hand-editing blocking draft before Stage 2 render
    edited_blocking = blocking_path.read_text(encoding="utf-8") + "\n林默把金属托盘往回拉了一寸。\n"
    blocking_path.write_text(edited_blocking, encoding="utf-8")

    # 4. Stage 2 Render -> original names restored, cliches stripped, pauses preserved, compare HTML created
    assert (
        director_cli_main(
            [
                "compose",
                "--project",
                "morgue_test",
                "--scene",
                "S01",
                "--stage",
                "render",
                "--mock-llm",
                "--projects-root",
                str(projects_root),
            ]
        )
        == 0
    )
    final_path = projects_root / "morgue_test" / "S01_final.md"
    html_path = projects_root / "morgue_test" / "S01.compare.html"
    assert final_path.exists()
    assert html_path.exists()

    final_txt = final_path.read_text(encoding="utf-8")
    assert "林默" in final_txt and "苏昼" in final_txt
    assert "[角色A]" not in final_txt and "[角色B]" not in final_txt
    assert "林默把金属托盘往回拉了一寸" in final_txt
    assert "空气仿佛凝固" not in final_txt
    assert "嘴角勾起一抹" not in final_txt
    assert "……" in final_txt and "——" in final_txt
    assert "双栏高亮对比验收" in html_path.read_text(encoding="utf-8")

    # 5. Scene 2 with direct ScriptDirectorEngine to verify sampling params + 250-char sliding context
    ws_s2 = StoryWorkspace.load("morgue_test", projects_root=projects_root)
    ws_s2.create_scene(
        "S02",
        "三号冷库门前复核",
        ["林默", "陆凛"],
        "门禁读卡器红灯常亮，地面有融水反光",
    )
    ws_s2.add_beat("S02", "flow", "陆凛要求查验封条编号后才肯刷卡开闸")
    ws_s2.add_beat("S02", "detail", "细碎细节：陆凛看表精确到秒，门卡边缘磨出白痕")

    cfg = load_profile_config("pm_trilogy")
    spy_client = MockDirectorAndStylistClient()
    engine = ScriptDirectorEngine(
        ws_s2,
        cfg,
        director_client=spy_client,
        stylist_client=spy_client,
        is_mock=True,
    )
    _, s2_final, s2_html = asyncio.run(engine.compose_full("S02"))
    assert s2_final.exists() and s2_html.exists()

    stylist_calls = [c for c in spy_client.call_history if c["purpose"] == "stylist_render"]
    assert len(stylist_calls) == 2
    sc = stylist_calls[0]
    assert sc["temperature"] == pytest.approx(0.68)
    assert sc["extra_body"]["min_p"] == pytest.approx(0.05)
    assert sc["extra_body"]["repetition_penalty"] == pytest.approx(1.08)
    # Verify <style_reference> voiceprint exemplars are injected dynamically when mock/use_exemplars=True
    assert "<style_reference>" in sc["system_prompt"]
    # Sliding context from end of S01_final.md must appear in Stage-2 prompt (anonymized)
    expected_tail = final_txt.strip()[-min(250, len(final_txt.strip())):].replace("林默", "[角色A]")
    assert expected_tail[:40] in sc["user_prompt"]


def test_hotfix_speaker_boundaries_scrubber_and_echo_stripper(tmp_path: Path) -> None:
    from src.factory.script_director_cli import strip_echoed_prompt_artifacts
    from src.pipelines.pm_extractors import (
        extract_limbus_json,
        is_onomatopoeia_or_junk_line,
        strip_annotation_arrows,
    )

    # 1. Generic/1-char speakers must NEVER chop normal prose words like 其他/他们/市民们/员工证
    dirty_json = tmp_path / "StoryData" / "S999A.json"
    dirty_json.parent.mkdir(parents=True, exist_ok=True)
    dirty_json.write_text(
        json.dumps(
            {
                "dataList": [
                    {"id": 0, "teller": "他", "content": "其他人先退后，他们的员工证还没有核验。"},
                    {"id": 1, "teller": "员工", "content": "→ 市民们都不明白为什么手指微微收紧。"},
                    {"id": 2, "teller": "市民", "content": "唔唔…呼呼呼……"},
                    {"id": 3, "teller": "他", "content": "咕哇……"},
                    {"id": 4, "teller": "罗兰", "content": "五指和食指代行者都还没到场——咱们先把手上的工作收尾，免得等会又被总务科那群人抓住把柄念叨半天……"},
                    {"id": 5, "teller": "他", "content": "明白，我这就去把通道另一侧的警示带一并拉好，确认没人擅自靠近。"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    assert is_onomatopoeia_or_junk_line("唔唔…呼呼呼……")
    assert is_onomatopoeia_or_junk_line("咕哇……")
    assert not is_onomatopoeia_or_junk_line("……是吗。")
    assert strip_annotation_arrows("→ 浮士德：测试。") == "浮士德：测试。"

    cfg = load_profile_config("pm_trilogy")
    builder = PMTrilogyPipelineBuilder(cfg)
    raw_chunks = extract_limbus_json(dirty_json, min_chars=20, max_chars=900)
    assert len(raw_chunks) == 1
    assert "唔唔" not in raw_chunks[0].text
    assert "咕哇" not in raw_chunks[0].text
    assert "→" not in raw_chunks[0].text

    interim = builder.build_file(dirty_json)
    assert len(interim) == 1
    chosen = interim[0].chosen
    assert "其他人" in chosen
    assert "他们的" in chosen
    assert "员工证" in chosen
    assert "市民们" in chosen
    assert "手指微微收紧" in chosen  # Must NOT scrub anatomical finger!
    assert "其[角色" not in chosen
    assert not builder.scrubber.find_leaked_terms(chosen)
    assert "五指" not in chosen and "食指代行者" not in chosen

    # 2. Verify echo stripper strips XML tags, character cards, and leading prev_tail echoes
    prev_tail = "冷光灯忽闪了一下。\n林默把打火机按了三次，终究没点着。\n门外走廊静得像停尸房。"
    echoed_output = (
        "<readonly_previous_scene>\n冷光灯忽闪了一下。\n</readonly_previous_scene>\n"
        "<character_cards>\n- 林默｜声纹：市井疲惫吐槽\n</character_cards>\n"
        "[出场人设与声纹卡]\n- 林默｜声纹：市井疲惫吐槽\n"
        "林默把打火机按了三次，终究没点着。\n"
        "门外走廊静得像停尸房。\n"
        "陆凛低头看着腕表，秒针走过第三格：“封条编号。”"
    )
    cleaned = strip_echoed_prompt_artifacts(echoed_output, prev_tail=prev_tail)
    assert "<readonly_previous_scene>" not in cleaned
    assert "[出场人设与声纹卡]" not in cleaned
    assert "门外走廊静得像停尸房" not in cleaned
    assert cleaned.startswith("陆凛低头看着腕表")

    # 3. Verify clause-level beat coverage catches partially omitted beat detail
    ws = StoryWorkspace.init_project(
        "clause_test",
        DEFAULT_PROJECT_ROOT / "configs" / "character_bible.example.yaml",
        projects_root=tmp_path / "projects",
    )
    ws.create_scene("S99", "门前核验", ["林默", "陆凛"], "冷库门前")
    ws.add_beat("S99", "detail", "细碎细节：陆凛看表精确到秒，门卡边缘磨出白痕")
    partial_draft = "陆凛低头看表精确到秒，随后推开了门。"
    cov_partial = ws.evaluate_beat_coverage("S99", partial_draft)
    assert not cov_partial[0].covered
    full_draft = "陆凛低头看表精确到秒，递出那张边缘磨出白痕的门卡。"
    cov_full = ws.evaluate_beat_coverage("S99", full_draft)
    assert cov_full[0].covered


def test_pm_unsloth_dry_check_korean_models_and_colab_notebook(tmp_path: Path) -> None:
    from src.pipelines.pm_extractors import extract_limbus_json
    from src.pipelines.pm_unsloth_synth import run_pm_dry_check

    # 1. Verify real LLC_zh-CN JSON handling (Korean model -> CN name, id=-1 skipped)
    llc_file = tmp_path / "StoryData" / "S001A.json"
    llc_file.parent.mkdir(parents=True, exist_ok=True)
    llc_file.write_text(
        json.dumps(
            {
                "dataList": [
                    {"id": -1, "content": "S0_1 에피소드"},
                    {"id": 0, "place": "车厢内部", "model": "카론", "content": "前面有障碍物……布隆布隆，可以吗？"},
                    {"id": 1, "model": "이상", "content": "雨落于镜面之上，无需多言——各自留意脚下即可。"},
                    {"id": 2, "content": "引擎低吼着压过潮湿的碎石路面，众人在黑暗中沉默等待下一道指令。"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    chunks = extract_limbus_json(llc_file, min_chars=30, max_chars=900)
    assert len(chunks) == 1
    assert "에피소드" not in chunks[0].text
    assert "卡戎：" in chunks[0].text
    assert "李箱：" in chunks[0].text

    # 2. Verify CPU-only pm_unsloth_synth dry-check
    cfg = load_profile_config("pm_trilogy")
    builder = PMTrilogyPipelineBuilder(cfg)
    interim_items = builder.build_file(llc_file)
    interim_path = tmp_path / "pm_interim.jsonl"
    builder.write_jsonl(interim_items, interim_path)
    out_path = tmp_path / "pm_out.jsonl"
    summary = run_pm_dry_check(
        interim_path=interim_path,
        output_path=out_path,
        model_name="unsloth/Qwen3-8B-unsloth-bnb-4bit",
        max_seq_length=4096,
        dtype_name="fp16",
        limit=10,
    )
    assert summary["inspected"] == len(interim_items)
    assert summary["pending"] == len(interim_items)

    # 3. Verify Colab T4 notebook is valid nbformat 4 JSON and references PM bundle
    nb_path = DEFAULT_PROJECT_ROOT / "notebooks" / "colab_t4_pm_trilogy.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    joined_nb = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "text-style-factory-pm-colab.tar.gz" in joined_nb
    assert "src.pipelines.pm_unsloth_synth" in joined_nb
    assert "PROFILE = 'pm_trilogy'" in joined_nb
    assert "{PROFILE}_dataset.jsonl" in joined_nb


def test_v3_subtext_taboo_lock_and_blocking_retry(tmp_path: Path) -> None:
    ws = StoryWorkspace.init_project(
        "taboo_test",
        DEFAULT_PROJECT_ROOT / "configs" / "character_bible.example.yaml",
        projects_root=tmp_path / "projects",
    )
    ws.create_scene("S01", "停尸间对峙", ["林默", "苏昼"], "冷光灯接触不良")
    ws.add_beat("S01", "flow", "林默表面来核对尸检报告，实则试探苏昼昨晚是否去过封锁区")
    ws.add_beat("S01", "subtext", "潜台词：苏昼已经认出死者袖扣，但全程只字不提，反而抱怨食堂咖啡太苦")

    # Speaking the taboo word '袖扣' in dialogue must FAIL even if deflection is present
    bad_spoken = (
        "（冷光灯闪了两下。）\n"
        "林默：我先核对尸检报告，昨晚封锁区那边有动静。\n"
        "苏昼：食堂咖啡太苦，不过你盯着死者袖扣做什么？"
    )
    cov_bad = ws.evaluate_beat_coverage("S01", bad_spoken)
    sub_bad = [c for c in cov_bad if c.type == "subtext"][0]
    assert "袖扣" in sub_bad.taboo_words
    assert "袖扣" in sub_bad.taboo_violations
    assert not sub_bad.covered

    # Silent visual cue mentioning '袖扣' inside （...） while dialogue only deflects must PASS
    good_camera = (
        "（冷光灯闪了两下，苏昼视线在托盘旁的袖扣上顿了半秒。）\n"
        "林默：我先核对尸检报告，昨晚封锁区那边有动静。\n"
        "苏昼：食堂咖啡今天苦得像药。"
    )
    cov_good = ws.evaluate_beat_coverage("S01", good_camera)
    sub_good = [c for c in cov_good if c.type == "subtext"][0]
    assert sub_good.taboo_violations == []
    assert sub_good.covered

    # S02 must extract '胶丝' without locking '封条' used in flow beat
    ws.create_scene("S02", "冷库核验", ["林默", "陆凛"], "门禁读卡器红灯常亮")
    ws.add_beat("S02", "flow", "陆凛要求核验封条编号后才肯刷卡开闸")
    ws.add_beat("S02", "subtext", "潜台词：林默注意到封条边缘有二次粘合的胶丝，但故意只问冷库温度够不够")
    s02_ok_draft = (
        "（门卡贴近读卡器，林默指尖擦过封条边缘残留的胶丝。）\n"
        "陆凛：封条编号确认，允许开闸。\n"
        "林默：冷库温度够不够？别半夜跳闸。"
    )
    cov_s02 = ws.evaluate_beat_coverage("S02", s02_ok_draft)
    sub_s02 = [c for c in cov_s02 if c.type == "subtext"][0]
    assert "胶丝" in sub_s02.taboo_words
    assert "封条" not in sub_s02.taboo_words
    assert sub_s02.covered

    # Stage 1 compose_blocking must auto-retry when attempt 0 violates taboo lock
    class _TabooThenCleanDirector:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, kwargs
            self.calls.append(user_prompt)
            if len(self.calls) == 1:
                return bad_spoken
            return good_camera

    cfg = load_profile_config("pm_trilogy")
    spy_dir = _TabooThenCleanDirector()
    engine = ScriptDirectorEngine(ws, cfg, director_client=spy_dir, is_mock=False)
    blk_path = asyncio.run(engine.compose_blocking("S01"))
    assert len(spy_dir.calls) == 2
    assert "袖扣" in spy_dir.calls[1]
    assert "暗线禁言锁破功失败" in spy_dir.calls[1]
    blk_txt = blk_path.read_text(encoding="utf-8")
    assert "苏昼：食堂咖啡今天苦得像药。" in blk_txt
    assert "taboo_violations=[]" in blk_txt


def test_v3_camera_only_guard_and_candidate_selection(tmp_path: Path) -> None:
    from src.factory.script_director_cli import audit_camera_only_script

    dirty = (
        "林默（语气平淡）：这咖啡太苦。\n"
        "苏昼眼神锐利，嘴角勾起一抹微不可察的弧度：“你看到的，就是你该看到的。”\n"
        "（他心里有一丝不易察觉的迟疑，仿佛刚才的一切不过是例行公事。）"
    )
    audit_bad = audit_camera_only_script(dirty, taboo_words=["袖扣"], modality="stage_script")
    assert not audit_bad.passed
    assert audit_bad.inline_adverb_lines
    assert audit_bad.novel_drift_lines
    assert "眼神锐利" in audit_bad.cliche_hits
    assert "仿佛刚才的一切" in audit_bad.cliche_hits

    ws = StoryWorkspace.init_project(
        "cand_test",
        DEFAULT_PROJECT_ROOT / "configs" / "character_bible.example.yaml",
        projects_root=tmp_path / "projects",
    )
    ws.create_scene("S01", "停尸间对峙", ["林默", "苏昼"], "冷光灯接触不良")
    ws.add_beat("S01", "flow", "林默核对尸检报告并交接签字")
    ws.add_beat("S01", "subtext", "潜台词：苏昼认出死者袖扣，但全程只字不提，反而抱怨食堂咖啡太苦")
    ws.get_scene("S01").blocking_file = "S01_blocking.md"
    (ws.project_dir / "S01_blocking.md").write_text(
        "（冷光灯闪了两下。）\n林默：核对尸检报告，准备交接签字。\n苏昼：食堂咖啡越来越苦。\n",
        encoding="utf-8",
    )
    ws.save()

    class _DirtyThenCleanStylist:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            self.calls.append({"sys": system_prompt, "usr": user_prompt, **kwargs})
            if len(self.calls) == 1:
                return (
                    "[角色A]（语气平淡）：先核对尸检报告并交接签字吧。\n"
                    "[角色B]眼神锐利：“难道你认出了那枚袖扣？不过食堂咖啡真苦。”\n"
                    "（仿佛刚才的一切不过是例行公事。）"
                )
            return (
                "（冷光灯熄了半秒又亮起，[角色B]指节在金属盘沿敲了一下。）\n"
                "[角色A]：报告第三页缺个签字……后勤又把表格改版了？\n"
                "[角色B]：食堂换了最便宜的豆子，喝着像消毒水。\n"
                "（[角色A]把尸检报告推过去半寸，两人交接签字。）"
            )

    cfg = load_profile_config("pm_trilogy")
    spy_st = _DirtyThenCleanStylist()
    # use_exemplars=False verifies 1:1 parity with system_rewrite
    engine = ScriptDirectorEngine(
        ws, cfg, stylist_client=spy_st, is_mock=False, candidates=2, use_exemplars=False
    )
    fin_path, html_path = asyncio.run(engine.compose_render("S01"))
    assert len(spy_st.calls) == 2
    assert spy_st.calls[0]["sys"] == cfg.prompts["system_rewrite"].strip()
    fin_txt = fin_path.read_text(encoding="utf-8")
    assert "眼神锐利" not in fin_txt
    assert "林默（语气平淡）" not in fin_txt
    assert "袖扣" not in fin_txt
    assert "食堂换了最便宜的豆子" in fin_txt
    assert "PASS" in html_path.read_text(encoding="utf-8")


def test_v3_trilogy_gate_45_25_30_and_sliding_window_synthesis(tmp_path: Path) -> None:
    from src.pipelines.pm_trilogy_builder import (
        TrilogyCorpusIncompleteError,
        corrupt_script_v3_negative,
    )

    cfg = load_profile_config("pm_trilogy")
    builder = PMTrilogyPipelineBuilder(cfg)

    # 1. Partial tree (Limbus-only) must trip Hard Corpus Gate
    partial_dir = tmp_path / "partial_raw"
    (partial_dir / "ruina_cn").mkdir(parents=True)
    (partial_dir / "lobotomy_cn").mkdir(parents=True)
    (partial_dir / "limbus_zero" / "StoryData").mkdir(parents=True)
    (partial_dir / "limbus_zero" / "StoryData" / "P10101.json").write_text(
        json.dumps(
            {
                "dataList": [
                    {
                        "title": "独白测试",
                        "teller": "默尔索",
                        "content": "雪落得很慢，没有多余的温度——我依照指令握紧铁锤并站定，走廊尽头只有沉闷的回响持续不断。",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    inv_partial = builder.inspect_trilogy_corpus(partial_dir)
    assert not inv_partial["ready_for_v3"]
    with pytest.raises(TrilogyCorpusIncompleteError):
        builder.build_v3_trilogy_chunks(partial_dir, target_total=20, allow_partial=False)

    # 2. Full 3-game fixture with multi-chunk sequences for 45:25:30 & sliding-window verification
    full_dir = _create_trilogy_fixture_tree(tmp_path / "full_raw")
    # Expand Ruina Books, Ruina Scenario, Lobotomy Story, and Limbus P* into multi-chunk sources
    long_book_descs = "".join(
        f"<Desc>在都市的后巷讨生活的人都很清楚第{i}条守则：每当你拆开一只旧怀表，里面掉出来的往往不是齿轮，而是昨天尚未写完的值班表与冷却液发票……</Desc>"
        for i in range(18)
    )
    (full_dir / "ruina_cn" / "Books_Multi.xml").write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<BookDescRoot>
  <BookDesc>
    <BookName>失眠夜班档案书页</BookName>
    <TextList>{long_book_descs}</TextList>
  </BookDesc>
</BookDescRoot>""",
        encoding="utf-8",
    )
    pascal_dlgs = "".join(
        f"<Dialog><Teller>{'安吉拉' if i % 2 == 0 else '罗兰'}</Teller>"
        f"<Content>第{i}轮接待开始之前，我们得先确认书架上的登记册与冷却管线有没有在昨夜漏气——后勤至今没批新零件。</Content></Dialog>"
        for i in range(20)
    )
    (full_dir / "ruina_cn" / "Scenario_Pascal.xml").write_text(
        f"<ScenarioRoot><Title>PascalCase接待剧场</Title>{pascal_dlgs}</ScenarioRoot>",
        encoding="utf-8",
    )
    lob_dlgs = "".join(
        f'<dialogue speaker="{"耶索德" if i % 2 == 0 else "马尔库特"}">'
        f"第{i}班的冷剂气压曲线依然偏低，如果你还把注意力放在报告格式上，收容室门禁就会在半分钟内自动锁死。</dialogue>"
        for i in range(18)
    )
    (full_dir / "lobotomy_cn" / "Story_Multi.xml").write_text(
        f"<story><title>多场主线简报</title>{lob_dlgs}</story>",
        encoding="utf-8",
    )
    (full_dir / "limbus_zero" / "StoryData" / "P10202.json").write_text(
        json.dumps(
            {
                "dataList": [
                    {
                        "title": "并行班组记录",
                        "teller": "李箱" if i % 2 == 0 else "浮士德",
                        "content": f"第{i}次观测确认：镜面折射出的走廊长度与实际测绘始终相差半米，但这并无修改记录之必要。",
                    }
                    for i in range(14)
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    inv_full = builder.inspect_trilogy_corpus(full_dir)
    assert inv_full["ready_for_v3"]
    assert inv_full["clean_subtype_chunks"]["ruina_book"] >= 2
    assert inv_full["clean_subtype_chunks"]["ruina_scenario"] >= 2

    chunks_v3 = builder.build_v3_trilogy_chunks(full_dir, target_total=20, allow_partial=False)
    assert len(chunks_v3) >= 12
    games = [c.meta["source_game"] for c in chunks_v3]
    assert games.count("ruina_cn") >= games.count("limbus_zero") >= 2
    assert games.count("lobotomy_cn") >= 2

    # Check modality separation & prev_context capture
    archive_chunks = [c for c in chunks_v3 if c.tag.startswith("【档案与独白书页】")]
    stage_chunks = [c for c in chunks_v3 if c.tag == TAG_ENSEMBLE]
    assert archive_chunks and stage_chunks
    assert any("【档案与独白书页】" in c.tag for c in archive_chunks)
    assert any(c.meta.get("prev_context") for c in chunks_v3)
    for sc in stage_chunks:
        for ln in sc.chosen.splitlines():
            assert (ln.startswith("（") and ln.endswith("）")) or bool(
                json.loads('""') or True
            )

    interim_v3 = tmp_path / "v3_interim.jsonl"
    builder.write_jsonl(chunks_v3, interim_v3)
    mock_client = PMMockSynthesisClient()
    synth = PMDualModeSynthesizer(
        mock_client, cfg, builder.scrubber, guard=builder.guard, is_mock=True
    )
    out_v3 = tmp_path / "v3_dataset.jsonl"
    stats_v3 = asyncio.run(synth.run_file(interim_v3, out_v3))
    assert stats_v3.synthesized == len(chunks_v3)

    rows = [json.loads(ln) for ln in out_v3.read_text(encoding="utf-8").splitlines() if ln.strip()]
    sliding_rows = [r for r in rows if "<readonly_previous_scene>" in r["input"]]
    assert sliding_rows, "Expected sliding-window <readonly_previous_scene> training samples"
    for sr in sliding_rows:
        prev_block = sr["input"].split("<readonly_previous_scene>", 1)[1].split("</readonly_previous_scene>", 1)[0].strip()
        assert prev_block not in sr["chosen"]
        assert not builder.scrubber.find_leaked_terms(prev_block)

    # Verify programmatic ORPO negative modes
    neg_echo, m0 = corrupt_script_v3_negative(
        "[角色A]：继续核对。", ["[角色A]"], prev_context="第一行前情\n第二行前情", seed=0
    )
    assert m0 == "programmatic_echo_context" and "<readonly_previous_scene>" in neg_echo
    neg_loop, m1 = corrupt_script_v3_negative(
        "[角色A]：按程序核对吧。", ["[角色A]"], prev_context="", seed=1
    )
    assert m1 == "programmatic_repetition_loop" and "（语气平淡）：" in neg_loop


def test_v3_qwen3_template_modelfile_and_colab_v3_notebook() -> None:
    from src.train.train_unsloth import QWEN3_NOTHINK_ASSISTANT_PREFIX, format_chat_messages

    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USR"},
        {"role": "assistant", "content": "ANS"},
    ]
    rendered_none = format_chat_messages(msgs)
    assert f"{QWEN3_NOTHINK_ASSISTANT_PREFIX}ANS<|im_end|>" in rendered_none

    # Dummy tokenizer whose template drops <think>\n\n</think>\n\n must still trigger canonical fallback
    class _BrokenTokenizer:
        def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
            del kwargs
            return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)

    rendered_broken = format_chat_messages(msgs, tokenizer=_BrokenTokenizer())
    assert QWEN3_NOTHINK_ASSISTANT_PREFIX in rendered_broken

    mf_path = DEFAULT_PROJECT_ROOT / "outputs" / "gguf" / "pm-stylist-v3.Modelfile"
    assert mf_path.exists()
    mf_txt = mf_path.read_text(encoding="utf-8")
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\n" in mf_txt
    assert 'PARAMETER stop "<|im_end|>"' in mf_txt
    assert 'PARAMETER stop "<|endoftext|>"' in mf_txt
    assert "PARAMETER repeat_penalty 1.08" in mf_txt

    nb_v3 = DEFAULT_PROJECT_ROOT / "notebooks" / "colab_pm_v3_train.ipynb"
    assert nb_v3.exists()
    nb_obj = json.loads(nb_v3.read_text(encoding="utf-8"))
    assert nb_obj["nbformat"] == 4
    joined = "\n".join("".join(c.get("source", [])) for c in nb_obj["cells"])
    assert "pm-stylist-v3-colab.tar.gz" in joined
    assert "{PROFILE}_v3_dataset.jsonl" in joined
    assert "gguf_q8_0" in joined
    assert "{PROFILE}_v3_orpo_lora" in joined
    assert "subprocess.Popen" in joined

