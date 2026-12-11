"""Unit tests for lossless .pptx OOXML rewriting and the plain-eng-deai skill CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import pytest

from src.common.config import DEFAULT_PROJECT_ROOT, load_profile_config
from src.common.pptx_io import A_NS, P_NS, PPTX_NS, rewrite_pptx_document
from src.factory.rewriter_cli import DocumentRewriter

SKILL_CLI = DEFAULT_PROJECT_ROOT / "skills" / "plain-eng-deai" / "scripts" / "deai_cli.py"


def build_sample_pptx(path: Path) -> Path:
    """Create a realistic 2-slide OOXML .pptx fixture with formatting, subscripts, table, pic, timing, and notes."""
    slide1_xml = f"""<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<p:sld xmlns:p="{P_NS}" xmlns:a="{A_NS}">
  <p:cSld>
    <p:spTree>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="2" name="Title 1"/><p:cNvSpPr/><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>
        <p:txBody><a:bodyPr/><a:p><a:r><a:t>光电频闪测速与干涉实验汇报</a:t></a:r></a:p></p:txBody>
      </p:sp>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="3" name="SlideNum"/><p:cNvSpPr/><p:nvPr><p:ph type="sldNum"/></p:nvPr></p:nvSpPr>
        <p:txBody><a:bodyPr/><a:p><a:r><a:t>1 / 2</a:t></a:r></a:p></p:txBody>
      </p:sp>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="4" name="Content 1"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
        <p:txBody>
          <a:bodyPr/>
          <a:p>
            <a:pPr lvl="1"><a:buChar char="•"/></a:pPr>
            <a:r><a:rPr sz="2000" b="1"/><a:t>值得注意的是，本方案通过构建异构光路耦合机制赋能向心力 F</a:t></a:r>
            <a:r><a:rPr sz="2000" b="1" baseline="-25000"/><a:t>n</a:t></a:r>
            <a:r><a:rPr sz="2000" b="1"/><a:t> 在 50.0 Hz 下的高鲁棒性闭环测量，待填槽 ______ Hz。</a:t></a:r>
            <a:endParaRPr lang="zh-CN"/>
          </a:p>
        </p:txBody>
      </p:sp>
      <p:pic><p:nvPicPr><p:cNvPr id="5" name="Pic 1"/></p:nvPicPr></p:pic>
      <p:graphicFrame><a:graphic><a:graphicData><a:tbl><a:tr><a:tc><a:txBody><a:p><a:r><a:t>表内数据 1.25 V</a:t></a:r></a:p></a:txBody></a:tc></a:tr></a:tbl></a:graphicData></a:graphic></p:graphicFrame>
    </p:spTree>
  </p:cSld>
  <p:timing><p:tnLst/></p:timing>
</p:sld>"""

    slide2_xml = f"""<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<p:sld xmlns:p="{P_NS}" xmlns:a="{A_NS}">
  <p:cSld>
    <p:spTree>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="2" name="Title 2"/><p:cNvSpPr/><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>
        <p:txBody><a:bodyPr/><a:p><a:r><a:t>误差分析与数据处理</a:t></a:r></a:p></p:txBody>
      </p:sp>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="3" name="Content 2"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
        <p:txBody>
          <a:bodyPr/>
          <a:p>
            <a:pPr lvl="0"/>
            <a:r><a:rPr sz="1800"/><a:t>总而言之，采用 LM317T 稳压电路与 0.0001 mm 微调鼓轮完成了先验误差证伪。</a:t></a:r>
          </a:p>
        </p:txBody>
      </p:sp>
    </p:spTree>
  </p:cSld>
</p:sld>"""

    notes1_xml = f"""<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<p:notes xmlns:p="{P_NS}" xmlns:a="{A_NS}">
  <p:cSld>
    <p:spTree>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="2" name="NotesBody"/><p:cNvSpPr/><p:nvPr><p:ph type="body"/></p:nvPr></p:nvSpPr>
        <p:txBody>
          <a:bodyPr/>
          <a:p><a:r><a:t>手把手提醒听众单向旋转鼓轮以消除 0.0005 mm 空程误差，筑牢可靠的质量防线。</a:t></a:r></a:p>
        </p:txBody>
      </p:sp>
    </p:spTree>
  </p:cSld>
</p:notes>"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("ppt/slides/slide1.xml", slide1_xml.encode("utf-8"))
        zf.writestr("ppt/slides/slide2.xml", slide2_xml.encode("utf-8"))
        zf.writestr("ppt/notesSlides/notesSlide1.xml", notes1_xml.encode("utf-8"))
    return path


@pytest.mark.asyncio
async def test_pptx_lossless_rewrite_preserves_bullets_rpr_baseline_tables_and_animations(
    tmp_path: Path,
) -> None:
    cfg = load_profile_config("academic")
    src_pptx = build_sample_pptx(tmp_path / "deck.pptx")
    out_pptx = tmp_path / "deck_deai.pptx"

    seen_prompts: list[str] = []

    class _PlainPptxClient:
        async def complete(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
            del system_prompt, kwargs
            seen_prompts.append(user_prompt)
            if "50.0 Hz" in user_prompt:
                return "通过分光光路配合稳定测量向心力 ⟪MATH_0⟫ 在 50.0 Hz 下的数值，待填槽 ⟪ENV_0⟫ Hz。"
            if "LM317T" in user_prompt:
                return "采用 LM317T 稳压电路与 0.0001 mm 微调鼓轮验证排除系统误差。"
            return "提醒听众单向旋转微调鼓轮以消除 0.0005 mm 空程误差。"

    rewriter = DocumentRewriter(
        client=_PlainPptxClient(),
        profile_cfg=cfg,
        candidates=1,
    )
    stats, md_preview = await rewrite_pptx_document(
        src_pptx, out_pptx, rewriter, cfg, include_notes=True
    )
    assert stats.total_prose_blocks == 3
    assert stats.rewritten_blocks == 3
    assert stats.fallback_blocks == 0
    assert stats.integrity_metrics == {
        "slides": 2,
        "p:pic": 1,
        "p:graphicFrame": 1,
        "p:timing": 1,
        "math_nodes": 0,
        "blanks": 1,
    }
    # Slide 2 must reset cross-slide prev_context
    assert "[上文语境参考" not in seen_prompts[1]
    assert "光电频闪测速与干涉实验汇报" in md_preview

    with zipfile.ZipFile(out_pptx, "r") as zin:
        s1_root = ET.fromstring(zin.read("ppt/slides/slide1.xml"))
        n1_root = ET.fromstring(zin.read("ppt/notesSlides/notesSlide1.xml"))

    # Verify bullet level, run bold/size, subscript baseline, blank slot, table, pic & animation survived
    s1_text = "".join(s1_root.itertext())
    assert "光电频闪测速与干涉实验汇报" in s1_text
    assert "1 / 2" in s1_text
    assert "表内数据 1.25 V" in s1_text
    assert "赋能" not in s1_text and "鲁棒性" not in s1_text
    assert "______" in s1_text and "50.0 Hz" in s1_text

    pprs = s1_root.findall(".//a:pPr", PPTX_NS)
    assert any(p.attrib.get("lvl") == "1" for p in pprs)
    rprs = s1_root.findall(".//a:rPr", PPTX_NS)
    assert any(r.attrib.get("sz") == "2000" and r.attrib.get("b") == "1" for r in rprs)
    assert any(r.attrib.get("baseline") == "-25000" for r in rprs)

    n1_text = "".join(n1_root.itertext())
    assert "手把手" not in n1_text and "筑牢" not in n1_text
    assert "0.0005 mm" in n1_text


def test_deai_skill_cli_preflight_extract_apply_audit_and_overwrite_guard(
    tmp_path: Path,
) -> None:
    assert SKILL_CLI.exists(), f"Missing skill CLI at {SKILL_CLI}"
    src_pptx = build_sample_pptx(tmp_path / "lab_report.pptx")

    # 1. preflight
    pre_json = tmp_path / "preflight.json"
    p1 = subprocess.run(
        [
            sys.executable,
            str(SKILL_CLI),
            "preflight",
            "--input",
            str(src_pptx),
            "--output",
            str(pre_json),
        ],
        cwd=DEFAULT_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    pre_data = json.loads(pre_json.read_text(encoding="utf-8"))
    assert pre_data["ok"] is True
    assert pre_data["total_blocks"] == 2
    assert pre_data["recommended_route"] in {
        "local_gpu_v3",
        "agent_assisted_short",
        "prompt_user_free_vram",
    }

    # 2. extract-blocks
    blocks_json = tmp_path / "blocks.json"
    p2 = subprocess.run(
        [
            sys.executable,
            str(SKILL_CLI),
            "extract-blocks",
            "--input",
            str(src_pptx),
            "--output",
            str(blocks_json),
        ],
        cwd=DEFAULT_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr
    extracted = json.loads(blocks_json.read_text(encoding="utf-8"))
    assert len(extracted["blocks"]) == 2
    assert extracted["blocks"][0]["jargon_hits"]

    # Modify block 0 cleanly; deliberately tamper number in block 1 to verify MaskGuard auto-fallback!
    extracted["blocks"][0]["rewritten_text"] = (
        "通过分光光路配合稳定测定向心力 $F_{n}$ 在 50.0 Hz 下的数值，待填槽 ______ Hz。"
    )
    extracted["blocks"][1]["rewritten_text"] = (
        "采用 LM317T 稳压电路与 0.9999 mm 微调鼓轮验证排除系统误差。"
    )
    edited_json = tmp_path / "blocks_edited.json"
    edited_json.write_text(
        json.dumps(extracted, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 3. Overwrite safety check (refuses --out-doc == --input without --in-place)
    bad_apply = subprocess.run(
        [
            sys.executable,
            str(SKILL_CLI),
            "apply-blocks",
            "--input",
            str(src_pptx),
            "--blocks-json",
            str(edited_json),
            "--out-doc",
            str(src_pptx),
            "--output",
            str(tmp_path / "bad.json"),
        ],
        cwd=DEFAULT_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_apply.returncode == 1

    # 4. Valid apply-blocks -> block 0 succeeds, block 1 safely falls back due to tampered 0.0001 -> 0.9999 mm
    apply_summary = tmp_path / "apply_summary.json"
    out_pptx = tmp_path / "lab_report_deai.pptx"
    p3 = subprocess.run(
        [
            sys.executable,
            str(SKILL_CLI),
            "apply-blocks",
            "--input",
            str(src_pptx),
            "--blocks-json",
            str(edited_json),
            "--out-doc",
            str(out_pptx),
            "--output",
            str(apply_summary),
        ],
        cwd=DEFAULT_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 0, p3.stderr
    sum_data = json.loads(apply_summary.read_text(encoding="utf-8"))
    assert sum_data["rewritten_blocks"] == 1
    assert sum_data["fallback_blocks"] == 1
    assert out_pptx.with_suffix(".compare.html").exists()

    # 5. audit --source certifies 100% MaskGuard invariance on final output .pptx
    audit_json = tmp_path / "audit.json"
    p4 = subprocess.run(
        [
            sys.executable,
            str(SKILL_CLI),
            "audit",
            "--input",
            str(out_pptx),
            "--source",
            str(src_pptx),
            "--output",
            str(audit_json),
        ],
        cwd=DEFAULT_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p4.returncode == 0, p4.stderr
    aud = json.loads(audit_json.read_text(encoding="utf-8"))
    assert aud["guard_verification"]["passed"] is True
