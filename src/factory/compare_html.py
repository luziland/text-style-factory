"""Side-by-side HTML visual diff & integrity verification report generator."""

from __future__ import annotations

import html
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


@dataclass
class BlockDiffRecord:
    """Single prose block transformation record for side-by-side visual auditing."""

    block_index: int
    tag: str
    original: str
    rewritten: str
    orig_slop: float
    rewritten_slop: float
    candidates_generated: int = 1
    candidates_passed: int = 1
    fell_back: bool = False
    is_list_item: bool = False
    note: str = ""


def render_inline_diff_html(original: str, rewritten: str) -> tuple[str, str]:
    """Produce side-by-side HTML fragments highlighting deletions and insertions."""
    if original == rewritten:
        esc = html.escape(original)
        return esc, esc

    matcher = SequenceMatcher(None, original, rewritten)
    left_parts: list[str] = []
    right_parts: list[str] = []

    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        orig_seg = html.escape(original[i1:i2])
        new_seg = html.escape(rewritten[j1:j2])
        if op == "equal":
            left_parts.append(orig_seg)
            right_parts.append(new_seg)
        elif op == "delete":
            left_parts.append(f'<del class="diff-del">{orig_seg}</del>')
        elif op == "insert":
            right_parts.append(f'<ins class="diff-ins">{new_seg}</ins>')
        elif op == "replace":
            left_parts.append(f'<del class="diff-del">{orig_seg}</del>')
            right_parts.append(f'<ins class="diff-ins">{new_seg}</ins>')

    return "".join(left_parts), "".join(right_parts)


def write_compare_html(
    output_html: Path,
    *,
    title: str,
    profile: str,
    model: str,
    records: list[BlockDiffRecord],
    integrity_metrics: dict[str, Any] | None = None,
) -> Path:
    """Render a standalone self-contained two-column HTML diff report."""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    total_blocks = len(records)
    changed_blocks = sum(1 for r in records if r.original != r.rewritten)
    fallback_blocks = sum(1 for r in records if r.fell_back)
    avg_orig_slop = (
        sum(r.orig_slop for r in records) / total_blocks if total_blocks else 0.0
    )
    avg_new_slop = (
        sum(r.rewritten_slop for r in records) / total_blocks if total_blocks else 0.0
    )

    integrity_badges = ""
    if integrity_metrics:
        items = "".join(
            f'<span class="badge badge-ok">{html.escape(str(k))}: {html.escape(str(v))}</span>'
            for k, v in integrity_metrics.items()
        )
        integrity_badges = f'<div class="integrity-bar"><strong>结构完整性校验：</strong>{items}</div>'

    rows_html: list[str] = []
    for rec in records:
        changed = rec.original != rec.rewritten
        left_html, right_html = render_inline_diff_html(rec.original, rec.rewritten)
        slop_delta = rec.rewritten_slop - rec.orig_slop
        status_cls = "row-changed" if changed else "row-unchanged"
        badge_list = '<span class="pill pill-list">短列表保护</span>' if rec.is_list_item else ""
        badge_fb = '<span class="pill pill-fb">保真回退</span>' if rec.fell_back else ""
        note_html = (
            f'<div class="note">{html.escape(rec.note)}</div>' if rec.note else ""
        )
        rows_html.append(
            f"""
            <div class="diff-card {status_cls}" data-changed="{'1' if changed else '0'}">
              <div class="card-head">
                <span class="blk-id">段落 #{rec.block_index}</span>
                <span class="pill">{html.escape(rec.tag)}</span>
                {badge_list}{badge_fb}
                <span class="slop-meta">AI/口语度: {rec.orig_slop:.3f} → {rec.rewritten_slop:.3f} ({slop_delta:+.3f}) | 候选通过 {rec.candidates_passed}/{rec.candidates_generated}</span>
              </div>
              {note_html}
              <div class="cols">
                <div class="col col-orig"><div class="col-title">原稿 (归一化基准)</div><div class="col-body">{left_html}</div></div>
                <div class="col col-new"><div class="col-title">润色输出</div><div class="col-body">{right_html}</div></div>
              </div>
            </div>
            """
        )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title)} — 双栏高亮对比验收</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; line-height: 1.7; }}
    .header {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px; margin-bottom: 18px; }}
    .header h1 {{ margin: 0 0 8px 0; font-size: 20px; }}
    .meta {{ color: #475569; font-size: 13px; margin-bottom: 12px; }}
    .kpis {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; }}
    .kpi {{ background: #f1f5f9; border-radius: 8px; padding: 10px 14px; font-size: 13px; }}
    .kpi b {{ font-size: 16px; display: block; color: #0f172a; }}
    .integrity-bar {{ background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 8px; padding: 10px 14px; font-size: 13px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    .badge-ok {{ background: #d1fae5; color: #065f46; padding: 2px 8px; border-radius: 999px; font-size: 12px; }}
    .toolbar {{ margin: 14px 0; display: flex; gap: 10px; }}
    .btn {{ border: 1px solid #cbd5e1; background: #ffffff; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 13px; }}
    .btn.active {{ background: #0f172a; color: #ffffff; border-color: #0f172a; }}
    .diff-card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; margin-bottom: 14px; overflow: hidden; }}
    .card-head {{ background: #f8fafc; border-bottom: 1px solid #e2e8f0; padding: 8px 14px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 12px; }}
    .blk-id {{ font-weight: 700; color: #1e293b; }}
    .pill {{ background: #e0f2fe; color: #0369a1; padding: 2px 8px; border-radius: 999px; }}
    .pill-list {{ background: #fef3c7; color: #92400e; }}
    .pill-fb {{ background: #f1f5f9; color: #475569; }}
    .slop-meta {{ margin-left: auto; color: #475569; }}
    .note {{ padding: 6px 14px; background: #fffbeb; color: #92400e; font-size: 12px; border-bottom: 1px solid #fef3c7; }}
    .cols {{ display: grid; grid-template-columns: 1fr 1fr; }}
    .col {{ padding: 12px 14px; font-size: 14px; white-space: pre-wrap; word-break: break-word; }}
    .col-orig {{ border-right: 1px solid #e2e8f0; background: #fffefe; }}
    .col-title {{ font-size: 11px; font-weight: 600; color: #64748b; text-transform: uppercase; margin-bottom: 6px; }}
    del.diff-del {{ background: #fee2e2; color: #991b1b; text-decoration: line-through; padding: 0 2px; border-radius: 3px; }}
    ins.diff-ins {{ background: #dcfce7; color: #166534; text-decoration: none; padding: 0 2px; border-radius: 3px; }}
    @media (max-width: 900px) {{ .cols {{ grid-template-columns: 1fr; }} .col-orig {{ border-right: none; border-bottom: 1px solid #e2e8f0; }} }}
  </style>
</head>
<body>
  <div class="header">
    <h1>{html.escape(title)}</h1>
    <div class="meta">Profile: <code>{html.escape(profile)}</code> | Model: <code>{html.escape(model)}</code></div>
    <div class="kpis">
      <div class="kpi">总段落数<b>{total_blocks}</b></div>
      <div class="kpi">实际改写<b>{changed_blocks}</b></div>
      <div class="kpi">保真回退<b>{fallback_blocks}</b></div>
      <div class="kpi">平均 AI/口语度<b>{avg_orig_slop:.3f} → {avg_new_slop:.3f}</b></div>
    </div>
    {integrity_badges}
  </div>
  <div class="toolbar">
    <button class="btn active" onclick="filterCards('all', this)">显示全部 ({total_blocks})</button>
    <button class="btn" onclick="filterCards('changed', this)">仅看改动段落 ({changed_blocks})</button>
  </div>
  <div id="cards">
    {''.join(rows_html)}
  </div>
  <script>
    function filterCards(mode, btn) {{
      document.querySelectorAll('.toolbar .btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.querySelectorAll('.diff-card').forEach(card => {{
        card.style.display = (mode === 'all' || card.dataset.changed === '1') ? 'block' : 'none';
      }});
    }}
  </script>
</body>
</html>
"""
    output_html.write_text(page, encoding="utf-8")
    return output_html
