---
name: plain-eng-deai
description: >-
  工科实验报告、学术论文、PPT 幻灯片与讲稿去 AI 味及通俗化降维工具（基于本地 academic-rewriter-v3 + MaskGuard + SlopScorer）。当用户要求对 .md、.tex、.docx、.pptx 或文字片段“去 AI 味 / 洗稿 / 降维改人话 / 删套话与大厂黑话 / 润色实验报告或 PPT”时触发；100% 无损保留公式、有效数字、单位、器件型号及 Word/PPT 排版结构，默认另存 *_deai.* 与 .compare.html 双栏对比页。
---

# 工科通俗化去 AI 味与无损洗稿（`plain-eng-deai`）

## Overview

本技能调用本机锁版归档的 `text-style-factory`（`v3.0-plain-eng`）与本地 Ollama 微调模型 `academic-rewriter-v3`（`Qwen3-8B` SFT + 反近义词偷懒 ORPO `Q8_0`），对 **Markdown (`.md`)、LaTeX (`.tex`)、Word 报告 (`.docx`)、PPT 幻灯片 (`.pptx`)** 或临时文本草稿执行三层外科精炼：

1. **整句切除零信息水分**：直接蒸发“发展长河 / 里程碑 / 坚实基石 / 筑牢质量防线 / 科学之美”等首尾升华铺垫，拆解“并非……而是…… / 双刃剑 / 黄金法则”等 GPT 排比骨架与“手把手 / 极易翻车 / 彻底堵死”等口语词。
2. **工科平实化降维（拒绝黑话与跨界炫技词）**：清除大厂/国自然公文黑话（`赋能 / 范式 / 抓手 / 闭环 / 颗粒度 / 底层逻辑 / 顶层设计 / 多维协同 / 全链路`）与无必要语境支撑的晦涩理科大词（如将非能级语境的 `跃迁` 改为 `明暗变化/跳变`、将 `鲁棒性` 改为 `稳定性/抗干扰能力`、将 `亚谐锁相` 改为 `整数分频静止`、将 `光路耦合机制` 改为 `光路配合/内部结构`）。
3. **100% 物理与排版无损硬护栏（`MaskGuard` + `typography`）**：锁死所有公式、带量纲有效数字、连字符器件型号（如 `LM317T`、`1157-8W`）、函数半角括号（如 `u(f)`、`u_A(Δd)`）、填空下划线 `______`，以及 `.docx` 的表格/插图/公式块和 `.pptx` 的母版布局/字号配色/项目符号层级/图表/动画时间轴。默认另存为 `<原名>_deai.<ext>` 并附带双栏高亮 `<原名>_deai.compare.html`。

## Dependencies

- **`local-llm-dispatch`**：遵循本机 RTX 5070 (12 GB) 显存纪律与**省云端 Token 铁律**——长文档润色产物一律落盘，Agent 只读 `--output` 生成的精简 JSON 摘要或局部差异块，**严禁将数千字润色全文读回云端上下文白烧 Token**。
- **`note-editing`**：当用户明确指定在既有笔记/讲稿文件上原地迭代时参考（本技能默认另存 `*_deai.*` 保底原稿，仅在用户明确要求覆盖时才加 `--in-place`）。
- **`office-preview` MCP（可选）**：产出 `*_deai.docx` 或 `*_deai.pptx` 后，可调用 `preview_office_document` 供用户直接预览排版。

## Quick Start

一律通过 `uv run` 调用本技能脚本（若输入只是一段聊天文字，先将其写入临时 `.md` 文件再调用）：

```bash
# 1. 前置显存与路由探测（必跑第一步！）
uv run --no-sync --directory $HOME/text-style-factory \
  python $HOME/.agents/skills/plain-eng-deai/scripts/deai_cli.py preflight \
  --input /path/to/report.docx \
  --output /tmp/deai_preflight.json

# 2. 当 recommended_route == "local_gpu_v3" 时：本地满血 v3 一键无损洗稿
uv run --no-sync --directory $HOME/text-style-factory \
  python $HOME/.agents/skills/plain-eng-deai/scripts/deai_cli.py rewrite \
  --input /path/to/report.docx \
  --output /tmp/deai_summary.json \
  --candidates 3
```

## Utility Scripts

入口脚本：`$HOME/.agents/skills/plain-eng-deai/scripts/deai_cli.py`（所有子命令均要求显式传入 `--output <json>` 将完整报告写盘）。

### 1. `preflight` — 显存与文档体量路由探测
```bash
uv run --no-sync --directory $HOME/text-style-factory \
  python $HOME/.agents/skills/plain-eng-deai/scripts/deai_cli.py preflight \
  --input /path/to/slides.pptx \
  --include-notes \
  --output /tmp/deai_preflight.json
```
读取 `/tmp/deai_preflight.json` 中的 `recommended_route`：
- `"local_gpu_v3"`（空闲显存 `>= 9000 MiB`）：直接执行 `rewrite`。
- `"agent_assisted_short"`（游戏/ComfyUI 占显存导致 `< 9000 MiB`，但总散文字数 `<= 1200` 字如短 PPT / 摘要片段）：走下方 **`extract-blocks` -> Agent 降维改写 -> `apply-blocks`** 快洗通道，无需打断用户关游戏。
- `"prompt_user_free_vram"`（显存不足且为长篇报告 `> 1200` 字）：**立即暂停**，告知用户当前占用显存的进程并询问是否先释放显存（或由用户确认 `--allow-cpu-spill`）。

### 2. `rewrite` — 本地 `academic-rewriter-v3` 无损改写
```bash
uv run --no-sync --directory $HOME/text-style-factory \
  python $HOME/.agents/skills/plain-eng-deai/scripts/deai_cli.py rewrite \
  --input /path/to/slides.pptx \
  --out-doc /path/to/slides_deai.pptx \
  --include-notes \
  --unload-after \
  --output /tmp/deai_summary.json
```
- `--include-notes`：处理 `.pptx` 时同步清洗演讲者备注页（默认只洗幻灯片正文文本框，跳过页码、页眉页脚、短标题与纯数据表格）。
- `--unload-after`：批处理结束后自动执行 `ollama stop academic-rewriter-v3` 释放 8.5 GB 显存。

### 3. `extract-blocks` & `apply-blocks` — 显存繁忙时的短稿/PPT 无损快洗通道
当 `recommended_route == "agent_assisted_short"` 时执行：
```bash
# Step A: 抽取可编辑块与命中黑话清单（保留底层 XML 槽位映射）
uv run --no-sync --directory $HOME/text-style-factory \
  python $HOME/.agents/skills/plain-eng-deai/scripts/deai_cli.py extract-blocks \
  --input /path/to/slides.pptx \
  --output /tmp/deai_blocks.json

# Step B: Agent 读取 /tmp/deai_blocks.json，仅修改每块的 "rewritten_text" 字段
# （必须 100% 保留 "protected_spans" 中的 $...$ 槽位、全部公式与带单位数字，彻底清除套话与 jargon_hits）

# Step C: 经 MaskGuard + 国标排版硬校验后无损写回 .pptx/.docx/.md 并生成 .compare.html
uv run --no-sync --directory $HOME/text-style-factory \
  python $HOME/.agents/skills/plain-eng-deai/scripts/deai_cli.py apply-blocks \
  --input /path/to/slides.pptx \
  --blocks-json /tmp/deai_blocks.json \
  --out-doc /path/to/slides_deai.pptx \
  --output /tmp/deai_apply_summary.json
```

### 4. `audit` — 毫秒级纯 CPU 离线 AI 味 + 黑话扫描 + 守恒复核
```bash
uv run --no-sync --directory $HOME/text-style-factory \
  python $HOME/.agents/skills/plain-eng-deai/scripts/deai_cli.py audit \
  --input /path/to/report_deai.docx \
  --source /path/to/report.docx \
  --output /tmp/deai_audit.json
```
不占任何 GPU，毫秒级检查改写后 `mean_rank_score`、`total_jargon_hits` 是否清零，以及相对 `--source` 的 `guard_verification.passed` 是否为 `true`。

## Rate Limiting

- 本地 `academic-rewriter-v3`（`Q8_0`，`8.5 GB`）由 `deai_cli.py` 内部的跨进程排他文件锁 `/tmp/plain_eng_deai_gpu.lock`（`fcntl.flock`）与 `max_concurrency = 1` 串行保护，并使用 `time.monotonic()` 计量耗时。
- 严禁绕过 `deai_cli.py` 同时启动多个并发 Ollama `Q8_0` 推理子进程，以免挤爆 12 GB 显存引发系统卡顿。

## Common Mistakes

1. **未做 `preflight` 直接强拉 `Q8_0` 模型**：用户后台开着游戏或 ComfyUI 时直接跑 `rewrite` 会导致 CPU/GPU 混合卸载减速数倍甚至卡顿；务必先跑 `preflight`。
2. **用 `python-pptx` / `pandoc` 重写 Office 文件破坏原排版**：处理 `.docx` 与 `.pptx` 必须走 `deai_cli.py`（底层 `docx_io.py` / `pptx_io.py` 原地操作 OOXML `<w:p>` / `<a:p>` 节点），绝不能转成 Markdown 再用 Pandoc 导回 Office（会毁掉母版、公式、表格与动画）。
3. **杀完黑话留下无动词残句**：工科降维改写必须写成**“具体器件/物理量 + 直接动作/变化”**的完整主谓句（如 `双路 LM317T 稳压电路驱动电机，150 Ω 限流电阻保护光源。`），禁止把黑话删完后只留孤立名词短语；交付前务必把 `*_deai.<ext>` 与 `*.compare.html` 的可点击链接一并给用户验收。
