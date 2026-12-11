# HANDOFF — Text Style Factory (`v3.0-plain-eng` 封版归档)

## 1. 当前封版状态（2026-12-11）

本仓库已完成 **`academic-v3` 三态外科切除造数 + ORPO 反近义词偷懒微调 + 工科通俗化降维推理管线** 全部升级并锁死归档（Git Tag: `v3.0-plain-eng`），全量回归单测 **`73/73` 通过**。

- **日常调用入口（全局 Skill，Antigravity 与 Cindy 共用）**：
  - 仓库正本：`skills/plain-eng-deai/SKILL.md`、`skills/plain-eng-deai/scripts/deai_cli.py`（通过 `./scripts/install_release.sh` 一键同步至 `~/.agents/skills/plain-eng-deai/` 并拉取合并 Release 模型权重）
  - 支持格式：`.md`、`.tex`、无损 `.docx`（`src/common/docx_io.py`）、无损 `.pptx`（`src/common/pptx_io.py`）
- **本地推理底座（不重训）**：
  - Ollama 模型名：`academic-rewriter-v3:latest`（`Qwen3-8B` SFT 2.0 Epochs + ORPO 1.2 Epochs `beta=0.18`，`Q8_0` 满血版 `8.5 GB`）
  - 本地权重与模板：`outputs/gguf/academic-rewriter-v3.gguf`（`8,709,518,880` bytes）、`outputs/gguf/academic-rewriter-v3.Modelfile`（焊死 `enable_thinking=False` ChatML 模板）
  - 离线评分器：`outputs/models/academic_slop_scorer.joblib`（`504 KB`，验证集 `ROC-AUC = 0.9760`，叠加 `DeJargonConfig` 大厂黑话与语境门控跨界炫技词罚分）
  - 冻结训练集：`data/processed/academic_v3_train.jsonl`（`668` 条 3:4:3 跨学科三态三元组，`0` LaTeX `\left（` 污染，`100%` `MaskGuard` 校验与国标排版幂等）

---

## 2. 封版验收基线（不可退化红线）

1. **迈克尔逊高浓度 GPT 压测稿（`tests/fixtures/gpt_slop_michelson.md`）**：
   - `11/11` 段零回退改写，正文字数 `1,714 -> 900`（压缩 **`-47.5%`**），`rank_score` `2.0800 -> 0.1082`，显式套话 `48 -> 0`，晦涩词（`耦合机制/范式/跃迁/鲁棒性`）`4 -> 0`，跨章节零串台。
2. **重度黑话+跨界炫技工科电路/光学段（`outputs/eval/de_jargon_stress_原版.md`）**：
   - 19 项黑话/晦涩术语（`底层逻辑/顶层设计/多维协同/深度耦合/亚谐锁相/跃迁/表征/先验/证伪/鲁棒性/解耦` 等）**`19 -> 0` 清零**，`rank_score` `4.9447 -> 0.1124`，`LM317T / 150 Ω / 50.0 Hz / 0.12 V` 100% 无损。
3. **Office 无损读写基线（`.docx` & `.pptx`）**：
   - `.docx`：`w:tbl`、`w:drawing`、`m:oMathPara`、上下标 `w:vertAlign` 与填空槽 `______` 100% 零损；
   - `.pptx`：幻灯片母版、`<p:pic>`、`<p:graphicFrame>` 图表/表格、`<p:timing>` 动画、`<a:pPr lvl>` 项目符号层级、`<a:rPr>` 字号加粗与 `baseline` 上下标 100% 零损。
4. **插件化解耦测试**：
   - `src/common/*.py`、`src/train/*.py`、`src/factory/*.py` 零领域硬编码（由 `tests/test_guards_and_parsers.py` 与 `tests/test_train_and_factory.py` 强制守护）。

---

## 3. 维护与协作边界

- **只调词表、不动权重**：后续若遇到新的公文黑话或跨界炫技大词，直接在 `configs/academic_rules.yaml` 的 `de_jargon.corporate_and_grant_jargon` 或 `de_jargon.overkill_esoteric_terms` 中追加词条与 `plain_hint` 即可即时生效，无需重训模型。
- **显存礼仪**：本机 RTX 5070 Laptop 为 `12 GB` 显存；调用前一律先跑 `deai_cli.py preflight`，空闲显存 `< 9000 MiB` 时短稿/PPT 走 `extract-blocks` / `apply-blocks`，长报告提示用户释放显存，批处理完建议带 `--unload-after` 释放显存。
- **原稿保护**：严禁在未经用户明确要求时传 `--in-place` 覆盖用户原版报告或 PPT。
