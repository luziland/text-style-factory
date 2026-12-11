# Text Style Factory（工科通俗化去 AI 味与无损文风渲染工厂 `v3.0-plain-eng`）

基于 **三态非对称外科切除造数 + ORPO 反近义词偷懒对齐 + `MaskGuard` 物理/排版 100% 硬护栏 + `SlopScorer` 工科通俗化降维评分器** 的本地无损去 AI 味系统。支持 **`.md`、`.tex`、`.docx`（Word 实验报告）与 `.pptx`（PPT 幻灯片及备注）** 无损洗稿，并已封装为全局 Agent Skill `~/.agents/skills/plain-eng-deai/`。

---

## 核心特性（`v3.0-plain-eng`）

1. **三态外科切除（有水狠拧、无水守恒）**：整句蒸发首尾零物理信息的背景拔高与价值升华，彻底拆解“并非……而是…… / 双刃剑 / 黄金法则”等 AI 排比套话及“手把手 / 极易翻车 / 彻底堵死”等口语词；输入已是高密度干货时保持原样不动。
2. **工科平实化降维（专治大厂黑话与跨界炫技大词）**：内置 `DeJargonConfig` 与动态“工科降维译人话”子提示，精准识别并压制 `赋能 / 范式 / 抓手 / 闭环 / 颗粒度 / 底层逻辑 / 顶层设计 / 多维协同 / 全链路` 及无语境支撑的 `跃迁 / 鲁棒性 / 亚谐锁相 / 先验 / 证伪 / 光路耦合机制 / 对称性破缺` 等词，翻译为“具体器件/物理量 + 直接动作/变化”的直白语言。
3. **100% 物理与 Office 结构零损**：
   - `MaskGuard` + `typography.py`：100% 锁死 LaTeX 公式（含裸 `\begin{aligned}` 与 `\left(...\right)`）、带量纲有效数字、连字符型号（`1157-8W`、`LM317T`）、函数半角括号（`u(f)`、`u_A(Δd)`）与填空槽 `______`；
   - `.docx` / `.pptx` 原生 OOXML 节点级替换：100% 保留 Word 表格、插图、公式块及 PPT 母版布局、项目符号层级、字号加粗颜色、上下标、图表与动画时间轴，自动导出双栏高亮 `*.compare.html` 验收页。

---

## 目录结构

```text
text-style-factory/
├── HANDOFF.md                      # v3.0-plain-eng 封版归档说明、基线指标与协作红线
├── scripts/
│   └── install_release.sh          # 一键安装全局 Skill + 拉取合并 Release GGUF + 注册 Ollama
├── skills/
│   └── plain-eng-deai/             # 全局去 AI 味 Agent Skill 正本 (SKILL.md + scripts/deai_cli.py)
├── configs/
│   ├── academic_rules.yaml         # 学术/工科规则：掩码、排版、三态造数、工科降维词表与推理超参
│   └── sources_manifest.yaml       # 2022 年前跨学科 3:4:3 均衡语料清单
├── notebooks/
│   └── colab_academic_v3_train.ipynb # Colab T4 (FP16) SFT + ORPO 训练与 Q8_0 GGUF 导出脚本
├── outputs/
│   └── models/
│       └── academic_slop_scorer.joblib # 离线毫秒级 AI 味评分器 (ROC-AUC = 0.9760)
├── src/
│   ├── common/
│   │   ├── config.py               # 声明式 YAML 配置模型（含 DeJargonConfig）
│   │   ├── mask_guard.py           # 公式/引用/填空掩码与有效数字/核心术语防篡改硬护栏
│   │   ├── typography.py           # 国标全角排版双向归一化、列表序号对齐与截断/泄漏守卫
│   │   ├── slop_scorer.py          # TF-IDF 逻辑回归 + 套话/黑话/炫技词分级罚分器
│   │   ├── docx_io.py              # 无损 OOXML (.docx) 段落级读写与块抽取器
│   │   ├── pptx_io.py              # 无损 OOXML (.pptx) 幻灯片/备注读写与块抽取器
│   │   └── llm_client.py           # 异步造数与本地 ollama-cli 推理客户端
│   ├── pipelines/
│   │   └── academic_builder.py     # 3:4:3 语料清洗切块与 75/15/10 三态逆向造数管线
│   ├── train/
│   │   ├── train_unsloth.py        # Unsloth QLoRA SFT + ORPO 训练与导出
│   │   └── export_llamafactory.py  # LLaMA-Factory 数据包导出器
│   └── factory/
│       ├── rewriter_cli.py         # Best-of-3 + 跨标题清滑窗 + 动态工科降维批量渲染 CLI
│       ├── compare_html.py         # 双栏字符级高亮 Diff 与结构完整性 HTML 报告生成器
│       └── register_ollama.py      # 锁定 Qwen3 enable_thinking=False ChatML 的 Modelfile 生成器
└── tests/                          # 73 项全量回归与无损结构单元测试
```

---

## 一键安装（含全局 Skill + GitHub Release 8.2GB `Q8_0` 模型）

新机器克隆后直接执行一键部署脚本，即可自动安装 `~/.agents/skills/plain-eng-deai`、拉取并校验合并 `v3.0-plain-eng` Release 中的 `academic-rewriter-v3`（`Q8_0`）分卷权重并注册进 Ollama：

```bash
git clone https://github.com/luziland/text-style-factory.git "$HOME/text-style-factory"
cd "$HOME/text-style-factory"
./scripts/install_release.sh
```

（若本机已有 GGUF 权重、仅需更新全局 Skill，可运行 `./scripts/install_release.sh --skill-only`。）

---

## 日常使用（推荐通过全局 `plain-eng-deai` Skill CLI）

```bash
# 1. 前置显存与文档体量路由探测
uv run --no-sync --directory "$HOME/text-style-factory" \
  python "$HOME/.agents/skills/plain-eng-deai/scripts/deai_cli.py" preflight \
  --input /path/to/report_or_slides.pptx \
  --include-notes \
  --output /tmp/deai_preflight.json

# 2. 本地满血 academic-rewriter-v3 一键无损去 AI 味（默认另存 *_deai.* + *.compare.html）
uv run --no-sync --directory "$HOME/text-style-factory" \
  python "$HOME/.agents/skills/plain-eng-deai/scripts/deai_cli.py" rewrite \
  --input /path/to/report_or_slides.pptx \
  --include-notes \
  --unload-after \
  --output /tmp/deai_summary.json

# 3. 毫秒级纯 CPU 离线 AI 味/黑话审计与 MaskGuard 守恒复核
uv run --no-sync --directory "$HOME/text-style-factory" \
  python "$HOME/.agents/skills/plain-eng-deai/scripts/deai_cli.py" audit \
  --input /path/to/report_or_slides_deai.pptx \
  --source /path/to/report_or_slides.pptx \
  --include-notes \
  --output /tmp/deai_audit.json
```

运行全套回归测试：
```bash
cd "$HOME/text-style-factory"
uv run --no-sync pytest -q
```
