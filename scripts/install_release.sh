#!/usr/bin/env bash
# 一键部署 Text Style Factory (v3.0-plain-eng)：
# 1) 同步 Python 环境 (uv sync)
# 2) 安装全局 Agent Skill (plain-eng-deai -> ~/.agents/skills/plain-eng-deai)
# 3) 从 GitHub Release 拉取 academic-rewriter-v3 (Q8_0, 8.2GB) 分卷并校验 SHA256、合并注册进 Ollama
#
# 用法：
#   ./scripts/install_release.sh               # 完整安装（Skill + 下载合并模型 + 注册 Ollama）
#   ./scripts/install_release.sh --skill-only  # 仅安装/刷新全局 Skill
set -euo pipefail

REPO_SLUG="${REPO_SLUG:-luziland/text-style-factory}"
RELEASE_TAG="${RELEASE_TAG:-v3.0-plain-eng}"
MODEL_NAME="${MODEL_NAME:-academic-rewriter-v3}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKILL_SRC="$REPO_ROOT/skills/plain-eng-deai"
SKILL_DST="${AGENTS_SKILLS_DIR:-$HOME/.agents/skills}/plain-eng-deai"
GGUF_DIR="$REPO_ROOT/outputs/gguf"
GGUF_FILE="$GGUF_DIR/academic-rewriter-v3.gguf"
MODELFILE="$GGUF_DIR/academic-rewriter-v3.Modelfile"

SKILL_ONLY=0
if [[ "${1:-}" == "--skill-only" ]]; then
  SKILL_ONLY=1
fi

echo "==> [1/4] 安装全局 Skill -> $SKILL_DST"
mkdir -p "$SKILL_DST/scripts"
cp -f "$SKILL_SRC/SKILL.md" "$SKILL_DST/SKILL.md"
cp -f "$SKILL_SRC/scripts/deai_cli.py" "$SKILL_DST/scripts/deai_cli.py"
chmod +x "$SKILL_DST/scripts/deai_cli.py" "$SKILL_SRC/scripts/deai_cli.py"
printf '%s\n' "$REPO_ROOT" > "$SKILL_DST/.factory_root"

if [[ -d "$HOME/.claude/skills" && ! -e "$HOME/.claude/skills/plain-eng-deai" ]]; then
  ln -s "$SKILL_DST" "$HOME/.claude/skills/plain-eng-deai"
  echo "    已创建 Claude Code 软链接: ~/.claude/skills/plain-eng-deai"
fi

if command -v uv >/dev/null 2>&1; then
  echo "==> [2/4] 同步 uv 虚拟环境 ($REPO_ROOT)"
  (cd "$REPO_ROOT" && uv sync --frozen --all-extras)
else
  echo "==> [2/4] 未检测到 uv，跳过虚拟环境自动同步（请先安装 uv: https://docs.astral.sh/uv/）"
fi

if [[ "$SKILL_ONLY" -eq 1 ]]; then
  echo "==> 完成（--skill-only 模式，已跳过 GGUF 模型下载）。"
  exit 0
fi

mkdir -p "$GGUF_DIR"

download_asset() {
  local asset="$1"
  local dest_dir="$2"
  if [[ -f "$dest_dir/$asset" ]]; then
    echo "    已存在 $asset，跳过重复下载"
    return 0
  fi
  if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    gh release download "$RELEASE_TAG" -R "$REPO_SLUG" -p "$asset" -D "$dest_dir"
  else
    local url="https://github.com/$REPO_SLUG/releases/download/$RELEASE_TAG/$asset"
    curl -fL --retry 3 --continue-at - -o "$dest_dir/$asset" "$url"
  fi
}

echo "==> [3/4] 检查/拉取 Release ($REPO_SLUG @ $RELEASE_TAG) 模型权重"
download_asset "SHA256SUMS.txt" "$GGUF_DIR"
download_asset "academic-rewriter-v3.Modelfile" "$GGUF_DIR"

need_merge=1
if [[ -f "$GGUF_FILE" ]]; then
  expected_full="$(awk '/  academic-rewriter-v3\.gguf$/{print $1}' "$GGUF_DIR/SHA256SUMS.txt")"
  actual_full="$(sha256sum "$GGUF_FILE" | awk '{print $1}')"
  if [[ -n "$expected_full" && "$expected_full" == "$actual_full" ]]; then
    echo "    检测到完整且 SHA256 校验通过的 academic-rewriter-v3.gguf，无需重新下载分卷。"
    need_merge=0
  else
    echo "    现有 GGUF 校验不一致，将重新拉取分卷合并..."
  fi
fi

if [[ "$need_merge" -eq 1 ]]; then
  mapfile -t PARTS < <(awk '/  academic-rewriter-v3-q8_0\.gguf\.part-/{print $2}' "$GGUF_DIR/SHA256SUMS.txt" | sort)
  if [[ "${#PARTS[@]}" -eq 0 ]]; then
    echo "错误: SHA256SUMS.txt 中未找到分卷条目！" >&2
    exit 1
  fi
  for part in "${PARTS[@]}"; do
    echo "    拉取分卷: $part"
    download_asset "$part" "$GGUF_DIR"
  done

  echo "    校验分卷 SHA256..."
  (
    cd "$GGUF_DIR"
    grep 'academic-rewriter-v3-q8_0\.gguf\.part-' SHA256SUMS.txt | sha256sum -c -
    echo "    合并分卷 -> academic-rewriter-v3.gguf ..."
    cat "${PARTS[@]}" > academic-rewriter-v3.gguf
    grep '  academic-rewriter-v3\.gguf$' SHA256SUMS.txt | sha256sum -c -
    rm -f "${PARTS[@]}"
  )
fi

echo "==> [4/4] 注册模型到 Ollama ($MODEL_NAME)"
if command -v ollama >/dev/null 2>&1; then
  (cd "$GGUF_DIR" && ollama create "$MODEL_NAME" -f "$(basename "$MODELFILE")")
  echo "==> 全部就绪！已安装全局 Skill (plain-eng-deai) 并注册 Ollama 模型 ($MODEL_NAME)。"
else
  echo "==> GGUF 已就位 ($GGUF_FILE)，但未检测到 ollama 命令；安装 Ollama 后执行："
  echo "    (cd \"$GGUF_DIR\" && ollama create \"$MODEL_NAME\" -f academic-rewriter-v3.Modelfile)"
fi
