#!/usr/bin/env bash
# 一次性配置：本仓库用个人 GitHub 推送，不改全局 git 公司账号
# 用法: bash scripts/git-personal-remote.sh YOUR_GITHUB_USER [your@gmail.com] [Your Name]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

USER="${1:?用法: $0 YOUR_GITHUB_USER [email] [name]}"
EMAIL="${2:-}"
NAME="${3:-}"

KEY="${HOME}/.ssh/id_ed25519_github_personal"
REPO_NAME="${REPO_NAME:-pcba-anomalydino}"

if [[ -n "$EMAIL" ]]; then
  git config user.email "$EMAIL"
  echo "[ok] 本仓库 user.email = $EMAIL"
fi
if [[ -n "$NAME" ]]; then
  git config user.name "$NAME"
  echo "[ok] 本仓库 user.name = $NAME"
fi

if [[ -f "$KEY" ]]; then
  git config core.sshCommand "ssh -i ${KEY} -o IdentitiesOnly=yes"
  REMOTE="git@github.com-personal:${USER}/${REPO_NAME}.git"
  echo "[ok] core.sshCommand -> 个人 SSH 密钥"
else
  echo "[warn] 未找到 ${KEY}，将使用 HTTPS remote（push 时需 Personal Access Token）"
  REMOTE="https://github.com/${USER}/${REPO_NAME}.git"
fi

if git remote get-url origin &>/dev/null; then
  git remote set-url origin "$REMOTE"
else
  git remote add origin "$REMOTE"
fi

echo "[ok] origin = $REMOTE"
echo ""
echo "下一步："
echo "  1. 在个人 GitHub 创建 Private 仓库: ${REPO_NAME}"
echo "  2. 若用 SSH：配置 ~/.ssh/config 里的 github.com-personal（见 docs/PERSONAL_GITHUB.md）"
echo "  3. git push -u origin main"
