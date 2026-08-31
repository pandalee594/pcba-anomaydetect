# 推到个人 GitHub（不改全局 git 公司账号）

全局 `git config --global user.*` 仍是公司账号也没关系。  
**只在当前仓库**覆盖身份和 SSH 密钥即可。

## 1. 个人 GitHub 准备

1. 登录**个人** GitHub → New repository → **Private**
2. 仓库名示例：`pcba-anomalydino`（不要勾选 README，避免冲突）
3. 个人账号 → Settings → SSH and GPG keys → 添加一把**个人专用**公钥

生成个人密钥（若还没有）：

```bash
ssh-keygen -t ed25519 -C "your_personal@gmail.com" -f ~/.ssh/id_ed25519_github_personal
cat ~/.ssh/id_ed25519_github_personal.pub
# 把输出粘贴到个人 GitHub → SSH keys
```

## 2. SSH 别名（推荐）

编辑 `~/.ssh/config`，**追加**（不动公司那套）：

```
Host github.com-personal
    HostName github.com
    User git
    IdentityFile ~/.ssh/id_ed25519_github_personal
    IdentitiesOnly yes
```

测试：

```bash
ssh -T git@github.com-personal
# 应显示你的个人 GitHub 用户名
```

## 3. 仅在本仓库设置（在项目根目录执行）

```bash
cd /path/to/morecomponent

# 提交作者：只影响这个仓库
git config user.name "YourPersonalName"
git config user.email "your_personal@gmail.com"

# 推送时强制用个人密钥（只影响这个仓库）
git config core.sshCommand "ssh -i ~/.ssh/id_ed25519_github_personal -o IdentitiesOnly=yes"

# 关联个人远程（把 YOUR_USER 换成个人用户名）
git remote add origin git@github.com-personal:YOUR_USER/pcba-anomalydino.git

# 首次推送
git push -u origin main
```

> `git config` 不加 `--global` 时，配置写在 `.git/config`，**不会改** `~/.gitconfig` 里的公司账号。

## 4. 以后日常用法

```bash
git add .
git commit -m "update demo"
git push    # 自动走个人 SSH，与公司账号无关
```

## 备选：HTTPS + Token（不用 SSH）

```bash
git remote add origin https://github.com/YOUR_USER/pcba-anomalydino.git
git config credential.helper store
git push -u origin main
# 用户名填 GitHub 用户名，密码填 Personal Access Token（不是登录密码）
```

Token 会存在 `~/.git-credentials`；若担心与公司混用，可改用 SSH 方案。

## 5. 若 remote 已误绑公司仓库

```bash
git remote remove origin
git remote add origin git@github.com-personal:YOUR_USER/pcba-anomalydino.git
```
