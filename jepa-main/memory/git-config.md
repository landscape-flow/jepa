---
name: git-config
description: "Git/GitHub config and memory sync policy — remotes, auth, identity, and mirroring rules"
metadata: 
  node_type: memory
  type: reference
  originSessionId: 47e85be3-08a5-48d1-bedb-9345ad0f6bb7
---

# Git / GitHub 配置

- **本地路径**: `/home/flow/code/jepa/`（git 根目录，`jepa-main/` 是子目录）
- **远程**: `git@github.com:landscape-flow/jepa.git`（SSH）
- **GitHub 页面**: https://github.com/landscape-flow/jepa
- **分支**: `main`

## 用户身份
```
git config --global user.name  "zanebiann"
git config --global user.email "470598278@qq.com"
```

## SSH 认证
- **密钥**: `~/.ssh/id_ed25519`（ED25519）
- **公钥**: `~/.ssh/id_ed25519.pub`
- **GitHub SSH keys**: https://github.com/settings/keys

## 代理
- **HTTP/HTTPS 代理**: `http://127.0.0.1:7897`（git 全局配置）
- **SSH** 直连，不走代理
- 如果 HTTPS push 失败，改用 SSH

## 常用操作
```bash
git -C /home/flow/code/jepa status
git -C /home/flow/code/jepa add <files>
git -C /home/flow/code/jepa commit -m "message"
git -C /home/flow/code/jepa push
ssh -T git@github.com                    # 测试连接
```

## 记忆同步规则
每次更新 `~/.claude/projects/-home-flow-code-jepa/memory/` 后，必须同步到 git 仓库：
```bash
cp ~/.claude/.../memory/*.md /home/flow/code/jepa/jepa-main/memory/
git -C /home/flow/code/jepa add jepa-main/memory/ && git commit -m "sync memory" && git push
```
这样 clone 仓库到任何机器都能看到项目记忆。

See also: [[jepa-project-overview]]
