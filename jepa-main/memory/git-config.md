---
name: git-config
description: "Git and GitHub configuration for this project — remotes, auth, user identity"
metadata: 
  node_type: memory
  type: reference
  originSessionId: 47e85be3-08a5-48d1-bedb-9345ad0f6bb7
---

# Git / GitHub 配置

## 仓库信息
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
- **指纹**: `SHA256:DX1deiASByj0oLbZyG0l7i4ZTI+yar4u9wKyORhFNJc`
- **GitHub SSH keys 管理**: https://github.com/settings/keys

## 代理
- **HTTP/HTTPS 代理**: `http://127.0.0.1:7897`（git 全局配置）
- **SSH** 直连，不走代理
- 如果 HTTPS push 失败（TLS 握手错误），改用 SSH —— 已验证可用

## 常用操作
```bash
# 查看状态
git -C /home/flow/code/jepa status

# 提交
git -C /home/flow/code/jepa add <files>
git -C /home/flow/code/jepa commit -m "message"

# 推送
git -C /home/flow/code/jepa push

# 拉取
git -C /home/flow/code/jepa pull

# 测试 SSH
ssh -T git@github.com
```

## 注意事项
- `.git` 在 `/home/flow/code/jepa/`，不是在 `jepa-main/` 里
- 用 SSH 不要用 HTTPS（HTTPS 走代理时 TLS 握手有问题）
- 换新机器/重装系统后需要重新生成 SSH key 并上传到 GitHub

See also: [[jepa-project-overview]], [[lewm-subproject]]
