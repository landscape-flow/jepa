---
name: memory-sync-policy
description: Every memory update must be synced to the git repo and pushed — keeps two copies in sync
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 47e85be3-08a5-48d1-bedb-9345ad0f6bb7
---

When updating any file under the Claude Code project memory directory:

**Source (Claude Code reads this)**:
`/home/flow/.claude/projects/-home-flow-code-jepa/memory/`

**Mirror (committed to git)**:
`/home/flow/code/jepa/jepa-main/memory/`

**Rule**: After every memory write/edit, immediately:
1. `cp` the changed file(s) from source to mirror
2. Commit the mirror changes
3. Push to `git@github.com:landscape-flow/jepa.git` (SSH)

This ensures the user can clone the repo on another machine and have all project knowledge available.

**Why:** User wants to be able to clone the repo on any computer and have the same context. Claude Code's project memory lives in `~/.claude/` which is outside the repo — syncing to `jepa-main/memory/` makes it portable.

**How to apply:** After any Write/Edit to memory files, run the sync+commit+push as a single sequence. Mention "synced and pushed" in the response.

See also: [[git-config]]
