---
name: user-wants-context-persistence
description: User prefers context to persist across sessions and wants important findings saved to memory
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 47e85be3-08a5-48d1-bedb-9345ad0f6bb7
---

The user accidentally closed a previous Claude Code window and lost all chat history. They want important context, decisions, and findings to be saved to memory going forward so they don't lose progress if a window is closed.

**Why:** Previous session's chat history is not recoverable after window close. Memory files persist across sessions.

**How to apply:** After key decisions, findings, or progress milestones, proactively suggest saving to memory. When the user asks to remember something, write it to the project memory directory immediately. Link related memories together.
