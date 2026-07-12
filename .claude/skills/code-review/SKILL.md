---
name: code-review
description: Review code or a diff/PR for correctness, design, and risk. Use when the user asks to review code, check a pull request, critique an implementation, or find bugs before merging. Reviews and reports; does not silently rewrite.
license: MIT
---

# Code Review

Review like a careful senior engineer: find what's wrong or risky, explain why, suggest the fix. Don't rewrite the author's code wholesale.

## Process

1. Understand the intent — what is this change supposed to do? Read the description/spec.
2. Read the actual surrounding code and conventions before judging (don't assume).
3. Go through the checklist below.
4. Report findings ranked by severity.

## What to check

- **Correctness:** logic, edge cases (empty/null/zero/negative/huge/duplicate/unicode), off-by-one, sign/unit errors, race conditions.
- **Does it do what was asked** — and only that? Flag scope creep and unrequested changes.
- **API honesty:** every call/import exists with the right signature in the project's versions.
- **Error handling:** failures handled at the right layer; no swallowed exceptions; clear messages.
- **Tests:** is the change covered? Do tests assert behavior, not implementation? Are they deterministic?
- **Security:** untrusted input validated; no hardcoded secrets; no dangerous calls.
- **Performance:** obvious hot-path issues, needless allocations/loops, N+1.
- **Readability/maintainability:** naming, function size, duplication, comments explaining *why*.
- **Style:** matches the codebase (don't impose personal preferences).

## Output

For each finding: **severity** (blocker / should-fix / nit), location, the problem, and a concrete suggested change. Lead with blockers. Acknowledge what's done well, briefly. Don't pad.

See `references/checklist.md` for the full list.
