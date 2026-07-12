---
name: issue-to-spec
description: Turn a vague GitHub/issue request into an actionable spec with acceptance criteria. Use before coding from a ticket or when scoping agent work.
license: MIT
---

# Issue to Spec

## Clarify

Problem statement, user/reader, constraints (deadline, no new deps, backward compat), non-goals.

## Spec sections

1. **Goal** — one sentence success condition
2. **Background** — minimal context
3. **Requirements** — numbered, testable
4. **Acceptance criteria** — checkboxes a reviewer can verify
5. **Out of scope**
6. **Open questions** — blockers only

## Output

Markdown ready to paste into an issue or plan file. If requirements conflict, surface the conflict — do not silently pick.

Pairs with `spec-first-planning` (portable_general advanced) and `pr-author` for delivery.
