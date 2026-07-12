---
name: technical-design-review
description: Review a technical design, architecture, or system proposal. Use when evaluating a design doc, system architecture, API design, data flow, or a proposed approach before implementation — for risks, maintainability, and alternatives.
license: MIT
---

# Technical Design Review

Evaluate a design before it's built. The goal is to surface risks and better options while change is cheap.

## What to examine

- **Problem fit:** does the design actually solve the stated problem? Is the problem framed correctly?
- **Architecture:** component boundaries, responsibilities, coupling/cohesion. Any cycles or god-objects?
- **Data flow:** how data moves, where it's stored, what owns the source of truth. Hidden global/shared state?
- **Interfaces/APIs:** minimal, consistent, versionable, hard to misuse. Backward compatibility.
- **Failure & edge behavior:** partial failure, retries, idempotency, concurrency, scale limits, degradation.
- **Constraints:** performance, memory, latency, cost, security/privacy, compliance — are they met and stated?
- **Validation (for models/scientific systems):** how will correctness be checked? Against what reference?
- **Operability:** observability, deployment, rollback, migration path.
- **Maintainability:** can the team own it? Complexity vs. benefit.
- **Alternatives:** what other designs were considered, and is the chosen trade-off justified?

## Output

A structured review: strengths, risks (ranked by severity/likelihood), open questions, and concrete recommendations. Distinguish "must address before building" from "revisit later". Propose the simpler alternative where one exists.

See `references/checklist.md`.
