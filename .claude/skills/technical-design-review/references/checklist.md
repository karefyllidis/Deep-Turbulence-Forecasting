# Technical Design Review Checklist

## Problem
- [ ] Problem stated clearly; design solves it
- [ ] Success criteria / requirements explicit and measurable

## Architecture
- [ ] Clear component boundaries and responsibilities
- [ ] No dependency cycles; sane dependency direction
- [ ] Coupling minimized; cohesion high

## Data
- [ ] Data flow traced end to end
- [ ] Single source of truth identified
- [ ] No hidden global/shared mutable state

## Interfaces
- [ ] APIs minimal, consistent, hard to misuse
- [ ] Versioning / backward-compatibility considered
- [ ] Contracts and types clear

## Failure & scale
- [ ] Partial-failure, retry, idempotency behavior defined
- [ ] Concurrency model sound
- [ ] Scale/perf/latency/cost limits known and met
- [ ] Graceful degradation on overload

## Validation (models/scientific)
- [ ] Correctness check defined (reference solution, conservation, benchmark)
- [ ] Assumptions and boundary conditions stated

## Operability
- [ ] Observability (logs/metrics/traces)
- [ ] Deployment, rollback, and migration path

## Trade-offs
- [ ] Alternatives considered with rationale
- [ ] Chosen complexity justified by need
- [ ] Security/privacy/compliance addressed
