# Code Review Checklist

## Correctness
- [ ] Does what the description/spec says
- [ ] Edge cases: empty, null, zero, negative, very large, duplicates, unicode
- [ ] Off-by-one, sign, unit, and rounding errors
- [ ] Concurrency / shared-state / ordering issues
- [ ] Float comparison uses tolerance, not `==`

## Scope
- [ ] Only the intended change; no drive-by refactors or reformatting
- [ ] No speculative features/abstractions added

## API & imports
- [ ] Every symbol/import exists in the pinned versions
- [ ] Signatures (arg order/names/types) match reality

## Errors & robustness
- [ ] Failures handled at the right layer; no bare/empty except
- [ ] Clear error messages; no silent corruption
- [ ] Resources closed (context managers); no leaks

## Tests
- [ ] New/changed behavior is covered
- [ ] Tests assert behavior, not internals
- [ ] Deterministic (seeded, no live network/clock)
- [ ] A regression test added for any bug fixed

## Security
- [ ] Untrusted input validated/sanitized
- [ ] No hardcoded secrets or PII in logs
- [ ] No eval/exec/shell-injection/unsafe deserialization

## Quality
- [ ] Names say what things are
- [ ] No needless duplication
- [ ] Comments explain why, not what
- [ ] Matches project style/formatter
- [ ] No obvious hot-path performance issue
