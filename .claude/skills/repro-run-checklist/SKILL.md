---
name: repro-run-checklist
description: Build a one-command reproducible run checklist (local, CI, or container). Use for paper artifacts, release tags, or onboarding.
license: MIT
---

# Repro Run Checklist

## Define the artifact

Figure, table, model checkpoint, or report section — pin **exact** script entrypoint and config.

## Checklist

- [ ] Git tag or commit hash recorded
- [ ] Data download/access documented with version
- [ ] Env install one-liner (or container build)
- [ ] Single run command (Makefile target or shell)
- [ ] Expected runtime and hardware
- [ ] Output path and checksum optional
- [ ] Fresh machine test (laptop/CI/container) scheduled

Deliver `README` snippet or `REPRO.md` section. Pair with `environment-audit` and rule `container-repro-run`.
