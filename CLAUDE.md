# Deep Turbulence Forecasting

Deep (transformer-based) forecasting of **2D isotropic turbulence** from JHTDB velocity slices. Deep-learning only — no classical ML baselines (KNN/XGBoost were removed; don't reintroduce them). 3D and Jupyter workflows are dropped for now; keep new work 2D-script-based unless asked otherwise.

## Data pipeline

- `configs/jhtdb.yaml` has a `storage: local|external` selector (`local` = repo `data/`, laptop-only; `external` = the drive path in the same file, for high-resolution datasets). Override per run with `--storage`, never by hand-editing the YAML for a one-off.
- Downloads and extractions are cached (params sidecar next to the `.h5`; mtime check on the `.npy` outputs). Don't remove this caching or reruns will silently re-hit the JHTDB API. Use `--force` to bypass intentionally.
- `configs/training.yaml` is for `scripts/train.py` (experiment/data/model/training sections) — separate from `configs/jhtdb.yaml`.

## Personal coding style

Derived from the repo owner's other projects — follow these by default:

- **No ternary chains for decisions.** A one-line ternary is fine only for a single, side-effect-free value fallback. Anything with more than one condition, a raise, or a return path gets an explicit `if`/`elif`/`else` block.
- **CLI parameter resolution**: args default to `None`; resolve with `if args.value is None: value = ... else: value = args.value` — not `args.value or default`.
- **Boolean flags/settings are prefixed `if_`** (e.g. `if_save_model`), not `is_`/`has_`/`should_`.
- **`ALL_CAPS` only for genuine constants**; user-tunable settings stay lowercase, consistently.
- **`pathlib.Path` exclusively** — never `os.path`. Resolve repo root once near the top: `REPO_ROOT = Path(__file__).resolve().parent(s[...])`.
- **f-strings only** for formatting.
- **Docstrings**: short, one-line, imperative (`"""Do X."""`). No Google/NumPy `Args:`/`Returns:` sections. Longer prose only for top-level pipeline-script headers.
- **Comment trade-offs on tunables**: `# lower = faster, less capacity; higher = slower, richer fits`.
- **No `assert` for validation** — `raise ValueError(...)` with an f-string stating the bad value and valid choices.
- **Keyword-only (`*,`)** for optional/config function parameters.
- **`@dataclass`** (`frozen=True` where immutable) for config/result objects once the codebase has enough of them to warrant it — don't force it onto a couple of loose dicts.
- **No inline `TODO`/`FIXME`** — track real open work in a top-level doc if it needs tracking.
- **Git commits**: imperative subject line, `-`-bulleted body only for larger/multi-part changes, no conventional-commit prefixes. Small, logically-grouped commits over one giant diff — ask before batching unrelated changes together.

## Working with this repo

- Anti-over-engineering: build only what's asked. No speculative flags/config/abstraction for single-use code; inline first, extract on the second real use.
- Accuracy over agreement: never invent APIs/signatures; verify by reading the source, not by guessing. Don't claim something "works" without having run it.
- Security: never hardcode tokens/paths; `JHTDB_TOKEN` comes from env/`.env`/`private/.env` only, never a literal in code.
- Testing: when adding real logic (not stubs), write a test that would fail before the fix and pass after, rather than asserting success from reading the diff.
- Dataset splits, once training exists: document how each split was made and why; no leakage across splits; record seeds and split manifests, not just ratios.
- Reproducibility: record RNG seeds, data provenance (JHTDB dataset name + params), and units for anything that ends up in a plot or a metric.
- Dependencies: don't add a package the stdlib or an existing dep already covers; justify any new one in one line.
- Big or multi-file changes: state a short plan (files + why) before starting; confirm before destructive/irreversible actions (deleting tracked files, force-push, history rewrites).

## Skills and rules

`.claude/skills/` has specialized skills for this kind of work (code review, scientific Python analysis, dataset-card/split-audit, experiment tracking, HPC job hygiene, PR authoring). Reach for them when the task matches rather than reinventing the checklist inline.
