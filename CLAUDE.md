# Project Instructions for AI Agents

This file provides instructions and context for AI coding agents working on this project.

**Claude Code project pack:** `.claude/` (rules, commands, skills, agents, cloud-safe hooks).

## Issue tracking (source of truth)

**Canonical SoT = GitHub issues + Linear twins (`RM-*`).** Status, milestones,
close state, and handoff are decided there.

The GitHub Project [Model Systems & Compression](https://github.com/users/rmems/projects/6) and Linear project **Grok-1 Model Systems & Quantization** track this work.

## After a squash merge: delete the branch (verify first), avoid blind rebase

PRs here land as **squash merges**, which create one new commit on `main` with
**no ancestry link** to the branch's individual commits. The local branch still
holds all of them.

After a PR has been squash-merged, rebasing its branch replays every original commit onto a
`main` that already contains the same content under a different SHA. Git cannot
tell they are equivalent and stops on `both added (AA)` conflicts in essentially
every file the branch touched.

```bash
# WRONG after your PR was squash-merged -- 27 commits, ~8 AA conflicts
git checkout experiment/my-branch && git pull --rebase

# RIGHT: the work is already on main; start clean
git checkout main && git pull --ff-only
# Branch deletion is manual — verify first, then delete only if you intend to:
# git diff --stat origin/main experiment/my-branch  # should be empty if fully merged
# git branch -D experiment/my-branch  # manual only
git checkout -b feat/next-thing
```

Confirm the branch really is fully merged before deleting — an empty diff means
it contributes nothing beyond `main` (manual check):

Do **not** try to resolve these conflicts; abort the rebase instead.

## Build & Test

Rust edition 2024 crate. CLI binary is feature-gated.

Prefer the root `justfile` (#62 / RM-250):

```bash
just --list
just check              # fmt + clippy (cli) while iterating
just test               # cargo test --features cli + Python unittests
just ci                 # pre-PR parity with GitHub Actions
just doctor             # env/path diagnosis (ok/warn/missing; non-zero only if recipe broken)
just experiment-smoke   # release CLI --help + local data probe
```

If `just` is unavailable, mirror the recipes manually (include Python — do not cargo-only):

```bash
# just check
cargo fmt --all -- --check
cargo clippy --all-targets --features cli --locked -- -D warnings

# just test (numpy required for several scripts/test_* modules)
# These twenty modules are `_python-tests` in the justfile and the twenty
# unittest steps in .github/workflows/python-scripts.yml. Keep all three lists
# in sync: a module omitted here is one an agent will silently skip.
# (GH #98 added the final two and folded away `_python-tests-extra`; before it
# landed, CI ran only the first eleven. GH #142 / RM-1026 added ordered inputs.)
python3 -c 'import numpy; print(numpy.__version__)'
cargo test --features cli --locked
python3 -m unittest scripts.test_export_grok1_embedding_npy -v
python3 -m unittest scripts.test_export_grok1_int8_npy -v
python3 -m unittest scripts.test_export_grok1_int8_select -v
python3 -m unittest scripts.test_route_preservation_surface -v
python3 -m unittest scripts.test_route_preservation_io -v
python3 -m unittest scripts.test_route_preservation_completeness -v
python3 -m unittest scripts.test_json_canonical -v
python3 -m unittest scripts.test_grok1_multiblock_experiment -v
python3 -m unittest scripts.test_grok1_multiblock_progress -v
python3 -m unittest scripts.test_grok1_multiblock_v4_decision -v
python3 -m unittest scripts.test_grok1_multiblock_side_table -v
python3 -m unittest scripts.test_grok1_multiblock_side_table_binding -v
python3 -m unittest scripts.test_grok1_multiblock_v4_supervisor -v
python3 -m unittest scripts.test_grok1_alpha_schedule_protocol -v
python3 -m unittest scripts.test_grok1_alpha_schedule_runner -v
python3 -m unittest scripts.test_grok1_alpha_schedule_lifecycle -v
python3 -m unittest scripts.test_grok1_block_forward -v
python3 -m unittest scripts.test_grok1_block_weights -v
python3 -m unittest scripts.test_grok1_tau_quality_sweep -v
python3 -m unittest scripts.test_grok1_ordered_inputs -v

# just ci (pre-PR parity; --locked is intentional and stricter than GHA)
cargo fmt --all -- --check
cargo clippy --all-targets --features cli,myelin --locked -- -D warnings
cargo test --all-targets --features cli,myelin --locked
cargo build --all-targets --features cli,myelin --locked
cargo doc --no-deps --features cli,myelin --locked
# + the twenty python3 -m unittest lines above
for f in scripts/*.sh; do bash -n "$f"; done
# GH #98 also made these blocking in CI (.github/workflows/lint.yml):
shellcheck scripts/*.sh .codex/hooks/*.sh
actionlint

# CLI smoke
cargo run --features cli -- --help
cargo run --features cli -- quantize-goz1 --help
```

Python 3 is only required for Grok-1 pickle → `.npy` export and host-side analysis:

| Script | Deps | Scope |
|--------|------|-------|
| `scripts/export_grok1_embedding_npy.py` | **stdlib only** | one f32 tensor per invocation (byte copy) |
| `scripts/export_grok1_int8_npy.py` | **numpy** | int8 `QuantizedWeight8bit` → f32 dequant export; manifest-driven, whole pilot block per invocation (`--block`/`--mode`). `--structural-name` is a debug/repair hatch for partial re-export — not the pilot contract |
| `scripts/goz1_trit_histogram.py` | stdlib only | exact GOZ1 trit counts |
| `scripts/route_preservation_metrics.py` | numpy | fills the run3 route-preservation surface from a pack |

Slash shortcuts (Claude Code): `/smoke`, `/quantize-embed`, `/v2-bridge`, `/pr-ready`.

## Architecture Overview

**grok-ozempic** = SNN-style quantization engine + GOZ1 packing. Grok-1 is the
reference [`ModelProfile`](src/core/models/grok1.rs); add a family via
[`docs/adding-a-model.md`](docs/adding-a-model.md).

| Layer | Role |
|-------|------|
| ModelProfile | Per-family inventory, convention, GIF defaults (`src/core/model.rs`) |
| Manifests | dissect JSON → preserve / fp16 / ternary_snn |
| Stream | Out-of-core three-pass quant (`src/core/stream.rs`); Grok-1 arch metadata still |
| GOZ1 | Binary weight pack (`weight_pack*`) — on-disk layout unchanged |
| Backend | `LocalBackend` CPU today; `MyelinBackend` FFI later |
| Kernels | **Not here** — `myelin-accelerator` owns CUDA |

Key docs: `docs/ARCHITECTURE.md`, `docs/adding-a-model.md`, `docs/dissect-manifest.md`, `docs/grok1-saaq-artifact-flow.md`, `README.md`.

### Critical pipeline facts

1. Official Grok-1 pickle shards are **not** accepted by `quantize-goz1` — export npy first.
2. Runtime V2 structural manifests are **accepted** in `resolve_manifest` (**#40 / RM-191**); V2 requires structural-named inputs and hard-errors on any unmatched tensor (no defaults fallthrough).
3. Prefer `dissect/grok-1/structural-manifest.json` for real packs when inputs are structural-named (export-script npy stems); `baseline.json` (V1) remains for legacy `blk.*` names. Authoritative structural names: `~/rmems/grok-result/xai-dissect/LATEST_CORRECT_GROK1_RUN/manifests/xai-grok-1-ckpt-0/`.
4. Preserve > fp16 > ternary_candidates > defaults — a name mismatch that ternary-quantizes routers/norms is a classification bug (fix the matcher; do not paper over with defaults).

### Open critical path

**Do not hardcode issue numbers here.** This table went stale for ~40 commits
while naming #40 and #39 as open; both had shipped (`67034e8`, `73cf7d3`), so
agents were pointed at finished work. Read the live board instead:

```bash
gh issue list --repo rmems/grok-ozempic --state open --limit 30
```

Shipped and no longer open: **#40 / RM-191** (V2 structural name bridge in
`resolve_manifest`) and **#39 / RM-190** (first embedding → GOZ1 experiment;
results under `reports/grok-1-first-embed-goz1/`). Both are load-bearing
context for new work — they are listed here as *history*, not as open items.

## Conventions & Patterns

- **Commits:** imperative subject, why in the body, GH + Linear IDs when known. Claude Code cloud adds `Claude-Session:` trailers automatically.
- **PR titles:** include GH + Linear IDs, e.g. `(#40 / RM-191)`.
- **Tracking:** GitHub issues and Linear.
- **No secrets** in repo or cloud environment variables that are world-readable.
- **Feature flag:** production CLI uses `--features cli`.

### Claude Code on the web

- Anthropic-managed VM (Ubuntu, Rust preinstalled). Repo clone only — **no** home checkpoints.
- Customize packages via **claude.ai cloud environment** setup script (not a repo Dockerfile).
- SessionStart runs `scripts/claude-session-start.sh`.
- Multi-GiB quant experiments need local machine or Remote Control.

### Multi-agent environment handoff

| Path | Audience |
|------|----------|
| `.claude/` + this file | Claude Code local + cloud |
| `.cursor/Dockerfile` | Cursor cloud agents |
| `.devin/blueprint.yaml` | Devin |

## Agent pack map

| Path | Purpose |
|------|---------|
| `.claude/rules/` | Standing project constraints (GOZ1, manifests, kernels, workflow) |
| `.claude/commands/` | `/smoke`, `/quantize-embed`, `/v2-bridge`, `/pr-ready` |
| `.claude/skills/` | Deep playbooks for quantize + structural V2 |
| `.claude/agents/goz1-reviewer.md` | Review specialist |
| `.codex/agents/goz1-reviewer.toml` | Codex counterpart of the same reviewer |
| `scripts/claude-session-start.sh` | Cloud-safe SessionStart / PreCompact |

**`.claude/` is the single source for rules and skills.** Other agent surfaces
(`.codex/`, `.cursor/`, `.devin/`) should *reference* those files, not copy them.
A forked copy drifts silently: the untracked `.agents/skills/` duplicate was
found pointing at `.Codex/rules/manifests.md`, a path that exists in no casing,
and is now gitignored (GH #96).
