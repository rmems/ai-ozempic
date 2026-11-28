# Agent workflow

## Tracking

- **Canonical SoT = GitHub issues + Linear (`RM-*`).** Create/update/close there for anything that must survive machines or agents. Markdown under `.claude/` is acceptance/scope, not the tracker.
- **Board scope:** GitHub Project [Model Systems & Compression](https://github.com/users/rmems/projects/6) and Linear project **Grok-1 Model Systems & Quantization** track the same work.
- **After a squash merge, branch deletion is manual — never `git pull --rebase` it.**
  Verify with `git diff --stat origin/main <branch>` first (should be empty if fully merged), then delete manually only if intended. Squash merges leave no ancestry link, so replaying commits onto `main` conflicts (`AA`) on every file it touched. See `CLAUDE.md`.

### Issue relationships (what next after close)

- Use GitHub issues and Linear for status, parent and dependency relationships, and follow-on work.

## Quality gates before done

Prefer the root `justfile` tiers (#62 / RM-250):

```bash
just check   # iterate (fmt + clippy --features cli)
just ci      # before done / pre-PR (matches rust.yml + python-scripts.yml spirit)
just doctor  # env/data diagnosis (always exit 0)
```

Slash commands `/smoke` (`just check` + `just test`) and `/pr-ready` (`just ci`) call the same recipes.

Equivalent cargo matrix if `just` is unavailable (see `.github/workflows/rust.yml`; `--locked` is stricter than CI and preferred):

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --features cli,myelin --locked -- -D warnings
cargo test --all-targets --features cli,myelin --locked
cargo build --all-targets --features cli,myelin --locked
cargo doc --no-deps --features cli,myelin --locked
```

CLI-focused fast path while iterating (fallback without `just`):

```bash
cargo clippy --all-targets --features cli --locked -- -D warnings
cargo test --features cli --locked
```

## Commits and PRs

- Clear imperative subjects; body explains **why**. Link GH + Linear IDs when known.
- Claude Code on the web already attaches a `Claude-Session:` trailer / session URL — do not invent a third-party tool citation.
- PR titles include GH issue + Linear when known, e.g. `(#40 / RM-191)`.
- Do not commit secrets, multi-GiB weights,.
- Session is not complete until **`git push`** succeeds (mandatory session-completion protocol in `CLAUDE.md` / `AGENTS.md`). Do not leave finished work only on the local machine.

## GitHub issues / PRs (MCP first + xAI citation)

Prefer the **GitHub MCP** (`github__issue_write`, `github__add_issue_comment`, `github__triage_issue`) over bare `gh` for create/update/triage when the server is connected — set labels, milestone, assignees, and body in one shot.

**Always cite the agent** on create and on material triage comments (Grok Build / xAI). Do not ship bare issues.

Required first line of every new issue/PR body (and Linear twin description):

```markdown
**Agent:** Grok Build: Grok 4.5 (xAI) · **Issue:** #N / Linear RM-XXX
```

If Linear IDs are unknown at create time, still open with:

```markdown
**Agent:** Grok Build: Grok 4.5 (xAI)
```

…then patch the body once twins exist.

Also set on create (do not leave for a follow-up turn):

| Field | Default for this repo |
|-------|------------------------|
| `assignees` | `rmems` (owner) unless user names someone else |
| `milestone` | Active path → `2` (`Spiking-sparse multi-tensor GOZ1`); GPU consumer → `3` (`MyelinBackend RTX 5080`); long-horizon → `4` (`Backlog / later`) |
| `labels` | Match siblings (`repo:grok-ozempic`, `GOZ1`/`SAAQ`/`quantization`/`experiment`/`fable-sprint` as applicable) |

Non-Grok agents use their own product line (e.g. `Claude Code: Fable 5`) — never omit agent attribution.

## Claude Code on the web

- Runs on Anthropic-managed Ubuntu VMs (~4 vCPU / 16 GB / 30 GB). Repo clone only — **no** `~/.models/xai-grok-1` unless the user mounts data or uses Remote Control.
- No committed `.claude/Dockerfile`. Customize VM via **claude.ai cloud environment** setup script if needed (`gh`, extra apt).
- Project pack: `.claude/rules`, `commands`, `skills`, `agents` + root `CLAUDE.md`.

## Multi-agent handoff (other surfaces)

| Path | Consumer |
|------|----------|
| `.cursor/Dockerfile` | Cursor cloud agents |
| `.devin/blueprint.yaml` | Devin |
| `.claude/` + `CLAUDE.md` | Claude Code (local + web) |
