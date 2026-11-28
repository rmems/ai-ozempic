# /pr-ready — ship checklist

## 1. Quality gates (match CI)

Prefer the root `justfile` (#62 / RM-250):

```bash
just ci
```

Fallback if `just` is unavailable (`--locked` is intentional and stricter than
GHA). **This is not a hand-maintained copy of the module list** -- that is what
went stale before: this file listed five Python modules while `just ci` ran
thirteen, and named no linters at all, while claiming parity.

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --features cli,myelin --locked -- -D warnings
cargo test --all-targets --features cli,myelin --locked
cargo build --all-targets --features cli,myelin --locked
cargo doc --no-deps --features cli,myelin --locked

# Python modules: read the list from the justfile rather than retyping it.
python3 -c 'import numpy; print(numpy.__version__)'
sed -n '/^    mods=(/,/^    )/p' justfile | grep -oE 'scripts\.[a-z0-9_]+' \
  | while read -r m; do python3 -m unittest "$m" -v || exit 1; done

for f in scripts/*.sh; do bash -n "$f"; done

# Linters -- blocking in CI via .github/workflows/lint.yml (GH #98 / #101).
# Omitting these is the most common way a "green" local run disagrees with CI.
ruff check scripts/                      # pip install 'ruff==0.15.14'
shellcheck scripts/*.sh .codex/hooks/*.sh
actionlint
```

Fast smoke while iterating on CLI-only edits (not sufficient alone before merge):

```bash
just check
just test
# or without just (mirrors just check + just test):
cargo fmt --all -- --check
cargo clippy --all-targets --features cli --locked -- -D warnings
cargo test --features cli --locked

# `just test` also runs every Python module. A comment pointing at the loop
# above does not run it, so the loop is repeated here -- this block is only a
# mirror of `just check` + `just test` if it actually executes both halves.
python3 -c 'import numpy; print(numpy.__version__)'
sed -n '/^    mods=(/,/^    )/p' justfile | grep -oE 'scripts\.[a-z0-9_]+' \
  | while read -r m; do python3 -m unittest "$m" -v || exit 1; done
```

Path-scoped extras (only when those paths change; not part of `just ci`):

```bash
# scripts/export_grok1_embedding_npy.py or scripts/test_export_grok1_embedding_npy.py
python3 -c 'import numpy; print(numpy.__version__)'
python3 -m unittest scripts.test_export_grok1_embedding_npy -v

# Cargo.toml or Cargo.lock → cargo-audit.yml
cargo audit

# .cursor/Dockerfile: image build only if changed
# docker build -f .cursor/Dockerfile .
```

## 2. Diff hygiene

- No secrets, tokens, or credentials
- No multi-GiB weight artifacts
- Scope matches the issue (do not mix #40 bridge with unrelated refactors unless requested)

## 3. Commit message

- Imperative subject + body that explains **why**
- GH + Linear IDs when applicable
- Claude Code cloud sessions already add a `Claude-Session:` trailer — leave that alone

## 4. Tracker update

Before the final code push, update linked GitHub issues and Linear handoff state.

## 5. Push until the remote is current

```bash
# If this open PR branch is behind main, update it without rewriting history:
git fetch origin
git merge --no-edit origin/main
git push
git status   # branch up to date with origin AND clean working tree
# expect: nothing to commit, working tree clean; tracking branch up to date
```

Never rebase or force-push a published PR branch. If push fails, **fix the cause**
(auth, non-fast-forward, protected branch, hooks), then retry. Do not spin on the
same error. Do not hand off with only a local commit or with dirty uncommitted work.

## 6. PR

- Title: `type: summary (#N / RM-xxx)`
- Body: problem, approach, test plan, link issues
- Create: `gh pr create` when needed
- Update existing PR metadata: `gh pr edit` (not `gh pr view` — view is read-only)
- Verify: `gh pr view`
- Squash-merge only after CI is green and all review threads are resolved

## 7. Handoff

Comment on the GitHub issue (two-way Linear sync when configured) with the PR URL
and residual risks. Clean temp artifacts and leave a short handoff note.
