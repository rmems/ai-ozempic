# Agent Instructions

See @CLAUDE.md for additional repository context. The @-mention makes Amp load it; Amp reads `CLAUDE.md` on its own only when no `AGENTS.md` exists.

## Git workflow

- If an open PR branch is behind `main`, fetch and merge `origin/main` into it.
  Do not rebase or force-push a published PR branch unless the repository owner
  explicitly requests a history rewrite.
- Push completed work with `git push`.
- Squash-merge a PR only after CI is green and all review threads are resolved.
## Non-Interactive Shell Commands

**ALWAYS use non-interactive flags** with file operations to avoid hanging on confirmation prompts.

Shell commands like `cp`, `mv`, and `rm` may be aliased to include `-i` (interactive) mode on some systems, causing the agent to hang indefinitely waiting for y/n input.

**Use these forms instead:**
```bash
# Force overwrite without prompting
cp -f source dest           # NOT: cp source dest
mv -f source dest           # NOT: mv source dest
rm -f file                  # NOT: rm file

# For recursive operations
rm -rf directory            # NOT: rm -r directory
cp -rf source dest          # NOT: cp -r source dest
```

**Other commands that may prompt:**
- `scp` - use `-o BatchMode=yes` for non-interactive
- `ssh` - use `-o BatchMode=yes` to fail instead of prompting
- `apt-get` - use `-y` flag
- `brew` - use `HOMEBREW_NO_AUTO_UPDATE=1` env var

## Codex commit attribution

Codex uses repository-local lifecycle hooks under `.codex/`; it does **not**
install a Git `post-commit` hook that would stamp commits made by the owner or
other agents.

- Review and trust new or changed project hooks with `/hooks` in Codex.
- The default trailer identity is defined in `.codex/hooks/coauthor-commit.sh`.
- Set `CODEX_COAUTHOR="Name <email>"` to override it or
  `CODEX_COAUTHOR=0` to disable it for a command/session.
- In a session that started before the hook was added or trusted, pass the
  trailer explicitly with `git commit --trailer`.
- Run `.codex/hooks/test-coauthor-hooks.sh` after changing attribution logic.

## Claude commit attribution

Claude Code native commit and PR co-author footers are **explicitly disabled** in
`.claude/settings.json` (`includeCoAuthoredBy: false`, empty `attribution.commit`
and `attribution.pr`). The former `.claude/hooks/coauthor-*.sh` amend path was
removed; do not re-enable without maintainer approval. Claude Code cloud may still
add a `Claude-Session:` trailer — that is session metadata, not a `Co-Authored-By`
line.

## Issue tracking

GitHub issues and their automatically synchronized Linear twins (`RM-*`) are
canonical. Create new work in GitHub; manually dual-create a Linear twin only
when a repository owner explicitly directs recovery from failed automatic
synchronization.

**See [CLAUDE.md → Issue tracking](CLAUDE.md#issue-tracking-source-of-truth) for
the full policy** and board scope. It is documented there once rather than restated here, so the
two files cannot drift apart.
