# Merge queue qualification

Queueing is on hold for [RM-185](https://linear.app/rpd-34/issue/RM-185).
The [shared rule](../.mergify.yml) uses `number=0` so every real pull
request is held, including a fully green PR carrying `mergify-ready`.
This also covers queue and requeue commands. Keep the configuration PR
out of the default queue.

## Before enabling the queue

1. Identify an owner-controlled GitHub App that can attest review completion
   for one repository, PR number, head SHA and base SHA. Verify who can cause
   it to publish and how it revokes stale evidence. In a separately reviewed
   configuration change, replace `number=0` with its app-qualified success
  check. An unqualified commit status can be written by other publishers.
  Qualify the ordinary case where Qlty emits no usage warning as well. Have
  the publisher verify absence from the complete head status and check-run
  lists before allowing that case. An API error, unknown conclusion or
  unexpected publisher must hold. The draft accepts only an observed Qlty
  result and holds when the usage status is absent.
2. In CodeFactor, confirm import, analysis on `main` and PRs, the badge,
   and a successful `CodeFactor` run from `codefactor-io` on the draft head.
   Keep security, complexity and duplication checks enabled. Build output
   (`target/`), Python caches and local Qodana output are already ignored.
   Keep source, research reports and checked-in fixtures in scope.
3. Verify the protected branch's four required GitHub Actions checks, the
   owner opt-in label and Test Engine collection-only settings. Keep retries,
   quarantine and conflict resolution off. Validate the merged configuration
   and demonstrate holds on an unqueued PR before enabling queue requests.

## Evidence required for each request

- Record the PR, head and current `main` commit. Confirm the head contains
  that base and any stack predecessors have landed. Requalify after retargeting.
- Verify the named CI, scan and review results on that head against the
  [workflow definitions](../.github/workflows). Read both the Qodana job
  and its report. On [#158](https://github.com/rmems/ai-ozempic/runs/163583075501)
  the scan job passed while the neutral report listed eight problems.
  A missing patch result, unsuccessful coverage upload or neutral report
  holds the queue. Reconcile any proposed applicability change separately.
- Verify `qltysh[bot]` produced the analysis and formatting statuses and
  inspect the findings. Only a pending `qlty usage` message about analysis
  minutes is exempt. A missing analysis, other quota block, or unexpected
  publisher holds the PR. [Status evidence from #155](https://api.github.com/repos/rmems/ai-ozempic/commits/001f45c7d81d11c466814835dadcfaebc1ed0cb1/statuses).
- Read the reports and outstanding requests for all reviewers, including
  read-only reviewers and teams. Link same-head evidence for CodeAnt,
  Greptile, Sourcery, Sinatra and both Codex code and security reviews.
  Check any requested manual Grok run against its recorded head and base.
  A green summary, line limit, quota message, skipped review or deprecation
  notice cannot stand in for a completed review. Resolve each actionable
  finding and record the fix or disposition. Missing named publishers
  remain a hold until the owner verifies their replacement.
- Once qualified, the owner applies `mergify-ready` and explicitly requests
  `@mergifyio queue`. Requeue requires the same evidence. Dequeue, revoke
  the attestation and remove the label when the head, base, requested reviews
  or findings change. Do this before requesting a rerun. Keep the activation
  hold until the publisher can invalidate evidence reliably at merge time.
