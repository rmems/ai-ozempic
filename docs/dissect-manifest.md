# xai-dissect Manifest — schema v1

Machine-readable JSON contract that lets `ai-ozempic` consume structural
analysis produced by the upstream [`xai-dissect`](https://github.com/rmems/xai-dissect)
repository, without depending on it as a runtime crate.

This document freezes **schema v1**. The loader and runtime resolution path in
`stream::resolve_manifest` are active; V2 structural naming
(`block_{NNN}.slot_{SS}.{kind}`) is accepted for runtime GOZ1 packs as of
GitHub #40 / RM-191, with a fail-closed rule for unmatched tensors (see below).

## Authority and source of truth

- **`xai-dissect` is authoritative.** Manifests are produced there.
- The `dissect/grok-1/baseline.json` file committed in this repo is a
  **non-authoritative fallback / reference copy** regenerated from
  `xai-dissect` releases. Do not treat it as ground truth.
- `ai-ozempic` **never writes manifests** and never depends on
  `xai-dissect` as a Cargo crate.

## Inventory scan vs policy manifest (reports)

The policy document described below (`xai-dissect.manifest`) is a
classification contract. Its `blocks` entries carry only `index` /
`experts` / `role` — no shapes, dtypes, or byte counts — and that block
*count* is advisory.

Per-tensor dtype and byte counts already live in a **different**
xai-dissect document: `exports/<slug>/inventory.json` (`ModelInventory`
schema v2; see xai-dissect `docs/tensor-schema.md` and
`docs/export-contracts.md`). `ai-ozempic artifacts generate --inventory`
feeds that catalog to `reports::scan`, derives IR totals from the
`tensors` array, and hard-errors if declared `totals` (or block
summaries) disagree with that sum. `validate_ir` still asserts the
`GROK1_*` spec constants, so a scan that is not Grok-1 fails instead of
the detector and validator reading the same constants.

When `--weights-dir` and `--inventory` are both set, their shard counts
must agree; a mismatch is a hard error rather than mixing two
checkpoints. Checkpoint provenance still prefers `--checkpoint` / the
weights-directory name over `inventory.json`'s `checkpoint_path`,
because the latter is an export-time filesystem path and is not
comparable as a string to the CLI's short provenance name.

Do not add those fields to in-tree `dissect/grok-1/*.json`. Those files
are policy-manifest fallbacks, not inventory scans.

## Delivery

Runtime resolution is implemented in `stream::resolve_manifest` (first hit wins):

1. Explicit `QuantizationConfig.manifest_path` / CLI `--manifest` (caller-provided).
2. First nonempty UTF-8 path in `AI_OZEMPIC_MANIFEST` or legacy `GROK_OZEMPIC_MANIFEST`.
3. Embedded Grok-1 baseline **only if** `use_embedded_baseline` /
   `--use-embedded-baseline` is set (**opt-in**; default off). The in-tree
   `dissect/grok-1/baseline.json` is a reference copy and is **not** loaded
   automatically just because it exists on disk.
4. Otherwise `None` → legacy `router_patterns` substring heuristic in selection.

**V2 structural naming** (`block_{NNN}.slot_{SS}.{kind}`) is accepted by
`resolve_manifest` for runtime GOZ1 packs (GitHub #40 / RM-191). V2 requires
**structural-named inputs** (e.g. npy stems from
`scripts/export_grok1_embedding_npy.py`, `__` → `.`): under a V2 manifest a
tensor that matches **no explicit rule hard-errors**
(`ManifestV2UnmatchedTensor`) instead of falling through to `defaults` — this
is what keeps routers/norms from being silently ternary-quantized on a name
mismatch. V1 manifests keep defaults fallthrough.

The authoritative source of structural names and planning surface is the
latest xai-dissect run
(`~/rmems/grok-result/xai-dissect/LATEST_CORRECT_GROK1_RUN/manifests/xai-grok-1-ckpt-0/`,
override with `AI_OZEMPIC_DISSECT_RUN`); the in-tree
`dissect/grok-1/structural-manifest.json` is the non-authoritative policy
reference consumed by `--manifest`.

## Manifest precedence over legacy `router_patterns`

When a manifest is resolved (path, env, or opt-in embedded baseline), it
**wins** over the legacy `QuantizationConfig.router_patterns` substring list.
If both are present, a deprecation warning may be logged. The legacy field
remains supported only when no manifest is resolved.

## Schema v1

```json
{
  "schema": "xai-dissect.manifest",
  "schema_version": 1,
  "model": {
    "family": "grok-1",
    "source": "xai-org/grok-1",
    "tensor_name_convention": "blk.{L}.{role}.weight"
  },
  "produced_by": {
    "tool": "xai-dissect",
    "version": "0.x.y",
    "commit": "optional-sha"
  },
  "defaults": {
    "precision": "ternary_snn",
    "gif_threshold": 0.05
  },
  "preserve": [
    { "name": "blk.*.attn_router.weight", "reason": "routing-critical" }
  ],
  "fp16": [
    { "name": "token_embd.weight", "reason": "embedding table" }
  ],
  "ternary_candidates": [
    { "name": "blk.0.ffn_up.weight",   "rank": 0.98, "gif_threshold": 0.04 },
    { "name": "blk.0.ffn_down.weight", "rank": 0.95 }
  ],
  "blocks": [
    { "index": 0, "experts": 8, "role": "moe" }
  ]
}
```

### Resolution order inside a manifest

`preserve` > `fp16` > `ternary_candidates` > `defaults`.

### Name matching

- Exact tensor names or simple globs where `*` matches **exactly one**
  dotted segment (e.g. `blk.*.attn_router.weight` matches
  `blk.0.attn_router.weight` but **not**
  `blk.0.sub.attn_router.weight`).
- Matching is anchored at dotted segments. The pattern and the tensor
  name must have the same segment count; each segment must equal `*` or
  match the literal.
- **No regular expressions in v1.**
- `gate` substring matches are intentionally not performed; this is why
  globs must be segment-anchored. Historical false positives like
  `ffn_gate` being swept up by a `gate` substring are impossible in v1.

### Precision tiers (v1)

| Tier           | Meaning                                                 |
| -------------- | ------------------------------------------------------- |
| `preserve`     | Routing-critical / no-touch tier. **GOZ1 v1: FP16-at-rest** — emits the same on-disk bytes as `fp16` (both use `TENSOR_F16`). Kept as a distinct tier to carry manifest intent (which list claimed the tensor) and to leave room for a future GOZ1 format version that may introduce true source-dtype passthrough. This is the **final, documented behavior** for GOZ1 v1, not a transitional shortcut. |
| `fp16`         | Force FP16 passthrough (current router behavior).       |
| `ternary_snn` | Ternary {-1, 0, +1} with GIF saliency threshold.         |

### Precision → backend mapping

Classification is an orchestration decision. The planned kernel verb lives
on `DryRunPlanner` / `OperationKind` in [`src/core/dry_run.rs`](../src/core/dry_run.rs);
the deployable kernel interface is the `BackendKernel` trait in
[`src/core/backend.rs`](../src/core/backend.rs). Full ownership table:
[`ARCHITECTURE.md`](./ARCHITECTURE.md).

| Manifest tier | JSON operation | `BackendKernel` method (when the live path dispatches) |
| ------------- | -------------- | ------------------------------------------------------- |
| `preserve`    | `convert_fp16`  | `convert_f32_to_f16_bytes` / `passthrough_f16` (GOZ1 still stores `TENSOR_F16`) |
| `fp16`        | `convert_fp16`  | same |
| `ternary_snn` on float source | `quantize_ternary` | `quantize_f32` or `quantize_f16` (already returns packed `QuantizedTensor`) |
| `ternary_snn` on already-quantized `i8`/`int8`/`u8` | `wrap_existing_quantized` | none — wrap the payload; do not re-quantize |

`JSON operation` is the serde / `OperationKind::as_str` wire form
(`quantize_ternary` ↔ `OperationKind::QuantizeTernary`). Do not call
`pack_ternary` after `quantize_f32` / `quantize_f16`; that method accepts an
uncompressed `&[f32]` ternary slice, not a `QuantizedTensor`.

`quantize-goz1` today calls `quantizer.rs` directly rather than
`LocalBackend` / `MyelinBackend`. The mapping above is what a backend-switched
pack would invoke; `MyelinBackend` only provides host packing behind the
optional `myelin` feature. A name mismatch that ternary-quantizes a router or
norm is a **matcher bug** — fix the glob, do not paper over it with `defaults`.

### Per-tensor fields

- `rank` — optional hint in `[0, 1]`. Higher = stronger ternary candidate.
- `gif_threshold` — optional per-tensor override of the global threshold.
- `reason` — free-form human string, ignored by the loader.

## Hard-fail validation

### Loader (`load_manifest` / parse)

Reject with typed errors rather than best-effort parse:

- `schema_version` other than `1`.
- `model.tensor_name_convention` other than an entry in
  `ACCEPTED_NAME_CONVENTIONS` (currently V1 `"blk.{L}.{role}.weight"`, V2
  `"block_{NNN}.slot_{SS}.{kind}"`, and HuggingFace-style MoE
  `"model.layers.{L}.{module}.{param}"`). Unknown conventions fail.
- Non-existent / unreadable manifest file.
- Malformed JSON / invalid precision strings.

Unknown top-level fields are **tolerated** for forward compatibility.

### Runtime GOZ1 stream (fail-closed classification)

`stream::resolve_manifest` accepts V1, V2, and other registered conventions
(#40 / RM-191, #32 / RM-65). Under any **non-V1** manifest, classification is
fail-closed: any input tensor that matches no `preserve` / `fp16` /
`ternary_candidates` rule aborts the run with
`AiOzempicError::ManifestV2UnmatchedTensor` naming the tensor. Those
manifests are authored for full explicit coverage, so an unmatched name means
the inputs do not follow the declared convention (or a rule is missing) — the
exact scenario that would otherwise ternary-quantize a router/norm via
`defaults`. V1 manifests keep defaults fallthrough.

Alignment and dry-run continue to load embedded V2 fixtures via their own
entry points (`alignment.rs`).

## Versioning

Future schema versions bump `schema_version`. Loaders must refuse any
version they do not explicitly understand. This prevents silent drift
between `xai-dissect` and `ai-ozempic`.

## See also

- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — manifest → selection → `BackendKernel` → myelin
- [`grok1-saaq-artifact-flow.md`](./grok1-saaq-artifact-flow.md) — copyable ingest / pack commands
- [`artifact-compatibility-plan.md`](./artifact-compatibility-plan.md) — inventory IR and `DryRunPlanner` coverage JSON
- [`first-quantization-target.md`](./first-quantization-target.md) — first real-weight embedding contract
