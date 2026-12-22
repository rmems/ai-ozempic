# ai-ozempic ↔ xai-dissect Artifact Compatibility Plan

## 1. Schema Contract & JSON/Intermediate Representation

To ensure `ai-ozempic` produces artifacts structurally identical to `xai-dissect`, we define a strict internal intermediate representation (IR) that serializes natively to the expected markdown.

```rust
// src/reports/schema.rs
pub struct ArtifactManifest {
    pub model_family: String, // "grok-1"
    pub checkpoint: String,
    pub shards: usize,        // 770
    pub schema_version: u32,  // inventory schema v2
}

pub struct Hyperparameters {
    pub vocab_size: usize, // 131072
    pub d_model: usize,    // 6144
    pub n_experts: usize,  // 8
    pub d_ff: usize,       // 32768
    pub n_blocks: usize,   // 64
}

pub struct TensorTotals {
    pub total: usize,
    pub f32_tensors: usize,
    pub int8_tensors: usize,
    pub quant_tensors: usize,
    pub total_elements: u64,
    pub total_bytes: u64,
}

pub struct RouterEntry {
    pub block: usize,
    pub slot: usize, // 11
    pub shape: (usize, usize), // (6144, 8)
    pub orientation: String, // "d_model_to_experts"
    pub experts: usize, // 8
    pub kind: String, // "router"
    pub structural_name: String, // "block_{:03}.routing_slot_11"
}

pub struct ExpertBlock {
    pub block: usize,
    pub experts: usize, // 8
    pub expert_tensors: usize, // 3
    pub slots: Vec<usize>, // [0, 1, 2]
    pub shapes: Vec<String>, // ["expert_slot_00 (8, 6144, 32768)", ...]
}

pub struct SaaqTarget {
    pub rank: usize,
    pub tensor: String,
    pub kind: String,
    pub region: String,
    pub readiness: f64,
    pub opportunity: f64,
    pub risk: f64,
    pub disposition: String,
}

pub struct SaaqCritical {
    pub tensor: String,
    pub readiness: f64,
    pub risk: f64,
    pub reasons: String, // "distribution=dense_balanced<br>..."
}

pub struct StatsEntry {
    pub tensor: String,
    pub kind: String,
    pub block: usize,
    pub value: f64, // RMS
}
```

## 2. Canonical Tensor Naming & Classification Rules

Mapping `ai-ozempic` physical tensor states to `xai-dissect` logical artifact names:

| Physical/Logical Kind | Expected Artifact Name | Properties |
| --- | --- | --- |
| `token_embedding` | `embedding.slot_00.token_embedding` | Shape `(131072, 6144)` |
| `router` | `block_{:03}.routing_slot_11` | Shape `(6144, 8)` |
| `expert_00` | `expert_slot_00` | Shape `(8, 6144, 32768)` (up / w1) |
| `expert_01` | `expert_slot_01` | Shape `(8, 32768, 6144)` (down / w2) |
| `expert_02` | `expert_slot_02` | Shape `(8, 6144, 32768)` (gate / w3) |
| rank-2 quantized attention, full width | `attn_proj_i8.model_width` | Shape `(6144, 6144)`, exact Q/K/V/O role unresolved |
| rank-2 quantized attention, narrow | `attn_proj_i8.narrow` | Shape `(6144, 1024)`, exact Q/K/V/O role unresolved |

## 3. Routing Detection Rules & Invariants

- **Rule:** Filter tensor records matching segment globs `*.*.attn_router.weight` or legacy `router` substrings.
- **Invariants to enforce:**
  1. Exactly `n_blocks` (64) routers must exist.
  2. The shape must strictly be `(6144, 8)`.
  3. The orientation must be labeled `d_model_to_experts`.
  4. The artifact slot must be `11`.
  5. The structural name format must strictly be `block_{:03}.routing_slot_11`.

## 4. Expert Detection Rules & Invariants

- **Rule:** Filter tensor records matching expert projection shapes within a blocked loop.
- **Invariants to enforce:**
  1. Each block must have exactly 3 expert tensors.
  2. `expert_slot_00` must map to `(8, d_model, d_ff)` -> `(8, 6144, 32768)`.
  3. `expert_slot_01` must map to `(8, d_ff, d_model)` -> `(8, 32768, 6144)`.
  4. `expert_slot_02` must map to `(8, d_model, d_ff)` -> `(8, 6144, 32768)`.
  5. The total expert count per block must be `8`.

## 5. Markdown Output Templates

Reports must match the upstream headers precisely.

**`inventory.md`**
```markdown
# xai-dissect inventory

- **model_family**: `{model_family}`
- **checkpoint**: `{checkpoint}`
- **shards**: {shards}
- **schema_version**: 2

## Inferred hyperparameters

| Field | Value |
| ----- | ----- |
| vocab_size | {vocab_size} |
| d_model | {d_model} |
...

## Tensor kinds

| Kind | Count | Bytes |
| ---- | ----: | ----: |
| attn_proj_i8.model_width | 128 | ... |
| attn_proj_i8.narrow | 128 | ... |
```

**`routing-report.md`**
```markdown
# xai-dissect routing report

- **model_family**: `{model_family}`
- **checkpoint**: `{checkpoint}`
- **shards**: {shards}
- **relevant_blocks**: 64
- **expected_experts_per_router**: 8
- **schema_version**: 1

## Candidate routing tensors

| Block | Slot | Shape | Orientation | Experts | Kind | Structural name |
| ----: | ---: | ----- | ----------- | ------: | ---- | --------------- |
| {block} | {slot} | `{shape}` | {orientation} | {experts} | {kind} | `{structural_name}` |
```

**`experts.md`**
```markdown
# xai-dissect expert atlas

...

## Expert counts by block

| Block | Experts | Expert tensors | Slots | Shapes |
| ----: | ------: | -------------: | ----- | ------ |
| {block} | {experts} | {expert_tensors} | {slots} | {shapes_html_br} |
```

## 6. Validator Tests Requirements

- `test_inventory_totals`: Verify tensors parse and total exactly 770.
- `test_inventory_uses_resolved_attention_labels`: Verify the inventory emits `attn_proj_i8.model_width` and `attn_proj_i8.narrow` instead of the old `unknown` bucket.
- `test_router_shape_strict`: Inject an invalid `(8, 6144)` router shape into the IR and verify the validator strictly rejects it.
- `test_expert_slot_mapping`: Verify that the order `00, 01, 02` strictly aligns with the shapes `(8, 6144, 32768)`, `(8, 32768, 6144)`, and `(8, 6144, 32768)`.
- `test_saaq_readiness_criticality`: Ensure `token_embedding` is listed as a candidate and all 64 routers are listed as high-risk/critical.

## 7. Failure Modes

1. **Incomplete Checkpoint Stream:** Emitting a report where the sum of tensors is less than 770.
2. **Dimension Transposition:** Accidental transposition of `.npy` shapes mapping the router as `(8, 6144)`. The validator *must* halt report generation.
3. **Missing Legacy Slot Fallbacks:** The legacy xai-dissect format used hardcoded slot index strings (`slot_11`, `slot_00`, `slot_01`, `slot_02`). Missing these exactly will break downstream regex parsers.
4. **HTML Markdown Escaping:** The `experts.md` table uses `<br>` tags to separate the shapes in a single cell. Standard markdown renderers might escape this if generating via a strict markdown AST builder. Must use raw string interpolation to ensure the literal `<br>` is present.

## 8. CLI Shape Integration

To stay decoupled from the core quantization loop, we expose this via a new subcommand:

```bash
ai-ozempic artifacts generate \
    --manifest path/to/dissect.json \
    --output-dir ./reports/grok-1-official__ckpt-0

ai-ozempic artifacts validate \
    --report-dir ./reports/grok-1-official__ckpt-0
```

## 9. Exact Cursor Patch Checklist

**Historical.** The Artifacts CLI, `src/reports` modules, validator, writer,
detector, templates, schema, and tests listed below are already in tree
(`src/bin/ai-ozempic/` + `src/reports/`). Kept as a landed record, not a
todo. The `DryRunPlanner` contract in the next section is separately marked
as already landed.

- [x] 1. Add `clap` CLI entrypoint in `src/bin/ai-ozempic/main.rs` (or equivalent binary target) exposing the `artifacts` subcommand.
- [x] 2. Create `src/reports/mod.rs` to expose the new reporting module.
- [x] 3. Create `src/reports/schema.rs` with the `ArtifactManifest`, `Hyperparameters`, `RouterEntry`, and other structs defined in Section 1.
- [x] 4. Create `src/reports/detector.rs` that validates the manifest envelope and constructs the constant-backed Grok-1 specification IR. It does **not** apply `preserve`, `ternary_candidates`, or `defaults` classification rules, and GOZ1-stream ingestion is not implemented by this CLI.
- [x] 5. Create `src/reports/templates.rs` providing `format!()` macros for `inventory.md`, `routing-report.md`, `experts.md`, `saaq-readiness.md`, and `stats.md` matching Section 5 exactly.
- [x] 6. Create `src/reports/writer.rs` that writes the interpolated templates to the `--output-dir`.
- [x] 7. Create `src/reports/validator.rs` implementing strict invariant checks (770 tensors, shapes, block counts) that either panic or return `Err` if the generated IR violates the schema.
- [x] 8. Add unit tests in `src/reports/tests.rs` covering the requirements in Section 6.

## 10. Open Questions

- Should `stats.md` compute real RMS values from the `.goz1` tensor payloads or proxy dummy values for structural compatibility if payloads aren't fully read during artifact generation? For now, we will pass through `xai-dissect` values if parsing an upstream manifest, or compute naive estimates if processing a raw checkpoint.

## DryRunPlanner coverage

Markdown inventory / routing reports (sections 5–8) are the xai-dissect-shaped
artifact surface. Backend **planning** coverage is a separate, already-landed
output from `DryRunPlanner` in [`src/core/dry_run.rs`](../src/core/dry_run.rs)
([PR #25](https://github.com/rmems/ai-ozempic/pull/25), typed
`OperationKind` in [#93](https://github.com/rmems/ai-ozempic/issues/93) /
PR #132).

`DryRunPlanner::plan` walks `preserve` / `fp16` / `ternary_candidates` /
`defaults` against a `ModelInventory` (770 tensors for Grok-1) and returns a
`DryRunReport`. `DryRunPlanner::planned_backend_calls_json` is the
machine-readable form:

- one object per manifest matcher: `operation`, `precision`, `gif_threshold`,
  `estimated_tensor_count`, `class`
- reserved key `__coverage__`:

```json
{
  "by_operation": { "quantize_ternary": 1, "convert_fp16": 321, "wrap_existing_quantized": 448 },
  "covered_by_rules": 770,
  "inventory_total": 770,
  "coverage": "Full",
  "backend_handled_total": 770
}
```

Those `by_operation` counts are the embedded V2 structural fixture, not
placeholders: `backend_handled_total` is the sum of the map (1 float
embedding quantized + 321 preserve/`convert_fp16` + 448 already-quantized
wraps = 770). Alignment tests lock the class split as 321 preserve / 0 fp16
/ 449 ternary (1 `token_embedding` + 192 MoE expert + 256 `attn_proj_i8`) /
0 default (`src/core/alignment.rs`).

`coverage` is the `Debug` spelling of `CoverageStatus` (`Full`,
`Partial { missing: N }`, `OverComplete { extra: N }`). Structural-manifest
alignment tests in `src/core/alignment.rs` assert `CoverageStatus::Full` for
the embedded V2 fixture.

This JSON is **not** a GOZ1 pack, not a `plan_fingerprint`, and not a payload
digest. It answers “would every inventory tensor map to a planner verb?”
A green `__coverage__` is **not** a live-pack preflight: `DryRunPlanner`
still assigns uncovered inventory to `manifest.defaults` (and can report
`CoverageStatus::Full`), while `stream::classify_and_decide` rejects an
unmatched V2 name with `ManifestV2UnmatchedTensor`. The live pack path still
calls `quantizer.rs` directly; `MyelinBackend` only provides optional host
packing, not live quantization or CUDA dispatch. See
[`ARCHITECTURE.md`](./ARCHITECTURE.md) and the precision table in
[`dissect-manifest.md`](./dissect-manifest.md#precision--backend-mapping).

## See also

- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — `BackendKernel` trait and ownership
- [`dissect-manifest.md`](./dissect-manifest.md) — schema and matching rules
- [`grok1-saaq-artifact-flow.md`](./grok1-saaq-artifact-flow.md) — runbook
- [README](../README.md#backend-and-kernel-boundary) — entry-point boundary
