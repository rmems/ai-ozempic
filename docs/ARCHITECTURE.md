# Architecture: kernel ownership boundary

This document is the ownership map between `ai-ozempic` and
[`myelin-accelerator`](https://github.com/Limen-Neural/myelin-accelerator).
The boundary landed in
[PR #25](https://github.com/rmems/ai-ozempic/pull/25)
([#21](https://github.com/rmems/ai-ozempic/issues/21)).
Docs that walk a new reader through it are tracked as
[#20](https://github.com/rmems/ai-ozempic/issues/20) /
[RM-64](https://linear.app/rpd-34/issue/RM-64).

`ai-ozempic` is the **quantization and orchestration engine**, with Grok-1 as
the reference `ModelProfile`; see [`adding-a-model.md`](./adding-a-model.md).
It must not grow a duplicated CUDA kernel stack unless a kernel is truly
family-specific. Kernel ownership lives in `myelin-accelerator` so that
binary/ternary/SAAQ kernels, bitpacking, benchmarks, and FFI stay reusable
across `corinth-canal`, Grok-1 experiments, and future Metis/Spikenaut work.

---

## Five-minute path: manifest → selection → backend → myelin

Start here. The rest of this file is the ownership table and the current vs
future dispatch caveat.

```
xai-dissect manifest (JSON)
        │  preserve > fp16 > ternary_candidates > defaults
        ▼
stream::resolve_manifest  +  selection.rs / precision::decide
        │  V2 unmatched names hard-error (no defaults fallthrough)
        ▼
DryRunPlanner  (src/core/dry_run.rs)
        │  OperationKind per rule + CoverageSummary vs 770-tensor inventory
        ▼
BackendKernel trait  (src/core/backend.rs)
        ├── LocalBackend     → quantizer.rs (CPU, current math)
        └── MyelinBackend    → myelin-accelerator host packing (`myelin` feature)
                ▼
        Limen-Neural/myelin-accelerator
            host packing linked; packed ternary GEMV/GEMM adapter still open
```

| Step | What to open | What it does |
|------|----------------|--------------|
| 1. Manifest | [`dissect-manifest.md`](./dissect-manifest.md), `dissect/grok-1/structural-manifest.json` | Assigns `preserve` / `fp16` / `ternary_snn`. `xai-dissect` is authoritative; the in-tree copies are policy references. |
| 2. Selection | `src/core/selection.rs`, `src/core/precision.rs` | First matching rule wins. V2 requires structural-named inputs and fails closed on a miss. |
| 3. Dry-run plan | [`src/core/dry_run.rs`](../src/core/dry_run.rs) | Maps each rule to an [`OperationKind`](#operationkind) and reports inventory coverage. **No weight payloads.** Distinct from CLI `--dry-run` on `smoke-grok1` / `convert-grok1` (those write SAAQ metadata indexes). |
| 4. Backend trait | [`src/core/backend.rs`](../src/core/backend.rs) | `quantize_f32`, `quantize_f16`, `pack_ternary`, `passthrough_f16`, `convert_f32_to_f16_bytes`. |
| 5. Kernels | [Limen-Neural/myelin-accelerator](https://github.com/Limen-Neural/myelin-accelerator) | Reusable CUDA / packed GEMV. Route new kernel work there, not here. |

**Today's `quantize-goz1` path does not dispatch through the trait.**
`run_quantization` in [`src/core/stream.rs`](../src/core/stream.rs) still calls
`quantizer::quantize_f32` / FP16 helpers directly. The math is the same as
`LocalBackend`; the FFI seam is not on the hot path. Do not report myelin or
CUDA as the backend for a GOZ1 pack. See
[`first-quantization-target.md`](./first-quantization-target.md) and the
[README backend section](../README.md#backend-and-kernel-boundary).

---

## Ownership table

| Area | Owner | Reason |
|------|-------|--------|
| Grok-1 checkpoint / shard handling | `ai-ozempic` | Grok-1 shard naming, safetensors / NPY layout |
| Tensor inventory and mapping | `ai-ozempic` | `ModelInventory` plus per-family profiles |
| Router/expert-aware quantization planning | `ai-ozempic` | Manifest globs plus model-agnostic `DryRunPlanner` |
| Per-expert quantization manifests | `ai-ozempic` | xai-dissect schema; additional accepted conventions are explicit |
| Validation against xai-dissect artifacts | `ai-ozempic` | Grok-1 artifact contract |
| Dry-run quantization reports | `ai-ozempic` | Orchestration concern; coverage works with any `ModelInventory` |
| High-level experiment orchestration | `ai-ozempic` | Pipeline entry points |
| GOZ1 binary container format | `ai-ozempic` | Grok-specific output format ([`goz1-format.md`](./goz1-format.md)) |
| CPU `pack_trits` / `encode_trit` | `ai-ozempic` (`quantizer.rs`) | Current `LocalBackend` / stream path; same math, not CUDA |
| Host / CUDA bitpacking | **`myelin-accelerator`** | Reusable `bitpacking`; do not grow a second CUDA packer here |
| Packed ternary GEMV / GEMM | `myelin-accelerator` | Generic CUDA kernel (myelin [#9](https://github.com/Limen-Neural/myelin-accelerator/issues/9)) |
| SAAQ routing / reduction kernels | `myelin-accelerator` | Generic CUDA kernel |
| Kernel benchmarks | `myelin-accelerator` | Reusable infrastructure (`just bench` here exits until a harness exists) |
| Rust/CUDA FFI and launch helpers | `myelin-accelerator` | Reusable infrastructure |

---

## Backend integration layer

The `BackendKernel` trait in [`src/core/backend.rs`](../src/core/backend.rs)
is the interface `ai-ozempic` will use for deployable kernel operations.
Both implementations are re-exported from the crate root.

```
ai-ozempic (orchestration)
    │
    ├── BackendKernel trait (src/core/backend.rs)
    │       │
    │       ├── LocalBackend       — delegates to quantizer.rs (CPU, current)
    │       └── MyelinBackend      — host packer with `myelin`; quantization,
    │                                 passthrough, and CUDA adapter unavailable
    │
    ├── DryRunPlanner (src/core/dry_run.rs)
    │       — maps each manifest rule to an OperationKind / planned call
    │
    └── Live pack path today: stream.rs → quantizer.rs (not via the trait)
```

### `LocalBackend` (current math)

Wraps the existing Rust implementations in
[`src/core/quantizer.rs`](../src/core/quantizer.rs). Tests assert it matches
calling those functions directly. Use this type when writing new callers that
should be backend-swappable.

### `MyelinBackend` (partial integration)

The optional `myelin` feature enables the published `myelin-accelerator` 0.2.0
crate with its default features disabled. `pack_ternary` then calls the
CUDA-free `bitpacking::pack_ternary_bytes` host API. Quantization, passthrough,
and the CUDA GEMV/GEMM adapter still return
`AiOzempicError::BackendNotAvailable`; enabling `myelin` does not enable
myelin's `cuda` or `bench` features. The separate opt-in `cuda` feature includes
`myelin` and forwards `myelin-accelerator/cuda`; it remains outside CPU CI. The
dependency is
[`Limen-Neural/myelin-accelerator`](https://github.com/Limen-Neural/myelin-accelerator)
(not a second kernel tree in this repo). Host packing is already public there
as `bitpacking`. Device ternary matmul landed under myelin
[#9](https://github.com/Limen-Neural/myelin-accelerator/issues/9). The full
GOZ1 adapter and RTX 5080 validation remain tracked in
[ai-ozempic #50](https://github.com/rmems/ai-ozempic/issues/50). Until that
work lands, `quantize-goz1` stays on its existing CPU path.

---

## Dry-run planner

`DryRunPlanner::plan` reads an xai-dissect manifest plus a `ModelInventory`
and produces a `DryRunReport`:

1. **Validation** — planned calls vs the 770-tensor Grok-1 inventory
   (`CoverageStatus::Full` / `Partial` / `OverComplete`).
2. **Backend readiness** — which `OperationKind` counts a real `BackendKernel`
   must provide before the live pack path can switch off direct
   `quantizer.rs` calls.

`DryRunPlanner::planned_backend_calls_json` is the machine-readable form.
Each manifest matcher maps to `{operation, precision, gif_threshold,
estimated_tensor_count, class}`. The reserved key `__coverage__` holds
`by_operation`, `covered_by_rules`, `inventory_total`, `coverage`, and
`backend_handled_total`. See
[`artifact-compatibility-plan.md`](./artifact-compatibility-plan.md) for how
that output sits next to the inventory / routing reports.

Alignment tests in `src/core/alignment.rs` already run the structural
manifest through this planner. CLI `--dry-run` on the SAAQ metadata commands
is a different switch: it writes `saaq-g1-v0` indexes without packing weights.
Do not treat a green metadata report as a weight-fidelity experiment.

### `OperationKind`

This is an orchestration verb, not a 1:1 `BackendKernel` method list.
Wrapping an already-quantized source is an artifact-path operation, not a
kernel. Convert and quantize map onto real trait methods.

| `OperationKind` | When | BackendKernel method (when dispatched) |
|-----------------|------|------------------------------------------|
| `quantize_ternary` | `ternary_snn` on a float source (`f32` / `f16` / `bf16`) | `quantize_f32` (or `quantize_f16`) |
| `convert_fp16` | `preserve` or `fp16` | `convert_f32_to_f16_bytes` / `passthrough_f16` |
| `wrap_existing_quantized` | `ternary_snn` whose inventory dtype is already `i8` / `int8` / `u8` | none — wrap, do not re-quantize |

Wrap vs re-quantize is decided from inventory dtype, never from a glob
substring. Mixed dtypes on one matcher fail closed
(`AiOzempicError::MixedInventoryDtype`).

---

## What stays local (adapter/glue code)

Some tensor layout transforms are Grok-1-specific enough that they warrant
local glue rather than backend kernel implementations:

| Transform | Justification |
|-----------|---------------|
| GOZ1 tensor table assembly | Grok-specific container format |
| Per-expert quantization manifest serialization | Grok-1 MoE structure |
| `ManifestEntry` → `PackTensorHeader` mapping | Combines manifest classification + GOZ1 format |
| Source dtype detection (F32/F16/BF16) | Input format handling, not kernel logic |

---

## Dependency status

`myelin-accelerator` 0.2.0 is an optional crates.io dependency in
[`Cargo.toml`](../Cargo.toml). The `myelin` feature enables it with default
features disabled, so default and `myelin` builds do not select upstream
`cuda` or `bench`. The opt-in `cuda` feature forwards only upstream `cuda`;
upstream `bench` is never enabled. Default features remain empty for CPU CI.

There is no 2026-05-28 sprint cutoff and no in-tree GPU provisioning runbook.
Kernel work and cloud GPU experiments belong in `myelin-accelerator` and
measured reports, not in this crate's default `just ci` path.

---

## Related docs

| Doc | Role |
|-----|------|
| [README](../README.md#backend-and-kernel-boundary) | Entry point: backend trait, measured status, CLI paths |
| [`dissect-manifest.md`](./dissect-manifest.md) | Manifest schema and precision → `OperationKind` mapping |
| [`grok1-saaq-artifact-flow.md`](./grok1-saaq-artifact-flow.md) | Copyable runbook, including backend call flow |
| [`first-quantization-target.md`](./first-quantization-target.md) | First real-weight pack; CPU path, not myelin |
| [`artifact-compatibility-plan.md`](./artifact-compatibility-plan.md) | Inventory IR plus `DryRunPlanner` coverage JSON |
| [`goz1-format.md`](./goz1-format.md) | GOZ1 container layout |

---

## Acceptance criteria

- [x] Repo documentation clearly states that CUDA kernel ownership lives in
      `myelin-accelerator`.
- [x] `ai-ozempic` has a backend integration plan (`BackendKernel` trait +
      dry-run planner).
- [x] Any local CUDA code is justified as Grok-specific glue, not reusable
      kernel infrastructure.
- [x] Future kernel work is routed to `myelin-accelerator` issues/PRs.
