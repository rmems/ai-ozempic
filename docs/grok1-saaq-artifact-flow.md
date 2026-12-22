# Grok-1 metadata and first real-weight GOZ1 runbook

SAAQ means **Spiking Adaptive Activity Quantization**, terminology coined by
this project's creator. This runbook connects its metadata validation path to
the first verified real Grok-1 embedding pack. The paths are complementary, but
they produce different artifacts: the SAAQ commands write structural metadata,
while `quantize-goz1` reads exported tensor values and writes a GOZ1 container.

## 1. Build and choose portable locations

From the repository root:

```bash
cargo build --release --features cli

GROK1_CKPT="${GROK1_CKPT:-$HOME/.models/xai-grok-1/ckpt-0}"
GROK1_NPY="${GROK1_NPY:-$(mktemp -d "${TMPDIR:-/tmp}/grok1-first-embed.XXXXXX")}"
GROK1_ARTIFACTS="${GROK1_ARTIFACTS:-$HOME/.models/xai-grok-1/artifacts}"
GROK1_MANIFEST="${GROK1_MANIFEST:-dissect/grok-1/structural-manifest.json}"
mkdir -p "$GROK1_NPY" "$GROK1_ARTIFACTS"
```

`GROK1_CKPT` must point to a local official `ckpt-0` directory. The measured
checkpoint used for the first experiment contained 770 shards and occupied
about 297 GiB, but `validate-ingest` does not establish those counts; exact
local checkpoint inventory validation remains with [GitHub #35](https://github.com/rmems/ai-ozempic/issues/35).

`GROK1_MANIFEST` defaults to the checked-in, loader-compatible policy reference
so the example is copyable. Override it with an authoritative
xai-dissect-derived V2 runtime manifest when one is available. The authoritative
run's `quant-plan.json` is planning input, not itself the
`xai-dissect.manifest` schema accepted by `quantize-goz1`.

## 2. Validate ingest metadata

```bash
./target/release/ai-ozempic validate-ingest \
  --manifest dissect/grok-1/baseline.json \
  --checkpoint "$GROK1_CKPT"
```

This checks manifest identity and schema, checkpoint-directory presence, and
the entries in checkpoint `checksums.json` when that optional file exists. If
present, those entries cause real shard reads for hashing. That ingest file is
a payload digest of named shard files. It is not the convert-time
`plan_fingerprint` sidecar (name/length/policy only). It does not independently
count all checkpoint shards or quantize weights.

## 3. Run the metadata-only smoke and conversion gates

```bash
./target/release/ai-ozempic smoke-grok1 \
  --manifest dissect/grok-1/baseline.json \
  --block 0 \
  --include-embedding true \
  --include-final-norm true \
  --output-root /tmp/grok1-smoke \
  --dry-run

./target/release/ai-ozempic convert-grok1 \
  --manifest dissect/grok-1/baseline.json \
  --output-root /tmp/grok1-artifact \
  --format saaq-g1-v0 \
  --protect-routers true \
  --protect-norms true \
  --dry-run

./target/release/ai-ozempic validate-grok1-artifact \
  --manifest dissect/grok-1/baseline.json \
  --artifact-index /tmp/grok1-artifact/artifact.index.json \
  --plan-fingerprints /tmp/grok1-artifact/plan_fingerprints.json \
  --output-root /tmp/grok1-validation \
  --strict-router-protection true
```

The smoke output is a block-0 structural slice. The conversion output includes
`artifact.index.json`, `conversion.summary.md`, `plan_fingerprints.json`,
`manifest.used.json`, and `warnings.json`. Each index entry carries a
`plan_fingerprint`: a lowercase hex hash of **name, planned byte length, and
quant policy only**. It is **not** a payload sha256 and is not emitted with a
`sha256:` prefix. `validate-grok1-artifact` checks that fingerprint against an
independently rebuilt plan; matching it does not claim content-digest coverage
of tensor bytes. The final command validates that metadata contract, including
protected routers and norms. It still does not write packed tensor payloads.
GitHub #36 owns the complete 770-entry, 64-router metadata execution gate.

## 4. Export the real embedding from pickle to NPY

The official shard is a JAX pickle frame, which `quantize-goz1` cannot consume
directly. The known embedding payload is `tensor00000_000`, offset 151, f32,
shape `(131072, 6144)`:

```bash
python3 scripts/export_grok1_embedding_npy.py \
  --shard "$GROK1_CKPT/tensor00000_000" \
  --output-dir "$GROK1_NPY"

FOUND_NPY="$(find "$GROK1_NPY" -maxdepth 1 -type f -name '*.npy' -printf '%f\n')"
test "$FOUND_NPY" = "embedding__slot_00__token_embedding.npy"
```

The command reads the real approximately 3 GiB payload and writes
`$GROK1_NPY/embedding__slot_00__token_embedding.npy`. The NPY loader converts
the stem's `__` separators to the logical name
`embedding.slot_00.token_embedding`. Safetensors checkpoints can instead be
passed directly to the real-weight packer with `--input-format safetensors`;
the official pickle shard cannot. The default NPY directory is unique per run.
If `GROK1_NPY` is overridden, the subsequent `test` fails closed unless the
directory contains exactly the expected embedding NPY and no other NPY tensor.

The exporter prefers independent layout discovery through a working
`xai-dissect`. When it is unavailable, the exact `tensor00000_000` basename
uses the measured offset, dtype, and shape shown above and checks payload bounds;
that fallback does not prove source identity or verify a checkpoint checksum.

## 5. Pack and verify a real GOZ1 artifact

```bash
./target/release/ai-ozempic quantize-goz1 \
  --input-dir "$GROK1_NPY" \
  --output "$GROK1_ARTIFACTS/grok1-first-embed.goz1" \
  --manifest "$GROK1_MANIFEST" \
  --input-format npy \
  --verify
```

This is the first command in the runbook that quantizes and packs weight
values. Current writes use GOZ1 layout version 3, with per-tensor
reconstruction scale, GIF threshold, applied absolute threshold, and the row
sentinel documented in [`goz1-format.md`](./goz1-format.md). The V2 structural
manifest path fails closed when an input name has no explicit rule, protecting
against silent router/norm misclassification.

The original measured experiment used the then-current baseline manifest and
GOZ1 version 1; it produced a verified 192.00 MiB embedding artifact. See the
canonical [`results.md`](../reports/grok-1-first-embed-goz1/results.md) for its
immutable command, file size, and compression result. The exact histogram is
recorded separately in the canonical
[`tau-sweep results`](../reports/grok-1-tau-sweep/results.md). No first-pack hash
is claimed by either report. A new v3 pack is a reproduction of the workflow,
not a promise of byte identity with that v1 file.

This command runs on **CPU** via `run_quantization` → `quantizer.rs`. It does
not call `BackendKernel`, `LocalBackend`, or `MyelinBackend`. CUDA kernels
belong in [`myelin-accelerator`](https://github.com/Limen-Neural/myelin-accelerator);
see [`ARCHITECTURE.md`](./ARCHITECTURE.md).

## Backend kernel call flow

Three different “dry-run / plan” surfaces exist. They are not interchangeable.

```
manifest (structural V2 or V1 baseline)
    │
    ├─► stream::resolve_manifest + selection/precision
    │         live classify for quantize-goz1
    │
    ├─► DryRunPlanner::plan  (src/core/dry_run.rs)
    │         OperationKind per rule
    │         CoverageSummary vs 770-tensor inventory
    │         JSON: planned_backend_calls_json, key __coverage__
    │         no weight payloads
    │
    ├─► smoke-grok1 / convert-grok1 --dry-run
    │         saaq-g1-v0 metadata indexes + plan_fingerprint
    │         not DryRunPlanner, not a GOZ1 pack
    │
    └─► quantize-goz1 --verify
              CPU quantizer.rs (same math as LocalBackend)
              future: BackendKernel → MyelinBackend CUDA adapter
```

| Surface | Reads weights? | Backend? |
|---------|----------------|----------|
| `DryRunPlanner` | No | Plans `OperationKind` that *would* map to `BackendKernel` methods |
| SAAQ CLI `--dry-run` | No (may hash shards named by `checksums.json`) | None |
| `quantize-goz1` | Yes | CPU `quantizer.rs` today; `MyelinBackend` only has optional host packing |

Precision → kernel mapping is tabulated in
[`dissect-manifest.md`](./dissect-manifest.md#precision--backend-mapping).
Coverage JSON shape is in
[`artifact-compatibility-plan.md`](./artifact-compatibility-plan.md#dryrunplanner-coverage).

## 6. Inspect the result and understand the boundary

`--verify` reopens the container and validates its header, tensor table,
payload bounds, scale/threshold fields, and row sentinel. For a histogram using
the repository's independent parser:

```bash
python3 scripts/goz1_trit_histogram.py \
  "$GROK1_ARTIFACTS/grok1-first-embed.goz1"
```

The first embedding experiment proves only export → ternary pack → container
verification for one tensor. It does not run full inference or establish
routing or model-quality preservation.

## Advanced multi-block evidence

GitHub #85 and PR #89 extend the research to blocks 0–3 at the locked 8192-token
Grok-1 context. The canonical entry point is the surviving out-of-process
[`grok1_multiblock_v4_supervisor.py`](../scripts/grok1_multiblock_v4_supervisor.py),
not three manually launched experiment commands. It runs one high-memory child
at a time and fails closed if an arm cannot publish valid evidence. Its
approximately 64 MiB intra-expert chunks bound side-table construction without
splitting an expert row.

Read the canonical
[`results.md`](../reports/grok-1-expert-precision-remedy-v4/results.md) and
[`metrics.json`](../reports/grok-1-expert-precision-remedy-v4/metrics.json)
rather than copying their decision values into this runbook. The experiment's
persisted INT4 code/scale side tables are research caches; they are not the GOZ1
container format and must not be presented as deployable GOZ1 artifacts.

## Non-goals

This runbook does not claim completion of [GitHub #35](https://github.com/rmems/ai-ozempic/issues/35)
or [GitHub #36](https://github.com/rmems/ai-ozempic/issues/36), run full-model
inference, quantize routers or norms, provision cloud resources, or rerun the
multi-hour [GitHub #85](https://github.com/rmems/ai-ozempic/issues/85)
experiment.

It is not a cloud-credit or GPU-instance sprint runbook. There is no
2026-05-28 cutoff, no serverless-inference burn plan, and no GPU
provisioning section. Kernel CUDA work belongs in `myelin-accelerator`; a
green metadata report is not a weight-fidelity experiment.

## See also

- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — ownership boundary and five-minute trace
- [`dissect-manifest.md`](./dissect-manifest.md) — schema and precision mapping
- [`first-quantization-target.md`](./first-quantization-target.md) — first embedding contract
- [`goz1-format.md`](./goz1-format.md) — container layout
- [README](../README.md#backend-and-kernel-boundary) — backend trait and measured status
