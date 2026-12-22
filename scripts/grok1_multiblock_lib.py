#!/usr/bin/env python3
"""Helpers for GH #68/#73/#85 multi-block residual fidelity.

GH #85 / RM-608 adds the supervised three-arm v4 protocol and bounded INT4
side-table construction.  Keep the helpers small enough for the repository's
complexity gates while preserving the earlier research surfaces.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - exercised only off POSIX
    _fcntl = None

import numpy as np

from grok1_block_forward import ForwardError
from grok1_block_weights import (
    EXPERT_ROLES,
    PRESERVED_ROLES,
    F16Weights,
    MixedWeights,
    NpyWeights,
    PackWeights,
)
from json_canonical import canonical_json  # noqa: E402
from route_preservation_io import TENSOR_TERNARY, read_trits


class LegacyOracleError(ForwardError):
    """Raised when a pack falls back to legacy oracle α (not v3 pack-only)."""

AGENT_LINE = (
    "Grok Build: Grok 4.5 (xAI) · Model: grok-4.5 · Issue: #68 / Linear RM-255 · "
    "beads goz-vvgm5z"
)

# #73 / RM-362 — Grok Build product line; model string holds Grok-4.5 (high).
REMEDY_AGENT_LINE = (
    "Grok Build: Grok 4.5 (xAI) · Model: Grok-4.5 (high) · Issue: #73 / Linear RM-362"
)

REMEDY_V2_AGENT_LINE = (
    "OpenAI Codex: GPT-5.6 Sol (xhigh) · Issue: #75 / Linear RM-462 · beads goz-rvk"
)

REMEDY_V3_AGENT_LINE = (
    "Grok Build: Grok 4.5 (high) (xAI) · Issue: #80 / Linear RM-468 · beads goz-d603r4"
)

REMEDY_V4_AGENT_LINE = (
    "Codex (OpenAI) · Issue: #85 / Linear RM-608 · beads goz-3h3"
)

# #85 / RM-608 — Grok-1 max *sequence* budget for the real causal forward.
#
# Do not confuse with embedding vocab 131072: token_ids can sample that many
# unique rows without replacement, but ``attention`` allocates logits of shape
# (kv_heads, groups, T, T) ≈ O(T²). At T=131072 that is ~3 TiB and is not
# runnable. Published Grok-1 context is 8192 tokens; that is the locked T.
BASELINE_85 = {
    "source": "GH #85 / RM-608 — protocol lock (Grok-1 max context sequence)",
    "tokens": 8192,
    "token_seed": 2026 * 10_000 + 806,
    "blocks": [0, 1, 2, 3],
    "top_k": 2,
    "tokens_note": (
        "8192 = Grok-1 published max context (causal sequence). "
        "Vocab size 131072 is the sampler ceiling only — not a valid T for "
        "dense attention in this harness."
    ),
}

V4_PRIMARY_ARM = "expert_int4_channel_alpha"
V4_SECONDARY_ARM = "expert_int4_channel_alpha_123"
V4_INT4_BASELINE_ARM = "expert_int4"  # re-measured at 8192; not #80 historical
_V4_ARM_LABELS = frozenset({V4_PRIMARY_ARM, V4_SECONDARY_ARM, V4_INT4_BASELINE_ARM})
V4_REQUIRED_ARMS = (V4_INT4_BASELINE_ARM, V4_SECONDARY_ARM, V4_PRIMARY_ARM)
V4_CANDIDATE_ARMS = (V4_PRIMARY_ARM, V4_SECONDARY_ARM)
V4_IMPROVEMENT_EPS = 1e-3  # above 1/8192 token-level granularity
INT4_SCALE_ABSMAX = "absmax"
INT4_SCALE_LS_CHANNEL_ALPHA = "ls_channel_alpha"
INT4_CHUNK_BYTES = 64 * 1024 * 1024
INT4_SIDECAR_SCHEMA_VERSION = 2

# Cited from reports/grok-1-expert-precision-remedy-v2/ (PR #76 option 2).
BASELINE_76_DENSER = {
    "source": "reports/grok-1-expert-precision-remedy-v2/ (PR #76 / #75 / RM-462)",
    "tokens": 2048,
    "token_seed": 2026 * 10_000 + 806,
    "blocks": [0, 1, 2, 3],
    "top_k": 2,
    "decision": 2,
    "block_output_cosine": [0.963572, 0.963211, 0.939684, 0.913853],
    "residual_in_drift": [0.0, 0.277351, 0.279321, 0.348475],
    "router_top1": [1.0, 0.887695, 0.729004, 0.615723],
    "router_top2": [1.0, 0.680664, 0.592773, 0.408691],
    "chain_exit_residual_drift": 0.4370545723375058,
    "arm_label": "expert_periodic_hp_123",
}

BASELINE_76_CEILING = {
    "source": "reports/grok-1-expert-precision-remedy-v2/hp-ceiling/ (PR #76)",
    "tokens": 2048,
    "token_seed": 2026 * 10_000 + 806,
    "blocks": [0, 1, 2, 3],
    "top_k": 2,
    "block_output_cosine": [1.0, 0.999997, 0.999998, 0.999984],
    "router_top1": [1.0, 1.0, 1.0, 1.0],
    "chain_exit_residual_drift": 0.005690267932494616,
    "arm_label": "expert_hp_ceiling",
    "viable": True,
}

V3_PRIMARY_ARM = "expert_int4"
V3_SECONDARY_ARM = "expert_int4_123"
INT4_QMAX = 7

# Cited from reports/grok-1-expert-only-multiblock/ (PR #72); bit-identical
# settings: tokens=2048, seed=20260806, blocks=0..3, pack-only v3 experts.
BASELINE_72 = {
    "source": "reports/grok-1-expert-only-multiblock/ (PR #72 / #68 / RM-255)",
    "tokens": 2048,
    "token_seed": 2026 * 10_000 + 806,
    "blocks": [0, 1, 2, 3],
    "top_k": 2,
    "decision": 3,
    "block_output_cosine": [0.963572, 0.945765, 0.884956, 0.839144],
    "residual_in_drift": [0.0, 0.277351, 0.341935, 0.498308],
    "router_top1": [1.0, 0.887695, 0.666504, 0.528320],
    "router_top2": [1.0, 0.680664, 0.548828, 0.289551],
    "chain_exit_residual_drift": 0.6538863846584987,
    "arm_label": "goz1_expert_ternary_only",
    # Pack SHAs from the #72 decision run (multiblock-68 packs).
    "pack_sha256": {
        0: "eb28728b6b66454753bc67072b105e701d99f589ca20f4edf174fecd06e0e1c4",
        1: "dd66181d6ce42ed47a6a257feaf606d20c4b0b23f471004ae373b21c1398c17f",
        2: "e61641e19735293e6802c33d69dda6f83507480fc955141f358eb0df31da8560",
        3: "9db504ff9ee08a2523f74e3f842228296458fc524a1ccf406de46c53d9e18302",
    },
    "pack_names": {
        0: "block_000-attention_plus_expert.goz1",
        1: "block_001-attention_plus_expert.goz1",
        2: "block_002-attention_plus_expert.goz1",
        3: "block_003-attention_plus_expert.goz1",
    },
}

# Cited from reports/grok-1-expert-precision-remedy/metrics.json (PR #74).
# The #74 Arm C run used the same samples and packs as #72.
BASELINE_74 = {
    "source": "reports/grok-1-expert-precision-remedy/ (PR #74 / #73 / RM-362)",
    "tokens": 2048,
    "token_seed": 2026 * 10_000 + 806,
    "blocks": [0, 1, 2, 3],
    "top_k": 2,
    "decision": 2,
    "block_output_cosine": [0.963572, 0.963211, 0.905360, 0.882308],
    "residual_in_drift": [0.0, 0.277351, 0.279321, 0.449088],
    "router_top1": [1.0, 0.887695, 0.729004, 0.547852],
    "router_top2": [1.0, 0.680664, 0.592773, 0.317383],
    "expert_load_js_bits": [0.0, 0.005559, 0.008548, 0.025243],
    "chain_exit_residual_drift": 0.5292121735722244,
    "arm_label": "expert_periodic_hp_n2",
    "pack_sha256": dict(BASELINE_72["pack_sha256"]),
    "pack_names": dict(BASELINE_72["pack_names"]),
}

BASELINE_64 = {
    "source": "reports/grok-1-full-block-forward/results.md (PR #64 / #61 / RM-249)",
    # Cite the published report only — do not attribute this PR's agent line to Fable.
    "tokens": 2048,
    "expert_only": {
        "block_output_cosine": 0.963572,
        "residual_stream_cosine": 1.0,
        "residual_drift_relative_norm": 0.0,
        "router_top1_agreement": 1.0,
        "router_top2_set_agreement": 1.0,
        "expert_load_js_bits": 0.0,
        "moe_output_cosine": 0.773483,
    },
}

V2_PRIMARY_ARM = "expert_periodic_hp_123"
V2_STACKED_ARM = "expert_periodic_hp_n2_plus_channel_alpha"
V2_CEILING_ARM = "expert_hp_ceiling"
V2_SECONDARY_ARMS = frozenset({V2_STACKED_ARM, V2_CEILING_ARM})


def parse_blocks(text: str) -> list[int]:
    """Parse ``0,1,2,3`` into a contiguous ascending chain."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise ForwardError("--blocks must list at least one block index")
    blocks = [int(p) for p in parts]
    _assert_block_chain(blocks)
    return blocks


def parse_hp_blocks(text: str) -> set[int]:
    """Parse an explicit, unordered HP block set such as ``1,2,3``."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise ForwardError("--hp-blocks must list at least one block index")
    try:
        blocks = {int(p) for p in parts}
    except ValueError as exc:
        raise ForwardError(f"--hp-blocks must contain integers, got {text!r}") from exc
    if any(b < 0 for b in blocks):
        raise ForwardError(f"negative HP block index in {sorted(blocks)}")
    return blocks


def _assert_block_chain(blocks: list[int]) -> None:
    if any(b < 0 for b in blocks):
        raise ForwardError(f"negative block index in {blocks}")
    if blocks != sorted(blocks):
        raise ForwardError(f"--blocks must be ascending, got {blocks}")
    expected = list(range(blocks[0], blocks[0] + len(blocks)))
    if blocks != expected:
        raise ForwardError(f"--blocks must be contiguous, got {blocks}")


def stem_of_inverse(path: Path) -> str:
    return path.stem.replace("__", ".")


def npy_names(npy_dir: Path) -> list[str]:
    return [stem_of_inverse(p) for p in sorted(npy_dir.glob("*.npy"))]


def resolve_path(root: Path, pattern: str, block: int) -> Path:
    path = Path(pattern.format(block=block))
    return path if path.is_absolute() else root / path


def residual_stream_metrics(ref_h: np.ndarray, other_h: np.ndarray) -> dict[str, float]:
    from grok1_block0_experiment import cosine, relative_drift

    return {
        "residual_in_cosine": cosine(ref_h, other_h),
        "residual_in_drift_relative_norm": relative_drift(ref_h, other_h),
    }


def _require_ternary_experts(pack: PackWeights, names: list[str]) -> None:
    present = set(pack.tensor_names())
    missing = [n for n in names if n not in present]
    if missing:
        raise ForwardError(f"{pack.pack.name}: missing expert tensors {missing}")
    wrong = [
        n for n in names if int(pack.tensor_entry(n)["tensor_type"]) != TENSOR_TERNARY
    ]
    if wrong:
        raise ForwardError(f"{pack.pack.name}: experts must be ternary: {wrong}")


def _assert_no_legacy(pack: PackWeights, sources: dict[str, str]) -> None:
    legacy = sorted(n for n, s in sources.items() if s == "legacy_oracle")
    if legacy:
        raise LegacyOracleError(
            f"{pack.pack.name}: legacy_oracle for {legacy}; rebuild GOZ1 v3"
        )


def _assert_pack_v3_scales(pack: PackWeights, names: list[str], sources: dict[str, str]) -> None:
    _assert_no_legacy(pack, sources)
    missing = sorted(n for n in names if n not in sources)
    if missing:
        raise ForwardError(f"{pack.pack.name}: no scale_sources for {missing}")
    versions = {pack.container_version(n) for n in names}
    if versions != {3}:
        raise ForwardError(f"{pack.pack.name}: expected GOZ1 v3, got {versions}")


def require_pack_only_scales(pack: PackWeights, expert_names: Iterable[str]) -> dict[str, str]:
    """Force pack-stored scales; abort on legacy_oracle or non-v3 rows."""
    names = list(expert_names)
    _require_ternary_experts(pack, names)
    for name in names:
        pack.scale(name)
    sources = dict(pack.scale_sources)
    _assert_pack_v3_scales(pack, names, sources)
    return sources


def _expert_names(reference: NpyWeights) -> list[str]:
    return [reference.roles[r] for r in sorted(EXPERT_ROLES) if r in reference.roles]


def _require_pack_experts(pack: PackWeights, pack_path: Path) -> None:
    for role in EXPERT_ROLES:
        if role not in pack.roles:
            raise ForwardError(f"{pack_path.name}: missing expert role {role!r}")


def periodic_hp_blocks(blocks: list[int], period: int = 2) -> set[int]:
    """Blocks that use high-precision experts under arm C.

    For period=2 on chain 0,1,2,3 → HP on {1,3}, ternary on {0,2}.
    Prose: \"every 2nd block\" means odd indices in the chain, not \"HP starting at 0\".
    """
    if period < 1:
        raise ForwardError(f"hp period must be >= 1, got {period}")
    return {b for i, b in enumerate(blocks) if (i % period) == (period - 1)}


def channel_alpha_dequant(weights: np.ndarray, trits: np.ndarray) -> np.ndarray:
    """Per-output-channel LS scale: α_n = Σ_k w·t / Σ_k t² along all but last axis."""
    if weights.shape != trits.shape:
        raise ForwardError(
            f"channel-α shape mismatch: weights {weights.shape} vs trits {trits.shape}"
        )
    w = weights.astype(np.float64, copy=False)
    t = trits.astype(np.float64, copy=False)
    if w.ndim <= 1:
        den = float((t * t).sum())
        alpha = (float((w * t).sum()) / den) if den > 0 else 0.0
        return trits.astype(np.float32) * np.float32(alpha)
    axes = tuple(range(w.ndim - 1))
    num = (w * t).sum(axis=axes)
    den = (t * t).sum(axis=axes)
    alpha = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return trits.astype(np.float32) * alpha.astype(np.float32)


def _require_finite_array(arr: np.ndarray, what: str) -> None:
    if not np.isfinite(arr).all():
        raise ForwardError(f"int4 dequant: non-finite {what}")


def _int4_reduce_axes(ndim: int) -> tuple[int, ...]:
    """Axes to reduce for absmax: contracting dims only.

    Rank-2 ``(K, N)`` reduces K. Rank ≥3 ``(E, K, N, …)`` preserves the leading
    expert axis and the last output-channel axis (matches per-expert 2-D path).
    """
    if ndim <= 1:
        return ()
    if ndim == 2:
        return (0,)
    return tuple(range(1, ndim - 1))


def _iter_c_order_chunks(
    array: np.ndarray,
    *,
    dtype: np.dtype | type = np.float32,
    chunk_bytes: int | None = None,
) -> Iterable[np.ndarray]:
    """Yield bounded buffers in the same C-order bytes as a contiguous cast.

    The real Grok exports are C-contiguous float32 memmaps, so their fast path is
    a sequence of views.  ``nditer`` provides the same ordering without a
    whole-tensor copy for unusual test/export layouts or dtypes.
    """
    source = np.asarray(array)
    target = np.dtype(dtype)
    budget = INT4_CHUNK_BYTES if chunk_bytes is None else int(chunk_bytes)
    chunk_elems = max(1, budget // target.itemsize)
    if source.dtype == target and source.flags.c_contiguous:
        flat = source.reshape(-1)
        for start in range(0, int(flat.size), chunk_elems):
            yield flat[start : start + chunk_elems]
        return
    iterator = np.nditer(
        source,
        flags=["external_loop", "buffered", "zerosize_ok"],
        op_flags=[["readonly"]],
        op_dtypes=[target],
        casting="unsafe",
        order="C",
        buffersize=chunk_elems,
    )
    for chunk in iterator:
        yield np.asarray(chunk, dtype=target)


def _iter_c_order_row_chunks(array: np.ndarray, n_out: int) -> Iterable[np.ndarray]:
    """Yield float32 C-order chunks containing whole output-channel rows."""
    if n_out < 1:
        raise ForwardError("int4 side-table: trailing output dimension must be positive")
    max_elems = max(n_out, (INT4_CHUNK_BYTES // np.dtype(np.float32).itemsize))
    chunk_elems = max(n_out, (max_elems // n_out) * n_out)
    carry = np.empty(0, dtype=np.float32)
    for raw in _iter_c_order_chunks(
        array, dtype=np.float32, chunk_bytes=chunk_elems * np.dtype(np.float32).itemsize
    ):
        flat = np.asarray(raw, dtype=np.float32).reshape(-1)
        if carry.size:
            flat = np.concatenate((carry, flat))
            carry = np.empty(0, dtype=np.float32)
        usable = (int(flat.size) // n_out) * n_out
        if usable:
            yield flat[:usable].reshape(-1, n_out)
        if usable != int(flat.size):
            carry = flat[usable:].copy()
    if carry.size:
        raise ForwardError("int4 side-table: C-order stream ended inside an output row")


def _iter_intra_expert_chunks(
    array: np.ndarray,
) -> Iterable[tuple[int | None, np.ndarray]]:
    """Yield roughly 64 MiB float32 chunks without crossing an expert boundary."""
    source = np.asarray(array)
    if source.size == 0:
        raise ForwardError("int4 dequant: empty weight tensor")
    if source.ndim == 0:
        raise ForwardError("int4 side-table: scalar weight tensor is unsupported")
    if source.ndim == 1:
        for chunk in _iter_c_order_chunks(source, dtype=np.float32):
            yield None, chunk
        return
    n_out = int(source.shape[-1])
    if source.ndim == 2:
        for chunk in _iter_c_order_row_chunks(source, n_out):
            yield None, chunk
        return
    for expert in range(int(source.shape[0])):
        for chunk in _iter_c_order_row_chunks(source[expert], n_out):
            yield expert, chunk


def _array_fingerprint(
    array: np.ndarray, *, dtype: np.dtype | type
) -> dict[str, object]:
    """Bounded content identity for one logical C-order array."""
    source = np.asarray(array)
    target = np.dtype(dtype)
    digest = hashlib.sha256()
    for chunk in _iter_c_order_chunks(source, dtype=target):
        digest.update(np.asarray(chunk, dtype=target).tobytes(order="C"))
    return {
        "sha256": digest.hexdigest(),
        "dtype": str(target),
        "shape": [int(d) for d in source.shape],
    }


def _reference_fingerprint(ref: np.ndarray) -> dict[str, object]:
    """Content identity of the FP32 reference a side table was built from.

    Shape and dtype alone do not identify an export -- two different runs of the
    same tensor agree on both -- so hash the bytes as well.
    """
    return _array_fingerprint(ref, dtype=np.float32)


def _sidecar_generation(
    reference: dict[str, object],
    q_codes: dict[str, object],
    scale: dict[str, object],
) -> str:
    """Bind one certifying sidecar generation to all three content identities."""
    payload = {"reference": reference, "q_codes": q_codes, "scale": scale}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _sidecar_binding(
    reference: dict[str, object],
    q_codes: dict[str, object],
    scale: dict[str, object],
) -> dict[str, object]:
    """Return the version-2 content binding stored for one tensor."""
    return {
        "reference": reference,
        "q_codes": q_codes,
        "scale": scale,
        "generation": _sidecar_generation(reference, q_codes, scale),
    }


def _binding_certifies_codes(
    binding: object,
    reference: dict[str, object],
    q_codes: dict[str, object],
) -> bool:
    """Whether a complete current binding certifies these shared q codes."""
    if not isinstance(binding, dict):
        return False
    scale = binding.get("scale")
    if not isinstance(scale, dict):
        return False
    return (
        binding.get("reference") == reference
        and binding.get("q_codes") == q_codes
        and binding.get("generation") == _sidecar_generation(reference, q_codes, scale)
    )


def _fingerprint_matches(path: Path, fingerprint: dict[str, object]) -> bool:
    """True only when ``path`` records exactly this reference identity."""
    if not path.is_file():
        return False
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(stored, dict):
        return False
    return all(stored.get(key) == value for key, value in fingerprint.items())


def int4_absmax_quantize(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-output-channel absmax INT4 codes (int8) + scale (f32).

    ``q ∈ [-INT4_QMAX, INT4_QMAX]`` stored as int8. Scale reduces contracting
    axes only (preserves expert lead dim when present). Scale shape is
    ``(N,)`` for 2-D and ``(E, N)`` for 3-D expert tensors.
    """
    w = np.asarray(weights, dtype=np.float32)
    if w.size == 0:
        raise ForwardError("int4 dequant: empty weight tensor")
    _require_finite_array(w, "source weights (NaN/Inf)")
    if w.ndim == 1:
        amax = np.asarray(np.max(np.abs(w)), dtype=np.float32)
        _require_finite_array(amax, "absmax")
        scale = np.float32(max(float(amax) / float(INT4_QMAX), 1e-12))
        q = np.clip(np.rint(w / scale), -INT4_QMAX, INT4_QMAX).astype(np.int8)
        return q, np.asarray([scale], dtype=np.float32)
    axes = _int4_reduce_axes(w.ndim)
    amax = np.max(np.abs(w), axis=axes)
    _require_finite_array(amax, "absmax")
    scale = np.maximum(amax / float(INT4_QMAX), 1e-12).astype(np.float32)
    scale_b = scale
    for ax in sorted(axes):
        scale_b = np.expand_dims(scale_b, ax)
    q = np.clip(np.rint(w / scale_b), -INT4_QMAX, INT4_QMAX).astype(np.int8)
    _require_finite_array(scale, "scales")
    return q, scale


def int4_dequant_from_codes(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Dequant INT4 codes × scale (research side-table load path).

    Scale may carry only the output-channel dimension ``(N,)`` or the
    per-expert output-channel dimensions ``(E, N)`` (and, in general, rank
    ``q.ndim - 1`` after collapsing the contracting axes between the leading
    expert axis and the trailing output axis). Missing middle axes are expanded
    to singletons so the broadcast matches ``q`` without materializing a full
    per-code scale tensor.
    """
    q_arr = np.asarray(q, dtype=np.float32)
    scale_arr = np.asarray(scale, dtype=np.float32)
    if 1 <= scale_arr.ndim < q_arr.ndim:
        if scale_arr.ndim >= 2 and scale_arr.shape[0] == q_arr.shape[0]:
            # Scale has a matching leading (expert) axis and a trailing output
            # axis. Insert singleton contracting axes between them.
            for _ in range(q_arr.ndim - scale_arr.ndim):
                scale_arr = np.expand_dims(scale_arr, 1)
        else:
            # One-dimensional scale (output channel only): prepend singleton
            # batch/expert axes so the trailing dimension aligns with q's last
            # axis.
            for _ in range(q_arr.ndim - scale_arr.ndim):
                scale_arr = np.expand_dims(scale_arr, 0)
    deq = (q_arr * scale_arr).astype(np.float32)
    _require_finite_array(deq, "dequantized weights")
    return deq


def int4_absmax_dequant(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize then dequant (convenience); prefer side-table codes for runs."""
    q, scale = int4_absmax_quantize(weights)
    return int4_dequant_from_codes(q, scale), scale


def int4_ls_channel_alpha_scale(weights: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per-output-channel LS scale for fixed INT4 codes: α = Σ w·q / Σ q².

    Same axes as absmax INT4 (preserves expert lead dim). Stacks #74 channel-α
    reconstruction with #80 INT4 codes — not pack_v2.

    Source/codes are streamed in roughly 64 MiB intra-expert chunks and the
    sufficient statistics accumulate in float64.  No full-size product is
    materialized.
    """
    source = np.asarray(weights)
    codes = np.asarray(q)
    if source.shape != codes.shape:
        raise ForwardError(
            f"int4 LS-α shape mismatch: weights {source.shape} vs codes {codes.shape}"
        )
    if codes.dtype != np.int8:
        raise ForwardError(f"int4 LS-α codes dtype {codes.dtype} != int8")
    if source.size == 0:
        raise ForwardError("int4 LS-α: empty weight tensor")
    if source.ndim == 1:
        num = np.zeros(1, dtype=np.float64)
        den = np.zeros(1, dtype=np.float64)
    elif source.ndim == 2:
        num = np.zeros(int(source.shape[-1]), dtype=np.float64)
        den = np.zeros_like(num)
    else:
        num = np.zeros((int(source.shape[0]), int(source.shape[-1])), dtype=np.float64)
        den = np.zeros_like(num)
    code_chunks = _iter_intra_expert_chunks(codes)
    for (expert, w_chunk), (q_expert, q_chunk) in zip(
        _iter_intra_expert_chunks(source), code_chunks, strict=True
    ):
        if expert != q_expert or w_chunk.shape != q_chunk.shape:
            raise ForwardError("int4 LS-α chunk layout differs between weights and codes")
        _require_finite_array(w_chunk, "LS-α source weights")
        product = np.multiply(w_chunk, q_chunk, dtype=np.float64)
        if source.ndim == 1:
            num[0] += product.sum(dtype=np.float64)
        elif expert is None:
            num += product.sum(axis=0, dtype=np.float64)
        else:
            num[expert] += product.sum(axis=0, dtype=np.float64)
        del product
        square = np.multiply(q_chunk, q_chunk, dtype=np.float64)
        if source.ndim == 1:
            den[0] += square.sum(dtype=np.float64)
        elif expert is None:
            den += square.sum(axis=0, dtype=np.float64)
        else:
            den[expert] += square.sum(axis=0, dtype=np.float64)
        del square
    alpha = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    scale = alpha.astype(np.float32)
    _require_finite_array(scale, "LS-α scales")
    return scale


def int4_quantize_with_scale_mode(
    weights: np.ndarray, scale_mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """INT4 codes + scale under ``absmax`` or ``ls_channel_alpha``."""
    q, absmax_scale = int4_absmax_quantize(weights)
    if scale_mode == INT4_SCALE_ABSMAX:
        return q, absmax_scale
    if scale_mode == INT4_SCALE_LS_CHANNEL_ALPHA:
        return q, int4_ls_channel_alpha_scale(weights, q)
    raise ForwardError(f"unknown int4 scale_mode {scale_mode!r}")


def _int4_side_scale_shape(ref_shape: tuple[int, ...]) -> tuple[int, ...]:
    """Persisted scale layout after reducing every contracting dimension."""
    if len(ref_shape) >= 3:
        return ref_shape[0], ref_shape[-1]
    if len(ref_shape) == 2:
        return (ref_shape[-1],)
    return (1,) if ref_shape else ()


def _chunked_absmax_scale(weights: np.ndarray) -> np.ndarray:
    """First quantizer pass: bounded per-output-channel absmax reduction."""
    source = np.asarray(weights)
    shape = _int4_side_scale_shape(tuple(int(d) for d in source.shape))
    amax = np.zeros(shape, dtype=np.float32)
    for expert, chunk in _iter_intra_expert_chunks(source):
        chunk_f = np.asarray(chunk, dtype=np.float32)
        _require_finite_array(chunk_f, "source weights (NaN/Inf)")
        if source.ndim == 1:
            amax[0] = max(float(amax[0]), float(np.max(np.abs(chunk_f))))
        elif expert is None:
            np.maximum(amax, np.max(np.abs(chunk_f), axis=0), out=amax)
        else:
            np.maximum(amax[expert], np.max(np.abs(chunk_f), axis=0), out=amax[expert])
    _require_finite_array(amax, "absmax")
    scale = np.maximum(amax / float(INT4_QMAX), 1e-12).astype(np.float32)
    _require_finite_array(scale, "scales")
    return scale


def _quantized_chunk(chunk: np.ndarray, scale: np.ndarray | float) -> np.ndarray:
    """Return one bounded chunk of bit-compatible absmax INT4 codes."""
    rounded = np.rint(np.asarray(chunk, dtype=np.float32) / scale)
    return np.clip(rounded, -INT4_QMAX, INT4_QMAX).astype(np.int8)


def _write_chunked_q(path: Path, weights: np.ndarray, scale: np.ndarray) -> None:
    """Second quantizer pass: write codes directly into an NPY memmap."""
    source = np.asarray(weights)
    q_map = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.int8, shape=tuple(int(d) for d in source.shape)
    )
    offsets: dict[int | None, int] = {}
    try:
        for expert, chunk in _iter_intra_expert_chunks(source):
            offset = offsets.get(expert, 0)
            rows = 1 if source.ndim == 1 else int(chunk.shape[0])
            if source.ndim == 1:
                q_map[offset : offset + int(chunk.size)] = _quantized_chunk(
                    chunk, np.float32(scale[0])
                )
                offsets[expert] = offset + int(chunk.size)
            elif expert is None:
                target = q_map.reshape(-1, int(source.shape[-1]))
                target[offset : offset + rows] = _quantized_chunk(chunk, scale)
                offsets[expert] = offset + rows
            else:
                target = q_map[expert].reshape(-1, int(source.shape[-1]))
                target[offset : offset + rows] = _quantized_chunk(chunk, scale[expert])
                offsets[expert] = offset + rows
        q_map.flush()
    finally:
        mmap_obj = getattr(q_map, "_mmap", None)
        if mmap_obj is not None:
            mmap_obj.flush()
        del q_map


def _temp_sibling(path: Path) -> Path:
    """Create a same-directory temporary sibling that is never a cache entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    return Path(raw)


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_directory_strict(path: Path) -> None:
    """Persist certifying-cache namespace changes or fail closed."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        # A scale-mode directory that has never existed cannot contain stale
        # certifying entries, so there is no namespace mutation to persist.
        return
    except OSError as exc:
        raise ForwardError(
            f"could not open INT4 cache directory for fsync {path}: {exc}"
        ) from exc
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            raise ForwardError(
                f"could not fsync INT4 cache directory {path}: {exc}"
            ) from exc
    finally:
        os.close(fd)


def _durable_replace(temp_path: Path, final_path: Path) -> None:
    """Rename a complete cache entry and prove its directory entry durable.

    A rename followed by a directory-fsync failure is not a successful
    certifying publication.  Remove the ambiguous final name before returning
    the original error so a later reader cannot mistake it for durable cache
    state.
    """
    os.replace(temp_path, final_path)
    try:
        _fsync_directory_strict(final_path.parent)
    except BaseException:
        try:
            final_path.unlink(missing_ok=True)
            _fsync_directory_strict(final_path.parent)
        except BaseException:
            # Preserve the original publication failure even when this
            # best-effort namespace rollback also fails.
            pass
        raise


def _publish_temp(temp_path: Path, final_path: Path) -> None:
    _fsync_file(temp_path)
    _durable_replace(temp_path, final_path)


def atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    temp_path = _temp_sibling(path)
    try:
        with temp_path.open("w", encoding="utf-8") as handle:
            handle.write(canonical_json(payload))
            handle.flush()
            os.fsync(handle.fileno())
        _durable_replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    temp_path = _temp_sibling(path)
    try:
        with temp_path.open("wb") as handle:
            np.save(handle, np.asarray(array), allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        _durable_replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


@contextmanager
def _int4_cache_lock(path: Path) -> Iterator[None]:
    """Serialize one block's shared q/scale/sidecar cache transaction.

    The certifying cache requires a local POSIX filesystem that supports both
    advisory ``flock`` and directory fsync.  All writers in this repository use
    the same persistent per-block lock file.
    """
    if _fcntl is None:
        raise ForwardError(
            "INT4 certifying cache requires POSIX advisory flock support"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as exc:
        raise ForwardError(f"could not open INT4 cache lock {path}: {exc}") from exc
    try:
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
        except OSError as exc:
            raise ForwardError(f"could not acquire INT4 cache lock {path}: {exc}") from exc
        yield
    finally:
        os.close(fd)


class Int4SideExperts:
    """Expert primary from a **persisted** INT4 research side-table.

    Scale provenance is ``research_int4_side`` (absmax) or
    ``research_int4_channel_alpha_side`` (LS channel-α on INT4 codes) — never
    claim pack_v2. Layout under ``side_root/block_{BBB}/``:
    ``{tensor}__q_int8.npy``, ``{tensor}__scale_f32.npy``, ``sidecar.json``.
    Missing tables are built once from the FP32 reference and written before
    any forward access. The cache root must be on a local POSIX filesystem with
    working advisory ``flock`` and directory fsync semantics.
    """

    def __init__(
        self,
        reference: NpyWeights,
        *,
        side_root: Path,
        block: int,
        scale_mode: str = INT4_SCALE_ABSMAX,
    ) -> None:
        if scale_mode not in (INT4_SCALE_ABSMAX, INT4_SCALE_LS_CHANNEL_ALPHA):
            raise ForwardError(
                f"int4 scale_mode must be absmax or ls_channel_alpha, got {scale_mode!r}"
            )
        self._scale_mode = scale_mode
        if scale_mode == INT4_SCALE_LS_CHANNEL_ALPHA:
            self.label = "research_int4_channel_alpha_side"
            codec = "int4_ls_channel_alpha_per_output_channel"
        else:
            self.label = "research_int4_side"
            codec = "int4_absmax_per_output_channel"
        self._ref = reference
        self._codec = codec
        self.roles = self._expert_role_map(reference)
        missing = sorted(EXPERT_ROLES - set(self.roles))
        if missing:
            raise ForwardError(f"int4 primary lacks expert roles {missing}")
        self.scale_sources = {self.roles[r]: self.label for r in self.roles}
        self._block = int(block)
        self._set_paths(Path(side_root).expanduser())
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._bindings: dict[str, dict[str, object]] = {}
        lock_path = self._absmax_dir / ".int4-side.lock"
        with _int4_cache_lock(lock_path):
            self._write_sidecar(self._build_sidecar(codec))

    def _set_paths(self, root: Path) -> None:
        """Absmax keeps the #80 layout; LS-α nests the scale under ``ls-alpha/``.

        The bit-identical INT4 codes are shared with the absmax table so they are
        not written twice.
        """
        self._root = root
        absmax_dir = root / f"block_{self._block:03d}"
        ls_dir = root / "ls-alpha" / f"block_{self._block:03d}"
        self._absmax_dir = absmax_dir
        self._ls_dir = ls_dir
        if self._scale_mode == INT4_SCALE_LS_CHANNEL_ALPHA:
            self._side_dir = ls_dir
            self._q_dir = absmax_dir
        else:
            self._side_dir = absmax_dir
            self._q_dir = absmax_dir
        self._q_dir.mkdir(parents=True, exist_ok=True)
        self._side_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _expert_role_map(reference: NpyWeights) -> dict[str, str]:
        """Filter the reference roles down to the expert tensors we quantize."""
        roles: dict[str, str] = {}
        for role in sorted(EXPERT_ROLES):
            if role in reference.roles:
                roles[role] = reference.roles[role]
        return roles

    def _build_sidecar(self, codec: str) -> dict[str, object]:
        """Assemble the sidecar metadata after all side tables are loaded."""
        sidecar: dict[str, object] = {
            "schema_version": INT4_SIDECAR_SCHEMA_VERSION,
            "block": self._block,
            "codec": codec,
            "scale_mode": self._scale_mode,
            "qmax": INT4_QMAX,
            "tensors": {},
        }
        for role, name in self.roles.items():
            self._cache[role] = self._load_or_build(name)
            q, scale = self._cache[role]
            q_path, s_path = self._paths(name)
            tensors = sidecar["tensors"]
            if not isinstance(tensors, dict):
                raise TypeError("sidecar tensors field is not a mapping")
            tensors[name] = {
                "q_file": os.path.relpath(str(q_path), str(self._side_dir)),
                "scale_file": os.path.relpath(str(s_path), str(self._side_dir)),
                "shape": list(q.shape),
                "scale_shape": list(scale.shape),
                "binding": self._bindings[name],
            }
        return sidecar

    def _write_sidecar(self, sidecar: dict[str, object]) -> None:
        path = self._side_dir / "sidecar.json"
        atomic_write_json(path, sidecar)
        self._publish_hook("sidecar_published", path)

    def _publish_hook(self, _step: str, _path: Path) -> None:
        """Test seam for simulating interruption at publication boundaries."""
        del self

    def _paths(self, name: str) -> tuple[Path, Path]:
        stem = name.replace(".", "__")
        return (
            self._q_dir / f"{stem}__q_int8.npy",
            self._side_dir / f"{stem}__scale_f32.npy",
        )

    def _fingerprint_path(self, name: str) -> Path:
        """Identity of the reference the persisted codes were built from.

        Lives beside the codes in the absmax directory, since both scale modes
        share one code file and must agree on which reference produced it.
        """
        stem = name.replace(".", "__")
        return self._q_dir / f"{stem}__q_int8.fingerprint.json"

    def _scale_paths(self, name: str) -> tuple[Path, Path]:
        """Return the absmax and LS/channel-alpha scale paths for shared codes."""
        stem = name.replace(".", "__")
        return (
            self._absmax_dir / f"{stem}__scale_f32.npy",
            self._ls_dir / f"{stem}__scale_f32.npy",
        )

    def _sidecar_paths(self) -> tuple[Path, Path]:
        return self._absmax_dir / "sidecar.json", self._ls_dir / "sidecar.json"

    @staticmethod
    def _remove_path(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise ForwardError(f"could not invalidate INT4 cache path {path}: {exc}") from exc

    def _cleanup_temps(self, name: str) -> None:
        """Remove abandoned same-directory siblings; they are never cache entries."""
        finals = [
            *self._paths(name),
            self._fingerprint_path(name),
            *self._scale_paths(name),
            *self._sidecar_paths(),
        ]
        for final in finals:
            for temp_path in final.parent.glob(f".{final.name}.*.tmp"):
                self._remove_path(temp_path)

    def _invalidate_shared_q_chain(self, name: str) -> None:
        """Invalidate both certifying modes before replacing the shared q file."""
        q_path, _ = self._paths(name)
        for sidecar_path in self._sidecar_paths():
            self._remove_path(sidecar_path)
        self._remove_path(self._fingerprint_path(name))
        # A replacement q must never become durable while an old certifying
        # sidecar can reappear after a crash.  The two scale modes live in
        # separate directories, so persist both deletion sets before moving on.
        _fsync_directory_strict(self._absmax_dir)
        _fsync_directory_strict(self._ls_dir)
        self._publish_hook("sidecars_invalidated", q_path)
        for scale_path in self._scale_paths(name):
            self._remove_path(scale_path)
        _fsync_directory_strict(self._absmax_dir)
        _fsync_directory_strict(self._ls_dir)
        self._publish_hook("scale_modes_invalidated", q_path)

    def _invalidate_active_sidecar(self) -> None:
        self._remove_path(self._side_dir / "sidecar.json")
        _fsync_directory_strict(self._side_dir)

    @staticmethod
    def _expected_side_scale_shape(ref_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Scale layout for preserved-expert INT4 scales.

        Shared by absmax and LS channel-α, which reduce the same axes
        (``int4_absmax_quantize`` / ``int4_ls_channel_alpha_scale``). For rank ≥3
        the scale collapses all contracting axes between the leading expert axis
        and the trailing output channel, giving ``(E, N)`` for 3-D and 4-D alike.
        """
        return _int4_side_scale_shape(ref_shape)

    @staticmethod
    def _validate_side_codes(
        name: str, q: np.ndarray, ref_shape: tuple[int, ...]
    ) -> np.ndarray:
        if q.dtype != np.int8:
            raise ForwardError(f"int4 side-table {name}: codes dtype {q.dtype} != int8")
        if tuple(int(d) for d in q.shape) != ref_shape:
            raise ForwardError(
                f"int4 side-table {name}: codes shape {q.shape} != reference {ref_shape}"
            )
        for chunk in _iter_c_order_chunks(q, dtype=np.int8):
            if chunk.size and (
                int(np.min(chunk)) < -INT4_QMAX or int(np.max(chunk)) > INT4_QMAX
            ):
                raise ForwardError(
                    f"int4 side-table {name}: codes outside [-{INT4_QMAX}, {INT4_QMAX}]"
                )
        return q

    def _validate_side_scale(
        self, name: str, scale: np.ndarray, ref_shape: tuple[int, ...]
    ) -> np.ndarray:
        scale_f = np.asarray(scale)
        if scale_f.dtype != np.dtype(np.float32):
            raise ForwardError(
                f"int4 side-table {name}: scale dtype {scale_f.dtype} != float32"
            )
        _require_finite_array(scale_f, "loaded scales")
        expected = self._expected_side_scale_shape(ref_shape)
        if tuple(int(d) for d in scale_f.shape) != expected:
            raise ForwardError(
                f"int4 side-table {name}: scale shape {scale_f.shape} != expected {expected}"
            )
        return scale_f

    def _validate_side_pair(
        self, name: str, q: np.ndarray, scale: np.ndarray, ref_shape: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fail-closed checks for loaded side-table codes + scales."""
        q_i = self._validate_side_codes(name, q, ref_shape)
        scale_f = self._validate_side_scale(name, scale, ref_shape)
        return q_i, scale_f

    def _sidecar_mode_contract(
        self, path: Path, name: str
    ) -> tuple[str, str, Path] | None:
        """Expected scale mode, codec, and scale path for one sidecar path."""
        abs_path, ls_path = self._sidecar_paths()
        abs_scale, ls_scale = self._scale_paths(name)
        if path == abs_path:
            return INT4_SCALE_ABSMAX, "int4_absmax_per_output_channel", abs_scale
        if path == ls_path:
            return (
                INT4_SCALE_LS_CHANNEL_ALPHA,
                "int4_ls_channel_alpha_per_output_channel",
                ls_scale,
            )
        return None

    def _certifying_sidecar_entry(
        self, path: Path, name: str, ref_shape: tuple[int, ...]
    ) -> dict[str, object] | None:
        """Return an entry only when its versioned sidecar metadata is exact."""
        try:
            sidecar = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(sidecar, dict):
            return None
        tensors = sidecar.get("tensors")
        entry = tensors.get(name) if isinstance(tensors, dict) else None
        if not isinstance(entry, dict):
            return None
        contract = self._sidecar_mode_contract(path, name)
        if contract is None:
            return None
        scale_mode, codec, scale_path = contract
        q_path, _ = self._paths(name)
        expected_sidecar = {
            "schema_version": INT4_SIDECAR_SCHEMA_VERSION,
            "block": self._block,
            "codec": codec,
            "scale_mode": scale_mode,
            "qmax": INT4_QMAX,
        }
        sidecar_metadata = {key: sidecar.get(key) for key in expected_sidecar}
        expected_entry = {
            "q_file": os.path.relpath(str(q_path), str(path.parent)),
            "scale_file": os.path.relpath(str(scale_path), str(path.parent)),
            "shape": list(ref_shape),
            "scale_shape": list(self._expected_side_scale_shape(ref_shape)),
        }
        entry_metadata = {key: entry.get(key) for key in expected_entry}
        if sidecar_metadata != expected_sidecar or entry_metadata != expected_entry:
            return None
        return entry

    def _sidecar_certifies_codes(
        self,
        name: str,
        ref_shape: tuple[int, ...],
        reference: dict[str, object],
        q_codes: dict[str, object],
    ) -> bool:
        """Require some complete current sidecar before reusing shared q."""
        for path in self._sidecar_paths():
            entry = self._certifying_sidecar_entry(path, name, ref_shape)
            if entry is not None and _binding_certifies_codes(
                entry.get("binding"), reference, q_codes
            ):
                return True
        return False

    def _sidecar_certifies(
        self,
        name: str,
        ref_shape: tuple[int, ...],
        binding: dict[str, object],
    ) -> bool:
        """Whether the active sidecar binds this exact reference/q/scale trio."""
        entry = self._certifying_sidecar_entry(
            self._side_dir / "sidecar.json", name, ref_shape
        )
        return entry is not None and entry.get("binding") == binding

    def _load_codes(self, name: str, q_path: Path, ref_shape: tuple[int, ...]):
        """Load and incrementally validate q, returning a read-only memmap."""
        try:
            q = np.load(q_path, mmap_mode="r", allow_pickle=False)
            return self._validate_side_codes(name, q, ref_shape)
        except (OSError, ValueError, ForwardError):
            return None

    def _build_shared_codes(
        self,
        name: str,
        ref: np.ndarray,
        ref_shape: tuple[int, ...],
        fingerprint: dict[str, object],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run the exact crash-safe shared-q replacement transaction."""
        q_path, _ = self._paths(name)
        fp_path = self._fingerprint_path(name)
        self._invalidate_shared_q_chain(name)
        scale_abs = _chunked_absmax_scale(ref)
        temp_q = _temp_sibling(q_path)
        try:
            _write_chunked_q(temp_q, ref, scale_abs)
            _fsync_file(temp_q)
            self._publish_hook("q_temp_durable", temp_q)
            _publish_temp(temp_q, q_path)
            self._publish_hook("q_published", q_path)
            atomic_write_json(fp_path, fingerprint)
            self._publish_hook("fingerprint_published", fp_path)
        finally:
            temp_q.unlink(missing_ok=True)
        q = self._load_codes(name, q_path, ref_shape)
        if q is None:
            raise ForwardError(f"int4 side-table {name}: published q failed validation")
        return q, scale_abs

    def _codes_for(
        self, name: str, ref: np.ndarray, ref_shape: tuple[int, ...]
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        dict[str, object],
        dict[str, object],
    ]:
        """Reuse persisted INT4 codes only when they came from this reference.

        The codes live in the absmax directory so absmax and LS-α never
        duplicate them. dtype/range/shape do not establish provenance — codes
        written from an earlier or different FP32 export pass all three, and the
        LS-α scale would then be fit to stale codes while the side table still
        claims ``research_int4_channel_alpha_side``. So gate reuse on a
        fingerprint of the reference bytes.

        Returns codes, an optional newly computed absmax scale, and the
        reference/q content identities used by the certifying sidecar.
        """
        q_path, s_path = self._paths(name)
        fp_path = self._fingerprint_path(name)
        self._cleanup_temps(name)
        fingerprint = _reference_fingerprint(ref)
        if q_path.is_file() and _fingerprint_matches(fp_path, fingerprint):
            q = self._load_codes(name, q_path, ref_shape)
            if q is not None:
                q_fingerprint = _array_fingerprint(q, dtype=np.int8)
                if self._sidecar_certifies_codes(
                    name, ref_shape, fingerprint, q_fingerprint
                ):
                    return q, None, fingerprint, q_fingerprint
        del s_path
        q, scale_abs = self._build_shared_codes(name, ref, ref_shape, fingerprint)
        return q, scale_abs, fingerprint, _array_fingerprint(q, dtype=np.int8)

    def _load_certified_scale(
        self,
        name: str,
        scale_path: Path,
        ref_shape: tuple[int, ...],
        reference_fingerprint: dict[str, object],
        q_fingerprint: dict[str, object],
    ) -> tuple[np.ndarray, dict[str, object]] | None:
        if not scale_path.is_file():
            return None
        try:
            scale = np.load(scale_path, mmap_mode="r", allow_pickle=False)
            scale = self._validate_side_scale(name, scale, ref_shape)
        except (OSError, ValueError, ForwardError):
            return None
        binding = _sidecar_binding(
            reference_fingerprint,
            q_fingerprint,
            _array_fingerprint(scale, dtype=np.float32),
        )
        if not self._sidecar_certifies(name, ref_shape, binding):
            return None
        return scale, binding

    def _compute_scale(
        self, ref: np.ndarray, q: np.ndarray, scale_abs: np.ndarray | None
    ) -> np.ndarray:
        if self._scale_mode == INT4_SCALE_ABSMAX:
            return scale_abs if scale_abs is not None else _chunked_absmax_scale(ref)
        return int4_ls_channel_alpha_scale(ref, q)

    def _load_or_build(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        role = next(r for r, n in self.roles.items() if n == name)
        ref = np.asarray(self._ref.vector(role))
        ref_shape = tuple(int(d) for d in ref.shape)
        _, s_path = self._paths(name)

        q, scale_abs, ref_fingerprint, q_fingerprint = self._codes_for(
            name, ref, ref_shape
        )
        certified = self._load_certified_scale(
            name, s_path, ref_shape, ref_fingerprint, q_fingerprint
        )
        if certified is None:
            self._invalidate_active_sidecar()
            scale = self._compute_scale(ref, q, scale_abs)
            _atomic_save_npy(s_path, scale)
            self._publish_hook("scale_published", s_path)
            pair = self._validate_side_pair(name, q, scale, ref_shape)
            binding = _sidecar_binding(
                ref_fingerprint,
                q_fingerprint,
                _array_fingerprint(pair[1], dtype=np.float32),
            )
        else:
            scale, binding = certified
            pair = self._validate_side_pair(name, q, scale, ref_shape)
        self._bindings[name] = binding
        return pair

    def vector(self, role: str) -> np.ndarray:
        q, scale = self._cache[role]
        return int4_dequant_from_codes(q, scale)

    def matrix(self, role: str) -> np.ndarray:
        return self.vector(role)

    def expert(self, role: str, index: int) -> np.ndarray:
        q, scale = self._cache[role]
        if q.ndim < 1 or not 0 <= index < int(q.shape[0]):
            raise ForwardError(f"int4 side-table {role}: expert {index} out of range")
        # Per-expert scale when lead dim was preserved (shape (E, N)).
        if scale.ndim >= 2 and scale.shape[0] == q.shape[0]:
            return int4_dequant_from_codes(q[index], scale[index])
        return int4_dequant_from_codes(q[index], scale)


class ChannelAlphaExperts:
    """Expert primary source: pack trits × research per-channel α (not pack scalar).

    Scale provenance tag is ``research_per_channel_side`` — never claim pack_v2.
    """

    label = "research_per_channel_side"

    def __init__(self, pack: PackWeights, reference: NpyWeights) -> None:
        self._pack = pack
        self._ref = reference
        self.roles = {r: pack.roles[r] for r in EXPERT_ROLES if r in pack.roles}
        missing = sorted(EXPERT_ROLES - set(self.roles))
        if missing:
            raise ForwardError(f"channel-α primary lacks expert roles {missing}")
        self.scale_sources = {
            self.roles[r]: "research_per_channel_side" for r in self.roles
        }

    def _trit_slice(self, role: str, start: int, count: int, shape: tuple[int, ...]) -> np.ndarray:
        entry = self._pack.tensor_entry(self.roles[role])
        if int(entry["tensor_type"]) != TENSOR_TERNARY:
            raise ForwardError(f"{entry['name']}: channel-α requires ternary payload")
        trits = read_trits(self._pack.pack, entry, start, count)
        return trits.astype(np.float32).reshape(shape)

    def vector(self, role: str) -> np.ndarray:
        entry = self._pack.tensor_entry(self.roles[role])
        shape = tuple(int(d) for d in entry["shape"])
        trits = self._trit_slice(role, 0, int(entry["numel"]), shape)
        w = np.asarray(self._ref.vector(role), dtype=np.float32)
        return channel_alpha_dequant(w, trits)

    def matrix(self, role: str) -> np.ndarray:
        return self.vector(role)

    def expert(self, role: str, index: int) -> np.ndarray:
        entry = self._pack.tensor_entry(self.roles[role])
        lead, rows, cols = (int(d) for d in entry["shape"])
        if not 0 <= index < lead:
            raise ForwardError(f"{entry['name']}: expert {index} out of range 0..{lead - 1}")
        per = rows * cols
        trits = self._trit_slice(role, index * per, per, (rows, cols))
        w = np.asarray(self._ref.expert(role, index), dtype=np.float32)
        return channel_alpha_dequant(w, trits)


def _expert_primary(
    mode: str,
    pack: PackWeights,
    reference: NpyWeights,
    control: F16Weights | None,
    *,
    block: int,
    hp_blocks: set[int],
    hp_period: int = 2,
    hp_label: str | None = None,
    int4_side_root: Path | None = None,
) -> tuple[object, str]:
    """Return (primary WeightSource for experts, arm label)."""
    if mode == "ternary":
        return pack, "goz1_expert_ternary_only"
    if mode == "periodic_hp":
        if block in hp_blocks:
            if control is None:
                raise ForwardError(
                    f"block {block}: periodic HP needs FP16 expert source "
                    "(do not --skip-fp16-control on decision runs)"
                )
            schedule = hp_label or f"n{int(hp_period)}"
            return control, f"expert_periodic_hp_{schedule}"
        return pack, "goz1_expert_ternary_only"
    if mode == "periodic_hp_plus_channel_alpha":
        if block in hp_blocks:
            if control is None:
                raise ForwardError(
                    f"block {block}: stacked HP+channel-alpha needs FP16 expert source "
                    "(do not --skip-fp16-control on decision runs)"
                )
            schedule = hp_label or f"n{int(hp_period)}"
            return control, f"expert_periodic_hp_{schedule}_plus_channel_alpha"
        return ChannelAlphaExperts(pack, reference), "research_per_channel_side"
    if mode == "all_hp":
        if control is None:
            raise ForwardError(
                f"block {block}: HP expert ceiling needs FP16 expert source "
                "(do not --skip-fp16-control on decision runs)"
            )
        return control, "expert_hp_ceiling"
    if mode == "channel_alpha":
        return ChannelAlphaExperts(pack, reference), "research_per_channel_side"
    if mode in ("int4", "int4_channel_alpha"):
        scale_mode = (
            INT4_SCALE_LS_CHANNEL_ALPHA
            if mode == "int4_channel_alpha"
            else INT4_SCALE_ABSMAX
        )
        if block in hp_blocks:
            if control is None:
                raise ForwardError(
                    f"block {block}: int4+HP needs FP16 expert source "
                    "(do not --skip-fp16-control on decision runs)"
                )
            schedule = hp_label or f"n{int(hp_period)}"
            if mode == "int4_channel_alpha":
                return control, f"expert_int4_channel_alpha_{schedule}"
            return control, f"expert_int4_{schedule}"
        if int4_side_root is None:
            raise ForwardError(
                "int4 arm requires int4_side_root (persisted research side-table); "
                "pass --int4-side-root or use the default under --out"
            )
        experts = Int4SideExperts(
            reference,
            side_root=int4_side_root,
            block=block,
            scale_mode=scale_mode,
        )
        return experts, experts.label
    raise ForwardError(f"unknown expert mode {mode!r}")


def _applied_expert_scale_sources(
    pack: PackWeights,
    primary: object,
    reference: NpyWeights,
    *,
    expert_mode: str,
    block: int,
    hp_blocks: set[int],
) -> dict[str, str]:
    """Map expert tensors to the scale source actually used for the pilot."""
    applied = dict(pack.scale_sources)
    if hasattr(primary, "scale_sources"):
        applied.update(dict(primary.scale_sources))
    elif expert_mode == "all_hp" or (
        expert_mode
        in ("periodic_hp", "periodic_hp_plus_channel_alpha", "int4", "int4_channel_alpha")
        and block in hp_blocks
    ):
        for name in _expert_names(reference):
            applied[name] = "fp16_control"
    return applied


def load_block_sources(
    block: int,
    npy_dir: Path,
    pack_path: Path,
    *,
    require_fp16: bool,
    expert_mode: str = "ternary",
    hp_blocks: set[int] | None = None,
    hp_period: int = 2,
    hp_label: str | None = None,
    int4_side_root: Path | None = None,
) -> tuple[NpyWeights, PackWeights, MixedWeights, F16Weights | None]:
    """Load reference, pack, expert mix (arm-aware), optional fp16 control."""
    expect = f"block_{block:03d}"
    names = npy_names(npy_dir)
    if not names:
        raise ForwardError(f"{npy_dir}: no .npy tensors")
    hp = hp_blocks or set()
    reference = NpyWeights(npy_dir, names, expect_block=expect)
    pack = PackWeights(pack_path, npy_dir, partial=True, expect_block=expect)
    _require_pack_experts(pack, pack_path)
    pack.require_preserved([r for r in PRESERVED_ROLES if r in pack.roles])
    require_pack_only_scales(pack, _expert_names(reference))
    control = F16Weights(npy_dir, names, expect_block=expect) if require_fp16 else None
    primary, label = _expert_primary(
        expert_mode,
        pack,
        reference,
        control,
        block=block,
        hp_blocks=hp,
        hp_period=hp_period,
        hp_label=hp_label,
        int4_side_root=int4_side_root,
    )
    mixed = MixedWeights(primary, reference, frozenset(EXPERT_ROLES), label)
    mixed.applied_scale_sources = _applied_expert_scale_sources(  # type: ignore[attr-defined]
        pack, primary, reference, expert_mode=expert_mode, block=block, hp_blocks=hp
    )
    return reference, pack, mixed, control


def _host_safe_name(path: Path) -> str:
    """Basename only — do not commit home-directory paths into reports."""
    return Path(path).name


def npy_dir_fingerprint(npy_dir: Path) -> str:
    """Content identity of the FP32 inputs a block was measured from.

    The pack SHA-256 covers the GOZ1 container only. INT4 codes, the reference
    trajectory and every non-expert weight come from ``NpyWeights``, so two arms
    can share a pack and still be measured against different checkpoints — the
    directory basename recorded alongside cannot tell them apart.

    Digest is over each ``*.npy`` file's name, size and bytes, sorted by name.
    Costs one streaming read of the directory per block.
    """
    digest = hashlib.sha256()
    for path in sorted(Path(npy_dir).glob("*.npy"), key=lambda p: p.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(str(path.stat().st_size).encode("utf-8"))
        with path.open("rb") as handle:
            for block in iter(lambda h=handle: h.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def pack_provenance_row(
    block: int,
    pack_path: Path,
    npy_dir: Path,
    pack: PackWeights,
    *,
    applied_scale_sources: dict[str, str] | None = None,
    npy_sha256: str | None = None,
    pack_sha256: str | None = None,
) -> dict:
    """Machine-readable pack provenance for one block.

    Callers that verify pack identity around a measurement may provide the
    uncached digest so provenance records those verified bytes instead of the
    ``PackWeights`` instance's cached construction-time fingerprint.
    """
    names = pack.tensor_names()
    versions = {pack.container_version(n) for n in names}
    versions.discard(None)
    return {
        "block": block,
        "pack": _host_safe_name(pack_path),
        "pack_sha256": (
            pack_sha256 if pack_sha256 is not None else pack.pack_sha256()
        ),
        "pack_bytes": pack_path.stat().st_size,
        "npy_dir": _host_safe_name(npy_dir),
        "npy_sha256": npy_sha256 or npy_dir_fingerprint(npy_dir),
        "container_versions": sorted(versions),
        "scale_sources": dict(applied_scale_sources or pack.scale_sources),
        "pack_scale_sources": dict(pack.scale_sources),
        "ternary_scales": {
            n: {"alpha": s.alpha, "sparsity": s.sparsity, "fired": s.fired, "total": s.total}
            for n, s in sorted(pack.scales().items())
        },
        "gif_thresholds": {
            n: {
                "gif_threshold": pack.tensor_entry(n).get("gif_threshold"),
                "threshold_abs": pack.tensor_entry(n).get("threshold_abs"),
            }
            for n in names
            if int(pack.tensor_entry(n).get("tensor_type", -1)) == TENSOR_TERNARY
        },
        "pack_metadata": {
            k: pack.metadata.get(k)
            for k in (
                "oz.quantization_version",
                "oz.gif_threshold",
                "oz.gif_threshold_authority",
                "oz.gif_threshold_scope",
            )
            if k in pack.metadata
        },
    }


def _topk_set_agreement(row: dict) -> float:
    """Router top-k set agreement; prefers explicit topk key over legacy top2."""
    e = row["expert_only"]
    return float(
        e.get(
            "router_topk_set_agreement",
            e.get("router_top2_set_agreement", e["router_top1_agreement"]),
        )
    )


def _metric_series(rows: list[dict]) -> dict[str, list[float]]:
    return {
        "cos": [r["expert_only"]["block_output_cosine"] for r in rows],
        "resid_in": [
            r["expert_only"]["residual_stream_in"]["residual_in_drift_relative_norm"] for r in rows
        ],
        "top1": [r["expert_only"]["router_top1_agreement"] for r in rows],
        "topk": [_topk_set_agreement(r) for r in rows],
        "js": [r["expert_only"]["expert_load_js_bits"] for r in rows],
        "out_drift": [r["expert_only"]["block_output_drift_relative_norm"] for r in rows],
    }


def _growth_ratios(later: list[float]) -> list[float]:
    out = []
    for i in range(len(later) - 1):
        out.append(later[i + 1] / later[i] if later[i] > 1e-12 else float("inf"))
    return out


def _is_saturating(later: list[float], finite: list[float]) -> bool:
    return bool(finite) and all(r < 1.15 for r in finite) and later[-1] < later[0] * 1.5 + 1e-6


def _is_runaway(later: list[float], finite: list[float]) -> bool:
    return any(r > 1.8 for r in finite) or later[-1] > later[0] * 3


def _label_from_later(later: list[float]) -> str:
    if len(later) < 2:
        return "unknown"
    finite = [r for r in _growth_ratios(later) if np.isfinite(r)]
    if _is_saturating(later, finite):
        return "sublinear_or_saturating"
    if _is_runaway(later, finite):
        return "superlinear_or_runaway"
    return "roughly_linear"


def _compounding_label(resid_in: list[float], end_drift: float | None = None) -> str:
    """Label residual growth; include end_drift so the final hop is counted."""
    series = list(resid_in)
    if end_drift is not None:
        series.append(float(end_drift))
    later = series[1:] if len(series) > 1 else []
    return _label_from_later(later)


def _chain_exit_metrics(chain: dict) -> dict | None:
    """Post-chain residual stream (residual into a virtual next block)."""
    end = chain.get("end_of_chain")
    if not isinstance(end, dict):
        return None
    # Prefer new keys; accept legacy misnamed key for older metrics.json.
    for key in ("expert_only_chain_exit", "expert_only_end_residual_in"):
        val = end.get(key)
        if isinstance(val, dict):
            return val
    return None


def _safe_float(raw: object) -> float | None:
    """Finite float from a real int/float only (reject bool, str, None)."""
    # bool is a subclass of int; reject JSON true/false and numeric strings.
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(val):
        return None
    return val


def _safe_int(raw: object, default: int | None = None) -> int | None:
    """Real non-bool int only — no float truncation or string coercion.

    Missing/malformed values return ``default`` (default ``None``) so callers
    can reject them instead of inventing baseline look-alikes (e.g. top_k→2).
    """
    if raw is None or isinstance(raw, bool) or not isinstance(raw, int):
        return default
    return raw


def _exit_metric_from_map(exit_m: dict) -> float | None:
    """First finite exit drift from preferred then legacy key; skip null/bad values."""
    for key in ("residual_drift_relative_norm", "residual_in_drift_relative_norm"):
        if exit_m.get(key) is None:
            continue
        val = _safe_float(exit_m[key])
        if val is not None:
            return val
    return None


def _exit_drift(chain: dict, out_drift: list[float]) -> float | None:
    """Drift after the final block (includes last hop). Prefer chain_exit keys."""
    exit_m = _chain_exit_metrics(chain)
    if exit_m is not None:
        val = _exit_metric_from_map(exit_m)
        if val is not None:
            return val
    return out_drift[-1] if out_drift else None


def _decision_payload(decision: int, text: str, rationale: list[str], compounding: str) -> dict:
    return {
        "decision": decision,
        "decision_text": text,
        "rationale": rationale,
        "compounding": compounding,
    }


def _topk_label(top_k: int) -> str:
    return f"router_top{top_k}_set_agreement" if top_k == 2 else f"router_topk_set_agreement_k{top_k}"


def _build_rationale(
    m: dict[str, list[float]],
    compounding: str,
    end_cos: float,
    last_resid_in: float | None,
    exit_drift: float | None,
    top_k: int,
) -> list[str]:
    baseline = BASELINE_64["expert_only"]["block_output_cosine"]
    topk_key = _topk_label(top_k)
    return [
        f"block_output_cosine sequence={[f'{c:.6f}' for c in m['cos']]}",
        f"residual_in_drift sequence={[f'{d:.6f}' for d in m['resid_in']]}",
        f"block_output_drift sequence={[f'{d:.6f}' for d in m['out_drift']]}",
        f"router_top1 sequence={[f'{t:.6f}' for t in m['top1']]}",
        f"{topk_key} sequence={[f'{t:.6f}' for t in m['topk']]}",
        f"expert_load_js_bits sequence={[f'{j:.6f}' for j in m['js']]}",
        f"compounding_heuristic={compounding}",
        f"end_block_output_cosine={end_cos:.6f}",
        f"last_block_residual_in_drift={last_resid_in}",
        f"chain_exit_residual_drift={exit_drift}",
        f"#64 block0 expert-only block_output_cosine baseline={baseline}",
    ]


def _fp16_gate(chain: dict, rows: list[dict], rationale: list[str], compounding: str) -> dict | None:
    if chain.get("skip_fp16_control"):
        return _decision_payload(
            4,
            "Inconclusive — FP16 control skipped; decision-quality run requires it.",
            rationale + ["fp16_control_skipped"],
            compounding,
        )
    fp16_rows = [r["fp16_control"] for r in rows if r.get("fp16_control") is not None]
    if not fp16_rows:
        return _decision_payload(
            4,
            "Inconclusive — FP16 control missing; decision-quality run requires it.",
            rationale + ["fp16_control_absent"],
            compounding,
        )
    fp16_cos = [r["block_output_cosine"] for r in fp16_rows]
    if min(fp16_cos) < 0.99:
        return _decision_payload(
            4,
            "Inconclusive — FP16 control block-output cosine fell below 0.99.",
            rationale + [f"fp16_block_output_cosine={fp16_cos}"],
            compounding,
        )
    return None


def _is_option_3(
    end_cos: float, min_top1: float, min_topk: float, compounding: str, exit_drift: float | None
) -> bool:
    return (
        end_cos < 0.85
        or min_top1 < 0.90
        or min_topk < 0.90
        or compounding == "superlinear_or_runaway"
        or (exit_drift is not None and exit_drift > 0.5)
    )


def _is_option_1(
    end_cos: float,
    min_top1: float,
    min_topk: float,
    compounding: str,
    exit_drift: float | None,
    cos: list[float],
) -> bool:
    return (
        end_cos >= 0.93
        and min_top1 >= 0.98
        and min_topk >= 0.98
        and compounding in ("sublinear_or_saturating", "unknown", "roughly_linear")
        and (exit_drift is None or exit_drift < 0.25)
        and min(cos) >= 0.92
    )


def decide(chain: dict) -> dict:
    """Pick exactly one of #68's four decision outputs."""
    rows = chain.get("per_block") or []
    if not rows:
        return _decision_payload(
            4,
            "Inconclusive — no blocks measured (activation-supply / harness gap).",
            ["empty per_block"],
            "unknown",
        )
    top_k = int(chain.get("top_k") or 2)
    m = _metric_series(rows)
    last_resid_in = m["resid_in"][-1] if m["resid_in"] else None
    exit_drift = _exit_drift(chain, m["out_drift"])
    # Compounding includes chain-exit drift so the final block hop is counted.
    compounding = _compounding_label(m["resid_in"], exit_drift)
    end_cos = m["cos"][-1]
    min_top1, min_topk = min(m["top1"]), min(m["topk"])
    rationale = _build_rationale(m, compounding, end_cos, last_resid_in, exit_drift, top_k)
    fp16_hit = _fp16_gate(chain, rows, rationale, compounding)
    if fp16_hit is not None:
        return fp16_hit
    if _is_option_3(end_cos, min_top1, min_topk, compounding, exit_drift):
        return _decision_payload(
            3,
            "Expert tier needs higher precision than single-scale ternary for multi-block "
            "(material residual / routing degradation across the chain).",
            rationale,
            compounding,
        )
    if _is_option_1(end_cos, min_top1, min_topk, compounding, exit_drift, m["cos"]):
        return _decision_payload(
            1,
            "Expert-only ternary remains viable for multi-block "
            "(drift bounded / non-compounding on the measured chain).",
            rationale,
            compounding,
        )
    return _decision_payload(
        2,
        "Needs a correction mechanism (e.g. residual feedback, scale refresh, "
        "or occasional higher-precision expert block) for multi-block expert ternary.",
        rationale,
        compounding,
    )


def _fmt_commit(impl: object) -> str:
    if isinstance(impl, dict):
        c = impl.get("commit") or "unknown"
        return f"{c}{' (dirty)' if impl.get('dirty') else ''}"
    if isinstance(impl, str):
        return impl
    return type(impl).__qualname__


def _why_not_others(decision: int) -> str:
    selected = {
        1: "selected — drift bounded / non-compounding on the measured chain.",
        2: "selected — intermediate degradation; correction mechanism indicated.",
        3: "selected — residual-driven multi-block collapse; raise expert precision.",
        4: "selected — unresolved gap or missing/failed control.",
    }
    rejected = {
        1: "rejected — residual and/or routing degrade beyond bounded thresholds.",
        2: "rejected as primary — evidence favors higher expert precision first.",
        3: "rejected — chain stayed within bounded multi-block viability bands.",
        4: "rejected — architecture, pack v3 scales, and FP16 control resolved.",
    }
    lines = []
    for i in (1, 2, 3, 4):
        tag = "selected" if i == decision else "not chosen"
        body = selected[i] if i == decision else rejected[i]
        lines.append(f"- **Option {i} ({tag}):** {body}")
    return "\n".join(lines)


def _metrics_table(rows: list[dict], top_k: int) -> list[str]:
    topk_hdr = "top-2" if top_k == 2 else f"top-{top_k}"
    lines = [
        f"| block | block_out cos | resid_in drift | top-1 | {topk_hdr} | JS bits | MoE-out cos |",
        "|------:|--------------:|---------------:|------:|------:|--------:|------------:|",
    ]
    for row in rows:
        e = row["expert_only"]
        ri = e["residual_stream_in"]
        tk = e.get("router_topk_set_agreement", e.get("router_top2_set_agreement"))
        lines.append(
            f"| {row['block']} | {e['block_output_cosine']:.6f} | "
            f"{ri['residual_in_drift_relative_norm']:.6f} | "
            f"{e['router_top1_agreement']:.6f} | {tk:.6f} | "
            f"{e['expert_load_js_bits']:.6f} | {e['moe_output_cosine']:.6f} |"
        )
    return lines


def _fp16_table(rows: list[dict], top_k: int, heading: str = "### FP16 control") -> list[str]:
    if not any(r.get("fp16_control") for r in rows):
        return []
    topk_hdr = "top-2" if top_k == 2 else f"top-{top_k}"
    lines = [
        "",
        heading,
        "",
        f"| block | block_out cos | top-1 | {topk_hdr} |",
        "|------:|--------------:|------:|------:|",
    ]
    for row in rows:
        f = row.get("fp16_control")
        if not f:
            continue
        tk = f.get("router_topk_set_agreement", f.get("router_top2_set_agreement"))
        lines.append(
            f"| {row['block']} | {f['block_output_cosine']:.6f} | "
            f"{f['router_top1_agreement']:.6f} | {tk:.6f} |"
        )
    return lines


def _report_header(payload: dict, dec: int, decision_text: str) -> list[str]:
    return [
        "# Expert-only ternary multi-block residual fidelity",
        "",
        f"**Agent:** {AGENT_LINE}",
        "**Design:** Grok Build super-research · **Baseline (#64):** PR #64 / #61",
        "**Issue:** GH [#68](https://github.com/rmems/ai-ozempic/issues/68) / RM-255",
        "**Predecessor:** PR [#64](https://github.com/rmems/ai-ozempic/pull/64) / #61",
        f"**Implementation commit:** `{_fmt_commit(payload['provenance'].get('implementation'))}`",
        "",
        "## Decision",
        "",
        f"**Option {dec} — {decision_text}**",
        "",
        "Rationale:",
        "",
    ]


def _block0_baseline_note(rows: list[dict]) -> str:
    baseline = BASELINE_64["expert_only"]["block_output_cosine"]
    if not rows:
        return f"Source: `reports/grok-1-full-block-forward/` (PR #64). Baseline cosine {baseline}."
    measured = float(rows[0]["expert_only"]["block_output_cosine"])
    delta = abs(measured - baseline)
    if delta <= 1e-5:
        return (
            f"Source: `reports/grok-1-full-block-forward/` (PR #64). "
            f"Block-0 expert-only cosine **{measured:.6f}** matches baseline **{baseline}**."
        )
    return (
        f"Source: `reports/grok-1-full-block-forward/` (PR #64). "
        f"Block-0 expert-only cosine **{measured:.6f}** vs baseline **{baseline}** "
        f"(Δ={delta:.6f}; not an automatic match claim)."
    )


def write_results_md(path: Path, payload: dict) -> None:
    """Human report with agent citation, #64 baseline, and one decision."""
    d = payload["decision"]
    dec = int(d["decision"])
    rows = payload["chain"]["per_block"]
    top_k = int(payload["chain"].get("top_k") or 2)
    lines = _report_header(payload, dec, d["decision_text"])
    for r in d.get("rationale", []):
        lines.append(f"- `{r}`")
    note = (payload.get("provenance") or {}).get("metrics_note")
    if note:
        lines += ["", f"**Metrics note:** {note}", ""]
    lines += ["", "### Why not the other options", "", _why_not_others(dec), ""]
    lines += [
        "## #64 baseline (block 0 only — cite, not re-proved)",
        "",
        _block0_baseline_note(rows),
        "",
        "## Method",
        "",
        "- Sequential chain with paired residual trajectories.",
        "- Experts ternary (v3 pack-only); attention/routers/norms f32.",
        f"- Tokens: {payload['chain']['tokens']}, seed {payload['chain']['token_seed']}, top_k={top_k}.",
        "",
        "## Per-block metrics (expert-only vs FP reference)",
        "",
    ]
    lines += _metrics_table(rows, top_k)
    lines += _fp16_table(rows, top_k)
    lines += [
        "",
        "## Provenance",
        "",
        "See `metrics.json` for pack SHA-256, scales, τ, and `scale_sources` (`pack_v2`).",
        "Chain exit residual metrics live under "
        "`chain.end_of_chain.expert_only_chain_exit` "
        "(post-final-block residual stream, not residual-in to the last block).",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


def _chain_blocks(chain: dict) -> list[int]:
    blocks = chain.get("blocks")
    if blocks is not None:
        return list(blocks)
    return [r["block"] for r in (chain.get("per_block") or [])]


def _schedule_match_72(chain: dict) -> bool:
    """Blocks/tokens/seed/top_k match the #72 decision run."""
    b72 = BASELINE_72
    # No baseline-shaped defaults: missing/malformed fields must not match #72.
    tokens = _safe_int(chain.get("tokens"))
    seed = _safe_int(chain.get("token_seed"))
    top_k = _safe_int(chain.get("top_k"))
    if tokens is None or seed is None or top_k is None:
        return False
    try:
        blocks = _chain_blocks(chain)
    except (TypeError, KeyError, AttributeError):
        return False
    observed = (blocks, tokens, seed, top_k)
    expected = (
        list(b72["blocks"]),
        int(b72["tokens"]),
        int(b72["token_seed"]),
        int(b72["top_k"]),
    )
    return observed == expected


def _canonical_block_id(value: object) -> int | None:
    """Accept only a real int block id (reject bool, float, and numeric strings)."""
    # bool is a subclass of int; reject it before the int check.
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _pack_identity_match_72(chain: dict) -> bool:
    """When pack_provenance is present, require #72 pack SHA-256 identity."""
    packs = chain.get("pack_provenance")
    if not packs:
        # Unit tests / dry metrics without packs: schedule settings only.
        return True
    if not isinstance(packs, list):
        return False
    expected = BASELINE_72["pack_sha256"]
    observed: dict[int, object] = {}
    for row in packs:
        if not isinstance(row, dict):
            return False
        block = _canonical_block_id(row.get("block"))
        if block is None:
            return False
        observed[block] = row.get("pack_sha256")
    return observed == expected


def settings_match_72(chain: dict) -> bool:
    """True when chain settings are bit-comparable to the cited #72 baseline.

    Compares blocks/tokens/seed/top_k, and pack SHA-256 when provenance is present.
    """
    return _schedule_match_72(chain) and _pack_identity_match_72(chain)


def settings_mismatch_reason(chain: dict) -> str | None:
    """Machine-readable why a chain is not comparable to #72, or None if ok."""
    if not _schedule_match_72(chain):
        return "settings_not_comparable_to_72"
    if not _pack_identity_match_72(chain):
        return "pack_identity_not_comparable_to_72"
    return None


def _improved_vs_72(m: dict[str, list[float]], exit_drift: float | None) -> bool:
    """True if remedy clearly beats cited #72 single-scale ternary baseline.

    Caller must ensure :func:`settings_match_72` first — otherwise final-block
    indices and sample size are not comparable to the fixed #72 vectors.
    """
    b72 = BASELINE_72
    if not m["top1"] or not m["cos"]:
        return False
    if len(m["top1"]) != len(b72["router_top1"]) or len(m["cos"]) != len(b72["block_output_cosine"]):
        return False
    top1_gain = m["top1"][-1] - b72["router_top1"][-1]
    cos_gain = m["cos"][-1] - b72["block_output_cosine"][-1]
    drift_gain = 0.0
    if exit_drift is not None:
        drift_gain = b72["chain_exit_residual_drift"] - exit_drift
    return top1_gain >= 0.05 or cos_gain >= 0.03 or drift_gain >= 0.08


def _remedy_option_1(
    end_cos: float,
    min_top1: float,
    min_topk: float,
    exit_drift: float | None,
    cos: list[float],
) -> bool:
    """#73 success shape: multi-block viability with documented remedy."""
    return (
        end_cos >= 0.93
        and min_top1 >= 0.95
        and min_topk >= 0.90
        and (exit_drift is None or exit_drift < 0.25)
        and min(cos) >= 0.90
    )


def _remedy_why_not(decision: int) -> str:
    selected = {
        1: "selected — remedy restores multi-block viability vs #72 collapse.",
        2: "selected — clear help vs #72 but residual/routing still need more.",
        3: "selected — tested remedies fail to stop residual-driven collapse.",
        4: "selected — inconclusive (control/pack/honesty gap).",
    }
    rejected = {
        1: "rejected — routing/residual still outside viability bands.",
        2: "rejected as primary — either fully viable or no clear help.",
        3: "rejected — remedy improved enough to prefer option 1 or 2.",
        4: "rejected — FP16 control and pack-honest path resolved.",
    }
    lines = []
    for i in (1, 2, 3, 4):
        tag = "selected" if i == decision else "not chosen"
        body = selected[i] if i == decision else rejected[i]
        lines.append(f"- **Option {i} ({tag}):** {body}")
    return "\n".join(lines)


def _remedy_rationale(chain: dict, m: dict, compounding: str, exit_drift: float | None) -> list[str]:
    top_k = int(chain.get("top_k") or 2)
    last_resid_in = m["resid_in"][-1] if m["resid_in"] else None
    rationale = _build_rationale(
        m, compounding, m["cos"][-1], last_resid_in, exit_drift, top_k
    )
    rationale.append(
        f"#72 baseline chain_exit_drift={BASELINE_72['chain_exit_residual_drift']:.6f} "
        f"b3_top1={BASELINE_72['router_top1'][-1]:.6f} "
        f"b3_cos={BASELINE_72['block_output_cosine'][-1]:.6f} (cited, not re-run)"
    )
    arm = chain.get("arm_label") or chain.get("expert_mode")
    if arm:
        rationale.append(f"arm={arm}")
    schedule = chain.get("hp_schedule_prose")
    if schedule:
        rationale.append(f"hp_schedule={schedule}")
    return rationale


def _remedy_from_metrics(
    chain: dict,
    m: dict[str, list[float]],
    exit_drift: float | None,
    rationale: list[str],
    compounding: str,
) -> dict:
    # All policy options (1–3) require #72-comparable settings; otherwise option 4.
    mismatch = settings_mismatch_reason(chain)
    if mismatch is not None:
        if mismatch == "pack_identity_not_comparable_to_72":
            text = (
                "Inconclusive — pack SHA-256 differs from cited #72 packs "
                "(schedule settings match, but weights are not the same packs)."
            )
        else:
            text = (
                "Inconclusive — chain settings differ from cited #72 baseline "
                "(blocks/tokens/seed/top_k); cannot claim option 1–3 vs that baseline."
            )
        return _decision_payload(4, text, rationale + [mismatch], compounding)
    end_cos = m["cos"][-1]
    min_top1, min_topk = min(m["top1"]), min(m["topk"])
    if _remedy_option_1(end_cos, min_top1, min_topk, exit_drift, m["cos"]):
        return _decision_payload(
            1,
            "Remedy restores multi-block viability "
            "(mostly-ternary experts with the documented remedy is policy-ready).",
            rationale,
            compounding,
        )
    if _improved_vs_72(m, exit_drift):
        return _decision_payload(
            2,
            "Remedy helps but needs further correction "
            "(clear improvement vs #72; residual still compounds).",
            rationale,
            compounding,
        )
    return _decision_payload(
        3,
        "Experts need still-higher / full higher precision "
        "(tested remedies fail to stop residual-driven routing collapse).",
        rationale,
        compounding,
    )


def decide_remedy(chain: dict) -> dict:
    """Pick exactly one of #73's four decision outputs (vs cited #72 baseline)."""
    rows = chain.get("per_block") or []
    if not rows:
        return _decision_payload(
            4,
            "Inconclusive — no blocks measured (activation-supply / harness gap).",
            ["empty per_block"],
            "unknown",
        )
    m = _metric_series(rows)
    exit_drift = _exit_drift(chain, m["out_drift"])
    compounding = _compounding_label(m["resid_in"], exit_drift)
    rationale = _remedy_rationale(chain, m, compounding, exit_drift)
    fp16_hit = _fp16_gate(chain, rows, rationale, compounding)
    if fp16_hit is not None:
        return fp16_hit
    return _remedy_from_metrics(chain, m, exit_drift, rationale, compounding)


def _v2_per_block_errors(chain: dict, label: str) -> list[str]:
    """Validate per_block row count, block IDs, and required nested metric fields."""
    rows = chain.get("per_block")
    if not isinstance(rows, list):
        return [f"{label}:per_block_missing_or_empty"]
    if not rows:
        return [f"{label}:per_block_missing_or_empty"]
    expected_blocks = list(BASELINE_72["blocks"])
    if len(rows) != len(expected_blocks):
        return [f"{label}:per_block_count={len(rows)} expected={len(expected_blocks)}"]
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            return [f"{label}:per_block[{index}]:not_a_mapping"]
    blocks: list[int] = []
    for index, row in enumerate(rows):
        block = _canonical_block_id(row.get("block"))
        if block is None:
            return [f"{label}:per_block[{index}]:invalid_block_id"]
        blocks.append(block)
    if sorted(blocks) != expected_blocks:
        return [f"{label}:per_block_blocks={sorted(blocks)} expected={expected_blocks}"]
    for row in rows:
        expert = row.get("expert_only")
        if not isinstance(expert, dict):
            return [f"{label}:block_{row.get('block')}:missing_expert_only"]
        residual = expert.get("residual_stream_in")
        residual = residual if isinstance(residual, dict) else {}
        topk = expert.get(
            "router_topk_set_agreement",
            expert.get("router_top2_set_agreement", expert.get("router_top1_agreement")),
        )
        probes = (
            expert.get("block_output_cosine"),
            residual.get("residual_in_drift_relative_norm"),
            expert.get("router_top1_agreement"),
            topk,
            expert.get("expert_load_js_bits"),
            expert.get("block_output_drift_relative_norm"),
        )
        for raw in probes:
            if _safe_float(raw) is None:
                return [f"{label}:block_{row.get('block')}:malformed_expert_only"]
    return []


def _malformed_exit_object(chain: dict) -> bool:
    """True when end_of_chain exit is present but yields no finite drift."""
    exit_m = _chain_exit_metrics(chain)
    if exit_m is None:
        return False
    return _exit_metric_from_map(exit_m) is None


def _v2_chain_summary(chain: dict) -> dict:
    rows = chain.get("per_block") or []
    if not rows:
        return {"arm_label": chain.get("arm_label"), "empty": True}
    if _malformed_exit_object(chain):
        return {"arm_label": chain.get("arm_label"), "empty": True, "malformed": True}
    try:
        metrics = _metric_series(rows)
        exit_drift = _exit_drift(chain, metrics["out_drift"])
        compounding = _compounding_label(metrics["resid_in"], exit_drift)
        viable = _remedy_option_1(
            metrics["cos"][-1],
            min(metrics["top1"]),
            min(metrics["topk"]),
            exit_drift,
            metrics["cos"],
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return {"arm_label": chain.get("arm_label"), "empty": True, "malformed": True}
    return {
        "arm_label": chain.get("arm_label"),
        "block_output_cosine": metrics["cos"],
        "residual_in_drift": metrics["resid_in"],
        "router_top1": metrics["top1"],
        "router_top2": metrics["topk"],
        "expert_load_js_bits": metrics["js"],
        "chain_exit_residual_drift": exit_drift,
        "compounding": compounding,
        "viable": viable,
    }


def _v2_expected_schedule(label: str) -> tuple[list[int], list[int], str]:
    schedules = {
        V2_PRIMARY_ARM: ([1, 2, 3], [], "periodic_hp"),
        V2_STACKED_ARM: ([1, 3], [0, 2], "periodic_hp_plus_channel_alpha"),
        V2_CEILING_ARM: ([0, 1, 2, 3], [], "all_hp"),
    }
    try:
        return schedules[label]
    except KeyError as exc:
        # Fail closed with a clear message instead of a bare KeyError.
        raise ValueError(f"unknown v2 schedule label={label!r}") from exc


def _v2_controls(chain: dict) -> tuple[list[dict], str | None]:
    if chain.get("skip_fp16_control"):
        return [], "fp16_control_skipped"
    rows = chain.get("per_block") or []
    if not isinstance(rows, list) or not rows:
        return [], "fp16_control_absent"
    if any(not isinstance(row, dict) for row in rows):
        return [], "fp16_control_malformed"
    controls = [row.get("fp16_control") for row in rows]
    if any(control is None for control in controls):
        return [], "fp16_control_absent"
    return controls, None


def _v2_control_error(chain: dict) -> str | None:
    controls, error = _v2_controls(chain)
    if error is not None:
        return error
    cosines: list[float] = []
    for control in controls:
        try:
            if not isinstance(control, dict) or "block_output_cosine" not in control:
                return "fp16_control_malformed"
            cosines.append(float(control["block_output_cosine"]))
        except (TypeError, ValueError, KeyError):
            return "fp16_control_malformed"
    if not cosines:
        return "fp16_control_malformed"
    if min(cosines) < 0.99:
        return f"fp16_control_cosine_below_0.99:{cosines}"
    return None


def _v2_applied_source(block: int, hp_blocks: list[int], channel_blocks: list[int]) -> str:
    if block in channel_blocks:
        return "research_per_channel_side"
    return "fp16_control" if block in hp_blocks else "pack_v2"


def _v2_pack_row_errors(
    row: object,
    label: str,
    hp_blocks: list[int],
    channel_blocks: list[int],
    *,
    index: int | None = None,
) -> list[str]:
    row_tag = f"pack_provenance[{index}]" if index is not None else "pack_provenance"
    if not isinstance(row, dict):
        return [f"{label}:{row_tag}:not_a_mapping"]
    block = _canonical_block_id(row.get("block"))
    if block is None:
        return [f"{label}:{row_tag}:invalid_block_id"]
    errors: list[str] = []
    versions = row.get("container_versions")
    if not isinstance(versions, list):
        return [f"{label}:block_{block}:container_versions_not_list"]
    try:
        version_set = set(versions)
    except TypeError:
        return [f"{label}:block_{block}:container_versions_unhashable"]
    if version_set != {3}:
        errors.append(f"{label}:block_{block}:container_not_v3")
    pack_scale_sources = row.get("pack_scale_sources")
    if not isinstance(pack_scale_sources, dict):
        return [f"{label}:block_{block}:pack_scale_sources_not_mapping"]
    try:
        pack_sources = set(pack_scale_sources.values())
    except TypeError:
        return [f"{label}:block_{block}:pack_scale_sources_unhashable"]
    if pack_sources != {"pack_v2"}:
        errors.append(f"{label}:block_{block}:pack_scale_source_not_pack_v2")
    scale_sources = row.get("scale_sources")
    if not isinstance(scale_sources, dict):
        return [f"{label}:block_{block}:scale_sources_not_mapping"]
    try:
        applied = set(scale_sources.values())
    except TypeError:
        return [f"{label}:block_{block}:scale_sources_unhashable"]
    expected = _v2_applied_source(block, hp_blocks, channel_blocks)
    if applied != {expected}:
        errors.append(
            f"{label}:block_{block}:applied_scale_sources={sorted(applied)} "
            f"expected={expected}"
        )
    return errors


def _v2_scale_source_errors(chain: dict, label: str) -> list[str]:
    hp_blocks, channel_blocks, _ = _v2_expected_schedule(label)
    packs = chain.get("pack_provenance")
    if not isinstance(packs, list):
        return [f"{label}:missing_pack_provenance"]
    if len(packs) != len(BASELINE_72["blocks"]):
        return [f"{label}:missing_pack_provenance"]
    errors: list[str] = []
    for index, row in enumerate(packs):
        errors.extend(
            _v2_pack_row_errors(row, label, hp_blocks, channel_blocks, index=index)
        )
    return errors


def _v2_schedule_errors(chain: dict, label: str) -> list[str]:
    hp_blocks, channel_blocks, mode = _v2_expected_schedule(label)
    checks = [
        ("hp_blocks", list(chain.get("hp_blocks") or []), hp_blocks),
        ("channel_alpha_blocks", list(chain.get("channel_alpha_blocks") or []), channel_blocks),
        ("expert_mode", chain.get("expert_mode"), mode),
    ]
    return [
        f"{label}:{field}={observed!r} expected={expected!r}"
        for field, observed, expected in checks
        if observed != expected
    ]


def _v2_chain_errors(chain: dict, expected_label: str) -> list[str]:
    label = chain.get("arm_label")
    if label != expected_label:
        return [f"arm_label={label!r} expected={expected_label!r}"]
    errors: list[str] = []
    per_block_errors = _v2_per_block_errors(chain, expected_label)
    errors.extend(per_block_errors)
    mismatch = settings_mismatch_reason(chain)
    if mismatch is not None:
        errors.append(f"{label}:{mismatch}")
    errors.extend(_v2_schedule_errors(chain, expected_label))
    # Skip control probes when per_block is already structurally invalid; those
    # rows cannot yield a meaningful fp16 gate and may not be mappings.
    if not per_block_errors:
        control_error = _v2_control_error(chain)
        if control_error is not None:
            errors.append(f"{label}:{control_error}")
    errors.extend(_v2_scale_source_errors(chain, expected_label))
    return errors


_V2_SECONDARY_EVIDENCE_ROLE = "secondary; no independent decision"


def _v2_secondary_provenance_errors(
    payload: dict,
    label: str,
    expected_implementation: dict,
) -> list[str]:
    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        return [f"{label}:secondary evidence missing provenance object"]
    errors = []
    if provenance.get("evidence_role") != _V2_SECONDARY_EVIDENCE_ROLE:
        errors.append(f"{label}:secondary evidence role is not locked")
    if provenance.get("implementation") != expected_implementation:
        errors.append(f"{label}:secondary implementation differs from primary")
    return errors


def _v2_secondary_map(
    payloads: list[dict],
    errors: list[str],
    expected_implementation: dict,
) -> dict[str, dict]:
    mapped: dict[str, dict] = {}
    for payload in payloads:
        if "decision" in payload:
            errors.append("secondary evidence contains a decision")
        chain = payload.get("chain")
        if not isinstance(chain, dict):
            errors.append("secondary evidence missing chain object")
            continue
        label = chain.get("arm_label")
        if label in mapped:
            errors.append(f"duplicate secondary arm {label!r}")
            continue
        if label not in V2_SECONDARY_ARMS:
            errors.append(f"unexpected secondary arm {label!r}")
            continue
        errors.extend(
            _v2_secondary_provenance_errors(payload, label, expected_implementation)
        )
        mapped[label] = payload
    missing = sorted(V2_SECONDARY_ARMS - set(mapped))
    if missing:
        errors.append(f"missing secondary arms {missing}")
    return mapped


def assemble_remedy_v2_comparison(
    primary_chain: dict,
    secondary_payloads: list[dict],
    *,
    primary_provenance: dict,
    load_errors: list[str] | None = None,
) -> dict:
    """Validate #75 evidence and return a decision-ready comparison payload."""
    errors = list(load_errors or [])
    implementation = primary_provenance.get("implementation")
    if not isinstance(implementation, dict):
        errors.append("primary evidence missing implementation provenance")
        implementation = {}
    secondary = _v2_secondary_map(secondary_payloads, errors, implementation)
    errors.extend(_v2_chain_errors(primary_chain, V2_PRIMARY_ARM))
    for label, payload in secondary.items():
        errors.extend(_v2_chain_errors(payload["chain"], label))
    summaries = {V2_PRIMARY_ARM: _v2_chain_summary(primary_chain)}
    summaries.update(
        {label: _v2_chain_summary(payload["chain"]) for label, payload in secondary.items()}
    )
    return {
        "primary_arm": V2_PRIMARY_ARM,
        "secondary_arms": secondary,
        "summaries": summaries,
        "validation_errors": errors,
    }


def _v2_improved_vs_74(summary: dict) -> bool:
    if summary.get("empty"):
        return False
    top1_gain = summary["router_top1"][-1] - BASELINE_74["router_top1"][-1]
    cos_gain = summary["block_output_cosine"][-1] - BASELINE_74["block_output_cosine"][-1]
    exit_drift = summary.get("chain_exit_residual_drift")
    drift_gain = 0.0 if exit_drift is None else BASELINE_74["chain_exit_residual_drift"] - exit_drift
    return top1_gain >= 0.05 or cos_gain >= 0.03 or drift_gain >= 0.08


def _v2_candidate_rank(summary: dict) -> tuple:
    if summary.get("empty"):
        return False, float("-inf"), float("-inf"), float("-inf")
    drift = summary.get("chain_exit_residual_drift")
    return (
        bool(summary["viable"]),
        float(summary["router_top1"][-1]),
        float(summary["block_output_cosine"][-1]),
        -float(drift if drift is not None else float("inf")),
    )


def _v2_best_candidate(summaries: dict) -> tuple[str, dict]:
    labels = (V2_PRIMARY_ARM, V2_STACKED_ARM)
    best_label = max(labels, key=lambda label: _v2_candidate_rank(summaries[label]))
    return best_label, summaries[best_label]


def _v2_decision_rationale(
    best_label: str,
    best: dict,
    ceiling: dict,
    any_improved: bool,
    ceiling_viable: bool,
) -> list[str]:
    return [
        f"best_mostly_ternary_arm={best_label}",
        f"best_b3_top1={best['router_top1'][-1]:.6f}",
        f"best_b3_cos={best['block_output_cosine'][-1]:.6f}",
        f"best_chain_exit_drift={best['chain_exit_residual_drift']}",
        f"#74_b3_top1={BASELINE_74['router_top1'][-1]:.6f} (cited, not re-run)",
        f"#74_b3_cos={BASELINE_74['block_output_cosine'][-1]:.6f} (cited, not re-run)",
        (
            f"#74_chain_exit_drift={BASELINE_74['chain_exit_residual_drift']:.6f} "
            "(cited, not re-run)"
        ),
        f"hp_ceiling_viable={ceiling['viable']}",
        f"any_mostly_ternary_improved_vs_74={any_improved}",
        f"locked_option_2_requires_improvement_and_ceiling={any_improved and ceiling_viable}",
    ]


def _v2_outcome(
    best: dict,
    *,
    any_improved: bool,
    ceiling_viable: bool,
) -> tuple[int, str]:
    if best["viable"]:
        return 1, "A stronger expert remedy restores multi-block viability for the measured chain."
    if any_improved and ceiling_viable:
        return 2, "Stronger remedies help, but full-HP experts or another correction remain required."
    if not any_improved and not ceiling_viable:
        return 3, "Even denser, stacked, and HP-ceiling expert remedies fail under the current policy."
    return 4, "Inconclusive — measured outcomes do not satisfy a locked decision branch."


def _v3_improved_vs_denser(summary: dict) -> bool:
    if summary.get("empty"):
        return False
    top1_gain = summary["router_top1"][-1] - BASELINE_76_DENSER["router_top1"][-1]
    cos_gain = summary["block_output_cosine"][-1] - BASELINE_76_DENSER["block_output_cosine"][-1]
    exit_drift = summary.get("chain_exit_residual_drift")
    denser_exit = BASELINE_76_DENSER["chain_exit_residual_drift"]
    drift_gain = 0.0 if exit_drift is None else denser_exit - float(exit_drift)
    return top1_gain >= 0.05 or cos_gain >= 0.03 or drift_gain >= 0.08


# #80 locked schedule: P0 all-INT4 primary + P1 denser-HP secondary (blocks 1,2,3).
_V3_SECONDARY_ARMS = frozenset({V3_SECONDARY_ARM})
_V3_SECONDARY_EVIDENCE_ROLE = "secondary; no independent decision"


def _v3_expected_schedule(label: str) -> tuple[list[int], list[int], list[int], str]:
    """Return (hp_blocks, int4_blocks, channel_alpha_blocks, expert_mode) for a locked arm label."""
    if label in (V3_PRIMARY_ARM, V4_INT4_BASELINE_ARM):
        return [], list(BASELINE_72["blocks"]), [], "int4"
    if label == V3_SECONDARY_ARM:
        return [1, 2, 3], [0], [], "int4"
    if label == V4_PRIMARY_ARM:
        return [], list(BASELINE_85["blocks"]), list(BASELINE_85["blocks"]), "int4_channel_alpha"
    if label == V4_SECONDARY_ARM:
        return [1, 2, 3], [0], [0], "int4_channel_alpha"
    raise ValueError(f"unknown locked schedule label={label!r}")


def _v3_applied_source(block: int, hp_blocks: list[int], label: str) -> str:
    if block in hp_blocks:
        return "fp16_control"
    if label in (V4_PRIMARY_ARM, V4_SECONDARY_ARM):
        return "research_int4_channel_alpha_side"
    return "research_int4_side"


def _canonical_block_list(raw: object) -> list[int] | None:
    """List of canonical block ids, or None if raw is not a list (incl. missing)."""
    if not isinstance(raw, list):
        return None
    out: list[int] = []
    for item in raw:
        block = _canonical_block_id(item)
        if block is None:
            return None
        out.append(block)
    return out


_V3_SCHEDULE_FIELDS = (
    "hp_blocks",
    "int4_blocks",
    "ternary_blocks",
    "channel_alpha_blocks",
)


def _v3_schedule_field_errors(
    chain: dict, label: str, field: str, expected: object
) -> list[str]:
    """Errors for one schedule field: missing, malformed, or mismatched."""
    if field not in chain:
        return [f"{label}:{field}_missing"]
    value = _canonical_block_list(chain[field])
    if value is None:
        return [f"{label}:{field}_not_block_list"]
    if value != expected:
        expected_text = expected if isinstance(expected, (list, tuple)) else type(expected).__qualname__
        return [f"{label}:{field}={value!r} expected={expected_text!r}"]
    return []


def _v3_schedule_errors(chain: dict, label: str) -> list[str]:
    try:
        hp_blocks, int4_blocks, channel_alpha_blocks, mode = _v3_expected_schedule(label)
    except ValueError as exc:
        return [f"{label}:{exc}"]
    expected: dict[str, object] = {
        "hp_blocks": hp_blocks,
        "int4_blocks": int4_blocks,
        "ternary_blocks": [],
        "channel_alpha_blocks": channel_alpha_blocks,
    }
    errors: list[str] = []
    for field in _V3_SCHEDULE_FIELDS:
        errors.extend(_v3_schedule_field_errors(chain, label, field, expected[field]))
    if "expert_mode" not in chain:
        errors.append(f"{label}:expert_mode_missing")
    elif chain.get("expert_mode") != mode:
        errors.append(
            f"{label}:expert_mode={chain.get('expert_mode')!r} expected={mode!r}"
        )
    return errors


def _value_set(mapping: object) -> set | None:
    """Values of a mapping as a set, or None if not a mapping / unhashable values."""
    if not isinstance(mapping, dict):
        return None
    try:
        return set(mapping.values())
    except TypeError:
        return None


def _version_set(versions: object) -> set | None:
    if not isinstance(versions, list):
        return None
    try:
        return set(versions)
    except TypeError:
        return None


def _canonical_container_versions(raw: object) -> list[int] | None:
    """Exact list of non-bool ints (no float 3.0, no set-equality tricks)."""
    if not isinstance(raw, list) or not raw:
        return None
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        out.append(item)
    return out


_STRUCTURAL_EXPERT_SUFFIXES = frozenset({"gate", "down", "up"})


def structural_expert_scale_map(block: int, source: str) -> dict[str, str]:
    """Three structural expert tensor names for pack/applied scale provenance."""
    return {
        f"block_{block:03d}.slot_00.moe_expert.gate": source,
        f"block_{block:03d}.slot_01.moe_expert.down": source,
        f"block_{block:03d}.slot_02.moe_expert.up": source,
    }


def _expert_tensor_keys_ok(keys: set[str], block: int) -> bool:
    """Full structural gate/up/down set for block (no aggregate fixture sentinel)."""
    if len(keys) != 3 or not all(isinstance(k, str) for k in keys):
        return False
    prefix = f"block_{block:03d}."
    suffixes: set[str] = set()
    for key in keys:
        if "moe_expert." not in key or not key.startswith(prefix):
            return False
        suffixes.add(key.rsplit(".", 1)[-1])
    return suffixes == _STRUCTURAL_EXPERT_SUFFIXES


def _v3_pack_row_shape(
    row: object, label: str, index: int
) -> tuple[int, set, dict, dict] | list[str]:
    """Return (block, versions, pack_map, scale_map) or a hard-error list."""
    row_tag = f"pack_provenance[{index}]"
    if not isinstance(row, dict):
        return [f"{label}:{row_tag}:not_a_mapping"]
    block = _canonical_block_id(row.get("block"))
    if block is None:
        return [f"{label}:{row_tag}:invalid_block_id"]
    versions = _canonical_container_versions(row.get("container_versions"))
    if versions is None:
        return [f"{label}:block_{block}:container_versions_not_list"]
    pack_map = row.get("pack_scale_sources")
    scale_map = row.get("scale_sources")
    if not isinstance(pack_map, dict):
        return [f"{label}:block_{block}:pack_scale_sources_not_mapping"]
    if not isinstance(scale_map, dict):
        return [f"{label}:block_{block}:scale_sources_not_mapping"]
    return block, versions, pack_map, scale_map


def _v3_scale_value_errors(
    label: str, block: int, pack_map: dict, scale_map: dict, expected: str
) -> list[str]:
    """Value-level pack/applied source checks after keys are known good."""
    try:
        pack_sources = set(pack_map.values())
        applied = set(scale_map.values())
    except TypeError:
        return [f"{label}:block_{block}:scale_sources_unhashable"]
    errors: list[str] = []
    if pack_sources != {"pack_v2"}:
        errors.append(f"{label}:block_{block}:pack_scale_source_not_pack_v2")
    if not all(isinstance(value, str) for value in applied):
        errors.append(f"{label}:block_{block}:applied_scale_sources_not_strings")
    elif applied != {expected}:
        errors.append(
            f"{label}:block_{block}:applied_scale_sources={sorted(applied)} "
            f"expected={expected}"
        )
    return errors


def _v3_pack_row_errors(row: object, label: str, hp_blocks: list[int], *, index: int) -> list[str]:
    """Pack-honest row checks for #80 (v3 container + pack_v2 + INT4/HP applied)."""
    shaped = _v3_pack_row_shape(row, label, index)
    if isinstance(shaped, list):
        return shaped
    block, versions, pack_map, scale_map = shaped
    errors: list[str] = []
    # Exact list [3] — not set equality (rejects [3.0] and [3, 3]).
    if versions != [3]:
        errors.append(f"{label}:block_{block}:container_not_v3")
    pack_keys = set(pack_map.keys())
    scale_keys = set(scale_map.keys())
    if not _expert_tensor_keys_ok(pack_keys, block) or not _expert_tensor_keys_ok(
        scale_keys, block
    ):
        return errors + [f"{label}:block_{block}:scale_source_keys_not_expert"]
    if pack_keys != scale_keys:
        return errors + [f"{label}:block_{block}:scale_source_key_mismatch"]
    expected = _v3_applied_source(block, hp_blocks, label)
    errors.extend(_v3_scale_value_errors(label, block, pack_map, scale_map, expected))
    return errors


def _v3_scale_source_errors(
    chain: dict, label: str, expected_blocks: list[int] | None = None
) -> list[str]:
    """Validate pack rows; `expected_blocks` defaults to the #72 ladder.

    The v4 path passes BASELINE_85's blocks. Both lists hold four blocks today,
    so defaulting is currently equivalent — but an independent #85 block change
    would otherwise produce spurious `missing_pack_provenance` and option 4.
    """
    try:
        hp_blocks, _, _, _ = _v3_expected_schedule(label)
    except ValueError as exc:
        return [f"{label}:{exc}"]
    blocks = list(BASELINE_72["blocks"]) if expected_blocks is None else expected_blocks
    packs = chain.get("pack_provenance")
    if not isinstance(packs, list) or len(packs) != len(blocks):
        return [f"{label}:missing_pack_provenance"]
    errors: list[str] = []
    for index, row in enumerate(packs):
        errors.extend(_v3_pack_row_errors(row, label, hp_blocks, index=index))
    return errors


def _finite_number(value: object) -> bool:
    """True for real int/float (not bool) that is finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _v3_chain_exit_error(chain: dict, label: str) -> str | None:
    """Require a real post-chain residual metric (no silent block-output fallback)."""
    end = chain.get("end_of_chain")
    if end is not None and not isinstance(end, dict):
        return f"{label}:end_of_chain_not_mapping"
    exit_m = _chain_exit_metrics(chain)
    if exit_m is None:
        return f"{label}:missing_chain_exit"
    val = _exit_metric_from_map(exit_m)
    if val is None:
        # Distinguish empty keys vs present-but-unparseable.
        if (
            exit_m.get("residual_drift_relative_norm") is None
            and exit_m.get("residual_in_drift_relative_norm") is None
        ):
            return f"{label}:chain_exit_missing_drift"
        return f"{label}:chain_exit_malformed"
    if val < 0.0:
        return f"{label}:chain_exit_out_of_domain"
    return None


def _v3_control_error(chain: dict) -> str | None:
    """FP16 control present, ≥0.99 cosine, finite, and in cosine domain."""
    error = _v2_control_error(chain)
    if error is not None:
        return error
    controls, _ = _v2_controls(chain)
    cos_hi = 1.0 + 1e-9
    for control in controls:
        if not isinstance(control, dict):
            return "fp16_control_malformed"
        cos = _safe_float(control.get("block_output_cosine"))
        if cos is None:
            return "fp16_control_non_finite"
        if cos < -1.0 or cos > cos_hi:
            return "fp16_control_out_of_domain"
    return None


def _v3_block_order_error(chain: dict, label: str) -> str | None:
    """Require per_block order [0,1,2,3] (not merely the same multiset)."""
    rows = chain.get("per_block")
    if not isinstance(rows, list) or not rows:
        return None
    blocks = [_canonical_block_id(row.get("block")) for row in rows if isinstance(row, dict)]
    expected = list(BASELINE_72["blocks"])
    if blocks != expected:
        return f"{label}:per_block_order={blocks} expected={expected}"
    return None


def _explicit_topk_raw(expert: dict) -> object:
    """Top-k set agreement without falling back to top-1 (locked top_k=2)."""
    if "router_topk_set_agreement" in expert:
        return expert["router_topk_set_agreement"]
    if "router_top2_set_agreement" in expert:
        return expert["router_top2_set_agreement"]
    return None


def _in_metric_domain(raw: object, lo: float, hi: float | None) -> bool:
    """True when raw is a real number inside [lo, hi] (hi=None → unbounded above)."""
    val = _safe_float(raw)
    if val is None or val < lo:
        return False
    return hi is None or val <= hi


def _v3_metric_domain_error(row: dict, label: str) -> str | None:
    """Reject non-finite or out-of-domain metrics that feed viable / ranking."""
    expert = row.get("expert_only")
    if not isinstance(expert, dict):
        return None
    residual = expert.get("residual_stream_in")
    if not isinstance(residual, dict):
        residual = {}
    topk = _explicit_topk_raw(expert)
    if topk is None:
        return f"{label}:block_{row.get('block')}:missing_top2_agreement"
    # Cosine upper bound allows tiny float noise above 1.0 (seen in-repo as 1+2e-16).
    cos_hi = 1.0 + 1e-9
    checks = (
        (expert.get("block_output_cosine"), -1.0, cos_hi),
        (residual.get("residual_in_drift_relative_norm"), 0.0, None),
        (expert.get("router_top1_agreement"), 0.0, 1.0),
        (topk, 0.0, 1.0),
        (expert.get("expert_load_js_bits"), 0.0, None),
        (expert.get("block_output_drift_relative_norm"), 0.0, None),
    )
    for raw, lo, hi in checks:
        if not _in_metric_domain(raw, lo, hi):
            return f"{label}:block_{row.get('block')}:metric_out_of_domain"
    return None


def _append_optional(errors: list[str], message: str | None) -> None:
    if message is not None:
        errors.append(message)


def _v3_finite_chain_errors(chain: dict, label: str) -> list[str]:
    for row in chain.get("per_block") or []:
        if isinstance(row, dict):
            message = _v3_metric_domain_error(row, label)
            if message is not None:
                return [message]
    return []


def _v3_chain_errors(chain: dict, expected_label: str) -> list[str]:
    label = chain.get("arm_label")
    if label != expected_label:
        return [f"arm_label={label!r} expected={expected_label!r}"]
    errors: list[str] = []
    per_block_errors = _v2_per_block_errors(chain, expected_label)
    errors.extend(per_block_errors)
    # Settings/pack probes subscript per_block rows — skip when structure is invalid.
    if per_block_errors:
        return errors
    _append_optional(errors, _v3_block_order_error(chain, expected_label))
    errors.extend(_v3_finite_chain_errors(chain, expected_label))
    control_error = _v3_control_error(chain)
    if control_error is not None:
        errors.append(f"{label}:{control_error}")
    mismatch = settings_mismatch_reason(chain)
    if mismatch is not None:
        errors.append(f"{label}:{mismatch}")
    errors.extend(_v3_schedule_errors(chain, expected_label))
    _append_optional(errors, _v3_chain_exit_error(chain, expected_label))
    errors.extend(_v3_scale_source_errors(chain, expected_label))
    return errors


def _v3_secondary_provenance_errors(
    payload: dict, label: str, expected_implementation: dict
) -> list[str]:
    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        return [f"{label}:secondary evidence missing provenance object"]
    errors: list[str] = []
    if provenance.get("evidence_role") != _V3_SECONDARY_EVIDENCE_ROLE:
        errors.append(f"{label}:secondary evidence role is not locked")
    if provenance.get("implementation") != expected_implementation:
        errors.append(f"{label}:secondary implementation differs from primary")
    return errors


def _v3_secondary_entry(
    payload: object,
    mapped: dict[str, dict],
    expected_implementation: dict,
) -> tuple[str | None, dict | None, list[str]]:
    """Return (label, payload, errors) for one secondary evidence item."""
    if not isinstance(payload, dict):
        return None, None, ["secondary evidence must be a JSON object"]
    errors: list[str] = []
    if "decision" in payload:
        errors.append("secondary evidence contains a decision")
    chain = payload.get("chain")
    if not isinstance(chain, dict):
        return None, None, errors + ["secondary evidence missing chain object"]
    label = chain.get("arm_label")
    if not isinstance(label, str):
        return None, None, errors + ["secondary arm_label must be a string"]
    if label in mapped:
        return None, None, errors + [f"duplicate secondary arm {label!r}"]
    if label not in _V3_SECONDARY_ARMS:
        return None, None, errors + [f"unexpected secondary arm {label!r}"]
    errors.extend(
        _v3_secondary_provenance_errors(payload, label, expected_implementation)
    )
    return label, payload, errors


def _v3_secondary_map(
    payloads: list[dict],
    errors: list[str],
    expected_implementation: dict,
) -> dict[str, dict]:
    mapped: dict[str, dict] = {}
    for payload in payloads:
        label, accepted, item_errors = _v3_secondary_entry(
            payload, mapped, expected_implementation
        )
        errors.extend(item_errors)
        if label is not None and accepted is not None:
            mapped[label] = accepted
    missing = sorted(_V3_SECONDARY_ARMS - set(mapped))
    if missing:
        errors.append(f"missing secondary arms {missing}")
    return mapped


def _v3_cited_summaries() -> dict[str, dict]:
    return {
        "cited_denser_76": {
            "arm_label": BASELINE_76_DENSER["arm_label"],
            "block_output_cosine": list(BASELINE_76_DENSER["block_output_cosine"]),
            "residual_in_drift": list(BASELINE_76_DENSER["residual_in_drift"]),
            "router_top1": list(BASELINE_76_DENSER["router_top1"]),
            "router_top2": list(BASELINE_76_DENSER["router_top2"]),
            "chain_exit_residual_drift": BASELINE_76_DENSER["chain_exit_residual_drift"],
            "compounding": "cited",
            "viable": False,
            "cited": True,
        },
        "cited_ceiling_76": {
            "arm_label": BASELINE_76_CEILING["arm_label"],
            "block_output_cosine": list(BASELINE_76_CEILING["block_output_cosine"]),
            "router_top1": list(BASELINE_76_CEILING["router_top1"]),
            "chain_exit_residual_drift": BASELINE_76_CEILING["chain_exit_residual_drift"],
            "compounding": "cited",
            "viable": True,
            "cited": True,
        },
    }


def assemble_remedy_v3_comparison(
    primary_chain: dict,
    secondary_payloads: list[dict],
    *,
    primary_provenance: dict,
    load_errors: list[str] | None = None,
) -> dict:
    """Validate #80 evidence and return a decision-ready comparison payload."""
    errors = list(load_errors or [])
    implementation = (primary_provenance or {}).get("implementation")
    if not isinstance(implementation, dict):
        errors.append("primary evidence missing implementation provenance")
        implementation = {}
    secondary = _v3_secondary_map(secondary_payloads, errors, implementation)
    errors.extend(_v3_chain_errors(primary_chain, V3_PRIMARY_ARM))
    for label, payload in secondary.items():
        errors.extend(_v3_chain_errors(payload["chain"], label))
    summaries = {V3_PRIMARY_ARM: _v2_chain_summary(primary_chain)}
    summaries.update(_v3_cited_summaries())
    summaries.update(
        {label: _v2_chain_summary(payload["chain"]) for label, payload in secondary.items()}
    )
    return {
        "primary_arm": V3_PRIMARY_ARM,
        "secondary_arms": secondary,
        "summaries": summaries,
        "validation_errors": errors,
        "baselines_cited": {
            "denser": BASELINE_76_DENSER,
            "ceiling": BASELINE_76_CEILING,
            "baseline_74": BASELINE_74,
            "baseline_72": BASELINE_72,
        },
        "primary_provenance": {"implementation": implementation},
    }


def _finite_series(series: object) -> bool:
    """True when series is a non-empty list of finite numbers (every element)."""
    if not isinstance(series, list) or not series:
        return False
    return all(_finite_number(value) for value in series)


def _v3_middle_complete(summary: dict) -> bool:
    """Complete middle-ground arm: finite viability inputs on every block."""
    if not isinstance(summary, dict) or "viable" not in summary:
        return False
    return (
        _finite_series(summary.get("router_top1"))
        and _finite_series(summary.get("router_top2"))
        and _finite_series(summary.get("block_output_cosine"))
        and _finite_number(summary.get("chain_exit_residual_drift"))
    )


def _v3_middle_labels(summaries: dict) -> list[str]:
    return [
        label
        for label, summary in summaries.items()
        if str(label).startswith("expert_int4")
        and not summary.get("cited")
        and _v3_middle_complete(summary)
    ]


def _v3_outcome(
    best: dict,
    *,
    any_improved: bool,
    ceiling_viable: bool,
) -> tuple[int, str]:
    if best.get("viable"):
        return (
            1,
            "Middle-ground INT4 experts restore multi-block viability for the measured chain.",
        )
    if any_improved and ceiling_viable:
        return (
            2,
            "INT4 middle-ground helps vs denser ternary, but full-HP experts or another "
            "correction remain required.",
        )
    if not any_improved:
        return (
            3,
            "INT4 middle-ground fails to beat denser ternary meaningfully — gap is not "
            "payload-width alone.",
        )
    return 4, "Inconclusive — measured outcomes do not satisfy a locked decision branch."


def _v3_decision_rationale(
    best_label: str,
    best: dict,
    *,
    any_improved: bool,
    ceiling_viable: bool,
) -> list[str]:
    top1 = best["router_top1"]
    cos = best["block_output_cosine"]
    return [
        f"best_middle_ground_arm={best_label}",
        f"best_b3_top1={float(top1[-1]):.6f}",
        f"best_b3_cos={float(cos[-1]):.6f}",
        f"best_chain_exit_drift={best.get('chain_exit_residual_drift')}",
        f"#76_denser_b3_top1={BASELINE_76_DENSER['router_top1'][-1]:.6f} (cited)",
        f"#76_denser_b3_cos={BASELINE_76_DENSER['block_output_cosine'][-1]:.6f} (cited)",
        f"#76_denser_exit_drift={BASELINE_76_DENSER['chain_exit_residual_drift']:.6f} (cited)",
        f"#76_ceiling_viable={ceiling_viable} (cited)",
        f"any_middle_ground_improved_vs_denser={any_improved}",
        f"codec=research_int4_side per-output-channel absmax qmax={INT4_QMAX}",
    ]


def decide_remedy_v3(comparison: dict) -> dict:
    """Pick exactly one #80 decision across INT4 middle-ground arms vs #76 bounds."""
    errors = list(comparison.get("validation_errors") or [])
    if errors:
        return _decision_payload(
            4,
            "Inconclusive — required multi-arm evidence is incomplete or incomparable.",
            errors,
            "unknown",
        )
    summaries = comparison["summaries"]
    middle_labels = _v3_middle_labels(summaries)
    if not middle_labels:
        return _decision_payload(
            4,
            "Inconclusive — no complete INT4 middle-ground arm summaries present.",
            ["no_int4_summaries"],
            "unknown",
        )
    best_label = max(middle_labels, key=lambda label: _v2_candidate_rank(summaries[label]))
    best = summaries[best_label]
    ceiling = summaries.get("cited_ceiling_76") or {"viable": True}
    any_improved = any(_v3_improved_vs_denser(summaries[label]) for label in middle_labels)
    ceiling_viable = bool(ceiling.get("viable", True))
    decision, text = _v3_outcome(
        best, any_improved=any_improved, ceiling_viable=ceiling_viable
    )
    rationale = _v3_decision_rationale(
        best_label, best, any_improved=any_improved, ceiling_viable=ceiling_viable
    )
    payload = _decision_payload(decision, text, rationale, best.get("compounding", "unknown"))
    payload["best_remedy_arm"] = best_label
    return payload


def _v4_stack_labels(summaries: dict) -> list[str]:
    """Return the two remedy candidates in the lower-complexity-first order."""
    return [
        label
        for label in V4_CANDIDATE_ARMS
        if label in summaries
        and not summaries[label].get("cited")
        and _v3_middle_complete(summaries[label])
    ]


def _v4_improved_vs_int4(summary: dict, int4_baseline: dict) -> bool:
    eps = V4_IMPROVEMENT_EPS
    top1_gain = float(summary["router_top1"][-1]) - float(int4_baseline["router_top1"][-1])
    cos_gain = float(summary["block_output_cosine"][-1]) - float(
        int4_baseline["block_output_cosine"][-1]
    )
    base_exit = int4_baseline.get("chain_exit_residual_drift")
    exit_drift = summary.get("chain_exit_residual_drift")
    drift_gain = (
        0.0
        if base_exit is None or exit_drift is None
        else float(base_exit) - float(exit_drift)
    )
    return top1_gain > eps or cos_gain > eps or drift_gain > eps


_V4_SECONDARY_ARMS = frozenset({V4_SECONDARY_ARM, V4_INT4_BASELINE_ARM})


def _v4_secondary_entry(
    payload: dict, expected_implementation: dict
) -> tuple[str | None, dict | None, list[str]]:
    """Accept #85 secondaries: denser stack P1 and/or re-measured absmax INT4."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return None, None, ["secondary evidence must be a JSON object"]
    chain = payload.get("chain")
    if not isinstance(chain, dict):
        return None, None, ["secondary payload missing chain object"]
    if "decision" in payload:
        return None, None, errors + ["secondary payload must not contain a decision field"]
    label = chain.get("arm_label")
    if not isinstance(label, str):
        return None, None, errors + ["secondary arm_label must be a string"]
    if label not in _V4_SECONDARY_ARMS:
        return None, None, errors + [f"secondary arm_label={label!r} not in #85 set"]
    errors.extend(
        _v3_secondary_provenance_errors(payload, label, expected_implementation)
    )
    return label, payload, errors


def _v4_secondary_map(
    secondary_payloads: list[dict],
    errors: list[str],
    expected_implementation: dict,
    arm_errors: dict[str, list[str]] | None = None,
) -> dict[str, dict]:
    mapped: dict[str, dict] = {}
    for payload in secondary_payloads:
        label, accepted, item_errors = _v4_secondary_entry(
            payload, expected_implementation
        )
        known_arm = label in (V4_SECONDARY_ARM, V4_INT4_BASELINE_ARM)
        if known_arm and arm_errors is not None:
            arm_errors[label].extend(item_errors)
        else:
            errors.extend(item_errors)
        if label is not None and accepted is not None:
            if label in mapped:
                duplicate = f"duplicate secondary arm {label!r}"
                if arm_errors is not None:
                    arm_errors[label].append(duplicate)
                else:
                    errors.append(duplicate)
            else:
                mapped[label] = accepted
    return mapped


def _v4_protocol_field_errors(chain: dict, label: str) -> list[str]:
    """Fail closed when chain settings differ from BASELINE_85."""
    errors: list[str] = []
    tokens = _safe_int(chain.get("tokens"))
    seed = _safe_int(chain.get("token_seed"))
    top_k = _safe_int(chain.get("top_k"))
    raw_blocks = chain.get("blocks")
    if not isinstance(raw_blocks, list):
        errors.append(f"{label}: blocks is not a list")
    else:
        blocks = list(raw_blocks)
        if blocks != list(BASELINE_85["blocks"]):
            errors.append(
                f"{label}: blocks={blocks} != locked {list(BASELINE_85['blocks'])}"
            )
    if tokens != int(BASELINE_85["tokens"]):
        errors.append(
            f"{label}: tokens={tokens} != locked {BASELINE_85['tokens']} "
            "(#85 Grok-1 max context sequence)"
        )
    if seed != int(BASELINE_85["token_seed"]):
        errors.append(f"{label}: token_seed={seed} != locked {BASELINE_85['token_seed']}")
    if top_k != int(BASELINE_85["top_k"]):
        errors.append(f"{label}: top_k={top_k} != locked {BASELINE_85['top_k']}")
    return errors


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _v4_pack_sha256_row_error(row: object, label: str, index: int) -> str | None:
    """Return an error string for a single pack_provenance row, or None.

    Both digests are required on every row. Making absence a per-row error is
    what stops the cross-arm identity checks from comparing a partial set: a row
    that omits a digest is dropped from the block map, so without this the
    comparison would silently skip that block and still decide 1-3.
    """
    if not isinstance(row, dict):
        return f"{label}:pack_provenance[{index}]:missing_pack_sha256"
    for field in ("pack_sha256", "npy_sha256"):
        value = row.get(field)
        if not isinstance(value, str):
            return f"{label}:pack_provenance[{index}]:missing_{field}"
        if not _SHA256_RE.fullmatch(value):
            return f"{label}:pack_provenance[{index}]:invalid_{field}"
    return None


def _v4_pack_sha256_errors(chain: dict, label: str) -> list[str]:
    """Require every pack_provenance row to declare the pack SHA-256 it was measured from."""
    packs = chain.get("pack_provenance")
    if not isinstance(packs, list):
        return [f"{label}:missing_pack_provenance"]
    errors: list[str] = []
    for index, row in enumerate(packs):
        err = _v4_pack_sha256_row_error(row, label, index)
        if err is not None:
            errors.append(err)
    errors.extend(_v4_pack_block_coverage_errors(packs, label))
    return errors


def _v4_pack_block_coverage_errors(packs: list, label: str) -> list[str]:
    """Each locked #85 block needs exactly one pack_provenance row.

    A row count alone is not coverage: four rows naming the same block satisfy
    the length check, collapse to one key in `_v4_pack_sha_by_block`, and leave
    every other block with no pack-identity comparison at all.
    """
    observed = [row.get("block") for row in packs if isinstance(row, dict)]
    expected = list(BASELINE_85["blocks"])
    errors: list[str] = []
    for block in expected:
        rows = observed.count(block)
        if rows != 1:
            errors.append(
                f"{label}:pack_provenance_rows_for_block_{block:03d}={rows} expected=1"
            )
    # Name a stray block directly. It cannot pass unnoticed today — the row
    # count is pinned to len(blocks), so an extra block displaces a required
    # one and is reported as that block missing — but "block 003 missing" is a
    # misleading way to describe a row for block 005.
    for block in sorted({b for b in observed if b not in expected}, key=repr):
        errors.append(f"{label}:pack_provenance_unexpected_block={block!r}")
    return errors


def _v4_pack_sha_by_block(packs: object) -> dict[int, str]:
    """Extract a block -> pack_sha256 map from a pack_provenance list."""
    sha_by_block: dict[int, str] = {}
    if not isinstance(packs, list):
        return sha_by_block
    for row in packs:
        if (
            isinstance(row, dict)
            and isinstance(row.get("block"), int)
            and isinstance(row.get("pack_sha256"), str)
        ):
            sha_by_block[row["block"]] = row["pack_sha256"]
    return sha_by_block


def _v4_payload_identity_row_error(
    row: object, label: str, primary_sha: dict[int, str]
) -> str | None:
    """Return a pack-identity mismatch for one row, or None."""
    if not isinstance(row, dict):
        return None
    block = row.get("block")
    sha = row.get("pack_sha256")
    if not isinstance(block, int) or not isinstance(sha, str):
        return None
    if primary_sha.get(block) != sha:
        return f"{label}:pack_sha256_mismatch:block_{block:03d}"
    return None


def _v4_payload_identity_errors(
    label: str, payload: dict, primary_sha: dict[int, str]
) -> list[str]:
    """Compare one secondary payload's pack provenance against the primary."""
    chain = payload.get("chain")
    if not isinstance(chain, dict):
        return []
    packs = chain.get("pack_provenance")
    if not isinstance(packs, list):
        return [f"{label}:missing_pack_provenance_for_identity"]
    errors: list[str] = []
    for row in packs:
        err = _v4_payload_identity_row_error(row, label, primary_sha)
        if err is not None:
            errors.append(err)
    return errors


def _v4_npy_sha_by_block(packs: object) -> dict[int, str]:
    """Extract a block -> npy_sha256 map, keeping only well-formed digests.

    Format is enforced here as well as per row so a malformed value can never
    be compared verbatim — two arms carrying the same invalid string must not
    read as sharing FP32 inputs.
    """
    sha_by_block: dict[int, str] = {}
    if not isinstance(packs, list):
        return sha_by_block
    for row in packs:
        if not isinstance(row, dict) or not isinstance(row.get("block"), int):
            continue
        sha = row.get("npy_sha256")
        if isinstance(sha, str) and _SHA256_RE.fullmatch(sha):
            sha_by_block[row["block"]] = sha
    return sha_by_block


def _v4_npy_identity_errors(primary: dict, secondary: dict[str, dict]) -> list[str]:
    """All #85 arms must be measured from the same FP32 inputs (per block).

    The pack SHA-256 covers the GOZ1 container only. INT4 codes, the reference
    trajectory and every non-expert weight come from ``NpyWeights``, so arms
    sharing a pack can still be measured against different checkpoints and be
    ranked as same-budget evidence.

    A missing or malformed ``npy_sha256`` is not reported here: it is already a
    per-row error from ``_v4_pack_sha256_row_error``, so raising it again would
    be redundant and would misname the defect when the real problem is an
    absent ``pack_provenance``.
    """
    primary_npy = _v4_npy_sha_by_block(primary.get("pack_provenance"))
    if not primary_npy:
        return []
    errors: list[str] = []
    for label, payload in secondary.items():
        chain = payload.get("chain")
        if not isinstance(chain, dict):
            continue
        for block, sha in sorted(_v4_npy_sha_by_block(chain.get("pack_provenance")).items()):
            if primary_npy.get(block) != sha:
                errors.append(f"{label}:npy_sha256_mismatch:block_{block:03d}")
    return errors


def _v4_pack_identity_errors(primary: dict, secondary: dict[str, dict]) -> list[str]:
    """All #85 arms must be measured from the same GOZ1 pack (per block)."""
    primary_sha = _v4_pack_sha_by_block(primary.get("pack_provenance"))
    if not primary_sha:
        return []
    errors: list[str] = []
    for label, payload in secondary.items():
        errors.extend(_v4_payload_identity_errors(label, payload, primary_sha))
    return errors


def _v4_chain_errors(chain: dict, expected_label: str) -> list[str]:
    """Comprehensive validation for v4 chains (protocol + structure + controls)."""
    label = chain.get("arm_label")
    if label != expected_label:
        return [f"arm_label={label!r} expected={expected_label!r}"]
    errors: list[str] = []
    # Protocol field validation (tokens, seed, top_k, blocks)
    errors.extend(_v4_protocol_field_errors(chain, expected_label))
    # Per-block structure validation
    per_block_errors = _v2_per_block_errors(chain, expected_label)
    errors.extend(per_block_errors)
    # Settings/pack probes subscript per_block rows — skip when structure is invalid.
    if per_block_errors:
        return errors
    # Block ordering
    _append_optional(errors, _v3_block_order_error(chain, expected_label))
    # Finite metrics
    errors.extend(_v3_finite_chain_errors(chain, expected_label))
    # FP16 control validation
    control_error = _v3_control_error(chain)
    if control_error is not None:
        errors.append(f"{label}:{control_error}")
    # Schedule validation is independent of pack provenance; scale-source
    # and pack-identity validation require the measured pack provenance.
    errors.extend(_v3_schedule_errors(chain, expected_label))
    _append_optional(errors, _v3_chain_exit_error(chain, expected_label))
    errors.extend(
        _v3_scale_source_errors(chain, expected_label, list(BASELINE_85["blocks"]))
    )
    errors.extend(_v4_pack_sha256_errors(chain, expected_label))
    return errors


def _dedupe_strings(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values))


def _v4_assign_identity_errors(
    errors: list[str], arm_errors: dict[str, list[str]], global_errors: list[str]
) -> None:
    """Attribute cross-arm failures to the named secondary when possible."""
    for error in errors:
        matched = False
        for label in (V4_INT4_BASELINE_ARM, V4_SECONDARY_ARM):
            if error.startswith(f"{label}:"):
                arm_errors[label].append(error)
                matched = True
                break
        if not matched:
            global_errors.append(error)


def _v4_evidence_completeness(
    present: set[str],
    arm_errors: dict[str, list[str]],
    global_errors: list[str],
) -> dict[str, object]:
    """Return the explicit pre-ranking state for all three mandatory arms."""
    missing = [label for label in V4_REQUIRED_ARMS if label not in present]
    invalid = [
        label
        for label in V4_REQUIRED_ARMS
        if label in present and bool(arm_errors.get(label))
    ]
    completed = [
        label
        for label in V4_REQUIRED_ARMS
        if label in present and label not in invalid
    ]
    normalized = {
        label: _dedupe_strings(arm_errors.get(label, [])) for label in V4_REQUIRED_ARMS
    }
    global_unique = _dedupe_strings(global_errors)
    complete = not missing and not invalid and not global_unique
    return {
        "protocol_complete": complete,
        "required_arms": list(V4_REQUIRED_ARMS),
        "candidate_arms": list(V4_CANDIDATE_ARMS),
        "completed": completed,
        "missing": missing,
        "invalid": invalid,
        "completed_arms": completed,
        "missing_arms": missing,
        "invalid_arms": invalid,
        "errors_by_arm": normalized,
        "global_errors": global_unique,
        "arm_status": {
            label: {
                "present": label in present,
                "complete": label in completed,
                "errors": normalized[label],
            }
            for label in V4_REQUIRED_ARMS
        },
    }


def _v4_validation_errors(completeness: dict[str, object]) -> list[str]:
    errors = list(completeness.get("global_errors") or [])
    by_arm = completeness.get("errors_by_arm")
    if isinstance(by_arm, dict):
        for label in V4_REQUIRED_ARMS:
            errors.extend(by_arm.get(label) or [])
    errors.extend(
        f"missing_required_arm:{label}" for label in completeness.get("missing_arms") or []
    )
    return _dedupe_strings(errors)


def _v4_baseline_delta(candidate: dict, baseline: dict) -> dict[str, float]:
    return {
        "b3_top1_gain": float(candidate["router_top1"][-1])
        - float(baseline["router_top1"][-1]),
        "b3_cos_gain": float(candidate["block_output_cosine"][-1])
        - float(baseline["block_output_cosine"][-1]),
        "chain_exit_drift_reduction": float(baseline["chain_exit_residual_drift"])
        - float(candidate["chain_exit_residual_drift"]),
    }


def _v4_ranking_contract(summaries: dict) -> dict[str, object]:
    """Rank P0/P1 only, preferring lower-complexity P0 on an exact tie."""
    candidates = _v4_stack_labels(summaries)
    baseline = summaries[V4_INT4_BASELINE_ARM]
    ordered = sorted(
        candidates,
        key=lambda label: (
            _v2_candidate_rank(summaries[label]),
            label == V4_PRIMARY_ARM,
        ),
        reverse=True,
    )
    winner = ordered[0]
    exact_tie = (
        len(ordered) == 2
        and _v2_candidate_rank(summaries[ordered[0]])
        == _v2_candidate_rank(summaries[ordered[1]])
    )
    tie_break = (
        f"exact metric-rank tie; preferred P0 {V4_PRIMARY_ARM} as the "
        "lower-complexity remedy"
        if exact_tie
        else "not needed; winner has the highest viability/top-1/cosine/exit-drift rank"
    )
    return {
        "ordered_candidates": ordered,
        "baseline_comparator": V4_INT4_BASELINE_ARM,
        "baseline_deltas": {
            label: _v4_baseline_delta(summaries[label], baseline) for label in ordered
        },
        "winner": winner,
        "tie_break_reason": tie_break,
    }


def assemble_remedy_v4_comparison(
    primary_chain: dict | None,
    secondary_payloads: list[dict],
    *,
    primary_provenance: dict | None = None,
    load_errors: list[str] | None = None,
) -> dict:
    """Assemble #85 stacked INT4+LS-α evidence at Grok-1 max context (8192)."""
    global_errors = list(load_errors or [])
    arm_errors = {label: [] for label in V4_REQUIRED_ARMS}
    implementation = (primary_provenance or {}).get("implementation")
    if not isinstance(implementation, dict):
        error = "primary evidence missing implementation provenance"
        arm_errors[V4_PRIMARY_ARM].append(error)
        implementation = {}
    secondary = _v4_secondary_map(
        secondary_payloads, global_errors, implementation, arm_errors
    )
    primary_present = isinstance(primary_chain, dict) and bool(primary_chain)
    primary = primary_chain if primary_present else {}
    present = set(secondary)
    if primary_present:
        present.add(V4_PRIMARY_ARM)
        arm_errors[V4_PRIMARY_ARM].extend(_v4_chain_errors(primary, V4_PRIMARY_ARM))
    for label, payload in secondary.items():
        arm_errors[label].extend(_v4_chain_errors(payload["chain"], label))
    if primary_present:
        _v4_assign_identity_errors(
            _v4_pack_identity_errors(primary, secondary), arm_errors, global_errors
        )
        _v4_assign_identity_errors(
            _v4_npy_identity_errors(primary, secondary), arm_errors, global_errors
        )
    completeness = _v4_evidence_completeness(present, arm_errors, global_errors)
    summaries = (
        {V4_PRIMARY_ARM: _v2_chain_summary(primary)} if primary_present else {}
    )
    summaries.update(
        {label: _v2_chain_summary(payload["chain"]) for label, payload in secondary.items()}
    )
    comparison = {
        "primary_arm": V4_PRIMARY_ARM,
        "secondary_arms": secondary,
        "summaries": summaries,
        "validation": completeness,
        "protocol_complete": bool(completeness["protocol_complete"]),
        "completed_arms": list(completeness["completed_arms"]),
        "missing_arms": list(completeness["missing_arms"]),
        "invalid_arms": list(completeness["invalid_arms"]),
        "validation_errors": _v4_validation_errors(completeness),
        "baselines_cited": {
            "historical_80_int4_all": {
                "note": "2048-token #80 P0 all-INT4 historical only — not same-budget",
                "b3_top1": 0.850586,
                "tokens": 2048,
            },
            "protocol": BASELINE_85,
        },
        "primary_provenance": {"implementation": implementation},
    }
    if comparison["protocol_complete"]:
        ranking = _v4_ranking_contract(summaries)
        comparison["ranking"] = ranking
        comparison["best_remedy_arm"] = ranking["winner"]
    return comparison


def _v4_int4_baseline_context(
    summaries: dict, best: dict
) -> tuple[bool, str, dict | None]:
    """Return (selected_improved, base_note, early_option4_or_None)."""
    int4_base = summaries.get(V4_INT4_BASELINE_ARM)
    if int4_base is not None and _v3_middle_complete(int4_base):
        selected_improved = _v4_improved_vs_int4(best, int4_base)
        base_top1 = float(int4_base["router_top1"][-1])
        return selected_improved, f"remeasured_int4_b3_top1={base_top1:.6f}", None
    base_note = "remeasured_int4_baseline=missing"
    if best.get("viable"):
        return False, base_note, None
    early = _decision_payload(
        4,
        "Inconclusive — stacked arm not viable and no same-budget INT4 baseline "
        "to rank improvement (pass --comparison-metrics with expert_int4 at 8192).",
        [base_note, "missing_same_budget_int4_baseline"],
        best.get("compounding", "unknown"),
    )
    return False, base_note, early


def _v4_outcome(best: dict, *, selected_improved: bool) -> tuple[int, str]:
    if best.get("viable"):
        return (
            1,
            "Stacked / denser INT4 remedy restores multi-block viability at Grok-1 max context.",
        )
    if selected_improved:
        return (
            2,
            (
                "Selected stacked / denser INT4 remedy helps vs re-measured INT4 baseline, "
                "but still compounds / misses the ~0.95 viability band."
            ),
        )
    return (
        3,
        (
            "Selected stacked / denser INT4 remedy fails to beat re-measured INT4 alone — "
            "the canonical winner does not close the gap."
        ),
    )


def _v4_decision_rationale(
    best_label: str, best: dict, *, base_note: str, selected_improved: bool
) -> list[str]:
    return [
        f"best_stack_arm={best_label}",
        f"best_b3_top1={float(best['router_top1'][-1]):.6f}",
        f"best_b3_cos={float(best['block_output_cosine'][-1]):.6f}",
        f"best_chain_exit_drift={best.get('chain_exit_residual_drift')}",
        base_note,
        f"selected_stack_improved_vs_remeasured_int4={selected_improved}",
        f"tokens={BASELINE_85['tokens']}",
        "codec=research_int4_channel_alpha_side INT4 codes × LS channel-α",
        "#80_historical_b3_top1=0.850586@2048 P0 all-INT4 (cite only; not same-budget)",
    ]


def decide_remedy_v4(comparison: dict) -> dict:
    """Pick one #85 decision only after baseline, P1, and P0 all validate."""
    errors = list(comparison.get("validation_errors") or [])
    if not bool(comparison.get("protocol_complete")) or errors:
        completeness = comparison.get("validation") or {}
        rationale = errors or ["protocol_complete=false"]
        rationale.extend(
            f"missing_required_arm:{label}"
            for label in completeness.get("missing_arms", comparison.get("missing_arms", []))
        )
        rationale.extend(
            f"invalid_required_arm:{label}"
            for label in completeness.get("invalid_arms", comparison.get("invalid_arms", []))
        )
        payload = _decision_payload(
            4,
            "Inconclusive — required multi-arm evidence is incomplete or incomparable.",
            _dedupe_strings(rationale),
            "unknown",
        )
        payload["protocol_complete"] = False
        payload["completed_arms"] = list(comparison.get("completed_arms") or [])
        payload["missing_arms"] = list(comparison.get("missing_arms") or [])
        payload["invalid_arms"] = list(comparison.get("invalid_arms") or [])
        return payload
    summaries = comparison["summaries"]
    ranking = comparison.get("ranking")
    if not isinstance(ranking, dict):
        return _decision_payload(
            4,
            "Inconclusive — complete evidence has no canonical P0/P1 ranking.",
            ["missing_v4_ranking_contract"],
            "unknown",
        )
    stack_labels = list(ranking.get("ordered_candidates") or [])
    best_label = ranking.get("winner")
    if best_label not in V4_CANDIDATE_ARMS or set(stack_labels) != set(V4_CANDIDATE_ARMS):
        return _decision_payload(
            4,
            "Inconclusive — canonical ranking does not contain exactly P0 and P1.",
            ["invalid_v4_ranking_contract"],
            "unknown",
        )
    best = summaries[best_label]
    selected_improved, base_note, early = _v4_int4_baseline_context(summaries, best)
    if early is not None:
        return early
    decision, text = _v4_outcome(best, selected_improved=selected_improved)
    rationale = _v4_decision_rationale(
        best_label,
        best,
        base_note=base_note,
        selected_improved=selected_improved,
    )
    payload = _decision_payload(decision, text, rationale, best.get("compounding", "unknown"))
    payload["best_remedy_arm"] = best_label
    payload["protocol_complete"] = True
    payload["ordered_candidates"] = stack_labels
    payload["baseline_deltas"] = dict(ranking.get("baseline_deltas") or {})
    payload["tie_break_reason"] = ranking.get("tie_break_reason")
    return payload


def decide_remedy_v2(comparison: dict) -> dict:
    """Pick exactly one #75 decision across denser, stacked, and ceiling arms."""
    errors = list(comparison.get("validation_errors") or [])
    if errors:
        return _decision_payload(
            4,
            "Inconclusive — required multi-arm evidence is incomplete or incomparable.",
            errors,
            "unknown",
        )
    summaries = comparison["summaries"]
    best_label, best = _v2_best_candidate(summaries)
    ceiling = summaries[V2_CEILING_ARM]
    any_improved = any(
        _v2_improved_vs_74(summaries[label])
        for label in (V2_PRIMARY_ARM, V2_STACKED_ARM)
    )
    ceiling_viable = bool(ceiling["viable"])
    rationale = _v2_decision_rationale(
        best_label, best, ceiling, any_improved, ceiling_viable
    )
    decision, text = _v2_outcome(
        best,
        any_improved=any_improved,
        ceiling_viable=ceiling_viable,
    )
    result = _decision_payload(decision, text, rationale, best["compounding"])
    result["best_remedy_arm"] = best_label
    return result


def _remedy_header_lines(prov: dict, dec: int, decision_text: str) -> list[str]:
    return [
        "# Expert higher-precision remedies for multi-block residual fidelity",
        "",
        f"**Agent:** {prov.get('agent', REMEDY_AGENT_LINE)}",
        "**Predecessor:** PR [#72](https://github.com/rmems/ai-ozempic/pull/72) / "
        "#68 option 3 · **Baseline (#64):** PR #64 / #61",
        f"**Implementation commit:** `{_fmt_commit(prov.get('implementation'))}`",
        "",
        "## Decision",
        "",
        f"**Option {dec} — {decision_text}**",
        "",
        "Rationale:",
        "",
    ]


def _remedy_baseline_section(*, mismatch: str | None) -> list[str]:
    b = BASELINE_72
    if mismatch is None:
        title = "## #72 baseline (cited — comparable settings + packs)"
        footer = "Re-run only if packs or harness invalidate comparison; this report cites."
    elif mismatch == "pack_identity_not_comparable_to_72":
        title = "## #72 baseline (reference only — pack identity not comparable)"
        footer = (
            "Schedule (blocks/tokens/seed/top_k) matches #72, but pack SHA-256 "
            "differs; option 1–3 vs that baseline are disabled (decision option 4)."
        )
    else:
        title = "## #72 baseline (reference only — schedule not comparable)"
        footer = (
            "This run's blocks/tokens/seed/top_k differ from the cited #72 decision run; "
            "option 1–3 vs that baseline are disabled (decision option 4)."
        )
    return [
        title,
        "",
        f"Source: `{b['source']}`.",
        f"Tokens={b['tokens']}, seed={b['token_seed']}, blocks={b['blocks']}.",
        f"Chain-exit residual drift **{b['chain_exit_residual_drift']:.6f}**; "
        f"b3 top-1 **{b['router_top1'][-1]:.6f}**; "
        f"b3 block_out cos **{b['block_output_cosine'][-1]:.6f}**.",
        "Decision option **3** (single-scale ternary not multi-block viable).",
        footer,
        "",
    ]


def remedy_metrics_note(chain: dict) -> str:
    """Human metrics_note reflecting schedule vs pack mismatch precisely."""
    tokens = _safe_int(chain.get("tokens"))
    arm = str(chain.get("arm_label") or "")
    # #85 arms are locked to BASELINE_85 (8192). Do not stamp those runs as
    # incomparable to the historical #72 2048 ladder — that is expected.
    if arm in _V4_ARM_LABELS and tokens == int(BASELINE_85["tokens"]):
        return (
            "#85 protocol (Grok-1 max context tokens=8192). "
            "#72/#80 2048-token figures are historical cites only; "
            "not same-budget and not a validation failure."
        )
    reason = settings_mismatch_reason(chain)
    if reason is None:
        return (
            "#72 single-scale ternary baseline cited from "
            "reports/grok-1-expert-only-multiblock/ "
            "(matching seed/tokens/blocks/top_k; pack SHA when recorded)."
        )
    if reason == "pack_identity_not_comparable_to_72":
        return (
            "Schedule settings match #72, but pack SHA-256 differs from the "
            "cited decision packs; not comparable for option 1–3."
        )
    return (
        "Chain settings differ from cited #72 baseline "
        "(blocks/tokens/seed/top_k); not comparable."
    )


def _remedy_method_lines(chain: dict, top_k: int) -> list[str]:
    lines = [
        "## Method",
        "",
        f"- Arm: `{chain.get('expert_mode', 'unknown')}` / label `{chain.get('arm_label', '')}`.",
    ]
    if chain.get("hp_schedule_prose"):
        lines.append(f"- {chain['hp_schedule_prose']}")
    lines += [
        "- Sequential chain with paired residual trajectories.",
        "- Attention / routers / norms never ternarized.",
        f"- Tokens: {chain['tokens']}, seed {chain['token_seed']}, top_k={top_k}.",
        "",
        "## Per-block metrics (remedy arm vs FP reference)",
        "",
    ]
    return lines


def write_remedy_results_md(path: Path, payload: dict) -> None:
    """#73 human report: Grok Build citation, #72 cite, arm C schedule prose."""
    d = payload["decision"]
    chain = payload["chain"]
    rows = chain["per_block"]
    top_k = int(chain.get("top_k") or 2)
    prov = payload.get("provenance") or {}
    mismatch = settings_mismatch_reason(chain)
    note = prov.get("metrics_note") or remedy_metrics_note(chain)
    lines = _remedy_header_lines(prov, int(d["decision"]), d["decision_text"])
    lines += [f"- `{r}`" for r in d.get("rationale", [])]
    lines += ["", f"**Metrics note:** {note}", ""]
    lines += ["", "### Why not the other options", "", _remedy_why_not(int(d["decision"])), ""]
    lines += _remedy_baseline_section(mismatch=mismatch)
    lines += _remedy_method_lines(chain, top_k)
    lines += _metrics_table(rows, top_k)
    lines += _fp16_table(rows, top_k)
    metrics_name = prov.get("metrics_filename") or "metrics.json"
    lines += [
        "",
        "## Provenance",
        "",
        f"See `{metrics_name}` for pack SHA-256, scales, τ, and applied `scale_sources`.",
        "Chain exit under `chain.end_of_chain.expert_only_chain_exit`.",
        "Arm A applied scales use `research_per_channel_side` (pack row may still be `pack_v2`).",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


def _v2_baseline_lines(number: int, baseline: dict) -> list[str]:
    return [
        f"## #{number} baseline (cited — bit-comparable settings and packs)",
        "",
        f"Source: `{baseline['source']}` (not re-run).",
        (
            f"Tokens={baseline['tokens']}, seed={baseline['token_seed']}, "
            f"blocks={baseline['blocks']}, top_k={baseline['top_k']}."
        ),
        (
            f"Chain-exit residual drift **{baseline['chain_exit_residual_drift']:.6f}**; "
            f"b3 top-1 **{baseline['router_top1'][-1]:.6f}**; "
            f"b3 block_out cos **{baseline['block_output_cosine'][-1]:.6f}**."
        ),
        f"Prior decision: **{baseline['decision']}**.",
        "",
    ]


def _v2_table_value(value: float, best: float) -> str:
    rendered = f"{value:.6f}"
    return f"**{rendered}**" if abs(value - best) <= 1e-12 else rendered


def _v2_comparison_table(comparison: dict) -> list[str]:
    summaries = comparison["summaries"]
    columns = [
        ("#72 ternary", BASELINE_72),
        ("#74 N=2", BASELINE_74),
        ("C denser", summaries[V2_PRIMARY_ARM]),
        ("N=2+C+A", summaries[V2_STACKED_ARM]),
        ("HP ceiling", summaries[V2_CEILING_ARM]),
    ]
    rows = [
        ("b3 top-1", "router_top1", True),
        ("b3 top-2", "router_top2", True),
        ("b3 block_out cos", "block_output_cosine", True),
        ("chain-exit drift", "chain_exit_residual_drift", False),
    ]
    lines = [
        "| Signal | " + " | ".join(name for name, _ in columns) + " |",
        "|---|" + "|".join("---:" for _ in columns) + "|",
    ]
    for label, key, higher_is_better in rows:
        values = []
        for _, source in columns:
            value = source[key]
            if isinstance(value, list):
                value = value[-1]
            values.append(float(value))
        if higher_is_better:
            best = max(values)
        else:
            best = min(values)
        lines.append(
            f"| {label} | "
            + " | ".join(_v2_table_value(value, best) for value in values)
            + " |"
        )
    return lines


def _v2_why_not(decision: int) -> str:
    reasons = {
        1: {
            1: "selected — a mostly-ternary remedy reaches every locked viability band.",
            2: "not chosen — the measured policy is already viable; further correction is not required.",
            3: "not chosen — a viable mostly-ternary arm contradicts the failure outcome.",
            4: "not chosen — the complete evidence resolves directly to viability.",
        },
        2: {
            1: "not chosen — neither mostly-ternary candidate met every locked viability band.",
            2: "selected — clear improvement and a viable HP ceiling both hold, but policy misses viability.",
            3: "not chosen — clear improvement plus a viable ceiling contradict total failure.",
            4: "not chosen — complete, comparable evidence satisfies the locked Option-2 pair.",
        },
        3: {
            1: "not chosen — no mostly-ternary candidate met every locked viability band.",
            2: "not chosen — improvement and a viable HP ceiling did not both hold.",
            3: "selected — remedies do not improve #74 and even the expert HP ceiling fails.",
            4: "not chosen — complete evidence resolves to the locked failure branch.",
        },
        4: {
            1: "not chosen — viability is not established by the available evidence.",
            2: "not chosen — the locked improvement-plus-ceiling pair is not established.",
            3: "not chosen — the locked joint-failure condition is not established.",
            4: "selected — evidence is incomplete/incomparable or outcomes miss every locked branch.",
        },
    }
    return "\n".join(
        f"- **Option {number}:** {reasons[decision][number]}"
        for number in (1, 2, 3, 4)
    )


def _v2_appendix_lines(label: str, payload: dict) -> list[str]:
    chain = payload["chain"]
    top_k = int(chain.get("top_k") or 2)
    lines = [
        f"### `{label}`",
        "",
        chain.get("hp_schedule_prose") or "No periodic schedule.",
        "",
    ]
    lines += _metrics_table(chain["per_block"], top_k)
    lines += _fp16_table(chain["per_block"], top_k, f"#### FP16 control — `{label}`")
    lines.append("")
    return lines


def _v2_report_header(payload: dict) -> list[str]:
    decision = payload["decision"]
    prov = payload.get("provenance") or {}
    dec = int(decision["decision"])
    return [
        "# Stacked and denser expert remedies for multi-block fidelity",
        "",
        f"**Agent:** {prov.get('agent', REMEDY_V2_AGENT_LINE)}",
        f"**Issue:** {prov.get('issue', 'GH #75 / Linear RM-462')}",
        "**Predecessor:** PR #74 / #73 / RM-362 (decision 2)",
        f"**Implementation commit:** `{_fmt_commit(prov.get('implementation'))}`",
        "",
        "## Decision",
        "",
        f"**Option {dec} — {decision['decision_text']}**",
        "",
        f"**Best mostly-ternary remedy:** `{decision.get('best_remedy_arm', 'unresolved')}`",
        "",
        "Rationale:",
        "",
        *[f"- `{item}`" for item in decision.get("rationale", [])],
        "",
        "### Why not the other options",
        "",
        _v2_why_not(dec),
        "",
    ]


def _v2_comparison_lines(comparison: dict) -> list[str]:
    lines = ["## Multi-arm comparison", ""]
    if comparison.get("validation_errors"):
        lines += [
            "Comparison validation failed:",
            "",
            *[f"- `{error}`" for error in comparison["validation_errors"]],
            "",
        ]
    else:
        lines += _v2_comparison_table(comparison)
        lines.append("")
    return lines


def _v2_primary_lines(chain: dict) -> list[str]:
    top_k = int(chain.get("top_k") or 2)
    lines = _remedy_method_lines(chain, top_k)
    lines += _metrics_table(chain["per_block"], top_k)
    lines += _fp16_table(chain["per_block"], top_k)
    return lines


def _v2_secondary_lines(comparison: dict) -> list[str]:
    lines = ["", "## Secondary-arm appendices", ""]
    secondary_arms = comparison.get("secondary_arms", {})
    for label in (V2_STACKED_ARM, V2_CEILING_ARM):
        if label in secondary_arms:
            lines += _v2_appendix_lines(label, secondary_arms[label])
    return lines


def _v2_provenance_lines() -> list[str]:
    return [
        "## Provenance",
        "",
        (
            "See `metrics.json` for the canonical decision, embedded secondary evidence, "
            "pack SHA-256, thresholds, schedules, and applied scale-source tags."
        ),
        "Secondary `metrics.json` files are evidence-only and intentionally contain no decision.",
        "The HP ceiling is an expert-tier bound, not a product recommendation.",
    ]


def write_remedy_v2_results_md(path: Path, payload: dict) -> None:
    """Write #75's sole decision plus all three measured-arm comparisons."""
    chain = payload["chain"]
    comparison = payload["comparison"]
    lines = _v2_report_header(payload)
    lines += _v2_baseline_lines(72, BASELINE_72)
    lines += _v2_baseline_lines(74, BASELINE_74)
    lines += _v2_comparison_lines(comparison)
    lines += _v2_primary_lines(chain)
    lines += _v2_secondary_lines(comparison)
    lines += _v2_provenance_lines()
    path.write_text("\n".join(lines).rstrip() + "\n")
