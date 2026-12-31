#!/usr/bin/env python3
"""Multi-block residual fidelity for #68/#73 and #85 / RM-608."""
from __future__ import annotations

import argparse
import os
import platform
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from json_canonical import canonical_json  # noqa: E402

from grok1_block0_experiment import (  # noqa: E402
    EXIT_UNRESOLVED,
    compare,
    embedding_rows,
    forward_block,
    token_ids,
)
from grok1_block_forward import (  # noqa: E402
    MODEL_SIZE,
    NUM_SELECTED_EXPERTS,
    ForwardError,
    UnresolvedArchitectureError,
)
from grok1_block_weights import implementation_commit, sha256_file  # noqa: E402
from grok1_multiblock_evidence import read_evidence_json  # noqa: E402
from grok1_multiblock_lib import (  # noqa: E402
    AGENT_LINE,
    BASELINE_64,
    BASELINE_72,
    BASELINE_74,
    BASELINE_76_CEILING,
    BASELINE_76_DENSER,
    BASELINE_85,
    REMEDY_AGENT_LINE,
    REMEDY_V2_AGENT_LINE,
    REMEDY_V3_AGENT_LINE,
    REMEDY_V4_AGENT_LINE,
    LegacyOracleError,
    assemble_remedy_v2_comparison,
    assemble_remedy_v3_comparison,
    assemble_remedy_v4_comparison,
    decide,
    decide_remedy,
    decide_remedy_v2,
    decide_remedy_v3,
    decide_remedy_v4,
    load_block_sources,
    npy_dir_fingerprint,
    pack_provenance_row,
    parse_blocks,
    parse_hp_blocks,
    periodic_hp_blocks,
    require_pack_only_scales,
    residual_stream_metrics,
    resolve_path,
    remedy_metrics_note,
    write_remedy_results_md,
    write_remedy_v2_results_md,
    write_results_md,
)
from grok1_multiblock_lib import _fp16_gate, _safe_int  # noqa: E402
from route_preservation_io import MetricsError  # noqa: E402

__all__ = [
    "ChainPaths",
    "_arm_meta",
    "_resolve_hp_blocks",
    "_validate_embedding_shard",
    "_validate_v2_cli",
    "decide",
    "decide_remedy",
    "decide_remedy_v2",
    "parse_blocks",
    "parse_hp_blocks",
    "periodic_hp_blocks",
    "require_pack_only_scales",
    "residual_stream_metrics",
    "run_chain",
    "write_results_md",
    "write_remedy_results_md",
    "write_remedy_v2_results_md",
    "main",
]

_ARM_TO_MODE = {
    "ternary_baseline": "ternary",
    "periodic_hp": "periodic_hp",
    "channel_alpha": "channel_alpha",
    "stacked_hp_channel_alpha": "periodic_hp_plus_channel_alpha",
    "hp_ceiling": "all_hp",
    "int4": "int4",
    "int4_channel_alpha": "int4_channel_alpha",
}
_REMEDY_ARMS = frozenset(_ARM_TO_MODE) - {"ternary_baseline"}
_V2_REMEDY_ARMS = frozenset({"stacked_hp_channel_alpha", "hp_ceiling"})
_V3_ARMS = frozenset({"int4"})
_V4_ARMS = frozenset({"int4_channel_alpha"})
_INT4_FAMILY_ARMS = _V3_ARMS | _V4_ARMS
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ABSOLUTE_NPY_PATTERN = "<ABSOLUTE_NPY_PATTERN>"
_ABSOLUTE_PACK_PATTERN = "<ABSOLUTE_PACK_PATTERN>"

EXIT_LEGACY_ORACLE = 5
EXIT_OK = 0
EXIT_OP = 1


@dataclass(frozen=True)
class ChainPaths:
    npy_root: Path
    npy_pattern: str
    pack_root: Path
    pack_pattern: str
    embedding_shard: Path


def _portable_input_pattern(pattern: str, placeholder: str) -> str:
    """Preserve a pattern's block suffix without persisting its host prefix."""
    path = Path(pattern)
    if not path.is_absolute():
        return pattern
    parts = path.parts[1:]
    start = next(
        (index for index, part in enumerate(parts) if "{block" in part),
        None,
    )
    suffix = path.name if start is None else Path(*parts[start:]).as_posix()
    return f"{placeholder}/{suffix}" if suffix else placeholder


def _validate_embedding_shard(shard: Path) -> None:
    """Shape-only checks; vocab bounds are enforced by ``embedding_rows``."""
    table = np.load(shard, mmap_mode="r")
    if table.ndim != 2:
        raise ForwardError(f"{shard}: expected 2-D embedding table, got shape {table.shape}")
    if table.shape[1] != MODEL_SIZE:
        raise ForwardError(f"{shard}: expected model width {MODEL_SIZE}, got {table.shape[1]}")


def _block_paths(paths: ChainPaths, b: int) -> tuple[Path, Path]:
    npy_dir = resolve_path(paths.npy_root, paths.npy_pattern, b)
    pack_path = resolve_path(paths.pack_root, paths.pack_pattern, b)
    if not npy_dir.is_dir():
        raise ForwardError(f"missing npy dir for block {b}: {npy_dir}")
    if not pack_path.is_file():
        raise ForwardError(f"missing pack for block {b}: {pack_path}")
    return npy_dir, pack_path


def atomic_write_json(path: Path, payload: dict) -> None:
    """Atomically replace ``path`` with one complete JSON document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(canonical_json(payload))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
        _fsync_directory(path.parent)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _fsync_directory(path: Path) -> None:
    """Make a successful same-directory rename durable."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_text(path: Path, body: str) -> None:
    """Atomically replace ``path`` with one complete UTF-8 document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
        _fsync_directory(path.parent)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _write_progress(
    path: Path | None,
    base: dict | None,
    *,
    current_block: int,
    completed_blocks: list[int],
) -> None:
    if path is None:
        return
    payload = {
        **(base or {}),
        "status": "running",
        "current_block": int(current_block),
        "completed_blocks": [int(block) for block in completed_blocks],
    }
    atomic_write_json(path, payload)


def _forward_fp16(control, h_fp16, ref_trace, stream_fp16, top_k):
    print("  fp16 control ...", flush=True)
    fp16_trace = forward_block(h_fp16, control, top_k=top_k)
    fp16_cmp = compare(ref_trace, fp16_trace)
    fp16_cmp["residual_stream_in"] = stream_fp16
    print(f"    {fp16_trace.seconds:.1f}s  block_out_cos={fp16_cmp['block_output_cosine']:.6f}", flush=True)
    return fp16_cmp, fp16_trace.block_out


@dataclass(frozen=True)
class _BlockRunCfg:
    top_k: int
    skip_fp16: bool
    expert_mode: str
    hp_blocks: frozenset[int]
    hp_period: int
    hp_label: str
    int4_side_root: Path | None


def _run_block(b, paths, streams, cfg: _BlockRunCfg):
    """Forward one block; streams is (h_ref, h_pilot, h_fp16)."""
    h_ref, h_pilot, h_fp16 = streams
    npy_dir, pack_path = _block_paths(paths, b)
    npy_sha256_before = npy_dir_fingerprint(npy_dir)
    pack_sha256_before = sha256_file(pack_path)
    print(f"== block {b:03d}  residual_in shape={h_ref.shape}", flush=True)
    reference, pack, mixed, control = load_block_sources(
        b,
        npy_dir,
        pack_path,
        require_fp16=not cfg.skip_fp16,
        expert_mode=cfg.expert_mode,
        hp_blocks=set(cfg.hp_blocks),
        hp_period=cfg.hp_period,
        hp_label=cfg.hp_label,
        int4_side_root=cfg.int4_side_root,
    )
    stream_pilot = residual_stream_metrics(h_ref, h_pilot)
    stream_fp16 = residual_stream_metrics(h_ref, h_fp16) if h_fp16 is not None else None

    print("  reference forward ...", flush=True)
    ref_trace = forward_block(h_ref, reference, top_k=cfg.top_k)
    print(f"    {ref_trace.seconds:.1f}s experts={ref_trace.experts_touched}", flush=True)

    print(f"  pilot ({mixed.label}) ...", flush=True)
    pilot_trace = forward_block(h_pilot, mixed, top_k=cfg.top_k)
    pilot_cmp = compare(ref_trace, pilot_trace)
    pilot_cmp["residual_stream_in"] = stream_pilot
    pilot_cmp["label"] = mixed.label
    print(
        f"    {pilot_trace.seconds:.1f}s  cos={pilot_cmp['block_output_cosine']:.6f} "
        f"top1={pilot_cmp['router_top1_agreement']:.6f} "
        f"drift={stream_pilot['residual_in_drift_relative_norm']:.6f}",
        flush=True,
    )
    fp16_cmp, next_fp16 = None, h_fp16
    if control is not None and h_fp16 is not None:
        fp16_cmp, next_fp16 = _forward_fp16(control, h_fp16, ref_trace, stream_fp16, cfg.top_k)
    row = {
        "block": b,
        "reference_seconds": ref_trace.seconds,
        "expert_only": pilot_cmp,
        "fp16_control": fp16_cmp,
        "pilot_label": mixed.label,
    }
    applied = getattr(mixed, "applied_scale_sources", None)
    npy_sha256_after = npy_dir_fingerprint(npy_dir)
    if npy_sha256_after != npy_sha256_before:
        raise ForwardError(
            f"block {b}: NPY inputs changed while the forward was being measured"
        )
    prov = pack_provenance_row(
        b,
        pack_path,
        npy_dir,
        pack,
        applied_scale_sources=applied,
        npy_sha256=npy_sha256_after,
        pack_sha256=pack_sha256_before,
    )
    pack_sha256_after = sha256_file(pack_path)
    if pack_sha256_after != pack_sha256_before:
        raise ForwardError(
            f"block {b}: GOZ1 pack changed while the forward was being measured"
        )
    return row, (ref_trace.block_out, pilot_trace.block_out, next_fp16), prov


def _chain_exit_block(h_ref, h_pilot, h_fp16) -> dict:
    expert_exit = residual_stream_metrics(h_ref, h_pilot)
    fp16_exit = None if h_fp16 is None else residual_stream_metrics(h_ref, h_fp16)
    return {
        "expert_only_chain_exit": {
            "residual_cosine": expert_exit["residual_in_cosine"],
            "residual_drift_relative_norm": expert_exit["residual_in_drift_relative_norm"],
            "note": "post-final-block residual stream (chain exit), not last-block residual-in",
        },
        "fp16_chain_exit": None
        if fp16_exit is None
        else {
            "residual_cosine": fp16_exit["residual_in_cosine"],
            "residual_drift_relative_norm": fp16_exit["residual_in_drift_relative_norm"],
            "note": "post-final-block residual stream under FP16 control",
        },
    }


def _explicit_schedule_label(hp_blocks: set[int]) -> str:
    ordered = sorted(hp_blocks)
    if any(block >= 10 for block in ordered):
        return "b" + "-".join(str(block) for block in ordered)
    return "".join(str(block) for block in ordered)


_SCHEDULED_MODES = frozenset({"periodic_hp", "periodic_hp_plus_channel_alpha"})


def _schedule_label(hp_blocks: set[int], hp_period: int, explicit_hp: bool) -> str:
    return _explicit_schedule_label(hp_blocks) if explicit_hp else f"n{hp_period}"


def _block_set_text(blocks: list[int]) -> str:
    return ",".join(map(str, blocks))


def _arm_identity(
    expert_mode: str,
    schedule: str,
    ternary_blocks: list[int],
    hp_blocks: list[int],
) -> tuple[str, str | None, list[int]]:
    if expert_mode == "periodic_hp":
        label = f"expert_periodic_hp_{schedule}"
        prose = (
            f"Arm C label `{label}`: ternary on {{{_block_set_text(ternary_blocks)}}}, "
            f"HP (FP16 experts) on {{{_block_set_text(hp_blocks)}}}."
        )
        return label, prose, ternary_blocks
    if expert_mode == "periodic_hp_plus_channel_alpha":
        label = f"expert_periodic_hp_{schedule}_plus_channel_alpha"
        prose = (
            f"Stacked C+A label `{label}`: channel-α trits on "
            f"{{{_block_set_text(ternary_blocks)}}}, HP (FP16 experts) on "
            f"{{{_block_set_text(hp_blocks)}}}."
        )
        return label, prose, ternary_blocks
    if expert_mode == "all_hp":
        return "expert_hp_ceiling", "HP expert ceiling: FP16 experts on every measured block.", []
    if expert_mode == "channel_alpha":
        # Channel-alpha is not pack ternary: keep ternary_blocks empty and record
        # the non-HP set only under channel_alpha_blocks in _arm_meta.
        return "research_per_channel_side", None, []
    if expert_mode == "int4":
        # INT4 is not pack ternary: keep ternary_blocks empty; INT4 set lives in int4_blocks.
        if not hp_blocks:
            return (
                "expert_int4",
                "INT4 experts (research_int4_side) on all chain blocks.",
                [],
            )
        label = f"expert_int4_{schedule}"
        prose = (
            f"INT4 middle-ground label `{label}`: research INT4 experts on "
            f"{{{_block_set_text(ternary_blocks)}}}, HP (FP16 experts) on "
            f"{{{_block_set_text(hp_blocks)}}}."
        )
        return label, prose, []
    if expert_mode == "int4_channel_alpha":
        if not hp_blocks:
            return (
                "expert_int4_channel_alpha",
                "INT4 codes × LS channel-α scales (research_int4_channel_alpha_side) "
                "on all chain blocks.",
                [],
            )
        label = f"expert_int4_channel_alpha_{schedule}"
        prose = (
            f"Stacked INT4+LS-α label `{label}`: INT4 codes with LS channel-α on "
            f"{{{_block_set_text(ternary_blocks)}}}, HP (FP16 experts) on "
            f"{{{_block_set_text(hp_blocks)}}}."
        )
        return label, prose, []
    return expert_mode, None, ternary_blocks


def _schedule_metadata(expert_mode: str, hp_period: int, explicit_hp: bool) -> tuple[int | None, str]:
    if expert_mode == "all_hp":
        return None, "all"
    if explicit_hp:
        return None, "explicit"
    if expert_mode in _SCHEDULED_MODES:
        return int(hp_period), "periodic"
    return None, "none"


def _arm_meta(
    blocks,
    expert_mode: str,
    hp_period: int,
    hp_blocks: set[int],
    labels: list,
    *,
    explicit_hp: bool,
) -> dict:
    non_hp_blocks = sorted(set(blocks) - hp_blocks)
    hp_list = sorted(hp_blocks)
    schedule = _schedule_label(hp_blocks, hp_period, explicit_hp)
    arm_label, prose, ternary_blocks = _arm_identity(
        expert_mode, schedule, non_hp_blocks, hp_list
    )
    stored_period, schedule_kind = _schedule_metadata(expert_mode, hp_period, explicit_hp)
    if expert_mode == "channel_alpha":
        channel_blocks = non_hp_blocks
    elif expert_mode == "periodic_hp_plus_channel_alpha":
        channel_blocks = ternary_blocks
    elif expert_mode == "int4_channel_alpha":
        channel_blocks = non_hp_blocks
    else:
        channel_blocks = []
    int4_blocks = (
        non_hp_blocks if expert_mode in ("int4", "int4_channel_alpha") else []
    )
    return {
        "expert_mode": expert_mode,
        "hp_period": stored_period,
        "hp_schedule_kind": schedule_kind,
        "hp_blocks": hp_list,
        "ternary_blocks": ternary_blocks,
        "int4_blocks": int4_blocks,
        "channel_alpha_blocks": channel_blocks,
        "hp_schedule_prose": prose,
        "arm_label": arm_label,
        "pilot_labels_per_block": labels,
    }


def _validate_explicit_hp_blocks(
    blocks: list[int], explicit_hp_blocks: set[int] | None
) -> set[int] | None:
    if explicit_hp_blocks is None:
        return None
    outside = sorted(explicit_hp_blocks - set(blocks))
    if outside:
        raise ForwardError(
            f"--hp-blocks contains blocks outside --blocks: {outside}; chain={blocks}"
        )
    return set(explicit_hp_blocks)


def _resolve_ceiling_blocks(chain_blocks: set[int], explicit: set[int] | None) -> set[int]:
    if explicit is not None and explicit != chain_blocks:
        raise ForwardError(
            "hp_ceiling requires every chain block in --hp-blocks "
            f"(expected {sorted(chain_blocks)}, got {sorted(explicit)})"
        )
    return chain_blocks


def _resolve_hp_blocks(
    blocks: list[int],
    expert_mode: str,
    hp_period: int,
    explicit_hp_blocks: set[int] | None,
) -> set[int]:
    chain_blocks = set(blocks)
    explicit = _validate_explicit_hp_blocks(blocks, explicit_hp_blocks)
    if expert_mode == "all_hp":
        return _resolve_ceiling_blocks(chain_blocks, explicit)
    if expert_mode in _SCHEDULED_MODES:
        if explicit is not None:
            return explicit
        return periodic_hp_blocks(blocks, hp_period)
    if expert_mode in ("int4", "int4_channel_alpha"):
        # #80/#85: optional explicit HP set; default all-INT4 / all-INT4+α (P0).
        return explicit if explicit is not None else set()
    if explicit is not None:
        raise ForwardError(
            f"--hp-blocks is only valid for scheduled HP arms or int4 family, "
            f"got mode {expert_mode!r}"
        )
    return set()


def run_chain(
    blocks,
    paths,
    *,
    tokens,
    seed,
    top_k,
    skip_fp16,
    expert_mode="ternary",
    hp_period=2,
    hp_blocks: set[int] | None = None,
    int4_side_root: Path | None = None,
    progress_path: Path | None = None,
    progress_base: dict | None = None,
) -> dict:
    if blocks[0] != 0:
        raise ForwardError(f"chain must start at block 0 (got blocks={blocks})")
    explicit_hp = hp_blocks is not None
    resolved_hp = _resolve_hp_blocks(blocks, expert_mode, hp_period, hp_blocks)
    cfg = _BlockRunCfg(
        top_k=top_k,
        skip_fp16=skip_fp16,
        expert_mode=expert_mode,
        hp_blocks=frozenset(resolved_hp),
        hp_period=int(hp_period),
        hp_label=_schedule_label(resolved_hp, hp_period, explicit_hp),
        int4_side_root=int4_side_root,
    )
    progress_meta = _arm_meta(
        blocks,
        expert_mode,
        hp_period,
        resolved_hp,
        [],
        explicit_hp=explicit_hp,
    )
    progress_base = {
        **(progress_base or {}),
        "arm_label": progress_meta["arm_label"],
        "hp_blocks": progress_meta["hp_blocks"],
    }
    ids = token_ids(tokens, seed, vocab=131072)
    _validate_embedding_shard(paths.embedding_shard)
    h0 = embedding_rows(paths.embedding_shard, ids)
    streams = (h0, h0.copy(), h0.copy() if not skip_fp16 else None)
    per_block, pack_provenance = [], []
    completed_blocks: list[int] = []
    for b in blocks:
        _write_progress(
            progress_path,
            {
                **progress_base,
                "pack_provenance": list(pack_provenance),
            },
            current_block=b,
            completed_blocks=completed_blocks,
        )
        row, streams, prov = _run_block(b, paths, streams, cfg)
        per_block.append(row)
        pack_provenance.append(prov)
        completed_blocks.append(b)
        _write_progress(
            progress_path,
            {
                **progress_base,
                "pack_provenance": list(pack_provenance),
            },
            current_block=b,
            completed_blocks=completed_blocks,
        )
    h_ref, h_pilot, h_fp16 = streams
    meta = _arm_meta(
        blocks,
        expert_mode,
        hp_period,
        resolved_hp,
        [r.get("pilot_label") for r in per_block],
        explicit_hp=explicit_hp,
    )
    return {
        "blocks": blocks,
        "tokens": int(ids.size),
        "token_seed": int(seed),
        "token_id_first": int(ids[0]),
        "token_id_last": int(ids[-1]),
        "top_k": int(top_k),
        "per_block": per_block,
        "end_of_chain": _chain_exit_block(h_ref, h_pilot, h_fp16),
        "pack_provenance": pack_provenance,
        "skip_fp16_control": bool(skip_fp16),
        **meta,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--blocks", default="0,1,2,3")
    p.add_argument("--npy-root", type=Path, required=True)
    p.add_argument("--npy-pattern", default="goz68-block_{block:03d}-attn")
    p.add_argument("--pack-root", type=Path, required=True)
    p.add_argument("--pack-pattern", default="block_{block:03d}-attention_plus_expert.goz1")
    p.add_argument("--embedding-shard", type=Path, required=True)
    p.add_argument(
        "--embedding-sha256",
        default=None,
        help=(
            "Whole-shard SHA-256 pinned by the #85 supervisor; required for "
            "canonical #85 evidence"
        ),
    )
    p.add_argument("--tokens", type=int, default=2048)
    # YYYYMMDD decision-run seed; arithmetic form avoids Bandit B105 on *token*.
    p.add_argument("--seed", type=int, default=2026 * 10_000 + 806)
    p.add_argument("--top-k", type=int, default=NUM_SELECTED_EXPERTS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--progress-json",
        type=Path,
        default=None,
        help="Optional atomic progress snapshot overwritten before and after each block",
    )
    p.add_argument("--skip-fp16-control", action="store_true")
    p.add_argument("--write-report-md", action="store_true")
    p.add_argument(
        "--arm",
        choices=sorted(_ARM_TO_MODE),
        default="ternary_baseline",
        help=(
            "ternary_baseline=#68; periodic_hp=#73 arm C; channel_alpha=#73 arm A; "
            "int4=#80; int4_channel_alpha=#85 (INT4 codes × LS channel-α @ 8192 tokens)"
        ),
    )
    p.add_argument(
        "--hp-period",
        type=int,
        default=2,
        help="Arm C: period N (N=2 → ternary {0,2}, HP {1,3} on chain 0..3)",
    )
    p.add_argument(
        "--hp-blocks",
        type=parse_hp_blocks,
        help="Explicit comma-separated HP block set; overrides --hp-period",
    )
    p.add_argument(
        "--evidence-only",
        action="store_true",
        help="Write a #75 secondary-arm metrics payload without a decision",
    )
    p.add_argument(
        "--comparison-metrics",
        action="append",
        default=[],
        type=Path,
        help="Secondary evidence metrics.json; repeat for stacked and ceiling arms",
    )
    p.add_argument(
        "--int4-side-root",
        type=Path,
        default=None,
        help=(
            "Root for persisted INT4 research side-tables (block_BBB/ q+scale npy). "
            "Requires local POSIX advisory locking and directory fsync. "
            "Default for --arm int4: <out>/int4-side/"
        ),
    )
    return p


def _is_remedy_arm(arm: str) -> bool:
    return arm in _REMEDY_ARMS


def _is_v2_primary(args: argparse.Namespace) -> bool:
    return args.arm == "periodic_hp" and getattr(args, "hp_blocks", None) == {1, 2, 3}


def _is_v2_run(args: argparse.Namespace) -> bool:
    return args.arm in _V2_REMEDY_ARMS or _is_v2_primary(args)


def _is_v3_primary(args: argparse.Namespace) -> bool:
    """#80 primary: int4 on all blocks with comparison metrics for P1."""
    return (
        args.arm == "int4"
        and not bool(getattr(args, "evidence_only", False))
        and not getattr(args, "hp_blocks", None)
    )


def _is_v3_run(args: argparse.Namespace) -> bool:
    return args.arm in _V3_ARMS


def _is_v4_primary(args: argparse.Namespace) -> bool:
    """#85 primary: INT4 + LS channel-α on all blocks."""
    return (
        args.arm == "int4_channel_alpha"
        and not bool(getattr(args, "evidence_only", False))
        and not getattr(args, "hp_blocks", None)
    )


def _is_v4_run(args: argparse.Namespace) -> bool:
    """True for #85 arms; also for the #85 same-budget absmax INT4 baseline."""
    if args.arm in _V4_ARMS:
        return True
    # The re-measured absmax INT4 baseline for #85 is run as --arm int4 --evidence-only
    # at the #85 token budget; label its provenance as #85, not #80.
    # `_safe_int` rather than `int()`: this helper feeds provenance and the
    # unresolved-artifact path, so a malformed `tokens` must classify the run,
    # not raise. It also rejects "8192"/8192.0, matching the repo rule that a
    # coerced value must never pass for a locked baseline setting.
    if (
        args.arm == "int4"
        and bool(getattr(args, "evidence_only", False))
        and _safe_int(getattr(args, "tokens", None)) == int(BASELINE_85["tokens"])
    ):
        return True
    return False


def _validate_locked_protocol(
    args: argparse.Namespace,
    *,
    issue: str,
    tokens: int,
    seed: int,
    top_k: int,
    blocks_want: list[int],
) -> None:
    locked = (
        ("tokens", int(args.tokens), int(tokens)),
        ("seed", int(args.seed), int(seed)),
        ("top_k", int(args.top_k), int(top_k)),
    )
    for name, got, want in locked:
        if got != want:
            raise ForwardError(
                f"{issue} runs require --{name.replace('_', '-')} {want} "
                f"(got {got}); noncanonical settings cannot produce comparison evidence"
            )
    blocks = parse_blocks(args.blocks)
    if blocks != list(blocks_want):
        raise ForwardError(
            f"{issue} runs require --blocks {','.join(str(b) for b in blocks_want)} "
            f"(got {blocks}); noncanonical chains cannot produce comparison evidence"
        )


def _reject_int4_hp_without_evidence(args: argparse.Namespace, evidence_only: bool) -> None:
    """P1 INT4+HP is evidence-only; primary never takes --hp-blocks."""
    if (
        args.arm in _INT4_FAMILY_ARMS
        and getattr(args, "hp_blocks", None)
        and not evidence_only
    ):
        raise ForwardError(
            f"--arm {args.arm} with --hp-blocks is P1 secondary: pass --evidence-only "
            f"(primary is --arm {args.arm} with no --hp-blocks)"
        )


def _validate_int4_evidence_hp(args: argparse.Namespace) -> None:
    """Evidence-only INT4 family: denser HP {1,2,3} or #85 absmax baseline (no HP)."""
    if args.arm not in _INT4_FAMILY_ARMS:
        return
    hp = getattr(args, "hp_blocks", None)
    # Must use the same rule as `_is_v4_run`. With bare `int()` here, a coerced
    # "8192"/8192.0 was accepted as the #85 baseline while `_is_v4_run` classed
    # it #80 — the run was taken as #85 evidence and stamped #80 provenance.
    is_85_budget = _safe_int(getattr(args, "tokens", None)) == int(BASELINE_85["tokens"])
    if args.arm == "int4" and is_85_budget:
        if hp is None:
            return
        raise ForwardError(
            "--arm int4 --evidence-only at 8192 tokens is the #85 absmax "
            "INT4 baseline and must not specify --hp-blocks"
        )
    if hp == {1, 2, 3}:
        return
    raise ForwardError(
        f"--arm {args.arm} --evidence-only denser-HP secondary: require "
        f"--hp-blocks 1,2,3 (got {sorted(hp) if hp else None}); "
        "or for #85 absmax INT4 baseline use --arm int4 --tokens 8192 "
        "--evidence-only without --hp-blocks"
    )


def _validate_int4_protocols(args: argparse.Namespace, evidence_only: bool) -> None:
    """Lock #80 to 2048 / #85 to 8192 before any real-weight forward."""
    if args.arm == "int4":
        tokens = getattr(args, "tokens", None)
        if (
            evidence_only
            and tokens is not None
            and int(tokens) == int(BASELINE_85["tokens"])
        ):
            _validate_locked_protocol(
                args,
                issue="#85 re-measured absmax int4",
                tokens=int(BASELINE_85["tokens"]),
                seed=int(BASELINE_85["token_seed"]),
                top_k=int(BASELINE_85["top_k"]),
                blocks_want=list(BASELINE_85["blocks"]),
            )
        else:
            _validate_locked_protocol(
                args,
                issue="#80 int4",
                tokens=int(BASELINE_72["tokens"]),
                seed=int(BASELINE_72["token_seed"]),
                top_k=int(BASELINE_72["top_k"]),
                blocks_want=list(BASELINE_72["blocks"]),
            )
    if args.arm == "int4_channel_alpha":
        _validate_locked_protocol(
            args,
            issue="#85 int4_channel_alpha",
            tokens=int(BASELINE_85["tokens"]),
            seed=int(BASELINE_85["token_seed"]),
            top_k=int(BASELINE_85["top_k"]),
            blocks_want=list(BASELINE_85["blocks"]),
        )


def _validate_int4_family(args: argparse.Namespace, evidence_only: bool) -> None:
    """Validate INT4-family arms including --hp-blocks and #85 baseline exception."""
    _reject_int4_hp_without_evidence(args, evidence_only)
    if evidence_only:
        _validate_int4_evidence_hp(args)
    _validate_int4_protocols(args, evidence_only)


def _is_primary_arm(args: argparse.Namespace) -> bool:
    """Primary arms may receive --comparison-metrics payloads."""
    return _is_v2_primary(args) or _is_v3_primary(args) or _is_v4_primary(args)


def _validate_v2_cli(args: argparse.Namespace) -> None:
    evidence_only = bool(getattr(args, "evidence_only", False))
    comparison_paths = list(getattr(args, "comparison_metrics", []))
    _validate_v2_evidence_only_arm(args, evidence_only)
    _validate_int4_family(args, evidence_only)
    _validate_v2_comparison_paths(args, comparison_paths)
    _validate_v2_fp16_control(args)
    if _is_v4_run(args) and _SHA256_RE.fullmatch(
        str(getattr(args, "embedding_sha256", ""))
    ) is None:
        raise ForwardError(
            "canonical #85 runs require --embedding-sha256 from the supervisor"
        )


def _validate_v2_evidence_only_arm(args: argparse.Namespace, evidence_only: bool) -> None:
    if args.arm in _V2_REMEDY_ARMS and not evidence_only:
        raise ForwardError(f"--arm {args.arm} requires --evidence-only")
    if evidence_only and args.arm not in _V2_REMEDY_ARMS | _INT4_FAMILY_ARMS:
        raise ForwardError(
            "--evidence-only is reserved for #75 stacked/HP-ceiling, #80 int4, "
            "or #85 int4_channel_alpha secondary"
        )


def _validate_v2_comparison_paths(
    args: argparse.Namespace, comparison_paths: list[Path]
) -> None:
    if comparison_paths and not _is_primary_arm(args):
        raise ForwardError(
            "--comparison-metrics is only valid for #75 primary "
            "(--arm periodic_hp --hp-blocks 1,2,3), #80 primary (--arm int4), "
            "or #85 primary (--arm int4_channel_alpha)"
        )


def _validate_v2_fp16_control(args: argparse.Namespace) -> None:
    if args.arm in _INT4_FAMILY_ARMS and bool(getattr(args, "skip_fp16_control", False)):
        issue = "85" if args.arm == "int4_channel_alpha" else "80"
        raise ForwardError(
            f"#{issue} {args.arm} runs require FP16 control (do not pass --skip-fp16-control)"
        )


def _load_comparison_payloads(paths: list[Path]) -> tuple[list[dict], list[str]]:
    payloads: list[dict] = []
    errors: list[str] = []
    for raw_path in paths:
        path = raw_path.expanduser()
        try:
            payload = read_evidence_json(path)
        except (OSError, ValueError, RecursionError) as exc:
            errors.append(f"could not load secondary evidence {path}: {exc}")
            continue
        if not isinstance(payload, dict):
            errors.append(f"secondary evidence {path} must contain a JSON object")
            continue
        payloads.append(payload)
    return payloads, errors


def _remedy_issue_meta(*, v2: bool, v3: bool, v4: bool = False) -> tuple[str, str, str, str]:
    """Return (issue, agent, model, design) for remedy provenance."""
    if v4:
        return (
            "GH #85 / Linear RM-608 / beads goz-3h3",
            REMEDY_V4_AGENT_LINE,
            "OpenAI Codex",
            (
                "Grok issue-planning lock: INT4 codes × LS channel-α stack at Grok-1 "
                "max context (8192); re-measure INT4 baseline same-budget; #80@2048 "
                "historical only; implementation and evidence by Codex (OpenAI)"
            ),
        )
    if v3:
        return (
            "GH #80 / Linear RM-468 / beads goz-d603r4",
            REMEDY_V3_AGENT_LINE,
            "Grok-4.5 (high)",
            "Grok Build design lock: INT4 research side-table middle-ground "
            "(P0 all-blocks + P1 denser HP); cite #76 denser/ceiling",
        )
    if v2:
        return (
            "GH #75 / Linear RM-462 / beads goz-rvk",
            REMEDY_V2_AGENT_LINE,
            "GPT-5.6 Sol (xhigh)",
            "Codex design lock: C denser, N=2+C+A, and HP expert ceiling",
        )
    return (
        "GH #73 / Linear RM-362",
        REMEDY_AGENT_LINE,
        "Grok-4.5 (high)",
        "Grok Build design lock: arms C (periodic HP) and A (channel α side-table)",
    )


def _remedy_scale_policy(*, v3: bool, v4: bool = False) -> str:
    if v4:
        return (
            "research_int4_channel_alpha_side: INT4 codes × LS channel-α scales; "
            "absmax INT4 baseline uses research_int4_side; abort on legacy_oracle"
        )
    if v3:
        return (
            "research_int4_side per-output-channel absmax on INT4 path; "
            "GOZ1 v3 pack-only on ternary cite path; abort on legacy_oracle"
        )
    return "GOZ1 v3 pack-only on ternary path; abort on legacy_oracle"


def _provenance(
    paths: ChainPaths,
    skip_fp16: bool,
    arm: str,
    *,
    v2: bool = False,
    v3: bool = False,
    v4: bool = False,
    embedding_sha256: str | None = None,
) -> dict:
    if not _is_remedy_arm(arm):
        return {
            "issue": "GH #68 / Linear RM-255",
            "agent": AGENT_LINE,
            "model": "grok-4.5",
            "design": "Grok Build super-research design (sequential chain, pack-only v3)",
            "baseline_64": BASELINE_64,
            "implementation": implementation_commit(),
            "architecture_source": "github.com/xai-org/grok-1 model.py + run.py",
            "numpy": np.__version__,
            "python": platform.python_version(),
            "embedding_shard": str(paths.embedding_shard),
            "skip_fp16_control": bool(skip_fp16),
            "activation_policy": "paired residuals; no Gaussian; no embed for b!=0",
            "ternary_policy": "experts only; attention/routers/norms high precision",
            "scale_policy": "GOZ1 v3 pack-only; abort on legacy_oracle",
        }
    issue, agent, model, design = _remedy_issue_meta(v2=v2, v3=v3, v4=v4)
    return {
        "issue": issue,
        "agent": agent,
        "model": model,
        "design": design,
        "baseline_64": BASELINE_64,
        "baseline_72": BASELINE_72,
        "baseline_74": BASELINE_74 if (v2 or v3 or v4) else None,
        "baseline_76_denser": BASELINE_76_DENSER if v3 else None,
        "baseline_76_ceiling": BASELINE_76_CEILING if v3 else None,
        "baseline_85": BASELINE_85 if v4 else None,
        "implementation": implementation_commit(),
        "architecture_source": "github.com/xai-org/grok-1 model.py + run.py",
        "numpy": np.__version__,
        "python": platform.python_version(),
        "embedding_shard": Path(paths.embedding_shard).name,
        "embedding_sha256": embedding_sha256 if v4 else None,
        "skip_fp16_control": bool(skip_fp16),
        "activation_policy": "paired residuals; no Gaussian; no embed for b!=0",
        "ternary_policy": "experts only on ternary blocks; attention/routers/norms high precision",
        "scale_policy": _remedy_scale_policy(v3=v3, v4=v4),
        "arm": arm,
        "metrics_filename": "metrics.json",
        # metrics_note filled after chain when comparability is known
        "metrics_note": None,
    }


def _progress_record_base(
    args: argparse.Namespace,
    blocks: list[int],
    paths: ChainPaths,
    provenance: dict,
    *,
    int4_side_root: Path | None,
) -> dict:
    """Build the stable portion of each child progress snapshot."""
    return {
        "arm": args.arm,
        "protocol": {
            "tokens": int(args.tokens),
            "seed": int(args.seed),
            "blocks": [int(block) for block in blocks],
            "top_k": int(args.top_k),
        },
        "implementation": provenance.get("implementation"),
        "input_identity": {
            "npy_root": "<NPY_ROOT>",
            "npy_pattern": _portable_input_pattern(
                paths.npy_pattern, _ABSOLUTE_NPY_PATTERN
            ),
            "pack_root": "<PACK_ROOT>",
            "pack_pattern": _portable_input_pattern(
                paths.pack_pattern, _ABSOLUTE_PACK_PATTERN
            ),
            "embedding_shard": Path(paths.embedding_shard).name,
            "embedding_sha256": provenance.get("embedding_sha256"),
            "int4_side_root": (
                "<INT4_SIDE_ROOT>" if int4_side_root is not None else None
            ),
        },
        "provenance_identity": {
            key: provenance.get(key)
            for key in (
                "issue",
                "agent",
                "model",
                "design",
                "architecture_source",
                "activation_policy",
                "scale_policy",
            )
        },
    }


def run(args: argparse.Namespace) -> int:
    if args.tokens < 1:
        raise ForwardError(f"tokens must be >= 1, got {args.tokens}")
    if args.hp_period < 1:
        raise ForwardError(f"--hp-period must be >= 1, got {args.hp_period}")
    _validate_v2_cli(args)
    blocks = parse_blocks(args.blocks)
    paths = ChainPaths(
        npy_root=args.npy_root.expanduser(),
        npy_pattern=args.npy_pattern,
        pack_root=args.pack_root.expanduser(),
        pack_pattern=args.pack_pattern,
        embedding_shard=args.embedding_shard.expanduser(),
    )
    args.out = args.out.expanduser()
    expert_mode = _ARM_TO_MODE[args.arm]
    int4_side_root = None
    if expert_mode in ("int4", "int4_channel_alpha"):
        raw_side = getattr(args, "int4_side_root", None)
        int4_side_root = (
            raw_side.expanduser()
            if raw_side is not None
            else (args.out / "int4-side")
        )
        int4_side_root.mkdir(parents=True, exist_ok=True)
    is_v2 = _is_v2_run(args)
    is_v3 = _is_v3_run(args)
    is_v4 = _is_v4_run(args)
    prov = _provenance(
        paths,
        args.skip_fp16_control,
        args.arm,
        v2=is_v2 and not is_v3 and not is_v4,
        v3=is_v3 and not is_v4,
        v4=is_v4,
        embedding_sha256=getattr(args, "embedding_sha256", None),
    )
    raw_progress_path = getattr(args, "progress_json", None)
    progress_path = (
        raw_progress_path.expanduser() if raw_progress_path is not None else None
    )
    chain = run_chain(
        blocks,
        paths,
        tokens=args.tokens,
        seed=args.seed,
        top_k=args.top_k,
        skip_fp16=args.skip_fp16_control,
        expert_mode=expert_mode,
        hp_period=args.hp_period,
        hp_blocks=args.hp_blocks,
        int4_side_root=int4_side_root,
        progress_path=progress_path,
        progress_base=_progress_record_base(
            args,
            blocks,
            paths,
            prov,
            int4_side_root=int4_side_root,
        ),
    )
    if _is_remedy_arm(args.arm):
        prov["metrics_note"] = remedy_metrics_note(chain)
    evidence_only = bool(getattr(args, "evidence_only", False))
    if evidence_only:
        prov["evidence_role"] = "secondary; no independent decision"
        payload = {"provenance": prov, "chain": chain}
        decision = None
    elif _is_v4_primary(args):
        secondary, load_errors = _load_comparison_payloads(
            list(getattr(args, "comparison_metrics", []))
        )
        comparison = assemble_remedy_v4_comparison(
            chain,
            secondary,
            primary_provenance=prov,
            load_errors=load_errors,
        )
        rows = chain.get("per_block") or []
        fp16_hit = _fp16_gate(chain, rows, [], "unknown")
        if fp16_hit is not None:
            decision = fp16_hit
            comparison = {
                **comparison,
                "validation_errors": list(comparison.get("validation_errors") or [])
                + list(fp16_hit.get("rationale") or []),
            }
        else:
            decision = decide_remedy_v4(comparison)
        prov["evidence_role"] = "primary; sole canonical #85 decision"
        payload = {
            "provenance": prov,
            "chain": chain,
            "comparison": comparison,
            "decision": decision,
        }
    elif _is_v3_primary(args):
        secondary, load_errors = _load_comparison_payloads(
            list(getattr(args, "comparison_metrics", []))
        )
        comparison = assemble_remedy_v3_comparison(
            chain,
            secondary,
            primary_provenance=prov,
            load_errors=load_errors,
        )
        # Same FP16 gate as legacy decide_remedy before ranking middle-ground arms.
        rows = chain.get("per_block") or []
        fp16_hit = _fp16_gate(chain, rows, [], "unknown")
        if fp16_hit is not None:
            decision = fp16_hit
            comparison = {
                **comparison,
                "validation_errors": list(comparison.get("validation_errors") or [])
                + list(fp16_hit.get("rationale") or []),
            }
        else:
            decision = decide_remedy_v3(comparison)
        prov["evidence_role"] = "primary; sole canonical #80 decision"
        payload = {
            "provenance": prov,
            "chain": chain,
            "comparison": comparison,
            "decision": decision,
        }
    elif _is_v2_primary(args):
        secondary, load_errors = _load_comparison_payloads(
            list(getattr(args, "comparison_metrics", []))
        )
        comparison = assemble_remedy_v2_comparison(
            chain,
            secondary,
            primary_provenance=prov,
            load_errors=load_errors,
        )
        decision = decide_remedy_v2(comparison)
        prov["evidence_role"] = "primary; sole canonical #75 decision"
        payload = {
            "provenance": prov,
            "chain": chain,
            "comparison": comparison,
            "decision": decision,
        }
    else:
        decision = decide_remedy(chain) if _is_remedy_arm(args.arm) else decide(chain)
        payload = {"provenance": prov, "chain": chain, "decision": decision}
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out / "metrics.json", payload)
    print(f"wrote {args.out / 'metrics.json'}")
    if evidence_only:
        print("EVIDENCE ONLY: no decision emitted")
        return EXIT_OK
    if decision is None:
        raise ForwardError("decision is unexpectedly None after chain evaluation")
    print(f"DECISION option {decision['decision']}: {decision['decision_text']}")
    if args.write_report_md or not args.skip_fp16_control:
        if _is_v4_primary(args) or _is_v3_primary(args):
            _write_v3_report(args.out / "results.md", payload)
        elif _is_v2_primary(args):
            write_remedy_v2_results_md(args.out / "results.md", payload)
            print(f"wrote {args.out / 'results.md'}")
        elif _is_remedy_arm(args.arm):
            write_remedy_results_md(args.out / "results.md", payload)
            print(f"wrote {args.out / 'results.md'}")
        else:
            write_results_md(args.out / "results.md", payload)
            print(f"wrote {args.out / 'results.md'}")
    return EXIT_OK


# Selected decision line only — not Why-not ``**Option N:**``.
_SELECTED_OPTION_RE = re.compile(
    r"(?m)^(?:\*\*Decision:\*\*\s*Option\s+(\d+)|\*\*Option\s+(\d+)\s+[—-])"
)


def _selected_option_in_report(body: str) -> int | None:
    """Parse the *selected* option from a report (not the Why-not list)."""
    match = _SELECTED_OPTION_RE.search(body)
    if match is None:
        return None
    return int(match.group(1) or match.group(2))


def _write_v3_report(report: Path, payload: dict) -> None:
    """Write a v3/v4 report, refreshing every canonical #85 P0 run.

    #80 keeps its pre-authored analysis on reruns.  The supervised #85 protocol
    instead requires the P0 child to refresh ``results.md`` so a stale report
    with the same option cannot be mistaken for current canonical evidence.
    """
    decision = payload.get("decision") or {}
    option = decision.get("decision")
    chain = payload.get("chain") or {}
    provenance = payload.get("provenance") or {}
    arm = str(chain.get("arm_label") or "") if isinstance(chain, dict) else ""
    issue = str(provenance.get("issue") or "") if isinstance(provenance, dict) else ""
    refresh_required = "#85" in issue or arm.startswith("expert_int4_channel_alpha")
    if report.is_file() and not refresh_required:
        reported = _selected_option_in_report(report.read_text(encoding="utf-8"))
        if option is not None and reported != option:
            print(
                f"warning: existing {report} selects Option {reported!r} but "
                f"metrics.json has Option {option} — metrics.json is SoT; "
                f"update the report by hand"
            )
        print(f"kept existing {report} (pre-authored; metrics.json is SoT)")
        return
    atomic_write_text(report, _v3_results_md(payload))
    print(f"wrote {report}")


def _mapping(payload: dict, key: str) -> dict:
    value = payload.get(key)
    return value if isinstance(value, dict) else {}


def _v3_results_md(payload: dict) -> str:
    """Skeleton markdown for #80 when a pre-authored report is absent."""
    decision = _mapping(payload, "decision")
    chain = _mapping(payload, "chain")
    prov = _mapping(payload, "provenance")
    summaries = _mapping(_mapping(payload, "comparison"), "summaries")
    agent = prov.get("agent", REMEDY_V3_AGENT_LINE)
    issue = str(prov.get("issue") or "")
    arm = str(chain.get("arm_label") or "")
    if "#85" in issue or arm.startswith("expert_int4_channel_alpha"):
        title = "# Expert stacked INT4 + LS channel-α multi-block fidelity (#85)"
        best_hdr = "Best stack arm"
    else:
        title = "# Expert middle-ground (INT4) multi-block fidelity"
        best_hdr = "Best middle-ground arm"
    header = (
        f"{title}\n\n"
        f"**Agent:** {agent}\n"
        f"**Decision:** Option {decision.get('decision')} — {decision.get('decision_text')}\n"
        f"**Arm:** `{arm}`\n"
        f"**{best_hdr}:** `{decision.get('best_remedy_arm')}`"
    )
    rationale = "\n".join(f"- `{item}`" for item in decision.get("rationale", ()))
    arms = "\n".join(f"- `{label}`" for label in sorted(summaries))
    footer = (
        "_Generated skeleton — expand with per-block tables when promoting a "
        "canonical report under `reports/`. `metrics.json` remains SoT._"
    )
    return f"{header}\n\n## Rationale\n\n{rationale}\n\n## Arms in comparison\n\n{arms}\n\n{footer}\n"


def _agent_for_args(args: argparse.Namespace) -> tuple[str, str]:
    arm = getattr(args, "arm", None)
    if _is_v4_run(args):
        return "GH #85 / Linear RM-608 / beads goz-3h3", REMEDY_V4_AGENT_LINE
    if _is_v3_run(args):
        return "GH #80 / Linear RM-468 / beads goz-d603r4", REMEDY_V3_AGENT_LINE
    if _is_v2_run(args):
        return "GH #75 / Linear RM-462 / beads goz-rvk", REMEDY_V2_AGENT_LINE
    remedy = _is_remedy_arm(arm or "ternary_baseline")
    if remedy:
        return "GH #73 / Linear RM-362", REMEDY_AGENT_LINE
    return "GH #68 / Linear RM-255", AGENT_LINE


def _write_unresolved(args: argparse.Namespace, exc: Exception) -> int:
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / "multiblock-unresolved.json"
    issue, agent = _agent_for_args(args)
    dest.write_text(
        canonical_json(
            {
                "provenance": {
                    "issue": issue,
                    "agent": agent,
                    "arm": getattr(args, "arm", None),
                    "implementation": implementation_commit(),
                },
                "decision": 4,
                "decision_text": "Inconclusive — architectural element unresolved.",
                "unresolved_reason": str(exc),
            },
            )
    )
    print(f"wrote conclusion-4 report to {dest}", file=sys.stderr)
    return EXIT_UNRESOLVED


def _write_legacy(args: argparse.Namespace, exc: Exception) -> int:
    if hasattr(args, "out"):
        args.out.mkdir(parents=True, exist_ok=True)
        _, agent = _agent_for_args(args)
        (args.out / "multiblock-legacy-oracle.json").write_text(
            canonical_json(
                {
                    "decision": 4,
                    "decision_text": "Inconclusive — legacy_oracle scale; rebuild v3 pack-only.",
                    "error": str(exc),
                    "agent": agent,
                    "arm": getattr(args, "arm", None),
                },
                )
        )
    return EXIT_LEGACY_ORACLE


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except UnresolvedArchitectureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _write_unresolved(args, exc)
    except LegacyOracleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _write_legacy(args, exc)
    except ForwardError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_OP
    except (MetricsError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_OP


if __name__ == "__main__":
    raise SystemExit(main())
