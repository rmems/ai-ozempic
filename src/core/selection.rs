//! Tensor classification — the **single source of truth** for deciding
//! whether a tensor belongs to the `preserve`, `fp16`, `ternary_candidate`,
//! or default bucket.
//!
//! When an `xai-dissect` manifest is supplied, classification is driven by
//! the manifest using segment-anchored glob matching (see
//! `docs/dissect-manifest.md`). When no manifest is present, the module
//! falls back to the legacy substring-router heuristic that was previously
//! embedded in [`crate::core::stream`]; that heuristic lives here now and
//! nowhere else in the codebase.
//!
//! Resolution order inside a manifest:
//! `preserve` > `fp16` > `ternary_candidates` > `Default`.

use crate::core::manifest::{DissectManifest, Fp16Entry, PreserveEntry, TernaryCandidate};
use serde::{Deserialize, Serialize};

/// Default legacy router-name substrings used when no manifest is present
/// and [`crate::types::QuantizationConfig::router_patterns`] is empty.
///
/// Kept here (not in [`crate::core::stream`]) so all classification logic
/// lives in one place.
pub const LEGACY_DEFAULT_ROUTER_PATTERNS: &[&str] =
    &["router", "gate", "moe_gate", "expert_router", "routing"];

/// Outcome of classification for a single tensor.
///
/// The classification is precision-agnostic: [`crate::core::precision::decide`]
/// turns it into a concrete [`crate::types::TensorPrecision`] plus effective
/// GIF threshold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorClass {
    /// Tensor appeared in the manifest's `preserve` list — must keep its
    /// source precision (routing-critical layers, etc.).
    Preserve { reason: Option<String> },
    /// Tensor appeared in the manifest's `fp16` list **or** matched the
    /// legacy router heuristic when no manifest is present.
    Fp16 { reason: Option<String> },
    /// Tensor appeared in the manifest's `ternary_candidates` list with
    /// optional rank and per-tensor threshold override, **or** did not
    /// match the legacy router heuristic when no manifest is present
    /// (explicit ternary, not a `Default` fallthrough).
    TernaryCandidate {
        rank: Option<f32>,
        gif_threshold: Option<f32>,
    },
    /// No explicit manifest entry. Precision is taken from
    /// `manifest.defaults.precision`; absence of that field is a hard
    /// error ([`crate::error::AiOzempicError::MissingDefaultPrecision`]).
    Default,
}

/// Pluggable classification used by alignment.
///
/// The default implementation is manifest glob matching ([`classify`]).
/// A family that cannot be expressed as dissect globs can supply its own
/// type instead of forking [`crate::core::alignment::check_alignment`].
pub trait TensorClassifier {
    /// Classify one tensor name.
    fn classify_name(&self, name: &str) -> TensorClass;
}

impl TensorClassifier for DissectManifest {
    fn classify_name(&self, name: &str) -> TensorClass {
        classify(name, Some(self), &[])
    }
}

/// Classify `name` against the manifest (if any), otherwise fall back to
/// the legacy substring-router heuristic.
///
/// `legacy_patterns` is consulted only when `manifest.is_none()`; if the
/// slice is empty, [`LEGACY_DEFAULT_ROUTER_PATTERNS`] is used.
pub fn classify(
    name: &str,
    manifest: Option<&DissectManifest>,
    legacy_patterns: &[String],
) -> TensorClass {
    if let Some(m) = manifest {
        return classify_from_manifest(name, m);
    }
    classify_legacy(name, legacy_patterns)
}

fn classify_from_manifest(name: &str, manifest: &DissectManifest) -> TensorClass {
    // Precedence: preserve > fp16 > ternary_candidates > default.
    if let Some(entry) = find_match(name, &manifest.preserve, |e: &PreserveEntry| &e.name) {
        return TensorClass::Preserve {
            reason: entry.reason.clone(),
        };
    }
    if let Some(entry) = find_match(name, &manifest.fp16, |e: &Fp16Entry| &e.name) {
        return TensorClass::Fp16 {
            reason: entry.reason.clone(),
        };
    }
    if let Some(entry) = find_match(
        name,
        &manifest.ternary_candidates,
        |e: &TernaryCandidate| &e.name,
    ) {
        return TensorClass::TernaryCandidate {
            rank: entry.rank,
            gif_threshold: entry.gif_threshold,
        };
    }
    TensorClass::Default
}

fn classify_legacy(name: &str, legacy_patterns: &[String]) -> TensorClass {
    let hit = if legacy_patterns.is_empty() {
        LEGACY_DEFAULT_ROUTER_PATTERNS
            .iter()
            .any(|p| name.contains(p))
    } else {
        legacy_patterns.iter().any(|p| name.contains(p.as_str()))
    };
    if hit {
        TensorClass::Fp16 { reason: None }
    } else {
        // The no-manifest heuristic's policy is "ternary everything that is
        // not a router". Encode that as an explicit class so `Default` stays
        // reserved for unmatched *manifest* names, which fail closed.
        TensorClass::TernaryCandidate {
            rank: None,
            gif_threshold: None,
        }
    }
}

fn find_match<'a, T, F>(name: &str, entries: &'a [T], get_pattern: F) -> Option<&'a T>
where
    F: Fn(&T) -> &String,
{
    entries.iter().find(|e| glob_match(get_pattern(e), name))
}

/// Segment-anchored glob matcher.
///
/// Each segment (text between `.` separators) is matched independently.
/// Within a segment, the following wildcards are supported:
/// - `*` as a complete segment matches any single segment value.
/// - `prefix*` matches any segment starting with `prefix`.
/// - `*suffix` matches any segment ending with `suffix`.
///
/// Pattern and name must have the same number of segments.
///
/// Examples:
/// - `glob_match("blk.*.attn_router.weight", "blk.0.attn_router.weight")` → `true`
/// - `glob_match("blk.*.attn_router.weight", "blk.0.sub.attn_router.weight")` → `false`
/// - `glob_match("block_*.slot_11.router", "block_000.slot_11.router")` → `true`
/// - `glob_match("gate", "blk.0.ffn_gate.weight")` → `false`
pub fn glob_match(pattern: &str, name: &str) -> bool {
    let mut p_iter = pattern.split('.');
    let mut n_iter = name.split('.');
    loop {
        match (p_iter.next(), n_iter.next()) {
            (Some(p), Some(n)) => {
                if !segment_match(p, n) {
                    return false;
                }
            }
            (None, None) => return true,
            _ => return false,
        }
    }
}

fn segment_match(pattern: &str, value: &str) -> bool {
    if pattern == "*" {
        return true;
    }
    if pattern == value {
        return true;
    }
    if let Some(prefix) = pattern.strip_suffix('*') {
        return value.starts_with(prefix);
    }
    if let Some(suffix) = pattern.strip_prefix('*') {
        return value.ends_with(suffix);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::manifest::{
        DissectManifest, Fp16Entry, MANIFEST_NAME_CONVENTION_V1, MANIFEST_SCHEMA_VERSION,
        ManifestDefaults, ManifestModel, PreserveEntry, TernaryCandidate,
    };

    fn empty_manifest() -> DissectManifest {
        DissectManifest {
            schema: "xai-dissect.manifest".into(),
            schema_version: MANIFEST_SCHEMA_VERSION,
            model: ManifestModel {
                family: "grok-1".into(),
                source: "xai-org/grok-1".into(),
                tensor_name_convention: MANIFEST_NAME_CONVENTION_V1.into(),
            },
            produced_by: None,
            defaults: ManifestDefaults::default(),
            preserve: vec![],
            fp16: vec![],
            ternary_candidates: vec![],
            blocks: vec![],
        }
    }

    // -------- glob_match --------

    #[test]
    fn glob_exact_match() {
        assert!(glob_match(
            "blk.0.attn_router.weight",
            "blk.0.attn_router.weight"
        ));
    }

    #[test]
    fn glob_single_segment_wildcard() {
        assert!(glob_match(
            "blk.*.attn_router.weight",
            "blk.0.attn_router.weight"
        ));
        assert!(glob_match(
            "blk.*.attn_router.weight",
            "blk.42.attn_router.weight"
        ));
    }

    #[test]
    fn glob_wildcard_does_not_cross_segments() {
        assert!(!glob_match(
            "blk.*.attn_router.weight",
            "blk.0.sub.attn_router.weight"
        ));
    }

    #[test]
    fn glob_rejects_substring_like_gate_false_positive() {
        // The legacy 'gate' substring heuristic would match this; the
        // glob matcher must not.
        assert!(!glob_match("gate", "blk.0.ffn_gate.weight"));
    }

    #[test]
    fn glob_rejects_different_segment_counts() {
        assert!(!glob_match("a.b.c", "a.b"));
        assert!(!glob_match("a.b", "a.b.c"));
    }

    #[test]
    fn glob_prefix_wildcard_matches_block_index() {
        assert!(glob_match(
            "block_*.slot_11.router",
            "block_000.slot_11.router"
        ));
        assert!(glob_match(
            "block_*.slot_11.router",
            "block_63.slot_11.router"
        ));
    }

    #[test]
    fn glob_prefix_wildcard_requires_prefix() {
        assert!(!glob_match(
            "block_*.slot_11.router",
            "blk_000.slot_11.router"
        ));
    }

    #[test]
    fn glob_prefix_wildcard_matches_expert_gate() {
        assert!(glob_match(
            "block_*.slot_00.moe_expert.gate",
            "block_000.slot_00.moe_expert.gate"
        ));
    }

    #[test]
    fn dissect_manifest_implements_tensor_classifier() {
        let mut m = empty_manifest();
        m.preserve.push(PreserveEntry {
            name: "blk.*.attn_router.weight".into(),
            reason: Some("routing-critical".into()),
        });
        assert!(matches!(
            m.classify_name("blk.0.attn_router.weight"),
            TensorClass::Preserve { .. }
        ));
        assert!(matches!(
            m.classify_name("blk.0.ffn_up.weight"),
            TensorClass::Default
        ));
    }

    // -------- classify (manifest path) --------

    #[test]
    fn manifest_precedence_preserve_wins_over_fp16() {
        let mut m = empty_manifest();
        // Both lists contain a matching pattern; preserve must win.
        m.preserve.push(PreserveEntry {
            name: "blk.*.attn_router.weight".into(),
            reason: Some("routing-critical".into()),
        });
        m.fp16.push(Fp16Entry {
            name: "blk.*.attn_router.weight".into(),
            reason: Some("legacy".into()),
        });
        let cls = classify("blk.0.attn_router.weight", Some(&m), &[]);
        assert!(matches!(cls, TensorClass::Preserve { .. }), "got {cls:?}");
    }

    #[test]
    fn manifest_precedence_fp16_wins_over_ternary() {
        let mut m = empty_manifest();
        m.fp16.push(Fp16Entry {
            name: "blk.0.w.weight".into(),
            reason: None,
        });
        m.ternary_candidates.push(TernaryCandidate {
            name: "blk.0.w.weight".into(),
            rank: Some(0.9),
            gif_threshold: None,
        });
        let cls = classify("blk.0.w.weight", Some(&m), &[]);
        assert!(matches!(cls, TensorClass::Fp16 { .. }), "got {cls:?}");
    }

    #[test]
    fn manifest_ternary_candidate_fields_propagate() {
        let mut m = empty_manifest();
        m.ternary_candidates.push(TernaryCandidate {
            name: "blk.0.ffn_up.weight".into(),
            rank: Some(0.98),
            gif_threshold: Some(0.04),
        });
        let cls = classify("blk.0.ffn_up.weight", Some(&m), &[]);
        match cls {
            TensorClass::TernaryCandidate {
                rank,
                gif_threshold,
            } => {
                assert_eq!(rank, Some(0.98));
                assert_eq!(gif_threshold, Some(0.04));
            }
            other => panic!("expected TernaryCandidate, got {other:?}"),
        }
    }

    #[test]
    fn manifest_unmatched_name_is_default() {
        let m = empty_manifest();
        let cls = classify("blk.0.ffn_up.weight", Some(&m), &[]);
        assert!(matches!(cls, TensorClass::Default), "got {cls:?}");
    }

    // -------- classify (legacy path) --------

    #[test]
    fn legacy_default_substrings_match_router_names() {
        assert!(matches!(
            classify("blk.0.moe_gate.weight", None, &[]),
            TensorClass::Fp16 { .. }
        ));
        assert!(matches!(
            classify("model.layers.4.expert_router.weight", None, &[]),
            TensorClass::Fp16 { .. }
        ));
        assert!(matches!(
            classify("transformer.h.1.routing.weight", None, &[]),
            TensorClass::Fp16 { .. }
        ));
    }

    #[test]
    fn legacy_heuristic_classifies_non_routers_as_ternary() {
        // The no-manifest heuristic's policy is explicit ternary for
        // everything that is not a router — not TensorClass::Default,
        // which now fail-closes in precision::decide (GH #92 / RM-796).
        // Note: with the legacy heuristic, 'ffn_gate' false-matches
        // 'gate'. That's a known weakness — see the manifest path for
        // the fix. This test documents current legacy behavior.
        assert!(matches!(
            classify("blk.0.ffn_down.weight", None, &[]),
            TensorClass::TernaryCandidate { .. }
        ));
        assert!(matches!(
            classify("blk.0.ffn_up.weight", None, &[]),
            TensorClass::TernaryCandidate { .. }
        ));
    }

    #[test]
    fn legacy_custom_patterns_override_defaults() {
        let patterns = vec!["special_router".to_string()];
        assert!(matches!(
            classify("blk.0.special_router.weight", None, &patterns),
            TensorClass::Fp16 { .. }
        ));
        // Default 'gate' is not consulted when a custom list is given.
        assert!(matches!(
            classify("blk.0.gate.weight", None, &patterns),
            TensorClass::TernaryCandidate { .. }
        ));
    }
}
