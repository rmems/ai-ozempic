//! Precision policy — turn a [`crate::core::selection::TensorClass`] into a
//! concrete [`crate::types::TensorPrecision`] and an effective GIF
//! threshold.
//!
//! Threshold resolution order:
//! 1. Per-tensor `gif_threshold` carried on a `TernaryCandidate` — explicit
//!    manifest authoring always wins.
//! 2. SAAQ-derived `gif_threshold` from [`QuantizationConfig::saaq_tau_map`]
//!    (looked up by tensor name; only consulted by [`decide_for_tensor`]).
//! 3. `manifest.defaults.gif_threshold` if set.
//! 4. `config.gif_threshold` (always present).
//!
//! Precision tier resolution:
//! - `TensorClass::Preserve`          → [`TensorPrecision::Preserve`]
//!   (FP16-at-rest in GOZ1 v1; semantically distinct from `Fp16`,
//!   identical on disk — see the `TensorPrecision::Preserve` docs).
//! - `TensorClass::Fp16`              → [`TensorPrecision::Fp16`]
//! - `TensorClass::TernaryCandidate`  → [`TensorPrecision::TernarySnn`]
//! - `TensorClass::Default`           → parsed from
//!   `manifest.defaults.precision`. Absence of a manifest, or of that
//!   field, is [`AiOzempicError::MissingDefaultPrecision`] — not a
//!   silent ternary fallback.
//!
//! Unknown `defaults.precision` strings are a **hard failure**
//! ([`AiOzempicError::ManifestInvalidPrecision`]) to match the rest of
//! the manifest validation story.

use crate::{
    core::{manifest::DissectManifest, selection::TensorClass},
    error::{AiOzempicError, Result},
    types::{QuantizationConfig, TensorPrecision},
};

/// Decide `(precision, effective_gif_threshold)` for a single tensor.
///
/// Equivalent to [`decide_for_tensor`] with no tensor name, so the optional
/// [`QuantizationConfig::saaq_tau_map`] source is not consulted. Pack-side
/// callers should prefer [`decide_for_tensor`] so SAAQ-derived per-tensor
/// thresholds apply.
pub fn decide(
    class: &TensorClass,
    manifest: Option<&DissectManifest>,
    config: &QuantizationConfig,
) -> Result<(TensorPrecision, f32)> {
    decide_for_tensor("", class, manifest, config)
}

/// [`decide`] with the tensor name, enabling the SAAQ-derived threshold
/// source (`config.saaq_tau_map`). SAAQ entries fill the per-tensor
/// `gif_threshold` slot: they apply only where the manifest carried no
/// explicit `ternary_candidates[].gif_threshold`, and outrank
/// `manifest.defaults` / `config.gif_threshold`.
pub fn decide_for_tensor(
    tensor_name: &str,
    class: &TensorClass,
    manifest: Option<&DissectManifest>,
    config: &QuantizationConfig,
) -> Result<(TensorPrecision, f32)> {
    let precision = match class {
        TensorClass::Preserve { .. } => TensorPrecision::Preserve,
        TensorClass::Fp16 { .. } => TensorPrecision::Fp16,
        TensorClass::TernaryCandidate { .. } => TensorPrecision::TernarySnn,
        TensorClass::Default => resolve_default_precision(manifest)?,
    };
    let threshold = resolve_threshold(tensor_name, class, manifest, config)?;
    Ok((precision, threshold))
}

fn resolve_default_precision(manifest: Option<&DissectManifest>) -> Result<TensorPrecision> {
    let Some(m) = manifest else {
        return Err(AiOzempicError::MissingDefaultPrecision);
    };
    match m.defaults.precision.as_deref() {
        None => Err(AiOzempicError::MissingDefaultPrecision),
        Some(s) => parse_precision_str(s),
    }
}

fn resolve_threshold(
    tensor_name: &str,
    class: &TensorClass,
    manifest: Option<&DissectManifest>,
    config: &QuantizationConfig,
) -> Result<f32> {
    let raw = if let TensorClass::TernaryCandidate {
        gif_threshold: Some(t),
        ..
    } = class
    {
        *t
    } else if let Some(t) = config
        .saaq_tau_map
        .as_ref()
        .and_then(|map| map.lookup(tensor_name))
    {
        t
    } else if let Some(m) = manifest
        && let Some(t) = m.defaults.gif_threshold
    {
        t
    } else {
        config.gif_threshold
    };
    // Manifest JSON and CLI can both supply thresholds; reject non-finite / negative
    // before quantize_f32 applies overlapping gates (Codex on #43).
    crate::types::validate_gif_threshold(raw).map_err(AiOzempicError::InvalidConfig)?;
    Ok(raw)
}

/// Parse a manifest precision string into a concrete
/// [`TensorPrecision`] tier.
///
/// Accepted values: `ternary_snn`, `fp16`, `preserve`.
pub fn parse_precision_str(s: &str) -> Result<TensorPrecision> {
    match s {
        "ternary_snn" => Ok(TensorPrecision::TernarySnn),
        "fp16" => Ok(TensorPrecision::Fp16),
        "preserve" => Ok(TensorPrecision::Preserve),
        other => Err(AiOzempicError::ManifestInvalidPrecision {
            got: other.to_string(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::test_support::manifest_with_defaults;

    fn config_with_threshold(t: f32) -> QuantizationConfig {
        QuantizationConfig {
            gif_threshold: t,
            ..Default::default()
        }
    }

    #[test]
    fn parse_precision_accepts_known_tiers() {
        assert_eq!(
            parse_precision_str("ternary_snn").unwrap(),
            TensorPrecision::TernarySnn
        );
        assert_eq!(parse_precision_str("fp16").unwrap(), TensorPrecision::Fp16);
        assert_eq!(
            parse_precision_str("preserve").unwrap(),
            TensorPrecision::Preserve
        );
    }

    #[test]
    fn parse_precision_hard_fails_on_unknown() {
        match parse_precision_str("mystery_tier") {
            Err(AiOzempicError::ManifestInvalidPrecision { got }) => {
                assert_eq!(got, "mystery_tier");
            }
            other => panic!("expected ManifestInvalidPrecision, got {other:?}"),
        }
    }

    #[test]
    fn preserve_class_maps_to_preserve_precision() {
        let config = config_with_threshold(0.05);
        let cls = TensorClass::Preserve { reason: None };
        let (p, _) = decide(&cls, None, &config).unwrap();
        assert_eq!(p, TensorPrecision::Preserve);
    }

    #[test]
    fn fp16_class_maps_to_fp16_precision() {
        let config = config_with_threshold(0.05);
        let cls = TensorClass::Fp16 { reason: None };
        let (p, _) = decide(&cls, None, &config).unwrap();
        assert_eq!(p, TensorPrecision::Fp16);
    }

    #[test]
    fn ternary_candidate_maps_to_ternary_snn() {
        let config = config_with_threshold(0.05);
        let cls = TensorClass::TernaryCandidate {
            rank: Some(0.9),
            gif_threshold: None,
        };
        let (p, _) = decide(&cls, None, &config).unwrap();
        assert_eq!(p, TensorPrecision::TernarySnn);
    }

    #[test]
    fn candidate_threshold_overrides_manifest_default() {
        let config = config_with_threshold(0.05);
        let m = manifest_with_defaults(None, Some(0.08));
        let cls = TensorClass::TernaryCandidate {
            rank: None,
            gif_threshold: Some(0.03),
        };
        let (_, t) = decide(&cls, Some(&m), &config).unwrap();
        assert_eq!(t, 0.03);
    }

    #[test]
    fn manifest_default_threshold_overrides_config_default() {
        let config = config_with_threshold(0.05);
        let m = manifest_with_defaults(Some("ternary_snn"), Some(0.08));
        let cls = TensorClass::Default;
        let (_, t) = decide(&cls, Some(&m), &config).unwrap();
        assert_eq!(t, 0.08);
    }

    #[test]
    fn config_default_wins_when_no_overrides() {
        let config = config_with_threshold(0.05);
        let cls = TensorClass::TernaryCandidate {
            rank: None,
            gif_threshold: None,
        };
        let (_, t) = decide(&cls, None, &config).unwrap();
        assert_eq!(t, 0.05);
    }

    #[test]
    fn manifest_default_precision_applies_to_default_class() {
        let config = config_with_threshold(0.05);
        let m = manifest_with_defaults(Some("preserve"), None);
        let (p, _) = decide(&TensorClass::Default, Some(&m), &config).unwrap();
        assert_eq!(p, TensorPrecision::Preserve);
    }

    #[test]
    fn default_class_without_manifest_is_missing_default_precision() {
        let config = config_with_threshold(0.05);
        let err = decide(&TensorClass::Default, None, &config).unwrap_err();
        assert!(
            matches!(err, AiOzempicError::MissingDefaultPrecision),
            "got {err:?}"
        );
    }

    #[test]
    fn default_class_without_defaults_precision_is_missing_default_precision() {
        let config = config_with_threshold(0.05);
        let m = manifest_with_defaults(None, None);
        let err = decide(&TensorClass::Default, Some(&m), &config).unwrap_err();
        assert!(
            matches!(err, AiOzempicError::MissingDefaultPrecision),
            "got {err:?}"
        );
    }

    #[test]
    fn unknown_defaults_precision_bubbles_as_typed_error() {
        let config = config_with_threshold(0.05);
        let m = manifest_with_defaults(Some("bogus"), None);
        let err = decide(&TensorClass::Default, Some(&m), &config).unwrap_err();
        assert!(
            matches!(err, AiOzempicError::ManifestInvalidPrecision { .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn negative_manifest_gif_threshold_rejected() {
        let config = config_with_threshold(0.05);
        let m = manifest_with_defaults(Some("preserve"), Some(-0.5));
        let err = decide(&TensorClass::Default, Some(&m), &config).unwrap_err();
        assert!(
            matches!(err, AiOzempicError::InvalidConfig(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn negative_per_tensor_gif_threshold_rejected() {
        let config = config_with_threshold(0.05);
        let cls = TensorClass::TernaryCandidate {
            rank: None,
            gif_threshold: Some(-1.0),
        };
        let err = decide(&cls, None, &config).unwrap_err();
        assert!(
            matches!(err, AiOzempicError::InvalidConfig(_)),
            "got {err:?}"
        );
    }
}
