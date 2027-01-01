use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::core::inventory::ModelInventory;
use crate::core::manifest::{
    DissectManifest, Fp16Entry, PreserveEntry, uses_exact_inventory_counts,
};
use crate::core::selection::TensorClass;
use crate::error::{AiOzempicError, Result};
use crate::types::{QuantizationConfig, TensorPrecision};

/// Orchestration-level verb for a planned tensor transform.
///
/// This is not a 1:1 map of [`crate::core::backend::BackendKernel`] methods:
/// wrapping an already-quantized source is an artifact-path operation, not a
/// kernel. Convert and quantize map onto real `BackendKernel` methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationKind {
    /// Ternary-quantize floating-point source weights
    /// ([`crate::core::backend::BackendKernel::quantize_f32`]).
    QuantizeTernary,
    /// Convert floating-point source to FP16 bytes
    /// ([`crate::core::backend::BackendKernel::convert_f32_to_f16_bytes`]).
    ConvertFp16,
    /// Wrap an already-quantized (typically int8) payload without re-quantizing.
    WrapExistingQuantized,
}

impl OperationKind {
    /// Manifest / JSON / artifact-policy spelling of this verb.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::QuantizeTernary => "quantize_ternary",
            Self::ConvertFp16 => "convert_fp16",
            Self::WrapExistingQuantized => "wrap_existing_quantized",
        }
    }

    /// Wrap vs re-quantize from a single source dtype.
    ///
    /// Unknown dtypes fail closed rather than guessing from a glob substring.
    pub fn for_ternary_source_dtype(dtype: &str) -> Result<Self> {
        if is_already_quantized_dtype(dtype) {
            Ok(Self::WrapExistingQuantized)
        } else if is_float_source_dtype(dtype) {
            Ok(Self::QuantizeTernary)
        } else {
            Err(AiOzempicError::MixedInventoryDtype {
                pattern: format!("dtype={dtype}"),
            })
        }
    }
}

impl std::fmt::Display for OperationKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// True when the source is already a quantized integer payload (wrap, don't
/// re-quantize). Inventory uses `i8`; the artifact planner uses `int8`.
pub fn is_already_quantized_dtype(dtype: &str) -> bool {
    matches!(dtype, "i8" | "int8" | "u8")
}

fn is_float_source_dtype(dtype: &str) -> bool {
    matches!(dtype, "f32" | "f16" | "bf16" | "fp16")
}

/// A single planned backend kernel invocation derived from a manifest rule.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedKernelCall {
    /// Glob pattern or concrete tensor name from the manifest.
    pub matcher: String,
    /// Orchestration verb this rule would execute.
    pub operation: OperationKind,
    /// Classification outcome.
    pub class: TensorClass,
    /// Resolved precision.
    pub precision: TensorPrecision,
    /// Effective GIF threshold (meaningful for ternary).
    pub gif_threshold: f32,
    /// Estimated tensor count this rule covers (from the provided
    /// [`crate::core::inventory::ModelInventory`]).
    pub estimated_tensor_count: usize,
}

/// Coverage analysis against the provided [`crate::core::inventory::ModelInventory`].
#[derive(Debug, Clone)]
pub struct CoverageSummary {
    /// How many tensors each operation is planned to handle.
    pub by_operation: BTreeMap<OperationKind, usize>,
    /// Total tensors covered by manifest rules.
    pub covered_by_rules: usize,
    /// Total tensors in the supplied inventory.
    pub inventory_total: usize,
    /// Match status.
    pub inventory_coverage: CoverageStatus,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CoverageStatus {
    Full,
    Partial { missing: usize },
    OverComplete { extra: usize },
}

struct PlanAccum<'a> {
    rule_plans: &'a mut Vec<PlannedKernelCall>,
    by_operation: &'a mut BTreeMap<OperationKind, usize>,
    covered_by_rules: &'a mut usize,
    claimed_exact_names: &'a mut HashSet<String>,
}

impl PlanAccum<'_> {
    fn record(&mut self, plan: PlannedKernelCall) {
        *self.by_operation.entry(plan.operation).or_insert(0) += plan.estimated_tensor_count;
        *self.covered_by_rules += plan.estimated_tensor_count;
        self.rule_plans.push(plan);
    }
}

trait NamedReasonRule {
    fn name(&self) -> &str;
    fn reason(&self) -> Option<String>;
}

impl NamedReasonRule for PreserveEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn reason(&self) -> Option<String> {
        self.reason.clone()
    }
}

impl NamedReasonRule for Fp16Entry {
    fn name(&self) -> &str {
        &self.name
    }

    fn reason(&self) -> Option<String> {
        self.reason.clone()
    }
}

fn plan_rules<I, Rule, F>(
    inventory: &I,
    manifest: &DissectManifest,
    rules: &[Rule],
    accum: &mut PlanAccum<'_>,
    mut planned_rule: F,
) -> Result<()>
where
    I: ModelInventory,
    F: FnMut(
        &Rule,
        &HashSet<String>,
    ) -> Result<(String, TensorClass, OperationKind, TensorPrecision, f32)>,
{
    for rule in rules {
        let (matcher, class, operation, precision, gif_threshold) =
            planned_rule(rule, accum.claimed_exact_names)?;
        let estimated = estimate_tensor_count_for_manifest(
            inventory,
            manifest,
            &matcher,
            accum.claimed_exact_names,
        );
        accum.record(PlannedKernelCall {
            matcher,
            operation,
            class,
            precision,
            gif_threshold,
            estimated_tensor_count: estimated,
        });
    }
    Ok(())
}

fn plan_preserve_rules<I: ModelInventory>(
    inventory: &I,
    manifest: &DissectManifest,
    config: &QuantizationConfig,
    accum: &mut PlanAccum<'_>,
) -> Result<()> {
    plan_convert_fp16_rules(
        inventory,
        manifest,
        config,
        &manifest.preserve,
        accum,
        TensorPrecision::Preserve,
        |reason| TensorClass::Preserve { reason },
    )
}

fn plan_fp16_rules<I: ModelInventory>(
    inventory: &I,
    manifest: &DissectManifest,
    config: &QuantizationConfig,
    accum: &mut PlanAccum<'_>,
) -> Result<()> {
    plan_convert_fp16_rules(
        inventory,
        manifest,
        config,
        &manifest.fp16,
        accum,
        TensorPrecision::Fp16,
        |reason| TensorClass::Fp16 { reason },
    )
}

fn plan_convert_fp16_rules<I, Rule, F>(
    inventory: &I,
    manifest: &DissectManifest,
    config: &QuantizationConfig,
    rules: &[Rule],
    accum: &mut PlanAccum<'_>,
    precision: TensorPrecision,
    class_from_reason: F,
) -> Result<()>
where
    I: ModelInventory,
    Rule: NamedReasonRule,
    F: Fn(Option<String>) -> TensorClass,
{
    plan_rules(inventory, manifest, rules, accum, |entry, _| {
        let class = class_from_reason(entry.reason());
        let (_, gif_threshold) = resolve_precision(entry.name(), &class, manifest, config)?;
        Ok((
            entry.name().to_string(),
            class,
            OperationKind::ConvertFp16,
            precision,
            gif_threshold,
        ))
    })
}

fn plan_ternary_rules<I: ModelInventory>(
    inventory: &I,
    manifest: &DissectManifest,
    config: &QuantizationConfig,
    accum: &mut PlanAccum<'_>,
) -> Result<()> {
    plan_rules(
        inventory,
        manifest,
        &manifest.ternary_candidates,
        accum,
        |entry, claimed_exact_names| {
            let class = TensorClass::TernaryCandidate {
                rank: entry.rank,
                gif_threshold: entry.gif_threshold,
            };
            // SAAQ τ applies here only when a map pattern matches this rule's
            // name; a map that subdivides one rule into several τ values is
            // still applied per-tensor at pack time (v3 tensor rows are
            // authoritative) — see core::saaq's dry-run caveat.
            let (_, gif_threshold) = resolve_precision(&entry.name, &class, manifest, config)?;
            let operation =
                ternary_operation_from_inventory(inventory, &entry.name, claimed_exact_names)?;
            Ok((
                entry.name.clone(),
                class,
                operation,
                TensorPrecision::TernarySnn,
                gif_threshold,
            ))
        },
    )
}

/// Wrap vs re-quantize from matching inventory dtypes, never from a glob
/// substring. No matches (legacy V1 names against a structural inventory)
/// default to quantize, which is the float-stream path.
fn ternary_operation_from_inventory<I: ModelInventory>(
    inventory: &I,
    pattern: &str,
    claimed_exact_names: &HashSet<String>,
) -> Result<OperationKind> {
    let mut saw_quantized = false;
    let mut saw_float = false;
    let mut saw_other = false;
    for tensor in inventory.tensors() {
        if !crate::core::selection::glob_match(pattern, &tensor.structural_name)
            || claimed_exact_names.contains(&tensor.structural_name)
        {
            continue;
        }
        if is_already_quantized_dtype(tensor.dtype) {
            saw_quantized = true;
        } else if is_float_source_dtype(tensor.dtype) {
            saw_float = true;
        } else {
            saw_other = true;
        }
    }
    match (saw_quantized, saw_float, saw_other) {
        (true, false, false) => Ok(OperationKind::WrapExistingQuantized),
        (false, true, false) | (false, false, false) => Ok(OperationKind::QuantizeTernary),
        _ => Err(AiOzempicError::MixedInventoryDtype {
            pattern: pattern.to_string(),
        }),
    }
}

fn calculate_coverage(covered: usize, total: usize) -> CoverageStatus {
    if covered == total {
        CoverageStatus::Full
    } else if covered < total {
        CoverageStatus::Partial {
            missing: total - covered,
        }
    } else {
        CoverageStatus::OverComplete {
            extra: covered - total,
        }
    }
}

fn plan_default_rule<I: ModelInventory>(
    inventory: &I,
    manifest: &DissectManifest,
    config: &QuantizationConfig,
    accum: &mut PlanAccum<'_>,
) -> Result<()> {
    // Non-V1 conventions fail closed at pack time; filling holes here would
    // report CoverageStatus::Full for a profile that `run_quantization`
    // immediately rejects (Codex P2 on PR #138 / GH #32).
    if manifest.unmatched_tensors_fail_closed() {
        return Ok(());
    }
    let inventory_total = inventory.total_tensors();
    let default_estimated = inventory_total.saturating_sub(*accum.covered_by_rules);
    if default_estimated == 0 {
        return Ok(());
    }
    let default_class = TensorClass::Default;
    // `<defaults>` covers every unclassified tensor, so the row reports the
    // manifest/CLI baseline. SAAQ-derived per-tensor values still apply at
    // pack time; the plan cannot name them at rule granularity (core::saaq).
    let (precision, gif_threshold) =
        resolve_precision("<defaults>", &default_class, manifest, config)?;
    let operation = match precision {
        TensorPrecision::TernarySnn => OperationKind::QuantizeTernary,
        TensorPrecision::Fp16 | TensorPrecision::Preserve => OperationKind::ConvertFp16,
    };
    accum.record(PlannedKernelCall {
        matcher: "<defaults>".to_string(),
        operation,
        class: default_class,
        precision,
        gif_threshold,
        estimated_tensor_count: default_estimated,
    });
    Ok(())
}

/// Top-level dry-run output.
#[derive(Debug, Clone)]
pub struct DryRunReport {
    /// Per-rule planned kernel calls.
    pub rule_plans: Vec<PlannedKernelCall>,
    /// Aggregate coverage analysis.
    pub coverage: CoverageSummary,
    /// Projected backend-handled tensor count.
    pub backend_handled_total: usize,
}

impl DryRunReport {
    pub fn summary(&self) -> String {
        format!(
            "DryRunReport: {rules} rules, {total} tensors planned, \
             {handled} backend-handled, coverage={cov:?}",
            rules = self.rule_plans.len(),
            total = self.coverage.covered_by_rules,
            handled = self.backend_handled_total,
            cov = self.coverage.inventory_coverage,
        )
    }
}

/// Plans which orchestration verbs each manifest rule would produce.
///
/// The planner reads a dissect-style manifest, classifies every rule
/// (preserve / fp16 / ternary_candidates / defaults) through the existing
/// selection pipeline, and maps each to an [`OperationKind`]. Wrap vs
/// re-quantize is decided from inventory dtype, not glob substrings.
/// The result can be validated against the caller's [`ModelInventory`]
/// to ensure full coverage.
pub struct DryRunPlanner;

impl DryRunPlanner {
    /// Walk every classification rule in the manifest and produce a
    /// `DryRunReport` mapping each rule to its planned operation.
    ///
    /// The `inventory` parameter provides model-specific tensor counts for
    /// accurate per-rule estimates. For any convention other than legacy V1
    /// `blk.*`, counts are taken exactly from the inventory; V1 still uses a
    /// wildcard heuristic.
    pub fn plan<I: ModelInventory>(
        inventory: &I,
        manifest: &DissectManifest,
        config: &QuantizationConfig,
    ) -> Result<DryRunReport> {
        let mut rule_plans = Vec::new();
        let mut by_operation: BTreeMap<OperationKind, usize> = BTreeMap::new();
        let mut covered_by_rules = 0usize;

        let mut claimed_exact_names = HashSet::new();
        let mut accum = PlanAccum {
            rule_plans: &mut rule_plans,
            by_operation: &mut by_operation,
            covered_by_rules: &mut covered_by_rules,
            claimed_exact_names: &mut claimed_exact_names,
        };
        Self::plan_all_rules(inventory, manifest, config, &mut accum)?;

        let inventory_coverage = calculate_coverage(covered_by_rules, inventory.total_tensors());
        let backend_handled_total = by_operation.values().sum();

        Ok(DryRunReport {
            rule_plans,
            coverage: CoverageSummary {
                by_operation,
                covered_by_rules,
                inventory_total: inventory.total_tensors(),
                inventory_coverage,
            },
            backend_handled_total,
        })
    }

    fn plan_all_rules<I: ModelInventory>(
        inventory: &I,
        manifest: &DissectManifest,
        config: &QuantizationConfig,
        accum: &mut PlanAccum<'_>,
    ) -> Result<()> {
        plan_preserve_rules(inventory, manifest, config, accum)?;
        plan_fp16_rules(inventory, manifest, config, accum)?;
        plan_ternary_rules(inventory, manifest, config, accum)?;
        plan_default_rule(inventory, manifest, config, accum)
    }

    /// Produce a machine-readable JSON mapping from rule matcher to planned
    /// operation, suitable for comparison with xai-dissect artifacts.
    pub fn planned_backend_calls_json(
        report: &DryRunReport,
    ) -> BTreeMap<String, serde_json::Value> {
        let mut map = BTreeMap::new();
        for plan in &report.rule_plans {
            map.insert(
                plan.matcher.clone(),
                serde_json::json!({
                    "operation": plan.operation,
                    "precision": plan.precision,
                    "gif_threshold": plan.gif_threshold,
                    "estimated_tensor_count": plan.estimated_tensor_count,
                    "class": format!("{:?}", plan.class),
                }),
            );
        }
        map.insert(
            "__coverage__".to_string(),
            serde_json::json!({
                "by_operation": report.coverage.by_operation,
                "covered_by_rules": report.coverage.covered_by_rules,
                "inventory_total": report.coverage.inventory_total,
                "coverage": format!("{:?}", report.coverage.inventory_coverage),
                "backend_handled_total": report.backend_handled_total,
            }),
        );
        map
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn resolve_precision(
    name: &str,
    class: &TensorClass,
    manifest: &DissectManifest,
    config: &QuantizationConfig,
) -> Result<(TensorPrecision, f32)> {
    crate::core::precision::decide_for_tensor(name, class, Some(manifest), config)
}

/// Heuristically estimate how many concrete tensors a single glob pattern
/// matches under the legacy V1 `blk.*` naming convention.
///
/// For every other accepted convention the planner uses exact counts from
/// [`ModelInventory::count_matching`] instead.
fn estimate_tensor_count<I: ModelInventory>(inventory: &I, pattern: &str) -> usize {
    // Wildcard patterns like "blk.*.ffn_up.weight" could match one tensor
    // per block. Exact names count as 1. Scale the wildcard multiplier from
    // unique block ids on the inventory (Grok-1's 64 blocks → 64/8 = 8,
    // matching the historical heuristic).
    let star_count = pattern.matches('*').count();
    match star_count {
        0 => 1,
        _ => {
            let mut unique_blocks = std::collections::HashSet::new();
            for t in inventory.tensors() {
                if let Some(b) = t.block {
                    unique_blocks.insert(b);
                }
            }
            let num_blocks = unique_blocks.len();
            let multiplier = if num_blocks > 0 {
                (num_blocks / 8).max(1)
            } else {
                8
            };
            multiplier * star_count
        }
    }
}

fn estimate_tensor_count_for_manifest<I: ModelInventory>(
    inventory: &I,
    manifest: &DissectManifest,
    pattern: &str,
    claimed_exact_names: &mut HashSet<String>,
) -> usize {
    if !uses_exact_inventory_counts(&manifest.model.tensor_name_convention) {
        return estimate_tensor_count(inventory, pattern);
    }

    inventory
        .tensors()
        .iter()
        .filter(|tensor| crate::core::selection::glob_match(pattern, &tensor.structural_name))
        .filter(|tensor| claimed_exact_names.insert(tensor.structural_name.clone()))
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::alignment::embedded_grok1_structural_manifest;
    use crate::core::alignment::plan_structural_manifest;
    use crate::core::grok1_inventory::Grok1Inventory;
    use crate::core::inventory::{InventoryTensor, VecInventory};
    use crate::core::manifest::MANIFEST_NAME_CONVENTION_V2;
    use crate::types::{GROK1_TENSOR_TOTAL, QuantizationConfig};

    #[test]
    fn structural_manifest_router_rule_counts_exactly_64() {
        let m = embedded_grok1_structural_manifest();
        assert_eq!(m.model.tensor_name_convention, MANIFEST_NAME_CONVENTION_V2);

        // The single router rule must count 64 (one per block), not the legacy 8.
        let router_rule = m
            .preserve
            .iter()
            .find(|e| e.name.contains("router"))
            .expect("structural manifest has router preserve rule");
        let mut claimed_exact_names = HashSet::new();
        let count = estimate_tensor_count_for_manifest(
            &Grok1Inventory::full(),
            m,
            &router_rule.name,
            &mut claimed_exact_names,
        );
        assert_eq!(
            count, 64,
            "router rule should count 64 via inventory, got {count}"
        );
    }

    #[test]
    fn structural_manifest_dry_run_covers_all_770_or_reports_reasonable_default() {
        let report = plan_structural_manifest();

        // With exact counts, covered_by_rules should be much closer to 770 than the old
        // heuristic (which produced ~8 per rule + 672+ in <defaults>).
        let covered = report.coverage.covered_by_rules;
        assert!(
            covered >= 700,
            "structural manifest dry-run should cover most of 770 via exact globs, got {covered}"
        );
        assert_eq!(report.coverage.inventory_total, GROK1_TENSOR_TOTAL);
    }

    #[test]
    fn preserve_rules_map_to_convert_fp16() {
        let report = plan_structural_manifest();

        for plan in &report.rule_plans {
            if matches!(plan.class, TensorClass::Preserve { .. }) {
                assert_eq!(
                    plan.operation,
                    OperationKind::ConvertFp16,
                    "preserve rule '{}' should use ConvertFp16, got {}",
                    plan.matcher,
                    plan.operation
                );
            }
        }
    }

    #[test]
    fn ternary_i8_inventory_rules_map_to_wrap() {
        let report = plan_structural_manifest();

        for plan in &report.rule_plans {
            if plan.matcher.contains("moe_expert") || plan.matcher.contains("attn_proj_i8") {
                assert_eq!(
                    plan.operation,
                    OperationKind::WrapExistingQuantized,
                    "i8 ternary rule '{}' should wrap, got {}",
                    plan.matcher,
                    plan.operation
                );
            }
        }
    }

    #[test]
    fn ternary_embedding_maps_to_quantize_ternary() {
        let report = plan_structural_manifest();

        let embedding_plan = report
            .rule_plans
            .iter()
            .find(|p| p.matcher.contains("token_embedding"))
            .expect("embedding rule should exist");
        assert_eq!(
            embedding_plan.operation,
            OperationKind::QuantizeTernary,
            "embedding should use QuantizeTernary, got {}",
            embedding_plan.operation
        );
    }

    #[test]
    fn default_rule_uses_manifest_default_precision() {
        let report = plan_structural_manifest();

        let default_plan = report.rule_plans.iter().find(|p| p.matcher == "<defaults>");
        if let Some(plan) = default_plan {
            match plan.operation {
                OperationKind::QuantizeTernary | OperationKind::ConvertFp16 => {}
                other => {
                    panic!("default rule should use QuantizeTernary or ConvertFp16, got {other}")
                }
            }
        } else {
            assert_eq!(
                report.coverage.inventory_coverage,
                CoverageStatus::Full,
                "no <defaults> rule should only be absent when coverage is Full"
            );
        }
    }

    #[test]
    fn coverage_full_when_rules_cover_all_770() {
        let report = plan_structural_manifest();

        assert_eq!(
            report.coverage.inventory_coverage,
            CoverageStatus::Full,
            "structural manifest should produce CoverageStatus::Full"
        );
    }

    #[test]
    fn by_operation_sums_to_backend_handled_total() {
        let report = plan_structural_manifest();

        let sum: usize = report.coverage.by_operation.values().sum();
        assert_eq!(
            sum, report.backend_handled_total,
            "by_operation values should sum to backend_handled_total"
        );
    }

    #[test]
    fn planned_backend_calls_json_contains_coverage_key() {
        let report = plan_structural_manifest();
        let json = DryRunPlanner::planned_backend_calls_json(&report);

        assert!(
            json.contains_key("__coverage__"),
            "JSON output should contain __coverage__ key"
        );
    }

    #[test]
    fn planned_backend_calls_json_uses_serde_precision_wire_form() {
        let report = plan_structural_manifest();
        let json = DryRunPlanner::planned_backend_calls_json(&report);
        let embedding = json
            .iter()
            .find(|(matcher, _)| matcher.contains("token_embedding"))
            .map(|(_, value)| value)
            .expect("embedding rule should exist");
        assert_eq!(
            embedding["precision"], "ternary_snn",
            "dry-run JSON must emit the serde wire form, not Debug/PascalCase"
        );
        assert_eq!(embedding["operation"], "quantize_ternary");
    }

    #[test]
    fn every_planned_operation_is_exhaustively_known() {
        let report = plan_structural_manifest();
        for plan in &report.rule_plans {
            match plan.operation {
                OperationKind::QuantizeTernary
                | OperationKind::ConvertFp16
                | OperationKind::WrapExistingQuantized => {}
            }
        }
    }

    fn tiny_tensor(name: &str, dtype: &'static str) -> InventoryTensor {
        InventoryTensor {
            structural_name: name.into(),
            expected_class: TensorClass::TernaryCandidate {
                rank: None,
                gif_threshold: None,
            },
            dtype,
            block: None,
            slot: None,
            kind: "test",
        }
    }

    fn v2_manifest_with_ternary(pattern: &str) -> DissectManifest {
        use crate::core::manifest::{
            MANIFEST_SCHEMA_VERSION, ManifestDefaults, ManifestModel, TernaryCandidate,
        };
        DissectManifest {
            schema: "xai-dissect.manifest".into(),
            schema_version: MANIFEST_SCHEMA_VERSION,
            model: ManifestModel {
                family: "test-model".into(),
                source: "ai-ozempic/test".into(),
                tensor_name_convention: MANIFEST_NAME_CONVENTION_V2.into(),
            },
            produced_by: None,
            defaults: ManifestDefaults {
                precision: Some("ternary_snn".into()),
                gif_threshold: None,
            },
            preserve: vec![],
            fp16: vec![],
            ternary_candidates: vec![TernaryCandidate {
                name: pattern.into(),
                rank: None,
                gif_threshold: None,
            }],
            blocks: vec![],
        }
    }

    #[test]
    fn fail_closed_manifest_leaves_unmatched_inventory_partial() {
        let inv = VecInventory::new(vec![
            tiny_tensor("block_000.slot_00.router", "f32"),
            tiny_tensor("block_000.slot_00.expert", "f32"),
        ]);
        let manifest = v2_manifest_with_ternary("block_000.slot_00.router");

        let report = DryRunPlanner::plan(&inv, &manifest, &QuantizationConfig::default())
            .expect("plan should succeed");

        assert_eq!(
            report.coverage.inventory_coverage,
            CoverageStatus::Partial { missing: 1 }
        );
        assert_eq!(report.coverage.covered_by_rules, 1);
        assert!(
            report
                .rule_plans
                .iter()
                .all(|plan| plan.matcher != "<defaults>"),
            "fail-closed manifests must not synthesize defaults for unmatched tensors"
        );
    }

    #[test]
    fn overlapping_rules_count_each_exact_inventory_tensor_once_by_precedence() {
        let inv = VecInventory::new(vec![
            tiny_tensor("block_000.slot_00.router", "f32"),
            tiny_tensor("block_000.slot_00.expert", "f32"),
        ]);
        let mut manifest = v2_manifest_with_ternary("block_000.slot_00.*");
        manifest
            .preserve
            .push(crate::core::manifest::PreserveEntry {
                name: "block_000.slot_00.router".into(),
                reason: Some("routing-critical".into()),
            });

        let report = DryRunPlanner::plan(&inv, &manifest, &QuantizationConfig::default())
            .expect("plan should succeed");

        assert_eq!(report.coverage.inventory_coverage, CoverageStatus::Full);
        assert_eq!(report.coverage.covered_by_rules, 2);
        assert_eq!(report.backend_handled_total, 2);
        let preserve = report
            .rule_plans
            .iter()
            .find(|plan| plan.matcher == "block_000.slot_00.router")
            .expect("preserve rule");
        assert_eq!(preserve.estimated_tensor_count, 1);
        let ternary = report
            .rule_plans
            .iter()
            .find(|plan| plan.matcher == "block_000.slot_00.*")
            .expect("ternary rule");
        assert_eq!(ternary.estimated_tensor_count, 1);
    }

    #[test]
    fn ternary_i8_source_plans_wrap_even_without_moe_expert_in_glob() {
        let inv = VecInventory::from(vec![tiny_tensor("block_000.slot_00.already_int8", "i8")]);
        let m = v2_manifest_with_ternary("block_*.slot_00.already_int8");
        let report = crate::core::test_support::plan_for(&inv, &m);
        let plan = report
            .rule_plans
            .iter()
            .find(|p| p.matcher.contains("already_int8"))
            .expect("ternary rule");
        assert_eq!(plan.operation, OperationKind::WrapExistingQuantized);
    }

    #[test]
    fn glob_containing_moe_expert_does_not_force_wrap_on_f32() {
        let inv = VecInventory::new(vec![tiny_tensor(
            "block_000.slot_00.moe_expert.floaty",
            "f32",
        )]);
        let m = v2_manifest_with_ternary("block_*.slot_00.moe_expert.floaty");
        let report = DryRunPlanner::plan(&inv, &m, &QuantizationConfig::default())
            .expect("plan should succeed");
        let plan = report
            .rule_plans
            .iter()
            .find(|p| p.matcher.contains("moe_expert"))
            .expect("ternary rule");
        assert_eq!(
            plan.operation,
            OperationKind::QuantizeTernary,
            "f32 source must quantize even if the glob contains moe_expert"
        );
    }

    #[test]
    fn mixed_inventory_dtypes_fail_closed() {
        let inv = VecInventory::new(vec![
            tiny_tensor("block_000.slot_00.mixed", "i8"),
            tiny_tensor("block_001.slot_00.mixed", "f32"),
        ]);
        let m = v2_manifest_with_ternary("block_*.slot_00.mixed");
        let err = DryRunPlanner::plan(&inv, &m, &QuantizationConfig::default())
            .expect_err("mixed dtypes must fail closed");
        assert!(
            matches!(
                err,
                crate::error::AiOzempicError::MixedInventoryDtype { .. }
            ),
            "got {err:?}"
        );
    }
}
