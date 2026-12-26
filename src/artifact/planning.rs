use super::validation::failure;
use super::*;

#[derive(Clone, Copy)]
pub(super) struct SmokeSelection {
    pub(super) block: usize,
    pub(super) include_embedding: bool,
    pub(super) include_final_norm: bool,
}

pub(super) fn planned_grok1_entries(
    protect_routers: bool,
    protect_norms: bool,
    selection: Option<SmokeSelection>,
) -> Result<Vec<ArtifactIndexEntry>> {
    let mut entries = Vec::new();
    let mut offset = 0u64;

    let include_embedding = selection.map(|s| s.include_embedding).unwrap_or(true);
    if include_embedding {
        push_entry(
            &mut entries,
            &mut offset,
            TensorPlan::new(
                "embedding.slot_00.token_embedding",
                "embedding.slot_00.token_embedding",
                None,
                Some(0),
                "token_embedding",
                "f32",
                vec![131_072, GROK1_HIDDEN_DIM],
                EMBEDDING_BYTES,
                "candidate_saaq_embedding",
                false,
                None,
            ),
        );
    }

    let block_range: Vec<usize> = if let Some(selection) = selection {
        vec![selection.block]
    } else {
        (0..GROK1_BLOCK_COUNT as usize).collect()
    };

    for block in block_range {
        push_block_entries(
            &mut entries,
            &mut offset,
            block,
            protect_routers,
            protect_norms,
        );
    }

    let include_final_norm = selection.map(|s| s.include_final_norm).unwrap_or(true);
    if include_final_norm {
        push_entry(
            &mut entries,
            &mut offset,
            TensorPlan::new(
                "final_norm.slot_00.final_norm",
                "final_norm.slot_00.final_norm",
                None,
                Some(0),
                "final_norm",
                "f32",
                vec![GROK1_HIDDEN_DIM],
                FINAL_NORM_BYTES,
                "passthrough_f32_norm",
                protect_norms,
                protect_norms.then_some("final norm protected by policy"),
            ),
        );
    }

    Ok(entries)
}

fn push_block_entries(
    entries: &mut Vec<ArtifactIndexEntry>,
    offset: &mut u64,
    block: usize,
    protect_routers: bool,
    protect_norms: bool,
) {
    let prefix = format!("block_{block:03}");
    // Slots 00..=06 come from the shared table (GH #106). This used to be a
    // hardcoded copy whose slots 00 and 02 read `moe_expert.unresolved`, while
    // the canonical structural manifest had already resolved them to `.gate`
    // and `.up`.
    for bs in GROK1_BLOCK_SLOTS.iter().filter(|s| s.is_int8) {
        let (slot, kind, shape, bytes) = (bs.slot, bs.kind, bs.shape.to_vec(), bs.bytes);
        let policy = OperationKind::for_ternary_source_dtype("int8")
            .expect("int8 expert/attn slots are already quantized")
            .as_str();
        push_entry(
            entries,
            offset,
            TensorPlan::new(
                &format!("{prefix}.slot_{slot:02}.{kind}"),
                &format!("{prefix}.slot_{slot:02}.{kind}"),
                Some(block),
                Some(slot),
                kind,
                "int8",
                shape,
                bytes,
                policy,
                false,
                None,
            ),
        );
    }

    for slot in 7..=10 {
        push_entry(
            entries,
            offset,
            TensorPlan::new(
                &format!("{prefix}.slot_{slot:02}.block_norm"),
                &format!("{prefix}.slot_{slot:02}.block_norm"),
                Some(block),
                Some(slot),
                "block_norm",
                "f32",
                vec![GROK1_HIDDEN_DIM],
                NORM_BYTES,
                "passthrough_f32_norm",
                protect_norms,
                protect_norms.then_some("block norm protected by policy"),
            ),
        );
    }

    push_entry(
        entries,
        offset,
        TensorPlan::new(
            &format!("{prefix}.slot_11.router"),
            &format!("{prefix}.slot_11.router"),
            Some(block),
            Some(11),
            "router",
            "f32",
            GROK1_ROUTER_SHAPE.to_vec(),
            ROUTER_BYTES,
            "passthrough_f32_router",
            protect_routers,
            protect_routers.then_some("router protected by policy"),
        ),
    );
}

struct TensorPlan<'a> {
    source_tensor_name: &'a str,
    structural_name: &'a str,
    block: Option<usize>,
    slot: Option<usize>,
    kind: &'a str,
    dtype: &'a str,
    shape: Vec<usize>,
    byte_len: u64,
    quant_policy_applied: &'a str,
    protected: bool,
    protected_reason: Option<&'a str>,
}

impl<'a> TensorPlan<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        source_tensor_name: &'a str,
        structural_name: &'a str,
        block: Option<usize>,
        slot: Option<usize>,
        kind: &'a str,
        dtype: &'a str,
        shape: Vec<usize>,
        byte_len: u64,
        quant_policy_applied: &'a str,
        protected: bool,
        protected_reason: Option<&'a str>,
    ) -> Self {
        Self {
            source_tensor_name,
            structural_name,
            block,
            slot,
            kind,
            dtype,
            shape,
            byte_len,
            quant_policy_applied,
            protected,
            protected_reason,
        }
    }
}

fn push_entry(entries: &mut Vec<ArtifactIndexEntry>, offset: &mut u64, plan: TensorPlan<'_>) {
    let plan_fingerprint = plan_fingerprint(
        plan.source_tensor_name,
        plan.byte_len,
        plan.quant_policy_applied,
    );
    entries.push(ArtifactIndexEntry {
        source_tensor_name: plan.source_tensor_name.to_string(),
        structural_name: plan.structural_name.to_string(),
        block: plan.block,
        slot: plan.slot,
        kind: plan.kind.to_string(),
        dtype: plan.dtype.to_string(),
        shape: plan.shape,
        byte_len: plan.byte_len,
        source_checksum: None,
        plan_fingerprint,
        quant_policy_applied: plan.quant_policy_applied.to_string(),
        artifact_path: "artifact.saaq-g1-v0.meta".to_string(),
        artifact_offset: *offset,
        protected: plan.protected,
        protected_reason: plan.protected_reason.map(str::to_string),
    });
    *offset += plan.byte_len;
}

/// Hash of name, planned byte length, and quant policy. Not a payload digest.
pub(super) fn plan_fingerprint(name: &str, byte_len: u64, policy: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(name.as_bytes());
    hasher.update(byte_len.to_le_bytes());
    hasher.update(policy.as_bytes());
    hex_lower(&hasher.finalize())
}

pub(super) fn build_index(
    mode: &str,
    format: &str,
    dry_run: bool,
    entries: Vec<ArtifactIndexEntry>,
) -> ArtifactIndex {
    let source_total_bytes = entries.iter().map(|entry| entry.byte_len).sum();
    let router_count = entries
        .iter()
        .filter(|entry| entry.kind == "router")
        .count();
    ArtifactIndex {
        schema: "grok-ozempic.artifact_index".to_string(),
        schema_version: 1,
        format: format.to_string(),
        model_family: "grok-1".to_string(),
        mode: mode.to_string(),
        dry_run,
        tensor_count: entries.len(),
        source_total_bytes,
        artifact_total_bytes: source_total_bytes,
        router_count,
        entries,
    }
}

pub(super) fn validate_full_expected_entries(
    entries: &[ArtifactIndexEntry],
    require_router_protection: bool,
    require_norm_protection: bool,
) -> Result<()> {
    if entries.len() != GROK1_TENSOR_TOTAL {
        return Err(GrokOzempicError::ArtifactValidation(format!(
            "expected {} tensors before writing final success, got {}",
            GROK1_TENSOR_TOTAL,
            entries.len()
        )));
    }
    let index = build_index("full", GROK1_ARTIFACT_FORMAT, true, entries.to_vec());
    let expected_entries = expected_full_entry_map()?;
    let report = build_validation_report(
        &index,
        GROK1_ARTIFACT_FORMAT,
        require_router_protection,
        require_norm_protection,
        Some(&expected_entries),
        None,
    );
    if report.status != "PASS" {
        return Err(GrokOzempicError::ArtifactValidation(format!(
            "planned full artifact failed internal validation: {:?}",
            report.failures
        )));
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct BlockCounts {
    tensors: usize,
    pub(super) expert_families: usize,
    routers: usize,
    norms: usize,
    projections: usize,
}

impl BlockCounts {
    pub(super) fn record(&mut self, entry: &ArtifactIndexEntry) {
        self.tensors += 1;
        self.expert_families += usize::from(entry.kind.starts_with("moe_expert"));
        self.routers += usize::from(entry.kind == "router");
        self.norms += usize::from(entry.kind == "block_norm");
        self.projections += usize::from(entry.kind.starts_with("attn_proj_i8"));
    }

    pub(super) fn validate(&self, block: usize, failures: &mut Vec<FailureRecord>) {
        let mut check = |category: &str, label: &str, expected: usize, actual: usize| {
            if actual != expected {
                failures.push(failure(
                    category,
                    None,
                    format!("block_{block:03} expected {expected} {label}, got {actual}"),
                ));
            }
        };
        check(
            "missing_tensor",
            "tensors",
            GROK1_BLOCK_TENSORS,
            self.tensors,
        );
        check(
            "expert_family_missing",
            "expert families",
            GROK1_EXPERT_FAMILIES_PER_BLOCK,
            self.expert_families,
        );
        check("router_count_mismatch", "router", 1, self.routers);
        check(
            "missing_tensor",
            "block norms",
            GROK1_NORMS_PER_BLOCK,
            self.norms,
        );
        check(
            "missing_tensor",
            "attention projection (attn_proj_i8) tensors",
            GROK1_UNKNOWN_DENSE_PER_BLOCK,
            self.projections,
        );
    }
}

pub(super) fn validate_smoke_entries(
    entries: &[ArtifactIndexEntry],
    block: usize,
    include_embedding: bool,
    include_final_norm: bool,
) -> Result<()> {
    let mut counts = BlockCounts::default();
    for entry in entries.iter().filter(|entry| entry.block == Some(block)) {
        counts.record(entry);
    }
    if counts.tensors != GROK1_BLOCK_TENSORS {
        return Err(GrokOzempicError::ArtifactValidation(format!(
            "smoke block_{block:03} tensor count mismatch: expected {}, got {}",
            GROK1_BLOCK_TENSORS, counts.tensors
        )));
    }
    if include_embedding
        && !entries
            .iter()
            .any(|entry| entry.source_tensor_name == "embedding.slot_00.token_embedding")
    {
        return Err(GrokOzempicError::ArtifactValidation(
            "smoke run requested embedding but it is absent from smoke index".to_string(),
        ));
    }
    if include_final_norm
        && !entries
            .iter()
            .any(|entry| entry.source_tensor_name == "final_norm.slot_00.final_norm")
    {
        return Err(GrokOzempicError::ArtifactValidation(
            "smoke run requested final norm but it is absent from smoke index".to_string(),
        ));
    }
    let router_count = counts.routers;
    if router_count != 1 {
        return Err(GrokOzempicError::ArtifactValidation(format!(
            "smoke block_{block:03} router count mismatch: expected 1, got {router_count}"
        )));
    }
    let expert_families = counts.expert_families;
    if expert_families != GROK1_EXPERT_FAMILIES_PER_BLOCK {
        return Err(GrokOzempicError::ArtifactValidation(format!(
            "smoke block_{block:03} expert family count mismatch: expected {}, got {}",
            GROK1_EXPERT_FAMILIES_PER_BLOCK, expert_families
        )));
    }
    Ok(())
}

pub(super) fn expected_full_entry_map() -> Result<BTreeMap<String, ArtifactIndexEntry>> {
    Ok(planned_grok1_entries(false, false, None)?
        .into_iter()
        .map(|entry| (entry.source_tensor_name.clone(), entry))
        .collect())
}

pub(super) fn push_plan_fingerprint_failures(
    failures: &mut Vec<FailureRecord>,
    tensor: &str,
    actual: &str,
    expected: &str,
    context: &str,
) {
    if has_content_digest_prefix(actual) || has_content_digest_prefix(expected) {
        failures.push(failure(
            "plan_fingerprint_kind_mismatch",
            Some(tensor.to_string()),
            format!(
                "{context}: plan_fingerprint is a name/length/policy fingerprint, not a payload digest; refuse sha256: prefix (expected {expected}, got {actual})"
            ),
        ));
        return;
    }
    if !actual.eq_ignore_ascii_case(expected) {
        failures.push(failure(
            "plan_fingerprint_mismatch",
            Some(tensor.to_string()),
            format!("{context}: expected plan fingerprint {expected}, got {actual}"),
        ));
    }
}
