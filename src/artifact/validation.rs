use super::*;

fn push_plan_fingerprint_failures(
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

pub(super) fn build_validation_report(
    index: &ArtifactIndex,
    expected_format: &str,
    require_router_protection: bool,
    require_norm_protection: bool,
    expected_entries: Option<&BTreeMap<String, ArtifactIndexEntry>>,
    plan_fingerprints: Option<&BTreeMap<String, String>>,
) -> ValidationReport {
    let mut failures = Vec::new();
    let warnings = planned_warnings();
    let mut names = HashSet::new();
    let mut duplicates = BTreeSet::new();
    let mut actual_names = BTreeSet::new();
    for entry in &index.entries {
        if !names.insert(entry.source_tensor_name.as_str()) {
            duplicates.insert(entry.source_tensor_name.clone());
        }
        actual_names.insert(entry.source_tensor_name.clone());
    }
    for duplicate in duplicates {
        failures.push(failure(
            "duplicate_tensor",
            Some(duplicate),
            "artifact index contains duplicate tensor entry",
        ));
    }

    if index.schema != "grok-ozempic.artifact_index" {
        failures.push(failure(
            "schema_mismatch",
            None,
            format!(
                "artifact index schema must be grok-ozempic.artifact_index, got {}",
                index.schema
            ),
        ));
    }
    if index.schema_version != 1 {
        failures.push(failure(
            "schema_version_mismatch",
            None,
            format!(
                "artifact index schema_version must be 1, got {}",
                index.schema_version
            ),
        ));
    }
    if index.format != expected_format {
        failures.push(failure(
            "format_mismatch",
            None,
            format!(
                "artifact index format must be {expected_format}, got {}",
                index.format
            ),
        ));
    }
    if index.model_family != "grok-1" {
        failures.push(failure(
            "manifest_artifact_mismatch",
            None,
            "artifact index model_family is not grok-1",
        ));
    }
    if index.mode == "full" && index.entries.len() != GROK1_TENSOR_TOTAL {
        failures.push(failure(
            "missing_tensor",
            None,
            format!(
                "full artifact must contain exactly {GROK1_TENSOR_TOTAL} tensors, got {}",
                index.entries.len()
            ),
        ));
    }
    match index.mode.as_str() {
        "full" | "smoke" => {}
        other => failures.push(failure(
            "mode_mismatch",
            None,
            format!("artifact index mode must be full or smoke, got {other}"),
        )),
    }
    if index.tensor_count != index.entries.len() {
        failures.push(failure(
            "count_mismatch",
            None,
            format!(
                "artifact index tensor_count {} does not match {} entries",
                index.tensor_count,
                index.entries.len()
            ),
        ));
    }
    if let Some(expected_entries) = expected_entries {
        let expected_names: BTreeSet<_> = expected_entries.keys().cloned().collect();
        for missing in expected_names.difference(&actual_names) {
            failures.push(failure(
                "missing_tensor",
                Some(missing.clone()),
                "expected tensor is missing from artifact index",
            ));
        }
        for unexpected in actual_names.difference(&expected_names) {
            failures.push(failure(
                "manifest_artifact_mismatch",
                Some(unexpected.clone()),
                "artifact index tensor is not part of the Grok-1 source inventory",
            ));
        }
        for entry in &index.entries {
            let Some(expected) = expected_entries.get(&entry.source_tensor_name) else {
                continue;
            };
            if entry.structural_name != expected.structural_name
                || entry.block != expected.block
                || entry.slot != expected.slot
                || entry.kind != expected.kind
                || entry.quant_policy_applied != expected.quant_policy_applied
            {
                failures.push(failure(
                    "manifest_artifact_mismatch",
                    Some(entry.source_tensor_name.clone()),
                    format!(
                        "expected structural_name {} block {:?} slot {:?} kind {} policy {}, got structural_name {} block {:?} slot {:?} kind {} policy {}",
                        expected.structural_name,
                        expected.block,
                        expected.slot,
                        expected.kind,
                        expected.quant_policy_applied,
                        entry.structural_name,
                        entry.block,
                        entry.slot,
                        entry.kind,
                        entry.quant_policy_applied
                    ),
                ));
            }
            if entry.dtype != expected.dtype {
                failures.push(failure(
                    "dtype_mismatch",
                    Some(entry.source_tensor_name.clone()),
                    format!("expected dtype {}, got {}", expected.dtype, entry.dtype),
                ));
            }
            if entry.shape != expected.shape {
                failures.push(failure(
                    "shape_mismatch",
                    Some(entry.source_tensor_name.clone()),
                    format!("expected shape {:?}, got {:?}", expected.shape, entry.shape),
                ));
            }
            if entry.byte_len != expected.byte_len {
                failures.push(failure(
                    "byte_mismatch",
                    Some(entry.source_tensor_name.clone()),
                    format!(
                        "expected byte length {}, got {}",
                        expected.byte_len, entry.byte_len
                    ),
                ));
            }
            if entry.artifact_path != expected.artifact_path {
                failures.push(failure(
                    "artifact_location_mismatch",
                    Some(entry.source_tensor_name.clone()),
                    format!(
                        "expected artifact_path {}, got {}",
                        expected.artifact_path, entry.artifact_path
                    ),
                ));
            }
            if entry.artifact_offset != expected.artifact_offset {
                failures.push(failure(
                    "artifact_location_mismatch",
                    Some(entry.source_tensor_name.clone()),
                    format!(
                        "expected artifact_offset {}, got {}",
                        expected.artifact_offset, entry.artifact_offset
                    ),
                ));
            }
            push_plan_fingerprint_failures(
                &mut failures,
                &entry.source_tensor_name,
                &entry.plan_fingerprint,
                &expected.plan_fingerprint,
                "artifact index",
            );
        }
    }

    let routers: Vec<_> = index
        .entries
        .iter()
        .filter(|entry| entry.kind == "router")
        .collect();
    let expected_routers = if index.mode == "smoke" {
        1
    } else {
        GROK1_BLOCK_COUNT as usize
    };
    if routers.len() != expected_routers {
        failures.push(failure(
            "router_count_mismatch",
            None,
            format!("expected {expected_routers} routers, got {}", routers.len()),
        ));
    }
    if index.router_count != routers.len() {
        failures.push(failure(
            "count_mismatch",
            None,
            format!(
                "artifact index router_count {} does not match {} router entries",
                index.router_count,
                routers.len()
            ),
        ));
    }
    let mut protected_router_violations = 0usize;
    for router in &routers {
        if router.dtype != "f32" {
            failures.push(failure(
                "dtype_mismatch",
                Some(router.source_tensor_name.clone()),
                "router must remain f32",
            ));
        }
        if router.shape != GROK1_ROUTER_SHAPE {
            failures.push(failure(
                "shape_mismatch",
                Some(router.source_tensor_name.clone()),
                "router must remain shape (6144, 8)",
            ));
        }
        if router.quant_policy_applied != "passthrough_f32_router" {
            protected_router_violations += 1;
            failures.push(failure(
                "router_policy_violation",
                Some(router.source_tensor_name.clone()),
                "router must remain pass-through/f32",
            ));
        } else if require_router_protection && !router.protected {
            protected_router_violations += 1;
            failures.push(failure(
                "router_policy_violation",
                Some(router.source_tensor_name.clone()),
                "router must be protected when strict router protection is enabled",
            ));
        }
    }

    let mut protected_norm_violations = 0usize;
    for norm in index
        .entries
        .iter()
        .filter(|entry| entry.kind == "block_norm" || entry.kind == "final_norm")
    {
        if norm.dtype != "f32" {
            failures.push(failure(
                "dtype_mismatch",
                Some(norm.source_tensor_name.clone()),
                "norm tensors must remain f32",
            ));
        }
        if norm.quant_policy_applied != "passthrough_f32_norm" {
            protected_norm_violations += 1;
            failures.push(failure(
                "norm_policy_violation",
                Some(norm.source_tensor_name.clone()),
                "norm tensors must remain pass-through/f32",
            ));
        } else if require_norm_protection && !norm.protected {
            protected_norm_violations += 1;
            failures.push(failure(
                "norm_policy_violation",
                Some(norm.source_tensor_name.clone()),
                "norm tensors must be protected when strict norm protection is enabled",
            ));
        }
    }

    let mut expert_association_count = 0usize;
    let blocks: Vec<_> = if index.mode == "full" {
        (0..GROK1_BLOCK_COUNT as usize).collect()
    } else {
        index
            .entries
            .iter()
            .filter_map(|entry| entry.block)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    };
    for block in blocks {
        let block_entries: Vec<_> = index
            .entries
            .iter()
            .filter(|entry| entry.block == Some(block))
            .collect();
        if block_entries.len() != GROK1_BLOCK_TENSORS {
            failures.push(failure(
                "missing_tensor",
                None,
                format!(
                    "block_{block:03} expected {GROK1_BLOCK_TENSORS} tensors, got {}",
                    block_entries.len()
                ),
            ));
        }
        let families = index
            .entries
            .iter()
            .filter(|entry| entry.block == Some(block) && entry.kind.starts_with("moe_expert"))
            .count();
        if families != GROK1_EXPERT_FAMILIES_PER_BLOCK {
            failures.push(failure(
                "expert_family_missing",
                None,
                format!(
                    "block_{block:03} expected {} expert families, got {families}",
                    GROK1_EXPERT_FAMILIES_PER_BLOCK
                ),
            ));
        }
        let router_count = block_entries
            .iter()
            .filter(|entry| entry.kind == "router")
            .count();
        if router_count != 1 {
            failures.push(failure(
                "router_count_mismatch",
                None,
                format!("block_{block:03} expected 1 router, got {router_count}"),
            ));
        }
        let norm_count = block_entries
            .iter()
            .filter(|entry| entry.kind == "block_norm")
            .count();
        if norm_count != GROK1_NORMS_PER_BLOCK {
            failures.push(failure(
                "missing_tensor",
                None,
                format!(
                    "block_{block:03} expected {GROK1_NORMS_PER_BLOCK} block norms, got {norm_count}"
                ),
            ));
        }
        let attn_proj_i8_count = block_entries
            .iter()
            .filter(|entry| entry.kind.starts_with("attn_proj_i8"))
            .count();
        if attn_proj_i8_count != GROK1_UNKNOWN_DENSE_PER_BLOCK {
            failures.push(failure(
                "missing_tensor",
                None,
                format!(
                    "block_{block:03} expected {GROK1_UNKNOWN_DENSE_PER_BLOCK} attention projection (attn_proj_i8) tensors, got {attn_proj_i8_count}"
                ),
            ));
        }
        expert_association_count += families * GROK1_EXPERT_COUNT as usize;
    }

    let source_total_bytes: u64 = index.entries.iter().map(|entry| entry.byte_len).sum();
    if index.source_total_bytes != source_total_bytes {
        failures.push(failure(
            "count_mismatch",
            None,
            format!(
                "artifact index source_total_bytes {} does not match recomputed {}",
                index.source_total_bytes, source_total_bytes
            ),
        ));
    }
    if source_total_bytes != index.artifact_total_bytes {
        failures.push(failure(
            "byte_mismatch",
            None,
            format!(
                "source byte accounting {source_total_bytes} != artifact byte accounting {}",
                index.artifact_total_bytes
            ),
        ));
    }
    if index.mode == "full" && source_total_bytes != GROK1_TENSOR_TOTAL_BYTES {
        failures.push(failure(
            "byte_mismatch",
            None,
            format!(
                "full raw source bytes must be {GROK1_TENSOR_TOTAL_BYTES}, got {source_total_bytes}"
            ),
        ));
    }

    let independent_covered = match expected_entries {
        Some(expected_entries) => index
            .entries
            .iter()
            .filter(|entry| {
                expected_entries
                    .get(&entry.source_tensor_name)
                    .is_some_and(|expected| {
                        !has_content_digest_prefix(&entry.plan_fingerprint)
                            && !has_content_digest_prefix(&expected.plan_fingerprint)
                            && entry
                                .plan_fingerprint
                                .eq_ignore_ascii_case(&expected.plan_fingerprint)
                    })
            })
            .count(),
        None => index
            .entries
            .iter()
            .filter(|entry| {
                !entry.plan_fingerprint.is_empty()
                    && !has_content_digest_prefix(&entry.plan_fingerprint)
            })
            .count(),
    };
    if let Some(sidecar) = plan_fingerprints {
        for entry in &index.entries {
            match sidecar.get(&entry.source_tensor_name) {
                Some(expected) => {
                    push_plan_fingerprint_failures(
                        &mut failures,
                        &entry.source_tensor_name,
                        &entry.plan_fingerprint,
                        expected,
                        "plan_fingerprints sidecar",
                    );
                }
                None => failures.push(failure(
                    "plan_fingerprint_missing",
                    Some(entry.source_tensor_name.clone()),
                    "plan_fingerprints file is missing this tensor entry",
                )),
            }
        }
        for unexpected in sidecar.keys().filter(|name| !actual_names.contains(*name)) {
            failures.push(failure(
                "plan_fingerprint_mismatch",
                Some(unexpected.clone()),
                "plan_fingerprints file contains a tensor not present in artifact index",
            ));
        }
    }
    let plan_fingerprint_coverage = format!(
        "{independent_covered}/{} plan fingerprints (name/length/policy; not a payload digest)",
        index.entries.len()
    );

    ValidationReport {
        status: if failures.is_empty() { "PASS" } else { "FAIL" }.to_string(),
        source_tensor_count: if index.mode == "full" {
            GROK1_TENSOR_TOTAL
        } else {
            index.entries.len()
        },
        artifact_tensor_count: index.entries.len(),
        router_count: routers.len(),
        protected_router_violations,
        protected_norm_violations,
        expert_association_count,
        unknown_unresolved_warning_count: warnings.len(),
        plan_fingerprint_coverage,
        source_total_bytes,
        artifact_total_bytes: index.artifact_total_bytes,
        byte_accounting_result: if source_total_bytes == index.artifact_total_bytes {
            "match"
        } else {
            "mismatch"
        }
        .to_string(),
        failures,
        warnings,
    }
}

fn failure(category: &str, tensor: Option<String>, message: impl Into<String>) -> FailureRecord {
    FailureRecord {
        category: category.to_string(),
        tensor,
        message: message.into(),
    }
}
