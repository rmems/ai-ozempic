use crate::core::stream::GROK1_EXPERT_COUNT;
use crate::error::{AiOzempicError, Result};
use crate::reports::schema::{ArtifactIR, ExpertBlock, RouterEntry, SaaqCritical};
use crate::types::{
    GROK1_HIDDEN_DIM, GROK1_TENSOR_F32, GROK1_TENSOR_INT8, GROK1_TENSOR_QUANT, GROK1_TENSOR_TOTAL,
    GROK1_TENSOR_TOTAL_BYTES, GROK1_TENSOR_TOTAL_ELEMENTS,
};
use std::collections::HashSet;
const CRITICAL_ROUTER_RISK_THRESHOLD: f64 = 0.5;

/// Check an [`ArtifactIR`] against the Grok-1 spec constants.
///
/// On an IR from [`super::detector::build_grok1_spec_ir`] (no scan) this is a
/// schema/self-consistency check: that builder writes the same `GROK1_*`
/// constants, so the happy path is a tautology. It still catches a mutated IR
/// and pins the constants against each other.
///
/// On an IR from [`super::detector::build_artifact_ir`] **with an
/// [`super::scan::InventoryScan`]**, totals come from the xai-dissect
/// `inventory.json` tensor list. This function still asserts `GROK1_*`, so
/// producer and validator no longer share a source: a scan that does not
/// describe Grok-1 fails here. That is the verification #113 / RM-984 added.
///
/// This module still does not read checkpoint payloads. A green result with a
/// scan means the catalog's derived totals match the spec, not that pickle
/// bytes on disk were re-parsed here.
pub fn validate_ir(ir: &ArtifactIR) -> Result<()> {
    validate_dimensions(ir)?;
    validate_totals(ir)?;
    validate_inventory_kinds(ir)?;
    validate_routers(ir)?;
    validate_expert_blocks(ir)?;
    validate_readiness(ir)
}

fn validate_dimensions(ir: &ArtifactIR) -> Result<()> {
    if ir.hyperparameters.d_model != GROK1_HIDDEN_DIM {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "d_model mismatch: expected {}, got {}",
            GROK1_HIDDEN_DIM, ir.hyperparameters.d_model
        )));
    }
    if ir.hyperparameters.n_experts != GROK1_EXPERT_COUNT as usize {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "n_experts mismatch: expected {}, got {}",
            GROK1_EXPERT_COUNT, ir.hyperparameters.n_experts
        )));
    }

    Ok(())
}

fn validate_totals(ir: &ArtifactIR) -> Result<()> {
    let sum_f32_int8 = ir
        .totals
        .f32_tensors
        .checked_add(ir.totals.int8_tensors)
        .ok_or_else(|| {
            AiOzempicError::ArtifactValidation(
                "Tensor subtotals overflow when computing f32_tensors + int8_tensors".to_string(),
            )
        })?;
    if sum_f32_int8 != ir.totals.total {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "Tensor subtotals do not sum to total: f32_tensors ({}) + int8_tensors ({}) = {}, expected total {}",
            ir.totals.f32_tensors, ir.totals.int8_tensors, sum_f32_int8, ir.totals.total
        )));
    }
    let totals = &ir.totals;
    check_count("Total tensors", GROK1_TENSOR_TOTAL, totals.total)?;
    check_count("f32 tensor count", GROK1_TENSOR_F32, totals.f32_tensors)?;
    check_count("int8 tensor count", GROK1_TENSOR_INT8, totals.int8_tensors)?;
    check_count(
        "quant tensor count",
        GROK1_TENSOR_QUANT,
        totals.quant_tensors,
    )?;
    check_count(
        "total element count",
        GROK1_TENSOR_TOTAL_ELEMENTS,
        totals.total_elements,
    )?;
    check_count(
        "total byte count",
        GROK1_TENSOR_TOTAL_BYTES,
        totals.total_bytes,
    )
}

fn check_count<T: PartialEq + std::fmt::Display>(
    label: &str,
    expected: T,
    actual: T,
) -> Result<()> {
    if actual != expected {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "{label} mismatch: expected {expected}, got {actual}"
        )));
    }
    Ok(())
}

fn validate_inventory_kinds(ir: &ArtifactIR) -> Result<()> {
    if ir.inventory_kinds.iter().any(|kind| kind.kind == "unknown") {
        return Err(AiOzempicError::ArtifactValidation(
            "Inventory kind counts must not include unknown after xai-dissect schema v2 attention classification".to_string(),
        ));
    }
    for required in ["attn_proj_i8.model_width", "attn_proj_i8.narrow"] {
        if !ir.inventory_kinds.iter().any(|kind| kind.kind == required) {
            return Err(AiOzempicError::ArtifactValidation(format!(
                "Missing inventory kind count for {required}"
            )));
        }
    }

    Ok(())
}

fn validate_routers(ir: &ArtifactIR) -> Result<()> {
    if ir.hyperparameters.n_blocks != crate::core::stream::GROK1_BLOCK_COUNT as usize {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "n_blocks mismatch: expected {}, got {}",
            crate::core::stream::GROK1_BLOCK_COUNT,
            ir.hyperparameters.n_blocks
        )));
    }
    if ir.routers.len() != ir.hyperparameters.n_blocks {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "Router count mismatch: expected {}, got {}",
            ir.hyperparameters.n_blocks,
            ir.routers.len()
        )));
    }

    let mut seen_router_blocks = HashSet::new();
    for router in &ir.routers {
        if router.block >= ir.hyperparameters.n_blocks {
            return Err(AiOzempicError::ArtifactValidation(format!(
                "Invalid router block index: expected < {}, got {}",
                ir.hyperparameters.n_blocks, router.block
            )));
        }
        if !seen_router_blocks.insert(router.block) {
            return Err(AiOzempicError::ArtifactValidation(format!(
                "Duplicate router entry for block {}",
                router.block
            )));
        }

        validate_router(ir, router)?;
    }
    Ok(())
}

fn validate_router(ir: &ArtifactIR, router: &RouterEntry) -> Result<()> {
    let expected_router_shape = (ir.hyperparameters.d_model, ir.hyperparameters.n_experts);
    if router.shape != expected_router_shape {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "Invalid router shape for block {}: expected {:?}, got {:?}",
            router.block, expected_router_shape, router.shape
        )));
    }

    if router.experts != ir.hyperparameters.n_experts {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "Invalid router experts count for block {}: expected {}, got {}",
            router.block, ir.hyperparameters.n_experts, router.experts
        )));
    }

    if router.orientation != "d_model_to_experts" {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "Invalid router orientation for block {}: expected d_model_to_experts, got {}",
            router.block, router.orientation
        )));
    }

    if router.slot != 11 {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "Invalid router slot for block {}: expected 11, got {}",
            router.block, router.slot
        )));
    }

    let expected_name = format!("block_{:03}.routing_slot_11", router.block);
    if router.structural_name != expected_name {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "Invalid router structural name for block {}: expected {}, got {}",
            router.block, expected_name, router.structural_name
        )));
    }
    Ok(())
}

fn validate_expert_blocks(ir: &ArtifactIR) -> Result<()> {
    if ir.expert_blocks.len() != ir.hyperparameters.n_blocks {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "Expert block count mismatch: expected {}, got {}",
            ir.hyperparameters.n_blocks,
            ir.expert_blocks.len()
        )));
    }

    let expected_expert_shapes = super::grok1_expected_expert_shape_strings();

    let mut seen_expert_blocks = HashSet::new();
    for block in &ir.expert_blocks {
        if block.block >= ir.hyperparameters.n_blocks {
            return Err(AiOzempicError::ArtifactValidation(format!(
                "Invalid expert block index: expected < {}, got {}",
                ir.hyperparameters.n_blocks, block.block
            )));
        }
        if !seen_expert_blocks.insert(block.block) {
            return Err(AiOzempicError::ArtifactValidation(format!(
                "Duplicate expert block entry for block {}",
                block.block
            )));
        }
        validate_expert_block(ir, block, &expected_expert_shapes)?;
    }
    Ok(())
}

fn validate_expert_block(
    ir: &ArtifactIR,
    block: &ExpertBlock,
    expected_expert_shapes: &[String],
) -> Result<()> {
    if block.expert_tensors != 3 {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "Invalid expert tensors count for block {}: expected 3, got {}",
            block.block, block.expert_tensors
        )));
    }

    if block.experts != ir.hyperparameters.n_experts {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "Invalid expert count for block {}: expected {}, got {}",
            block.block, ir.hyperparameters.n_experts, block.experts
        )));
    }

    if block.slots != [0, 1, 2] {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "Invalid expert slots for block {}: expected [0, 1, 2], got {:?}",
            block.block, block.slots
        )));
    }

    if block.shapes.len() != expected_expert_shapes.len() {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "Invalid expert shape count for block {}: expected {}, got {}",
            block.block,
            expected_expert_shapes.len(),
            block.shapes.len()
        )));
    }

    for (i, shape) in block.shapes.iter().enumerate() {
        if shape != &expected_expert_shapes[i] {
            return Err(AiOzempicError::ArtifactValidation(format!(
                "Invalid expert shape for block {}, slot {}: expected {}, got {}",
                block.block, i, expected_expert_shapes[i], shape
            )));
        }
    }
    Ok(())
}

fn critical_router_block(c: &SaaqCritical, n_blocks: usize) -> Option<usize> {
    let (prefix, _) = c.tensor.strip_prefix("block_")?.split_once('.')?;
    let block = prefix.parse::<usize>().ok()?;
    (block < n_blocks
        && c.tensor.ends_with("slot_11.router")
        && c.risk > CRITICAL_ROUTER_RISK_THRESHOLD)
        .then_some(block)
}

fn validate_readiness(ir: &ArtifactIR) -> Result<()> {
    let has_token_embedding_target = ir
        .saaq_targets
        .iter()
        .any(|t| t.tensor == "embedding.slot_00.token_embedding" && t.disposition == "candidate");
    if !has_token_embedding_target {
        return Err(AiOzempicError::ArtifactValidation(
            "Missing token_embedding as candidate target in saaq_targets".to_string(),
        ));
    }

    let critical_router_blocks: HashSet<_> = ir
        .saaq_critical
        .iter()
        .filter_map(|c| critical_router_block(c, ir.hyperparameters.n_blocks))
        .collect();

    if critical_router_blocks.len() != ir.hyperparameters.n_blocks {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "Missing high-risk critical routers: expected {}, got {}",
            ir.hyperparameters.n_blocks,
            critical_router_blocks.len()
        )));
    }

    Ok(())
}
