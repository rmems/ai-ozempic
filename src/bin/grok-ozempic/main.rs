//! CLI binary entrypoint for grok-ozempic.

mod artifacts;
mod quantize;

use artifacts::{ArtifactsCommands, cmd_artifacts};
use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};
use grok_ozempic::artifact::{self, ConvertOptions, GROK1_ARTIFACT_FORMAT, SmokeOptions};
use grok_ozempic::types::QuantizationInputFormat;
use quantize::cmd_quantize_goz1;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "grok-ozempic")]
#[command(about = "SNN-logic quantization for Grok models", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate and validate xai-dissect compatible artifacts
    Artifacts {
        #[command(subcommand)]
        cmd: ArtifactsCommands,
    },
    /// Validate ingest-time xai-dissect manifest/checksum inputs
    ValidateIngest {
        /// Path to the xai-dissect manifest JSON file
        #[arg(long)]
        manifest: PathBuf,

        /// Optional checkpoint directory; if it contains checksums.json entries are enforced
        #[arg(long)]
        checkpoint: Option<PathBuf>,
    },
    /// Convert a Grok-1 manifest/checkpoint into deterministic saaq-g1-v0 metadata artifacts
    ConvertGrok1 {
        /// Optional checkpoint directory; dry-run mode can omit large checkpoint payloads
        #[arg(long)]
        checkpoint: Option<PathBuf>,

        /// Path to the xai-dissect Grok-1 conversion manifest
        #[arg(long)]
        manifest: PathBuf,

        /// Output directory for manifest.used.json, artifact.index.json, plan_fingerprints, warnings, summary
        #[arg(long)]
        output_root: PathBuf,

        /// Output artifact format; only saaq-g1-v0 is supported in this sprint
        #[arg(long, default_value = GROK1_ARTIFACT_FORMAT)]
        format: String,

        /// Protect routers as f32 pass-through tensors
        #[arg(long, action = ArgAction::Set, default_value_t = true)]
        protect_routers: bool,

        /// Protect block norms and final norm as f32 pass-through tensors
        #[arg(long, action = ArgAction::Set, default_value_t = true)]
        protect_norms: bool,

        #[command(flatten)]
        receipt: ReceiptFlags,
    },
    /// Validate/convert a one-block Grok-1 smoke slice
    SmokeGrok1 {
        /// Optional checkpoint directory; dry-run mode can omit large checkpoint payloads
        #[arg(long)]
        checkpoint: Option<PathBuf>,

        /// Path to the xai-dissect Grok-1 conversion manifest
        #[arg(long)]
        manifest: PathBuf,

        /// Block index to select, e.g. 0 for block_000
        #[arg(long, default_value_t = 0)]
        block: usize,

        /// Include embedding.slot_00.token_embedding in the smoke slice
        #[arg(long, action = ArgAction::Set, default_value_t = true)]
        include_embedding: bool,

        /// Include final_norm.slot_00.final_norm in the smoke slice
        #[arg(long, action = ArgAction::Set, default_value_t = true)]
        include_final_norm: bool,

        /// Output directory for smoke summary/index/plan-fingerprint/warnings files
        #[arg(long)]
        output_root: PathBuf,

        #[command(flatten)]
        receipt: ReceiptFlags,
    },
    /// Recompute byte counts and SHA-256 digests for files listed in a receipt
    VerifyArtifactReceipt {
        /// Path to artifact.receipt.json or smoke.receipt.json
        #[arg(long)]
        receipt: PathBuf,
    },
    /// Validate a full Grok-1 saaq-g1-v0 artifact index against the xai-dissect manifest
    ValidateGrok1Artifact {
        /// Path to the original xai-dissect Grok-1 manifest
        #[arg(long)]
        manifest: PathBuf,

        /// Path to artifact.index.json emitted by convert-grok1
        #[arg(long)]
        artifact_index: PathBuf,

        /// Optional plan-fingerprint map emitted by convert-grok1 (name/length/policy).
        /// Not a payload sha256. `--checksums` is a compatibility alias for this sidecar.
        #[arg(long = "plan-fingerprints", visible_alias = "checksums")]
        plan_fingerprints: Option<PathBuf>,

        /// Output directory for validation.summary/report/failures/warnings
        #[arg(long)]
        output_root: Option<PathBuf>,

        /// Require every router to be protected/pass-through/f32
        #[arg(long, action = ArgAction::Set, default_value_t = true)]
        strict_router_protection: bool,
    },
    /// Pack safetensors or `.npy` weights into a GOZ1 checkpoint (real quantize path)
    ///
    /// Unlike `convert-grok1` / `smoke-grok1` (metadata-only), this streams tensor
    /// payloads through `run_quantization`. Official Grok-1 pickle shards are not
    /// accepted: export to `.npy` first (GitHub #37 / PR #42 / Linear RM-189).
    QuantizeGoz1 {
        /// Directory of `*.safetensors` shards or flat `*.npy` files
        #[arg(long)]
        input_dir: PathBuf,

        /// Output GOZ1 packed checkpoint path
        #[arg(long)]
        output: PathBuf,

        /// Optional xai-dissect manifest JSON: V1 `blk.*` names or V2 structural
        /// `block_{NNN}.slot_{SS}.{kind}` names. V2 requires structural-named
        /// inputs and hard-errors on any unmatched tensor (no defaults fallthrough)
        #[arg(long)]
        manifest: Option<PathBuf>,

        /// Input layout: npy (default, JAX export) or safetensors
        #[arg(long, value_enum, default_value_t = CliInputFormat::Npy)]
        input_format: CliInputFormat,

        /// GIF saliency threshold (default 0.05; manifest defaults may override)
        #[arg(long)]
        gif_threshold: Option<f32>,

        /// Use embedded Grok-1 baseline when `--manifest` is omitted
        #[arg(long, default_value_t = false)]
        use_embedded_baseline: bool,

        /// Optional SAAQ τ map JSON (corinth-canal `saaq-tau-map` schema):
        /// per-tensor/per-tier `gif_threshold` values derived from
        /// `saaq_delta_q_target`. Precedence: explicit per-tensor manifest
        /// `gif_threshold` > this map > `manifest.defaults` > `--gif-threshold`.
        /// Applied values land in each GOZ1 v3 tensor row.
        #[arg(long)]
        saaq_tau_map: Option<PathBuf>,

        /// Verify GOZ1 container after write
        #[arg(long, default_value_t = false)]
        verify: bool,
    },
}

#[derive(Args)]
struct ReceiptFlags {
    /// Validate and write reports without writing the .meta artifact
    #[arg(long)]
    dry_run: bool,

    /// Write a portable SHA-256 receipt for the emitted files
    #[arg(long)]
    emit_receipt: bool,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum CliInputFormat {
    Safetensors,
    Npy,
}

impl From<CliInputFormat> for QuantizationInputFormat {
    fn from(v: CliInputFormat) -> Self {
        match v {
            CliInputFormat::Safetensors => QuantizationInputFormat::Safetensors,
            CliInputFormat::Npy => QuantizationInputFormat::NpyDir,
        }
    }
}

fn main() -> anyhow::Result<()> {
    run_cli(Cli::parse().command)
}

// Keep the dispatcher compact so Lizard NLOC stays under Codacy's threshold.
#[rustfmt::skip]
fn run_cli(command: Commands) -> anyhow::Result<()> {
    match command {
        Commands::ValidateIngest { manifest, checkpoint } => {
            cmd_validate_ingest(manifest, checkpoint)
        }
        Commands::ConvertGrok1 {
            checkpoint, manifest, output_root, format, protect_routers, protect_norms, receipt,
        } => cmd_convert_grok1(
            checkpoint, manifest, output_root, format, protect_routers, protect_norms, receipt,
        ),
        Commands::SmokeGrok1 {
            checkpoint, manifest, block, include_embedding, include_final_norm, output_root, receipt,
        } => cmd_smoke_grok1(
            checkpoint, manifest, block, include_embedding, include_final_norm, output_root, receipt,
        ),
        Commands::VerifyArtifactReceipt { receipt } => {
            let report = artifact::verify_artifact_receipt(&receipt)?;
            println!("Verified {} emitted files; model payload: {}.", report.files.len(), report.model_payload);
            Ok(())
        }
        Commands::ValidateGrok1Artifact {
            manifest, artifact_index, plan_fingerprints, output_root, strict_router_protection,
        } => cmd_validate_grok1_artifact(
            manifest, artifact_index, plan_fingerprints, output_root, strict_router_protection,
        ),
        Commands::QuantizeGoz1 {
            input_dir, output, manifest, input_format, gif_threshold, use_embedded_baseline,
            saaq_tau_map, verify,
        } => cmd_quantize_goz1(
            input_dir, output, input_format,
            quantize::QuantizeGoz1Options {
                manifest, gif_threshold, use_embedded_baseline, saaq_tau_map, verify,
            },
        ),
        Commands::Artifacts { cmd } => cmd_artifacts(cmd),
    }
}

fn cmd_validate_ingest(manifest: PathBuf, checkpoint: Option<PathBuf>) -> anyhow::Result<()> {
    artifact::validate_ingest_path(&manifest, checkpoint.as_deref())
        .map_err(|e| anyhow::anyhow!("Ingest validation failed: {}", e))?;
    println!("Ingest validation passed for {}", manifest.display());
    Ok(())
}

fn cmd_convert_grok1(
    checkpoint: Option<PathBuf>,
    manifest: PathBuf,
    output_root: PathBuf,
    format: String,
    protect_routers: bool,
    protect_norms: bool,
    receipt: ReceiptFlags,
) -> anyhow::Result<()> {
    let options = ConvertOptions {
        checkpoint: checkpoint.as_deref(),
        manifest: &manifest,
        output_root: &output_root,
        format: &format,
        protect_routers,
        protect_norms,
        dry_run: receipt.dry_run,
    };
    let index = if receipt.emit_receipt {
        artifact::convert_grok1_with_receipt(options)
    } else {
        artifact::convert_grok1(options)
    }
    .map_err(|e| anyhow::anyhow!("Grok-1 conversion failed: {}", e))?;
    println!(
        "Grok-1 conversion metadata written to {} ({} tensors, {} routers).",
        output_root.display(),
        index.tensor_count,
        index.router_count
    );
    Ok(())
}

fn cmd_smoke_grok1(
    checkpoint: Option<PathBuf>,
    manifest: PathBuf,
    block: usize,
    include_embedding: bool,
    include_final_norm: bool,
    output_root: PathBuf,
    receipt: ReceiptFlags,
) -> anyhow::Result<()> {
    let options = SmokeOptions {
        checkpoint: checkpoint.as_deref(),
        manifest: &manifest,
        block,
        include_embedding,
        include_final_norm,
        output_root: &output_root,
        dry_run: receipt.dry_run,
    };
    let index = if receipt.emit_receipt {
        artifact::smoke_grok1_with_receipt(options)
    } else {
        artifact::smoke_grok1(options)
    }
    .map_err(|e| anyhow::anyhow!("Grok-1 smoke validation failed: {}", e))?;
    println!(
        "Grok-1 smoke metadata written to {} ({} tensors, {} routers).",
        output_root.display(),
        index.tensor_count,
        index.router_count
    );
    Ok(())
}

fn cmd_validate_grok1_artifact(
    manifest: PathBuf,
    artifact_index: PathBuf,
    plan_fingerprints: Option<PathBuf>,
    output_root: Option<PathBuf>,
    strict_router_protection: bool,
) -> anyhow::Result<()> {
    let report = artifact::validate_grok1_artifact(
        &manifest,
        &artifact_index,
        plan_fingerprints.as_deref(),
        output_root.as_deref(),
        strict_router_protection,
    )
    .map_err(|e| anyhow::anyhow!("Grok-1 artifact validation failed: {}", e))?;
    println!(
        "Grok-1 artifact validation {} ({} tensors, {} routers).",
        report.status, report.artifact_tensor_count, report.router_count
    );
    Ok(())
}
