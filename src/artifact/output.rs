//! Shared publication order for conversion and smoke metadata.
use super::{
    ARTIFACT_META_FILE, ArtifactIndex, GrokOzempicError, PLAN_FINGERPRINTS_FILE, Result,
    SMOKE_PLAN_FINGERPRINTS_FILE, WarningRecord, artifact_meta, conversion_summary,
    plan_fingerprint_map, receipt, reject_manifest_alias, smoke_summary, write_json,
};
use std::fs;
use std::path::{Path, PathBuf};

const MANIFEST_COPY: &str = "manifest.used.json";

pub(super) struct Outputs {
    pub(super) receipt: &'static str,
    peer: &'static str,
    index: &'static str,
    fingerprints: &'static str,
    warnings: &'static str,
    summary: &'static str,
    render: fn(&ArtifactIndex) -> String,
    copy_manifest: bool,
}

pub(super) const CONVERSION: Outputs = Outputs {
    receipt: "artifact.receipt.json",
    peer: "smoke.receipt.json",
    index: "artifact.index.json",
    fingerprints: PLAN_FINGERPRINTS_FILE,
    warnings: "warnings.json",
    summary: "conversion.summary.md",
    render: conversion_summary,
    copy_manifest: true,
};

pub(super) const SMOKE: Outputs = Outputs {
    receipt: CONVERSION.peer,
    peer: CONVERSION.receipt,
    index: "smoke.index.json",
    fingerprints: SMOKE_PLAN_FINGERPRINTS_FILE,
    warnings: "smoke.warnings.json",
    summary: "smoke.summary.md",
    render: smoke_summary,
    copy_manifest: false,
};

impl Outputs {
    fn preflight(&self, root: &Path, manifest: &Path, dry_run: bool) -> Result<Vec<&'static str>> {
        fs::create_dir_all(root)?;
        receipt::guard_shared_metadata(dry_run, &root.join(self.peer))?;
        let mut files = Vec::with_capacity(6);
        if self.copy_manifest {
            files.push(MANIFEST_COPY);
        }
        files.extend([self.index, self.fingerprints, self.warnings]);
        let meta = (!dry_run).then_some(ARTIFACT_META_FILE);
        for name in files.iter().copied().chain(meta) {
            check_destination(&root.join(name), manifest)?;
        }
        Ok(files)
    }

    pub(super) fn write(
        &self,
        root: &Path,
        manifest: &Path,
        index: &ArtifactIndex,
        warnings: &[WarningRecord],
        emit_receipt: bool,
    ) -> Result<()> {
        let emitted = self.preflight(root, manifest, index.dry_run)?;
        let receipt_path = root.join(self.receipt);
        let summary = (self.render)(index);
        let index_file = root.join(self.index);
        let permissions = receipt::clear_previous_output(
            &receipt_path,
            &root.join(self.summary),
            &index_file,
            &emitted,
            |path| {
                recognize_previous_summary(path, &index_file, &receipt_path, &summary, self.render)
            },
        )?;

        self.write_metadata(root, manifest, index, warnings)?;
        finish_metadata_outputs(
            root,
            index,
            emit_receipt.then_some(receipt_path),
            (self.summary, summary),
            permissions,
            emitted,
        )
    }

    fn write_metadata(
        &self,
        root: &Path,
        manifest: &Path,
        index: &ArtifactIndex,
        warnings: &[WarningRecord],
    ) -> Result<()> {
        if self.copy_manifest {
            // Copy bytes only. The source may be a read-only checkout or a mounted fixture.
            let mut source = fs::File::open(manifest)?;
            let mut destination = fs::File::create(root.join(MANIFEST_COPY))?;
            std::io::copy(&mut source, &mut destination)?;
        }
        write_json(root.join(self.index), index)?;
        write_json(root.join(self.fingerprints), &plan_fingerprint_map(index))?;
        write_json(root.join(self.warnings), warnings)
    }
}

fn check_destination(path: &Path, manifest: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            let label = if path.ends_with(MANIFEST_COPY) {
                "manifest copy"
            } else {
                "metadata output"
            };
            reject_manifest_alias(manifest, path, label)?;
            receipt::check_write_destination(path, &metadata)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn recognize_previous_summary(
    path: &Path,
    index_path: &Path,
    receipt_path: &Path,
    incoming_summary: &str,
    render: fn(&ArtifactIndex) -> String,
) -> Result<()> {
    let existing = fs::read(path)?;
    let matches_summary = match read_previous_index(index_path)? {
        Some(index) => existing == render(&index).as_bytes(),
        None => existing == incoming_summary.as_bytes(),
    };
    if !matches_summary && !receipt::records_file(receipt_path, path)? {
        return Err(GrokOzempicError::ArtifactValidation(format!(
            "existing file does not match the previous generated summary: {}; restore {} or use another output directory",
            path.display(),
            index_path.display()
        )));
    }
    Ok(())
}

fn read_previous_index(path: &Path) -> Result<Option<ArtifactIndex>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_file() => {
            Ok(serde_json::from_slice(&fs::read(path)?).ok())
        }
        Ok(_) => Err(GrokOzempicError::ArtifactValidation(format!(
            "previous index is not a regular file: {}",
            path.display()
        ))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn finish_metadata_outputs(
    output_root: &Path,
    index: &ArtifactIndex,
    receipt_path: Option<PathBuf>,
    (summary_path, summary): (&'static str, String),
    permissions: receipt::OutputPermissions,
    mut emitted: Vec<&str>,
) -> Result<()> {
    if !index.dry_run {
        let meta = ARTIFACT_META_FILE;
        let meta_path = output_root.join(meta);
        fs::write(&meta_path, artifact_meta(index)).map_err(|error| {
            GrokOzempicError::ArtifactValidation(format!(
                "could not write metadata {}: {error}",
                meta_path.display()
            ))
        })?;
        emitted.push(meta);
    }
    receipt::publish_summary(
        &output_root.join(summary_path),
        &summary,
        permissions.summary,
    )?;
    emitted.push(summary_path);
    if let Some(path) = receipt_path {
        let result = receipt::build(output_root, index.dry_run, &emitted)
            .and_then(|receipt| receipt::publish(&path, &receipt, permissions.receipt));
        if let Err(error) = result {
            fs::remove_file(output_root.join(summary_path)).map_err(|cleanup| {
                GrokOzempicError::ArtifactValidation(format!(
                    "{error}; failed to remove incomplete run summary: {cleanup}"
                ))
            })?;
            return Err(error);
        }
    }
    Ok(())
}
