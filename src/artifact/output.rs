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
    fn preflight(
        &self,
        root: &Path,
        manifest: &Path,
        dry_run: bool,
        emit_receipt: bool,
    ) -> Result<Vec<&'static str>> {
        fs::create_dir_all(root)?;
        receipt::guard_shared_metadata(dry_run, &root.join(self.peer))?;
        let mut files = Vec::with_capacity(6);
        if self.copy_manifest {
            files.push(MANIFEST_COPY);
        }
        files.extend([self.index, self.fingerprints, self.warnings]);
        let meta = (!dry_run).then_some(ARTIFACT_META_FILE);
        for name in files.iter().copied().chain(meta) {
            check_destination(&root.join(name), manifest, emit_receipt)?;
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
        let emitted = self.preflight(root, manifest, index.dry_run, emit_receipt)?;
        let receipt_path = root.join(self.receipt);
        let summary = (self.render)(index);
        let index_file = root.join(self.index);
        let summary_path = root.join(self.summary);
        let previous =
            receipt::check_previous_outputs(&receipt_path, &summary_path, &emitted, |path| {
                recognize_previous_summary(path, &index_file, &receipt_path, &summary, self.render)
            })?;

        // Check the copy's access mode before invalidating the last successful run.
        let copy = self
            .copy_manifest
            .then(|| prepare_copy(manifest, &root.join(MANIFEST_COPY)))
            .transpose()?;
        let permissions =
            receipt::clear_previous_output(previous, &receipt_path, &summary_path, &index_file)?;
        self.write_metadata(root, copy, index, warnings)?;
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
        copy: Option<(fs::File, fs::File)>,
        index: &ArtifactIndex,
        warnings: &[WarningRecord],
    ) -> Result<()> {
        if let Some((mut source, mut destination)) = copy {
            destination.set_len(0)?;
            std::io::copy(&mut source, &mut destination)?;
        }
        write_json(root.join(self.index), index)?;
        write_json(root.join(self.fingerprints), &plan_fingerprint_map(index))?;
        write_json(root.join(self.warnings), warnings)
    }
}

fn prepare_copy(input: &Path, output: &Path) -> Result<(fs::File, fs::File)> {
    let source = fs::File::open(input)?;
    let mut options = fs::OpenOptions::new();
    options.write(true).create(true).truncate(false);
    #[cfg(unix)]
    let source_permissions = {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        let metadata = source.metadata()?;
        let mode = (metadata.mode() & 0o044) | 0o600;
        options.mode(mode);
        (mode, metadata.gid())
    };
    let destination = options.open(output)?;
    #[cfg(unix)]
    restrict_manifest_copy(&destination, source_permissions)?;
    Ok((source, destination))
}

#[cfg(unix)]
fn restrict_manifest_copy(file: &fs::File, (source_mode, source_group): (u32, u32)) -> Result<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let metadata = file.metadata()?;
    let mut mode = metadata.mode() & source_mode;
    if metadata.gid() != source_group {
        mode &= !0o040;
    }
    if mode != metadata.mode() & 0o777 {
        file.set_permissions(fs::Permissions::from_mode(mode))?;
    }
    Ok(())
}

fn check_destination(path: &Path, manifest: &Path, emit_receipt: bool) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            let label = if path.ends_with(MANIFEST_COPY) {
                "manifest copy"
            } else {
                "metadata output"
            };
            reject_manifest_alias(manifest, path, label)?;
            receipt::check_write_destination(path, &metadata, emit_receipt)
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
