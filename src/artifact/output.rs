//! Shared publication order for conversion and smoke metadata.
use super::{
    ARTIFACT_META_FILE, ArtifactIndex, GrokOzempicError, PLAN_FINGERPRINTS_FILE, Result,
    SMOKE_PLAN_FINGERPRINTS_FILE, WarningRecord, artifact_meta, conversion_summary,
    plan_fingerprint_map, receipt, reject_manifest_alias, smoke_summary, write_json,
};
use std::fs;
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};

pub(super) const INCOMPLETE: &[u8] = b"ai-ozempic: metadata publication incomplete\n";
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
        check_destinations(
            root,
            manifest,
            emit_receipt,
            files.iter().copied().chain(meta),
            |dir| tempfile::NamedTempFile::new_in(dir).map(drop),
        )?;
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
        let (previous, writer) = receipt::check_previous_outputs(
            &receipt_path,
            &summary_path,
            &emitted,
            emit_receipt,
            |path| {
                recognize_previous_summary(
                    path,
                    &index_file,
                    &receipt_path,
                    &summary,
                    self.render,
                    emit_receipt,
                )
            },
        )?;

        // Check the copy's access mode before invalidating the last successful run.
        let copy = self
            .copy_manifest
            .then(|| prepare_copy(manifest, &root.join(MANIFEST_COPY)))
            .transpose()?;
        let permissions = receipt::recovery_permissions(&previous, &index_file)?;
        let publication = Summary::prepare(&summary_path, writer, permissions.summary)?;
        invalidate_then_publish(copy, || {
            publication.invalidate(previous, &receipt_path, &summary_path)
        })?;
        self.write_metadata(root, index, warnings)?;
        finish_metadata_outputs(
            root,
            index,
            emit_receipt.then_some(receipt_path),
            (self.summary, summary),
            publication,
            permissions.receipt,
            emitted,
        )
    }

    fn write_metadata(
        &self,
        root: &Path,
        index: &ArtifactIndex,
        warnings: &[WarningRecord],
    ) -> Result<()> {
        write_json(root.join(self.index), index)?;
        write_json(root.join(self.fingerprints), &plan_fingerprint_map(index))?;
        write_json(root.join(self.warnings), warnings)
    }
}

pub(super) fn invalidate_then_publish(
    copy: Option<PreparedCopy>,
    invalidate: impl FnOnce() -> Result<()>,
) -> Result<()> {
    invalidate()?;
    if let Some(copy) = copy {
        copy.publish()?;
    }
    Ok(())
}

// Retain the existing inode when its access mode is already suitable.
// A tighter Unix mode is applied only to a private staged file.
pub(super) enum PreparedCopy {
    InPlace(fs::File, fs::File),
    #[cfg(unix)]
    Staged(tempfile::NamedTempFile, PathBuf),
}

impl PreparedCopy {
    fn publish(self) -> Result<()> {
        match self {
            Self::InPlace(mut source, mut destination) => {
                destination.set_len(0)?;
                std::io::copy(&mut source, &mut destination)?;
            }
            #[cfg(unix)]
            Self::Staged(file, path) => {
                file.persist(path).map_err(|error| error.error)?;
            }
        }
        Ok(())
    }
}

#[cfg(not(unix))]
pub(super) fn prepare_copy(input: &Path, output: &Path) -> Result<PreparedCopy> {
    let source = fs::File::open(input)?;
    let destination = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(output)?;
    Ok(PreparedCopy::InPlace(source, destination))
}

#[cfg(unix)]
pub(super) fn prepare_copy(input: &Path, output: &Path) -> Result<PreparedCopy> {
    use std::os::unix::fs::MetadataExt;
    let source = fs::File::open(input)?;
    let metadata = source.metadata()?;
    let mode = (metadata.mode() & 0o044) | 0o600;
    match fs::symlink_metadata(output) {
        Ok(previous) => prepare_existing_copy(source, output, &previous, mode, metadata.gid()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            stage_copy(source, output, mode, metadata.gid())
        }
        Err(e) => Err(e.into()),
    }
}

#[cfg(unix)]
fn prepare_existing_copy(
    source: fs::File,
    output: &Path,
    previous: &fs::Metadata,
    mode: u32,
    group: u32,
) -> Result<PreparedCopy> {
    use std::os::unix::fs::MetadataExt;
    let existing = previous.mode() & 0o777;
    let mut allowed = mode & existing;
    if previous.gid() != group {
        allowed &= !0o040;
    }
    if allowed == existing {
        let destination = fs::OpenOptions::new().write(true).open(output)?;
        let input = source.metadata()?;
        let target = destination.metadata()?;
        if (input.dev(), input.ino()) == (target.dev(), target.ino()) {
            return Err(GrokOzempicError::ArtifactValidation(
                "input manifest aliases the manifest copy".into(),
            ));
        }
        return Ok(PreparedCopy::InPlace(source, destination));
    }
    receipt::check_replacement_access(output, previous)?;
    stage_copy(source, output, allowed, group)
}

#[cfg(unix)]
fn stage_copy(mut source: fs::File, output: &Path, mode: u32, group: u32) -> Result<PreparedCopy> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let parent = output.parent().expect("manifest output directory");
    let mut file = tempfile::Builder::new()
        .permissions(fs::Permissions::from_mode(mode))
        .tempfile_in(parent)?;
    let metadata = file.as_file().metadata()?;
    if metadata.gid() != group {
        file.as_file()
            .set_permissions(fs::Permissions::from_mode(metadata.mode() & 0o707))?;
    }
    std::io::copy(&mut source, file.as_file_mut())?;
    Ok(PreparedCopy::Staged(file, output.to_path_buf()))
}

pub(super) fn check_destinations<'a>(
    root: &Path,
    manifest: &Path,
    emit_receipt: bool,
    names: impl Iterator<Item = &'a str>,
    probe: impl FnOnce(&Path) -> std::io::Result<()>,
) -> Result<()> {
    let mut needs_creation = false;
    for name in names {
        needs_creation |= !check_destination(&root.join(name), manifest, emit_receipt)?;
    }
    if needs_creation {
        // Plain in-place reruns can only reuse files in a nonwritable directory.
        probe(root)?;
    }
    Ok(())
}

/// Validate an existing destination and report whether it already exists.
fn check_destination(path: &Path, manifest: &Path, emit_receipt: bool) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            let label = if path.ends_with(MANIFEST_COPY) {
                "manifest copy"
            } else {
                "metadata output"
            };
            receipt::check_write_destination(path, &metadata, emit_receipt)?;
            // Linux file bind mounts can alias any source or sibling with nlink == 1.
            #[cfg(target_os = "linux")]
            receipt::reject_file_mount(path)?;
            reject_manifest_alias(manifest, path, label)?;
            Ok(true)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

// Without directory write access we cannot unlink a prior PASS summary.
// Record an explicit retry state before changing any of the bundle files.
pub(super) fn mark_incomplete(mut file: &fs::File) -> Result<()> {
    file.write_all(INCOMPLETE)?;
    file.set_len(INCOMPLETE.len() as u64)?;
    file.rewind()?;
    Ok(())
}

fn recognize_previous_summary(
    path: &Path,
    index_path: &Path,
    receipt_path: &Path,
    incoming_summary: &str,
    render: fn(&ArtifactIndex) -> String,
    emit_receipt: bool,
) -> Result<()> {
    let existing = fs::read(path)?;
    // An exact marker is self-identifying even if the index is write-only.
    if existing == INCOMPLETE {
        return Ok(());
    }
    let previous = read_previous_index(index_path, emit_receipt)?.map(|index| render(&index));
    let expected = previous.as_deref().unwrap_or(incoming_summary);
    if !recognized_bytes(&existing, expected.as_bytes())
        && !receipt::records_file(receipt_path, path)?
    {
        return Err(GrokOzempicError::ArtifactValidation(format!(
            "existing file does not match the previous generated summary: {}; restore {} or use another output directory",
            path.display(),
            index_path.display()
        )));
    }
    Ok(())
}

// Each interrupted retry can replace a different prefix. Every header
// byte must still come from the marker or the matching generated summary.
pub(super) fn recognized_bytes(existing: &[u8], expected: &[u8]) -> bool {
    if existing == expected || existing == INCOMPLETE {
        return true;
    }
    let n = INCOMPLETE.len();
    if let Some(tail) = existing.strip_prefix(INCOMPLETE) {
        return expected.get(n..).is_some_and(|body| body.starts_with(tail));
    }
    if existing.get(n..) != expected.get(n..) || existing.len() < n {
        return false;
    }
    existing[..n]
        .iter()
        .zip(expected)
        .zip(INCOMPLETE)
        .all(|((actual, generated), marker)| actual == generated || actual == marker)
}

fn read_previous_index(path: &Path, emit_receipt: bool) -> Result<Option<ArtifactIndex>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_file() => read_index_contents(path, emit_receipt),
        Ok(_) => Err(GrokOzempicError::ArtifactValidation(format!(
            "previous index is not a regular file: {}",
            path.display()
        ))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn read_index_contents(path: &Path, emit_receipt: bool) -> Result<Option<ArtifactIndex>> {
    match fs::read(path) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes).ok()),
        // A plain writer can retry the same operation against its own
        // rendering. Receipt writers must still be able to hash the index.
        Err(e) if !emit_receipt && e.kind() == std::io::ErrorKind::PermissionDenied => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Keep the original summary inode available until receipt removal succeeds.
pub(super) fn remove_pair(summary: &Path, receipt: &Path) -> Result<()> {
    remove_pair_with(
        summary,
        || fs::remove_file(receipt),
        |backup| backup.close(),
        &mut std::io::stderr(),
    )
}

pub(super) fn remove_pair_with(
    summary: &Path,
    remove_receipt: impl FnOnce() -> std::io::Result<()>,
    dispose: impl FnOnce(tempfile::TempPath) -> std::io::Result<()>,
    warnings: &mut dyn Write,
) -> Result<()> {
    let root = summary.parent().expect("summary directory");
    let name = summary
        .file_name()
        .expect("summary filename")
        .to_string_lossy();
    let mut saved = tempfile::Builder::new()
        .prefix(&format!(".{name}.rollback-"))
        .tempfile_in(root)?
        .into_temp_path();
    fs::rename(summary, &saved)?;
    if let Err(remove) = remove_receipt() {
        if let Err(restore) = fs::rename(&saved, summary) {
            saved.disable_cleanup(true);
            return Err(std::io::Error::other(format!(
                "receipt removal failed ({remove}), summary restoration failed ({restore}), recover from {}",
                saved.display()
            )).into());
        }
        return Err(remove.into());
    }
    // The previous receipt is gone. Cleanup must not stop its replacement.
    let backup = saved.to_path_buf();
    if let Err(error) = dispose(saved) {
        let _ = writeln!(
            warnings,
            "warning: could not remove summary backup {}: {error}",
            backup.display()
        );
    }
    Ok(())
}

pub(super) fn publish_file(
    path: &Path,
    permissions: Option<fs::Permissions>,
    write: impl FnOnce(&mut fs::File) -> Result<()>,
) -> Result<()> {
    let mut staged = stage_file(path, permissions)?;
    write(staged.as_file_mut())?;
    staged.persist(path).map_err(|error| error.error)?;
    Ok(())
}

fn stage_file(
    path: &Path,
    permissions: Option<fs::Permissions>,
) -> Result<tempfile::NamedTempFile> {
    let root = path
        .parent()
        .expect("output is placed inside the output root");
    let builder = tempfile::Builder::new();
    #[cfg(unix)]
    let builder = {
        use std::os::unix::fs::PermissionsExt;
        let mut builder = builder;
        // Apply restrictions at creation so staged data is private too.
        let mode = permissions.map_or(0o666, |p| p.mode() & 0o666);
        builder.permissions(fs::Permissions::from_mode(mode));
        builder
    };
    #[cfg(not(unix))]
    let _ = permissions;
    Ok(builder.tempfile_in(root)?)
}

enum Summary {
    InPlace(fs::File),
    Staged(tempfile::NamedTempFile),
}

impl Summary {
    fn prepare(
        path: &Path,
        writer: Option<fs::File>,
        permissions: Option<fs::Permissions>,
    ) -> Result<Self> {
        if let Some(file) = writer {
            return Ok(Self::InPlace(file));
        }
        let staged = stage_file(path, permissions)?;
        // Plain reruns must recognize the prior summary too. Check the
        // effective mode after umask before changing the previous bundle.
        fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(staged.path())?;
        Ok(Self::Staged(staged))
    }

    fn invalidate(
        &self,
        previous: receipt::OutputPermissions,
        receipt_path: &Path,
        summary_path: &Path,
    ) -> Result<()> {
        if let Self::InPlace(file) = self {
            mark_incomplete(file)?;
        }
        receipt::clear_previous_output(previous, receipt_path, summary_path)
    }

    fn publish(self, path: &Path, text: &[u8]) -> Result<()> {
        match self {
            Self::InPlace(file) => write_in_place(file, text)?,
            Self::Staged(mut staged) => {
                staged.write_all(text)?;
                staged.persist(path).map_err(|error| error.error)?;
            }
        }
        Ok(())
    }
}

// Keep the marker until the entire body has been written.
pub(super) fn write_in_place(mut file: impl Write + Seek, text: &[u8]) -> std::io::Result<()> {
    let (header, body) = text.split_at(INCOMPLETE.len());
    file.seek(std::io::SeekFrom::Start(INCOMPLETE.len() as u64))?;
    file.write_all(body)?;
    file.rewind()?;
    file.write_all(header)
}

fn finish_metadata_outputs(
    output_root: &Path,
    index: &ArtifactIndex,
    receipt_path: Option<PathBuf>,
    summary: (&'static str, String),
    publication: Summary,
    permissions: Option<fs::Permissions>,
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
    let (name, text) = summary;
    let summary_path = output_root.join(name);
    publication.publish(&summary_path, text.as_bytes())?;
    emitted.push(name);
    if let Some(path) = receipt_path {
        let result = receipt::build(output_root, index.dry_run, &emitted)
            .and_then(|receipt| receipt::publish(&path, &receipt, permissions));
        if let Err(error) = result {
            fs::remove_file(summary_path).map_err(|cleanup| {
                GrokOzempicError::ArtifactValidation(format!(
                    "{error}; failed to remove incomplete run summary: {cleanup}"
                ))
            })?;
            return Err(error);
        }
    }
    Ok(())
}
