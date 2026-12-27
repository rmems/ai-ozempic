use super::{ARTIFACT_META_FILE, file_digest};
use crate::error::{GrokOzempicError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::Path;

const SCHEMA: &str = "ai-ozempic-artifact-receipt";
const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
pub struct ArtifactReceipt {
    pub schema: String,
    pub schema_version: u32,
    pub dry_run: bool,
    pub model_payload: ModelPayloadStatus,
    pub files: Vec<ArtifactReceiptFile>,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelPayloadStatus {
    /// The metadata emitter wrote no model weight files.
    Absent,
}

impl std::fmt::Display for ModelPayloadStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Absent => f.write_str("absent"),
        }
    }
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactReceiptFile {
    pub path: String,
    pub byte_count: u64,
    pub sha256: String,
}

pub(super) fn guard_shared_metadata(dry_run: bool, other_receipt: &Path) -> Result<()> {
    if dry_run {
        return Ok(());
    }
    match read_receipt(other_receipt) {
        Ok(receipt) if receipt.dry_run => Ok(()),
        Ok(_) => Err(invalid(format!(
            "writing shared metadata would invalidate {}; choose another output directory",
            other_receipt.display()
        ))),
        Err(GrokOzempicError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

pub(super) struct OutputPermissions {
    pub summary: Option<fs::Permissions>,
    pub receipt: Option<fs::Permissions>,
}

// Atomic replacement creates a new inode. Reject ACLs we cannot preserve
// before invalidating a previous output or creating one we cannot replace.
#[cfg(target_os = "linux")]
fn reject_acl(path: &Path, attribute: &str) -> Result<()> {
    use rustix::io::Errno;
    match rustix::fs::getxattr(path, attribute, &mut [0u8; 1][..]) {
        Err(Errno::NODATA | Errno::NOTSUP) => Ok(()),
        Ok(_) | Err(Errno::RANGE) => Err(invalid(format!(
            "cannot preserve {attribute} on {}. Use an output directory without a default ACL",
            path.display()
        ))),
        Err(e) => Err(std::io::Error::from(e).into()),
    }
}

#[cfg(windows)]
pub(super) fn access_descriptor(file: &fs::File) -> std::io::Result<Vec<u32>> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Security::{
        DACL_SECURITY_INFORMATION, GROUP_SECURITY_INFORMATION, GetKernelObjectSecurity,
        OWNER_SECURITY_INFORMATION,
    };
    let flags = OWNER_SECURITY_INFORMATION | GROUP_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION;
    let mut bytes = 0;
    let handle = file.as_raw_handle();
    // SAFETY: file owns the live handle. A null buffer with zero length
    // queries the size of the self-relative security descriptor.
    unsafe { GetKernelObjectSecurity(handle, flags, std::ptr::null_mut(), 0, &mut bytes) };
    if bytes == 0 {
        return Err(std::io::Error::last_os_error());
    }
    let mut data = vec![0u32; (bytes as usize).div_ceil(4)];
    // SAFETY: the DWORD-aligned buffer covers at least bytes writable bytes.
    if unsafe {
        GetKernelObjectSecurity(handle, flags, data.as_mut_ptr().cast(), bytes, &mut bytes)
    } == 0
    {
        return Err(std::io::Error::last_os_error());
    }
    Ok(data)
}

pub(super) fn check_write_destination(
    path: &Path,
    metadata: &fs::Metadata,
    will_hash: bool,
) -> Result<()> {
    if !metadata.file_type().is_file() {
        return Err(invalid(format!(
            "receipt output destination is not a regular file: {}",
            path.display()
        )));
    }
    #[cfg(any(unix, windows))]
    reject_multiple_links(path, metadata)?;
    if metadata.permissions().readonly() {
        return Err(invalid(format!(
            "receipt output is read-only: {}",
            path.display()
        )));
    }
    // Only receipt writers need to reopen sidecars for hashing.
    fs::OpenOptions::new()
        .read(will_hash)
        .write(true)
        .open(path)
        .map_err(|error| {
            invalid(format!(
                "cannot open receipt output for writing{} {}: {error}",
                if will_hash { " and hashing" } else { "" },
                path.display()
            ))
        })?;
    Ok(())
}

#[cfg(any(unix, windows))]
fn reject_multiple_links(path: &Path, metadata: &fs::Metadata) -> Result<()> {
    if link_count(path, metadata)? > 1 {
        return Err(invalid(format!(
            "receipt output destination has multiple hard links: {}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn link_count(_path: &Path, metadata: &fs::Metadata) -> std::io::Result<u64> {
    use std::os::unix::fs::MetadataExt;
    Ok(metadata.nlink())
}

#[cfg(windows)]
fn link_count(path: &Path, _metadata: &fs::Metadata) -> std::io::Result<u64> {
    use std::os::windows::fs::OpenOptionsExt;
    // A metadata-only handle can query the link count on a write-only destination.
    let file = fs::OpenOptions::new().access_mode(0).open(path)?;
    Ok(winapi_util::file::information(&file)?.number_of_links())
}

#[cfg(target_os = "linux")]
mod mounts;
#[cfg(target_os = "linux")]
pub(super) use mounts::reject_file_mount;

#[cfg(unix)]
pub(super) fn check_replacement_access(path: &Path, metadata: &fs::Metadata) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    #[cfg(target_os = "linux")]
    reject_acl(path, "system.posix_acl_access")?;
    #[cfg(target_os = "linux")]
    reject_file_mount(path)?;
    let probe = tempfile::NamedTempFile::new_in(path.parent().expect("output directory"))?;
    let new = probe.as_file().metadata()?;
    if (metadata.uid(), metadata.gid()) != (new.uid(), new.gid()) {
        return Err(invalid(format!(
            "replacement would change owner or group on {}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(windows)]
fn check_replacement_access(path: &Path, metadata: &fs::Metadata) -> Result<()> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::DELETE;

    if metadata.permissions().readonly() {
        return Err(invalid(format!("output is read-only: {}", path.display())));
    }
    let probe = tempfile::NamedTempFile::new_in(path.parent().expect("output directory"))?;
    if access_descriptor(&fs::File::open(path)?)? != access_descriptor(probe.as_file())? {
        return Err(invalid(format!(
            "replacement would change Windows access permissions on {}",
            path.display()
        )));
    }
    // A reader may share reads and writes while blocking deletion.
    // Probe both receipt and summary before invalidating either one.
    fs::OpenOptions::new()
        .access_mode(DELETE)
        .open(path)
        .map_err(|error| invalid(format!("cannot replace output {}: {error}", path.display())))?;
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn check_replacement_access(_path: &Path, _metadata: &fs::Metadata) -> Result<()> {
    Ok(())
}

fn check_prior_access(path: &Path, metadata: &fs::Metadata, in_place: bool) -> Result<()> {
    #[cfg(unix)]
    check_write_destination(path, metadata, true)?;
    #[cfg(windows)]
    reject_multiple_links(path, metadata)?;
    if in_place {
        #[cfg(target_os = "linux")]
        {
            reject_acl(path, "system.posix_acl_access")?;
            reject_file_mount(path)?;
        }
        return Ok(());
    }
    check_replacement_access(path, metadata)
}

fn check_previous(
    path: &Path,
    in_place: bool,
    recognize: impl FnOnce(&Path) -> Result<()>,
) -> Result<Option<fs::Permissions>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_file() => {
            check_prior_access(path, &metadata, in_place)?;
            recognize(path)?;
            Ok(Some(metadata.permissions()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Ok(_) => Err(invalid(format!(
            "output path is not a regular file: {}",
            path.display()
        ))),
        Err(e) => Err(e.into()),
    }
}

pub(super) fn check_previous_outputs(
    receipt_path: &Path,
    summary_path: &Path,
    emitted: &[&str],
    emit_receipt: bool,
    recognize_summary: impl FnOnce(&Path) -> Result<()>,
) -> Result<(OutputPermissions, Option<fs::File>)> {
    #[cfg(target_os = "linux")]
    reject_acl(
        receipt_path
            .parent()
            .expect("receipt has an output directory"),
        "system.posix_acl_default",
    )?;
    let receipt = check_previous(receipt_path, false, |path| {
        recognize_emitter_receipt(path, summary_path, emitted)
    })?;
    // A plain Unix rerun can update a writable summary even when the
    // directory does not permit creating or removing entries.
    let in_place = cfg!(unix) && !emit_receipt && receipt.is_none();
    let mut summary = check_previous(summary_path, in_place, recognize_summary)?;
    let writer = if in_place && summary.take().is_some() {
        Some(fs::OpenOptions::new().write(true).open(summary_path)?)
    } else {
        None
    };
    Ok((OutputPermissions { summary, receipt }, writer))
}

pub(super) fn clear_previous_output(
    previous: OutputPermissions,
    receipt_path: &Path,
    summary_path: &Path,
    index_path: &Path,
) -> Result<OutputPermissions> {
    let publication = recovery_permissions(&previous, index_path)?;
    for (path, permissions) in [
        (receipt_path, previous.receipt),
        (summary_path, previous.summary),
    ] {
        if permissions.is_some() {
            fs::remove_file(path)?;
        }
    }
    Ok(publication)
}

fn recognize_emitter_receipt(path: &Path, summary: &Path, emitted: &[&str]) -> Result<()> {
    let receipt = read_receipt(path)?;
    if receipt.files.iter().any(|file| !is_sha256(&file.sha256)) {
        return Err(invalid_receipt(path, "invalid SHA-256 digest"));
    }
    let summary_name = summary.file_name().and_then(|name| name.to_str());
    let shared_metadata = (!receipt.dry_run).then_some(ARTIFACT_META_FILE);
    let expected: BTreeSet<_> = emitted
        .iter()
        .copied()
        .chain(summary_name)
        .chain(shared_metadata)
        .collect();
    let actual: BTreeSet<_> = receipt
        .files
        .iter()
        .map(|file| file.path.as_str())
        .collect();
    if actual != expected || actual.len() != receipt.files.len() {
        return Err(invalid_receipt(
            path,
            "file inventory does not match the expected files for this command",
        ));
    }
    Ok(())
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn recovery_permissions(
    previous: &OutputPermissions,
    index_path: &Path,
) -> Result<OutputPermissions> {
    let (summary, receipt) = (previous.summary.clone(), previous.receipt.clone());
    #[cfg(unix)]
    let (mut summary, mut receipt) = (summary, receipt);
    // A retry may find just one output after an interrupted publication.
    #[cfg(unix)]
    if summary.is_some() || receipt.is_some() || index_path.try_exists()? {
        use std::os::unix::fs::PermissionsExt;
        summary.get_or_insert_with(|| fs::Permissions::from_mode(0o600));
        receipt.get_or_insert_with(|| fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    let _ = index_path;
    Ok(OutputPermissions { summary, receipt })
}

pub(super) fn records_file(receipt_path: &Path, path: &Path) -> Result<bool> {
    let receipt = match read_receipt(receipt_path) {
        Ok(receipt) => receipt,
        Err(GrokOzempicError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(false);
        }
        Err(error) => return Err(error),
    };
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let Some(entry) = receipt.files.iter().find(|entry| entry.path == name) else {
        return Ok(false);
    };
    let (byte_count, sha256) = file_digest(path)?;
    Ok(entry.byte_count == byte_count && entry.sha256 == sha256)
}

pub(super) fn build(root: &Path, dry_run: bool, emitted: &[&str]) -> Result<ArtifactReceipt> {
    let files = emitted
        .iter()
        .map(|path| measure(root, path))
        .collect::<Result<_>>()?;
    Ok(ArtifactReceipt {
        schema: SCHEMA.into(),
        schema_version: SCHEMA_VERSION,
        dry_run,
        model_payload: ModelPayloadStatus::Absent,
        files,
    })
}

pub(super) fn publish(
    path: &Path,
    receipt: &ArtifactReceipt,
    permissions: Option<fs::Permissions>,
) -> Result<()> {
    publish_file(path, permissions, |file| {
        serde_json::to_writer_pretty(&mut *file, receipt).map_err(|error| {
            invalid(format!(
                "could not write receipt {}: {error}",
                path.display()
            ))
        })?;
        file.write_all(b"\n")?;
        Ok(())
    })
}

pub(super) fn publish_summary(
    path: &Path,
    summary: &str,
    permissions: Option<fs::Permissions>,
) -> Result<()> {
    publish_file(path, permissions, |file| {
        Ok(file.write_all(summary.as_bytes())?)
    })
}

pub(super) fn publish_file(
    path: &Path,
    permissions: Option<fs::Permissions>,
    write: impl FnOnce(&mut fs::File) -> Result<()>,
) -> Result<()> {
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
    let mut staged = builder.tempfile_in(root)?;
    write(staged.as_file_mut())?;
    staged.persist(path).map_err(|error| error.error)?;
    Ok(())
}

/// Recompute the size and SHA-256 of every file named by a v1 receipt.
///
/// Paths are relative to the directory containing the receipt. Verification
/// checks the recorded bytes, with no claim about model weights or fidelity.
/// Use a trusted directory with no concurrent writers while verifying.
pub fn verify_artifact_receipt(receipt_path: &Path) -> Result<ArtifactReceipt> {
    let receipt = read_receipt(receipt_path)?;
    let root = receipt_path.parent().unwrap_or_else(|| Path::new("."));
    let mut seen = BTreeSet::new();
    for expected in &receipt.files {
        if !seen.insert(expected.path.to_ascii_lowercase()) {
            return Err(invalid(format!(
                "duplicate receipt path: {}",
                expected.path
            )));
        }
        let actual = measure(root, &expected.path)?;
        if actual != *expected {
            return Err(invalid(format!(
                "receipt mismatch for {}: expected {} bytes, sha256 {}; got {} bytes, sha256 {}",
                expected.path,
                expected.byte_count,
                expected.sha256,
                actual.byte_count,
                actual.sha256
            )));
        }
    }
    Ok(receipt)
}

fn read_receipt(receipt_path: &Path) -> Result<ArtifactReceipt> {
    if !fs::symlink_metadata(receipt_path)?.file_type().is_file() {
        return Err(invalid(format!(
            "receipt path is not a regular file: {}",
            receipt_path.display()
        )));
    }
    let bytes = fs::read(receipt_path)?;
    let receipt: ArtifactReceipt = serde_json::from_slice(&bytes)
        .map_err(|e| invalid_receipt(receipt_path, format_args!("failed to parse JSON: {e}")))?;
    if receipt.schema != SCHEMA || receipt.schema_version != SCHEMA_VERSION {
        return Err(invalid_receipt(
            receipt_path,
            "unsupported artifact receipt schema",
        ));
    }
    if receipt.files.is_empty() {
        return Err(invalid_receipt(
            receipt_path,
            "artifact receipt lists no emitted files",
        ));
    }
    Ok(receipt)
}

fn invalid_receipt(path: &Path, reason: impl std::fmt::Display) -> GrokOzempicError {
    invalid(format!(
        "invalid receipt {}: {reason}. If you know this receipt is damaged, move it aside \
         and rerun the original command. If the previous summary cannot be recognized, \
         use a fresh output directory.",
        path.display()
    ))
}

fn measure(root: &Path, relative: &str) -> Result<ArtifactReceiptFile> {
    validate_receipt_path(relative)?;
    let path = root.join(relative);
    let metadata = fs::symlink_metadata(&path)
        .map_err(|e| invalid(format!("cannot inspect receipt file {relative}: {e}")))?;
    if !metadata.file_type().is_file() {
        return Err(invalid(format!(
            "receipt path is not a regular file: {relative}"
        )));
    }
    let (byte_count, sha256) = file_digest(&path)?;
    Ok(ArtifactReceiptFile {
        path: relative.into(),
        byte_count,
        sha256,
    })
}

fn validate_receipt_path(relative: &str) -> Result<()> {
    // V1 emitters only write ASCII basenames. Reject lexical traversal on both
    // Windows and Unix. The verifier requires a stable directory during reads.
    if relative.is_empty()
        || relative.starts_with('.')
        || relative.ends_with('.')
        || is_windows_device_name(relative)
        || !relative
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(invalid(format!("invalid receipt path: {relative:?}")));
    }
    Ok(())
}

fn is_windows_device_name(path: &str) -> bool {
    let stem = path
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || matches!(
            stem.as_bytes(),
            [b'C', b'O', b'M', b'0'..=b'9'] | [b'L', b'P', b'T', b'0'..=b'9']
        )
}

fn invalid(message: impl Into<String>) -> GrokOzempicError {
    GrokOzempicError::ArtifactValidation(message.into())
}
