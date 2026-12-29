//! Out-of-Core (OOC) solver resource configuration passthrough.
//!
//! By architectural design, the framework does NOT implement a custom GINO / paging engine;
//! instead it exposes a uniform, serde-serializable [`SolverResourceConfig`] that is passed
//! through to solver backends (e.g., `FaerLltConfig`, `FaerLuConfig`, or external OOC direct
//! backends such as MUMPS / PARDISO / SuperLU_DIST) and validated eagerly before factorization.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use serde::{Deserialize, Serialize};

static PROBE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Resource and Out-of-Core (OOC) scratch-directory configuration passed through to solver backends.
///
/// Defaults to pure in-core execution (`scratch_dir: None`, `ooc_memory_mb: None`, `allow_ooc: false`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SolverResourceConfig {
    /// Optional directory where an OOC-capable solver backend may place temporary factor files.
    #[serde(default)]
    pub scratch_dir: Option<PathBuf>,
    /// Optional in-core memory ceiling (in MiB) above which an OOC-capable solver spills to `scratch_dir`.
    #[serde(default)]
    pub ooc_memory_mb: Option<usize>,
    /// Enables Out-of-Core spill when supported by the selected solver backend.
    #[serde(default)]
    pub allow_ooc: bool,
}

/// Validates [`SolverResourceConfig`] and verifies scratch-directory writability when
/// `allow_ooc == true`, without creating any paging/GINO runtime engine.
///
/// Returns:
/// - `Ok(None)` when `config.allow_ooc == false` (pure in-core mode; touches no files).
/// - `Ok(Some(path))` when `config.allow_ooc == true` and `path` exists, is a directory, and
///   passes a create/write/remove probe leaving zero leftover files.
/// - `Err(DiagnosticError)` on invalid `ooc_memory_mb == Some(0)`, missing `scratch_dir` while
///   `allow_ooc == true`, nonexistent/non-directory path, or unwritable directory.
pub fn validate_ooc_scratch_dir(config: &SolverResourceConfig) -> KernelResult<Option<PathBuf>> {
    if let Some(0) = config.ooc_memory_mb {
        return Err(DiagnosticError::new(
            ErrorDomain::BUDGET,
            ErrorCode::INVALID_ARGUMENT,
            "SolverResourceConfig ooc_memory_mb must be >= 1 when specified",
        ));
    }

    if !config.allow_ooc {
        return Ok(None);
    }

    let dir = config.scratch_dir.as_ref().ok_or_else(|| {
        DiagnosticError::new(
            ErrorDomain::BUDGET,
            ErrorCode::INVALID_ARGUMENT,
            "SolverResourceConfig allow_ooc is true but scratch_dir is not specified",
        )
    })?;

    let meta = fs::metadata(dir).map_err(|e| {
        DiagnosticError::new(
            ErrorDomain::BUDGET,
            "OOC_SCRATCH_INVALID",
            format!(
                "OOC scratch_dir '{}' is not accessible: {}",
                dir.display(),
                e
            ),
        )
    })?;

    if !meta.is_dir() {
        return Err(DiagnosticError::new(
            ErrorDomain::BUDGET,
            "OOC_SCRATCH_INVALID",
            format!("OOC scratch_dir '{}' is not a directory", dir.display()),
        ));
    }

    // Perform an atomic create-new write probe and immediately remove it to prove real writability.
    let seq = PROBE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let probe_path = dir.join(format!(
        ".rustulation_ooc_probe_{}_{}",
        std::process::id(),
        seq
    ));

    let write_res = (|| -> std::io::Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&probe_path)?;
        f.write_all(b"ooc_probe")?;
        f.flush()?;
        Ok(())
    })();

    // Always clean up if the probe file was created.
    let remove_res = fs::remove_file(&probe_path);

    if let Err(e) = write_res {
        return Err(DiagnosticError::new(
            ErrorDomain::BUDGET,
            "OOC_SCRATCH_UNWRITABLE",
            format!(
                "OOC scratch_dir '{}' is not writable: {}",
                dir.display(),
                e
            ),
        ));
    }

    if let Err(e) = remove_res {
        return Err(DiagnosticError::new(
            ErrorDomain::BUDGET,
            "OOC_SCRATCH_UNWRITABLE",
            format!(
                "OOC scratch_dir '{}' failed probe cleanup at '{}': {}",
                dir.display(),
                probe_path.display(),
                e
            ),
        ));
    }

    Ok(Some(dir.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_pure_in_core_and_skips_fs() {
        let cfg = SolverResourceConfig::default();
        assert!(!cfg.allow_ooc);
        assert!(cfg.scratch_dir.is_none());
        assert!(cfg.ooc_memory_mb.is_none());
        assert_eq!(validate_ooc_scratch_dir(&cfg).unwrap(), None);

        // Even with a nonexistent path, allow_ooc=false stays pure in-core.
        let cfg_inactive = SolverResourceConfig {
            scratch_dir: Some(PathBuf::from("/nonexistent_ooc_dir_should_not_be_checked")),
            ooc_memory_mb: Some(1024),
            allow_ooc: false,
        };
        assert_eq!(validate_ooc_scratch_dir(&cfg_inactive).unwrap(), None);
    }

    #[test]
    fn serde_roundtrip_and_zero_memory_validation() {
        let cfg = SolverResourceConfig {
            scratch_dir: Some(PathBuf::from("/tmp/rustulation_ooc")),
            ooc_memory_mb: Some(4096),
            allow_ooc: true,
        };
        let json = serde_json::to_string(&cfg).unwrap();
        let back: SolverResourceConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cfg);

        let empty: SolverResourceConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(empty, SolverResourceConfig::default());

        let zero_mem = SolverResourceConfig {
            ooc_memory_mb: Some(0),
            ..Default::default()
        };
        assert!(validate_ooc_scratch_dir(&zero_mem).is_err());
    }

    #[test]
    fn validate_writable_dir_and_reject_invalid_paths() {
        let base = std::env::temp_dir().join(format!(
            "rustulation_ooc_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let ok_cfg = SolverResourceConfig {
            scratch_dir: Some(base.clone()),
            ooc_memory_mb: Some(512),
            allow_ooc: true,
        };
        assert_eq!(validate_ooc_scratch_dir(&ok_cfg).unwrap(), Some(base.clone()));
        // Verify zero leftover probe files.
        assert_eq!(fs::read_dir(&base).unwrap().count(), 0);

        // Missing scratch_dir when allow_ooc=true must fail.
        let missing_dir = SolverResourceConfig {
            scratch_dir: None,
            ooc_memory_mb: Some(512),
            allow_ooc: true,
        };
        assert!(validate_ooc_scratch_dir(&missing_dir).is_err());

        // Nonexistent dir must fail.
        let nonexist = SolverResourceConfig {
            scratch_dir: Some(base.join("does_not_exist")),
            ooc_memory_mb: Some(512),
            allow_ooc: true,
        };
        assert!(validate_ooc_scratch_dir(&nonexist).is_err());

        // Regular file passed as scratch_dir must fail.
        let file_path = base.join("not_a_dir.tmp");
        fs::write(&file_path, b"hello").unwrap();
        let file_cfg = SolverResourceConfig {
            scratch_dir: Some(file_path.clone()),
            ooc_memory_mb: Some(512),
            allow_ooc: true,
        };
        assert!(validate_ooc_scratch_dir(&file_cfg).is_err());

        let _ = fs::remove_dir_all(&base);
    }
}
