//! Safe zero-copy SoA adapter wrapping a versioned C-ABI `extern "C"` constitutive
//! evaluation function pointer as a `kits::continuum::ConstitutiveModel` (§8.2 #4 & §8.4 P2).

use kernel::abi::{
    map_abi_return_code, validate_abi_header, ConstitutiveBatchAbiArgs, ConstitutiveBatchAbiFn,
    PluginAbiHeader, ABI_FLAG_DETERMINISTIC, ABI_FLAG_THREAD_SAFE, ABI_MODE_PLANE_STRAIN,
    ABI_MODE_PLANE_STRESS, ABI_MODE_SOLID_3D,
};
use kernel::plugin::{CommSideEffect, PluginDescriptor, PluginLifecycle, ThreadSafety};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, MaterialStateLayout, Stress,
};
use kits::diagnostics::{domain_error, DomainErrorCode};
use serde_json::json;

const DOMAIN_MATERIALS_C_ABI: &str = "plugin.materials.c_abi";

/// Safe Rust adapter bridging a version-checked C-ABI `extern "C"` constitutive callback
/// into `kits::continuum::ConstitutiveModel` with zero-copy SoA pointer marshalling,
/// strict slice bounds checking, return-code error mapping, and NaN/Inf rejection.
#[derive(Debug, Clone)]
pub struct CAbiConstitutiveAdapter {
    plugin_id: String,
    slot_id: String,
    flags: u32,
    state_layout: MaterialStateLayout,
    eval_fn: ConstitutiveBatchAbiFn,
}

// Compile-time layout assertions guaranteeing zero-copy pointer casting is 100% sound.
const _: () = {
    assert!(std::mem::size_of::<EngineeringStrain>() == 6 * std::mem::size_of::<f64>());
    assert!(std::mem::align_of::<EngineeringStrain>() == std::mem::align_of::<f64>());
    assert!(std::mem::size_of::<Stress>() == 6 * std::mem::size_of::<f64>());
    assert!(std::mem::align_of::<Stress>() == std::mem::align_of::<f64>());
    assert!(std::mem::size_of::<[f64; 36]>() == 36 * std::mem::size_of::<f64>());
    assert!(std::mem::align_of::<[f64; 36]>() == std::mem::align_of::<f64>());
};

impl CAbiConstitutiveAdapter {
    /// Validates `header` against `RUSTULATION_C_ABI_VERSION`, checks that `slot_id` is
    /// `"constitutive"` or `"material"`, and binds `eval_fn` into a safe `ConstitutiveModel`
    /// implementation.
    pub fn try_new(
        header: &PluginAbiHeader,
        eval_fn: ConstitutiveBatchAbiFn,
        state_layout: MaterialStateLayout,
    ) -> KernelResult<Self> {
        let (slot_id, plugin_id) = validate_abi_header(header)?;
        if slot_id != "material" && slot_id != "constitutive" {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "CAbiConstitutiveAdapter requires slot_id='constitutive' or 'material', got '{slot_id}'"
                ),
            )
            .with_context_str("slot_id", slot_id)
            .with_context_str("plugin_id", plugin_id));
        }
        Ok(Self {
            plugin_id: plugin_id.to_string(),
            slot_id: slot_id.to_string(),
            flags: header.flags,
            state_layout,
            eval_fn,
        })
    }

    pub fn slot_id(&self) -> &str {
        &self.slot_id
    }

    pub fn flags(&self) -> u32 {
        self.flags
    }

    /// Builds a `PluginDescriptor` suitable for registration in `kernel::plugin::PluginRegistry`.
    pub fn descriptor(&self) -> PluginDescriptor {
        let mut desc = PluginDescriptor::new(
            self.plugin_id.clone(),
            self.slot_id.clone(),
            crate::crate_version(),
            format!("C-ABI dynamic constitutive plugin '{}'", self.plugin_id),
        );
        desc.provides = vec![
            "material".to_string(),
            "c_abi".to_string(),
            self.plugin_id.clone(),
        ];
        desc.param_schema = json!({
            "type": "object",
            "additionalProperties": true
        });
        desc.deterministic = (self.flags & ABI_FLAG_DETERMINISTIC) != 0;
        desc.comm_side_effects = CommSideEffect::None;
        desc.thread_safety = if (self.flags & ABI_FLAG_THREAD_SAFE) != 0 {
            ThreadSafety::SendSync
        } else {
            ThreadSafety::SingleThread
        };
        desc.lifecycle = PluginLifecycle::Invocation;
        desc
    }
}

impl ConstitutiveModel for CAbiConstitutiveAdapter {
    fn id(&self) -> &str {
        &self.plugin_id
    }

    fn state_layout(&self) -> MaterialStateLayout {
        self.state_layout.clone()
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        let n = input.strains.len();
        if output.stresses.len() != n {
            return Err(domain_error(
                DOMAIN_MATERIALS_C_ABI,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "C-ABI batch stress buffer length {} does not match strains length {n}",
                    output.stresses.len()
                ),
            ));
        }
        if let Some(ref tangents) = output.tangents {
            if tangents.len() != n {
                return Err(domain_error(
                    DOMAIN_MATERIALS_C_ABI,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "C-ABI batch tangent buffer length {} does not match strains length {n}",
                        tangents.len()
                    ),
                ));
            }
        }

        let (analysis_mode, thickness) = match input.mode {
            AnalysisMode::PlaneStress { thickness } => {
                if !thickness.is_finite() {
                    return Err(domain_error(
                        DOMAIN_MATERIALS_C_ABI,
                        DomainErrorCode::NonFiniteValue,
                        format!("PlaneStress thickness must be finite, got {thickness}"),
                    ));
                }
                if thickness <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_MATERIALS_C_ABI,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("PlaneStress thickness must be > 0, got {thickness}"),
                    ));
                }
                (ABI_MODE_PLANE_STRESS, thickness)
            }
            AnalysisMode::PlaneStrain => (ABI_MODE_PLANE_STRAIN, 1.0),
            AnalysisMode::Solid3D => (ABI_MODE_SOLID_3D, 1.0),
        };

        let state_vars = self.state_layout.num_vars();
        let expected_state_len = state_vars.checked_mul(n).ok_or_else(|| {
            DiagnosticError::new(
                DOMAIN_MATERIALS_C_ABI,
                ErrorCode::INDEX_OVERFLOW,
                "C-ABI state buffer size overflow",
            )
        })?;

        if let Some(committed) = input.committed_state {
            if state_vars > 0 && committed.len() != expected_state_len {
                return Err(domain_error(
                    DOMAIN_MATERIALS_C_ABI,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "C-ABI committed_state length {} != state_vars({state_vars}) * num_points({n})",
                        committed.len()
                    ),
                ));
            }
            if committed.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_MATERIALS_C_ABI,
                    DomainErrorCode::NonFiniteValue,
                    "C-ABI committed_state contains non-finite value",
                ));
            }
        }

        if let Some(ref trial) = output.trial_state {
            if state_vars > 0 && trial.len() != expected_state_len {
                return Err(domain_error(
                    DOMAIN_MATERIALS_C_ABI,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "C-ABI trial_state length {} != state_vars({state_vars}) * num_points({n})",
                        trial.len()
                    ),
                ));
            }
        }

        // Validate input strain finiteness before crossing FFI boundary.
        for (pt_idx, eps) in input.strains.iter().enumerate() {
            if eps.0.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_MATERIALS_C_ABI,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite input strain at point {pt_idx} for C-ABI plugin '{}'", self.plugin_id),
                )
                .with_context_usize("point_index", pt_idx));
            }
        }

        if n == 0 {
            return Ok(());
        }

        // Zero-copy pointer marshalling using `#[repr(transparent)]` layout guarantees.
        let strains_ptr = input.strains.as_ptr().cast::<f64>();
        let committed_state_ptr = match input.committed_state {
            Some(slice) if !slice.is_empty() => slice.as_ptr(),
            _ => std::ptr::null(),
        };
        let stresses_out_ptr = output.stresses.as_mut_ptr().cast::<f64>();
        let tangents_out_ptr = match output.tangents.as_deref_mut() {
            Some(slice) => slice.as_mut_ptr().cast::<f64>(),
            None => std::ptr::null_mut(),
        };
        let trial_state_out_ptr = match output.trial_state.as_deref_mut() {
            Some(slice) if !slice.is_empty() => slice.as_mut_ptr(),
            _ => std::ptr::null_mut(),
        };

        let args = ConstitutiveBatchAbiArgs {
            num_points: n,
            analysis_mode,
            thickness,
            strains_ptr,
            committed_state_ptr,
            state_vars,
            stresses_out_ptr,
            tangents_out_ptr,
            trial_state_out_ptr,
        };

        // SAFETY: All non-null pointers originate from live Rust slices whose lengths have
        // been verified above to match `num_points * 6`, `num_points * 36`, and
        // `state_vars * num_points`, and remain exclusively borrowed for the duration of the call.
        let rc = unsafe { (self.eval_fn)(&args) };
        map_abi_return_code(rc, &self.plugin_id)?;

        // Fail-closed post-call NaN/Inf verification on all written output buffers.
        for (pt_idx, sig) in output.stresses.iter().enumerate() {
            if sig.0.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_MATERIALS_C_ABI,
                    DomainErrorCode::NonFiniteValue,
                    format!(
                        "C-ABI plugin '{}' produced non-finite stress at point {pt_idx}",
                        self.plugin_id
                    ),
                )
                .with_context_usize("point_index", pt_idx)
                .with_context_str("plugin_id", &self.plugin_id));
            }
        }
        if let Some(ref tangents) = output.tangents {
            for (pt_idx, d) in tangents.iter().enumerate() {
                if d.iter().any(|v| !v.is_finite()) {
                    return Err(domain_error(
                        DOMAIN_MATERIALS_C_ABI,
                        DomainErrorCode::NonFiniteValue,
                        format!(
                            "C-ABI plugin '{}' produced non-finite tangent at point {pt_idx}",
                            self.plugin_id
                        ),
                    )
                    .with_context_usize("point_index", pt_idx)
                    .with_context_str("plugin_id", &self.plugin_id));
                }
            }
        }
        if let Some(ref trial) = output.trial_state {
            if trial.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_MATERIALS_C_ABI,
                    DomainErrorCode::NonFiniteValue,
                    format!(
                        "C-ABI plugin '{}' produced non-finite trial_state output",
                        self.plugin_id
                    ),
                )
                .with_context_str("plugin_id", &self.plugin_id));
            }
        }

        Ok(())
    }
}
