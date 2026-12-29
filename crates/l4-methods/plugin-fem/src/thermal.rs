//! Thermal Conduction & Coupled Thermal-Structural FEM (`thermal.rs`, SOL 153 / SOL 159 physics).
//!
//! ## Formulations
//! 1. **Steady-State Heat Conduction**:
//!    $$[K_T] \mathbf{T} = \mathbf{Q}$$
//!    where $K_T = \int_\Omega (\nabla N)^T k (\nabla N)\,d\Omega + \int_{\Gamma_c} h N^T N\,d\Gamma$
//!    and $Q = \int_\Omega q_{\text{vol}} N^T\,d\Omega + \int_{\Gamma_q} q_n N^T\,d\Gamma + \int_{\Gamma_c} h T_\infty N^T\,d\Gamma$.
//! 2. **Transient Heat Conduction** ($\theta$-method: Crank-Nicolson $\theta = 0.5$, Backward Euler $\theta = 1.0$):
//!    $$[C_T] \frac{d\mathbf{T}}{dt} + [K_T] \mathbf{T} = \mathbf{Q}$$
//!    $$\left(\frac{1}{\Delta t} C_T + \theta K_T\right) T^{n+1} = \left(\frac{1}{\Delta t} C_T - (1-\theta) K_T\right) T^n + Q$$
//!    with consistent or lumped capacitance matrix $C_T = \int_\Omega \rho c_p N^T N\,d\Omega$.
//! 3. **Coupled Thermal-Structural Pass**:
//!    Maps the solved nodal temperature field $T$ + reference temperature $T_{\text{ref}}$ into a
//!    `ThermalLoadSet` (`CaseIR.thermal_load_sets`) so `FemAssembler` computes exact thermal-strain
//!    loads $f_{\text{th}} = \int_\Omega B^T D \alpha (T - T_{\text{ref}}) \mathbf{1}\,d\Omega$ and
//!    stresses $\sigma = D (B u - \alpha (T - T_{\text{ref}}) \mathbf{1})$.
//!
//! Supports all 2D & 3D solid elements (`Tri3`, `Tri6`, `Quad4`, `Quad8`, `Tet4`, `Tet10`,
//! `Hex8`, `Hex20`, `Wedge6`, `Wedge15`, `Pyramid5`) with Dirichlet temperature, Neumann heat flux,
//! volumetric heat generation, and Robin convection (`h (T - T_inf)`) BCs!

use std::collections::BTreeMap;

use fem_ir::{
    CaseIR, CellType, ElemId, NodeId, SectionSpec, ThermalBoundarySet, ThermalLoadSet,
    ThermalMaterialSpec,
};
use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::telemetry::KernelResult;
use kits::algebra::{linear_backward_error, LinearSolver};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};

use crate::assembly::SparseMatrixBuilder;
use crate::hex20::{hex20_gauss_points, hex20_gauss_rule};
use crate::hex8::{hex8_gauss_points, HEX8_GAUSS_WEIGHTS};
use crate::pyramid5::{pyramid5_gauss_points, PYRAMID5_GAUSS_WEIGHTS};
use crate::quad4::{quad4_gauss_points, quad4_shape, GAUSS_1D_2PT, QUAD4_GAUSS_WEIGHTS};
use crate::quad8::{
    quad8_gauss_points, quad8_shape, GAUSS_1D_3PT_NODES, GAUSS_1D_3PT_WEIGHTS, QUAD8_GAUSS_WEIGHTS,
};
use crate::tet10::{tet10_gauss_points, TET10_GAUSS_WEIGHTS};
use crate::tet4::{tet4_gauss_point, TET4_GAUSS_WEIGHT};
use crate::tri3::{tri3_gauss_point, TRI3_GAUSS_WEIGHT};
use crate::tri6::{
    tri6_gauss_points, tri6_shape, TRI6_GAUSS_6PT_POINTS, TRI6_GAUSS_6PT_WEIGHTS,
    TRI6_GAUSS_WEIGHTS,
};
use crate::wedge15::{wedge15_gauss_points, wedge15_gauss_rule};
use crate::wedge6::{wedge6_gauss_points, WEDGE6_GAUSS_WEIGHTS};

/// Assembled global thermal conduction matrices `[K_T]`, `[C_T]`, and thermal load vector `Q`.
#[derive(Debug, Clone)]
pub struct ThermalSystem {
    pub num_nodes: usize,
    /// Global conductivity + Robin convection matrix `K_T` (`General` CSC, symmetric positive semi-definite).
    pub k_cond: CscMatrix,
    /// Global heat capacity matrix `C_T` (`General` CSC, consistent or lumped).
    pub c_cap: CscMatrix,
    /// Global thermal RHS vector `Q` (volumetric sources + surface heat fluxes + Robin `h T_inf`).
    pub q_load: Vec<f64>,
    /// Dirichlet nodal temperatures `node_idx -> T_prescribed`.
    pub dirichlet: BTreeMap<usize, f64>,
}

/// Steady-state thermal conduction solve result (`[K_T] T = Q`).
#[derive(Debug, Clone)]
pub struct SteadyThermalResult {
    /// Nodal temperature vector `T` of length `mesh.num_nodes()`.
    pub temperatures: Vec<f64>,
    /// Recovered nodal heat-flow reactions `R_T = K_T T - Q` (non-zero at Dirichlet nodes).
    pub heat_reactions: Vec<f64>,
    /// Assembled `ThermalSystem`.
    pub system: ThermalSystem,
    /// Linear backward error on free temperature DOFs.
    pub residual_error: f64,
}

/// Time-stepping scheme for transient heat conduction `[C_T] dT/dt + [K_T] T = Q`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThermalTimeIntegrator {
    /// Backward Euler (`θ = 1.0`, unconditionally stable, L-stable, 1st-order accurate).
    BackwardEuler,
    /// Crank-Nicolson (`θ = 0.5`, unconditionally stable, 2nd-order accurate).
    CrankNicolson,
    /// General `θ ∈ (0, 1]` implicit scheme.
    Theta(f64),
}

impl ThermalTimeIntegrator {
    pub fn theta(self) -> f64 {
        match self {
            Self::BackwardEuler => 1.0,
            Self::CrankNicolson => 0.5,
            Self::Theta(t) => t,
        }
    }
}

/// Configuration for [`solve_transient_thermal`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransientThermalConfig {
    pub integrator: ThermalTimeIntegrator,
    pub dt: f64,
    pub num_steps: usize,
    /// When `true`, uses row-sum lumped heat capacity matrix (suppresses spatial oscillations).
    pub lumped_capacitance: bool,
    /// Record snapshot every `save_every` steps (default `1` = all steps).
    pub save_every: usize,
}

impl Default for TransientThermalConfig {
    fn default() -> Self {
        Self {
            integrator: ThermalTimeIntegrator::CrankNicolson,
            dt: 0.1,
            num_steps: 100,
            lumped_capacitance: false,
            save_every: 1,
        }
    }
}

/// Transient thermal conduction result (`[C_T] dT/dt + [K_T] T = Q`).
#[derive(Debug, Clone)]
pub struct TransientThermalResult {
    /// Saved time instants (including `t = 0.0`).
    pub times: Vec<f64>,
    /// Nodal temperature history at each saved time instant.
    pub temperatures_history: Vec<Vec<f64>>,
    /// Final nodal temperature vector at `t = num_steps * dt`.
    pub final_temperatures: Vec<f64>,
    /// Maximum linear backward error across all time steps.
    pub max_residual_error: f64,
}

/// Assembles global thermal matrices `(K_T, C_T, Q)` and Dirichlet map for `case` and `bc_set`.
pub fn assemble_thermal_system(
    case: &CaseIR,
    bc_set: &ThermalBoundarySet,
    lumped_capacitance: bool,
) -> KernelResult<ThermalSystem> {
    case.mesh.validate()?;
    let n_nodes = case.mesh.num_nodes();
    let t_mats = case.thermal_materials();

    let mut k_b = SparseMatrixBuilder::new(n_nodes, n_nodes, MatrixStorage::General);
    let mut c_b = SparseMatrixBuilder::new(n_nodes, n_nodes, MatrixStorage::General);
    let mut q_load = vec![0.0; n_nodes];

    // Map volumetric heat sources by ElemId
    let mut vol_src_map: BTreeMap<ElemId, f64> = BTreeMap::new();
    for s in &bc_set.sources {
        *vol_src_map.entry(s.elem).or_insert(0.0) += s.q_vol;
    }

    // Map ElemId -> (block_idx, local_idx, thickness) for face BCs
    let mut elem_lookup: BTreeMap<ElemId, (usize, usize, f64)> = BTreeMap::new();

    for (b_idx, block) in case.mesh.blocks.iter().enumerate() {
        let prop = case.properties.get(&block.property_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Thermal assembly: missing property {:?}", block.property_id),
            )
        })?;

        let (mat_id, thickness) = match &prop.section {
            SectionSpec::Solid2DPlaneStress { thickness }
            | SectionSpec::Solid2DPlaneStrainThick { thickness } => (prop.material_id, *thickness),
            SectionSpec::Solid2DPlaneStrain => (prop.material_id, 1.0),
            SectionSpec::Solid3D => (prop.material_id, 1.0),
            SectionSpec::Shell { thickness, .. } => (prop.material_id, *thickness),
            _ => continue,
        };

        let tmat = resolve_thermal_material(case, &t_mats, mat_id)?;
        let k_cond = tmat.conductivity;
        let rho_cp = tmat.density * tmat.specific_heat;

        for (l_idx, &eid) in block.elem_ids.iter().enumerate() {
            elem_lookup.insert(eid, (b_idx, l_idx, thickness));
            let conn = block.nodes_of(l_idx);
            let q_vol = vol_src_map.get(&eid).copied().unwrap_or(0.0);
            assemble_element_thermal(
                block.cell_type,
                conn,
                &case.mesh.coords,
                thickness,
                k_cond,
                rho_cp,
                q_vol,
                lumped_capacitance,
                &mut k_b,
                &mut c_b,
                &mut q_load,
                eid,
            )?;
        }
    }

    // Assemble surface Robin convection BCs: K_T += ∫ h N^T N dΓ, Q += ∫ h T_inf N^T dΓ
    for conv in &bc_set.convection {
        let &(b_idx, l_idx, thickness) = elem_lookup.get(&conv.elem).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("ThermalConvectionBc references missing {:?}", conv.elem),
            )
        })?;
        let block = &case.mesh.blocks[b_idx];
        let conn = block.nodes_of(l_idx);
        let f_local = block
            .cell_type
            .canonical_faces()
            .get(conv.face_idx)
            .ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "ThermalConvectionBc face_idx {} out of range for {:?}",
                        conv.face_idx, block.cell_type
                    ),
                )
            })?;
        let fnodes: Vec<NodeId> = f_local.iter().map(|&k| conn[k]).collect();
        let dim = block.cell_type.dimension();
        assemble_face_robin_or_flux(
            &fnodes,
            &case.mesh.coords,
            dim,
            thickness,
            Some((conv.h, conv.t_ambient)),
            None,
            &mut k_b,
            &mut q_load,
        )?;
    }

    // Assemble surface Neumann heat flux BCs: Q += ∫ q_n N^T dΓ
    for flx in &bc_set.fluxes {
        let &(b_idx, l_idx, thickness) = elem_lookup.get(&flx.elem).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("ThermalFluxBc references missing {:?}", flx.elem),
            )
        })?;
        let block = &case.mesh.blocks[b_idx];
        let conn = block.nodes_of(l_idx);
        let f_local = block
            .cell_type
            .canonical_faces()
            .get(flx.face_idx)
            .ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "ThermalFluxBc face_idx {} out of range for {:?}",
                        flx.face_idx, block.cell_type
                    ),
                )
            })?;
        let fnodes: Vec<NodeId> = f_local.iter().map(|&k| conn[k]).collect();
        let dim = block.cell_type.dimension();
        assemble_face_robin_or_flux(
            &fnodes,
            &case.mesh.coords,
            dim,
            thickness,
            None,
            Some(flx.flux),
            &mut k_b,
            &mut q_load,
        )?;
    }

    let mut dirichlet = BTreeMap::new();
    for d in &bc_set.dirichlet {
        if d.node.0 >= n_nodes {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("ThermalDirichletBc node {:?} out of bounds", d.node),
            ));
        }
        dirichlet.insert(d.node.0, d.temperature);
    }

    Ok(ThermalSystem {
        num_nodes: n_nodes,
        k_cond: k_b.freeze()?,
        c_cap: c_b.freeze()?,
        q_load,
        dirichlet,
    })
}

/// Solves steady-state heat conduction `[K_T] T = Q` with Dirichlet/Neumann/Robin BCs.
pub fn solve_steady_thermal(
    case: &CaseIR,
    bc_set: &ThermalBoundarySet,
    solver: &dyn LinearSolver,
) -> KernelResult<SteadyThermalResult> {
    let sys = assemble_thermal_system(case, bc_set, false)?;
    let n = sys.num_nodes;
    let (free_to_full, full_to_free) = build_free_map(n, &sys.dirichlet, &sys.k_cond, Some(&sys.c_cap));
    let n_free = free_to_full.len();

    let mut t_full = vec![0.0; n];
    for (&nid, &t_val) in &sys.dirichlet {
        t_full[nid] = t_val;
    }

    let residual_error = if n_free > 0 {
        let (k_ff, rhs_f) = extract_free_system(&sys.k_cond, &sys.q_load, &sys.dirichlet, &free_to_full, &full_to_free)?;
        let v0 = VersionChain::new();
        let sym = solver.analyze(&k_ff.pattern(), v0.pattern)?;
        let fac = solver.factorize(sym.as_ref(), &k_ff, v0.numeric)?;
        let mut t_f = vec![0.0; n_free];
        fac.solve(&rhs_f, &mut t_f)?;
        let berr = linear_backward_error(&k_ff, &t_f, &rhs_f)?;
        for (fi, &full_i) in free_to_full.iter().enumerate() {
            t_full[full_i] = t_f[fi];
        }
        berr
    } else {
        0.0
    };

    let mut kt_t = vec![0.0; n];
    sys.k_cond.spmv(&t_full, &mut kt_t)?;
    let heat_reactions: Vec<f64> = kt_t
        .iter()
        .zip(sys.q_load.iter())
        .map(|(&kt, &q)| kt - q)
        .collect();

    Ok(SteadyThermalResult {
        temperatures: t_full,
        heat_reactions,
        system: sys,
        residual_error,
    })
}

/// Solves transient heat conduction `[C_T] dT/dt + [K_T] T = Q` from initial nodal temperature
/// field `t_init` using Crank-Nicolson (`θ = 0.5`) or Backward Euler (`θ = 1.0`).
///
/// Factorizes the effective matrix `A_ff = (1/Δt) C_ff + θ K_ff` ONCE and reuses the
/// `NumericFactor` across all time steps!
pub fn solve_transient_thermal(
    case: &CaseIR,
    bc_set: &ThermalBoundarySet,
    t_init: &[f64],
    solver: &dyn LinearSolver,
    cfg: TransientThermalConfig,
) -> KernelResult<TransientThermalResult> {
    let theta = cfg.integrator.theta();
    if !theta.is_finite() || theta <= 0.0 || theta > 1.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("ThermalTimeIntegrator theta must be in (0, 1], got {theta}"),
        ));
    }
    if !cfg.dt.is_finite() || cfg.dt <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("TransientThermalConfig dt must be > 0, got {}", cfg.dt),
        ));
    }

    let sys = assemble_thermal_system(case, bc_set, cfg.lumped_capacitance)?;
    let n = sys.num_nodes;
    if t_init.len() != n {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("t_init length {} != num_nodes {n}", t_init.len()),
        ));
    }

    let (free_to_full, full_to_free) = build_free_map(n, &sys.dirichlet, &sys.k_cond, Some(&sys.c_cap));
    let n_free = free_to_full.len();
    let inv_dt = 1.0 / cfg.dt;

    // Build effective left-hand matrix A = (1/dt) C + theta * K and right-hand matrix B = (1/dt) C - (1-theta) * K
    let a_full = combine_csc(&sys.c_cap, inv_dt, &sys.k_cond, theta)?;
    let b_full = combine_csc(&sys.c_cap, inv_dt, &sys.k_cond, -(1.0 - theta))?;

    let mut t_cur = t_init.to_vec();
    for (&nid, &t_val) in &sys.dirichlet {
        t_cur[nid] = t_val;
    }

    let save_every = cfg.save_every.max(1);
    let mut times = vec![0.0];
    let mut history = vec![t_cur.clone()];
    let mut max_res_err = 0.0_f64;

    if n_free > 0 {
        let (a_ff, dirichlet_rhs_shift) =
            extract_free_matrix_and_dirichlet_shift(&a_full, &sys.dirichlet, &free_to_full, &full_to_free)?;
        let v0 = VersionChain::new();
        let sym = solver.analyze(&a_ff.pattern(), v0.pattern)?;
        let fac = solver.factorize(sym.as_ref(), &a_ff, v0.numeric)?;

        let mut b_t = vec![0.0; n];
        let mut rhs_f = vec![0.0; n_free];
        let mut t_f = vec![0.0; n_free];

        for step in 1..=cfg.num_steps {
            b_full.spmv(&t_cur, &mut b_t)?;
            for (fi, &full_i) in free_to_full.iter().enumerate() {
                rhs_f[fi] = b_t[full_i] + sys.q_load[full_i] - dirichlet_rhs_shift[fi];
            }
            fac.solve(&rhs_f, &mut t_f)?;
            let berr = linear_backward_error(&a_ff, &t_f, &rhs_f)?;
            max_res_err = max_res_err.max(berr);

            for (fi, &full_i) in free_to_full.iter().enumerate() {
                t_cur[full_i] = t_f[fi];
            }
            for (&nid, &t_val) in &sys.dirichlet {
                t_cur[nid] = t_val;
            }

            if step % save_every == 0 || step == cfg.num_steps {
                times.push((step as f64) * cfg.dt);
                history.push(t_cur.clone());
            }
        }
    } else {
        for step in 1..=cfg.num_steps {
            if step % save_every == 0 || step == cfg.num_steps {
                times.push((step as f64) * cfg.dt);
                history.push(t_cur.clone());
            }
        }
    }

    Ok(TransientThermalResult {
        times,
        temperatures_history: history,
        final_temperatures: t_cur,
        max_residual_error: max_res_err,
    })
}

/// Converts a solved nodal temperature field `temperatures` into a `ThermalLoadSet` ready for
/// one-way coupled thermal-structural stress analysis in `FemAssembler`.
pub fn build_thermal_load_set_from_temperatures(
    set_id: u32,
    name: impl Into<String>,
    temperatures: &[f64],
    default_temp: Option<f64>,
) -> ThermalLoadSet {
    let mut nodal_temps = BTreeMap::new();
    for (idx, &t) in temperatures.iter().enumerate() {
        nodal_temps.insert(NodeId(idx), t);
    }
    ThermalLoadSet {
        id: set_id,
        name: name.into(),
        default_temp,
        nodal_temps,
        shell_temp_gradients: BTreeMap::new(),
    }
}

/// Injects solved nodal temperatures (and reference temperature `t_ref`) directly into `case`
/// for subcase `subcase_id`, returning `(temp_load_set_id, temp_init_set_id)` ready for
/// `FemAssembler::assemble_physical_system_with_thermal` or `control::run_sol101`.
pub fn apply_thermal_field_to_structural_case(
    case: &mut CaseIR,
    temperatures: &[f64],
    t_ref: f64,
    load_set_id: u32,
    init_set_id: u32,
) {
    let load_set = build_thermal_load_set_from_temperatures(
        load_set_id,
        format!("THERMAL_COUPLED_{load_set_id}"),
        temperatures,
        Some(t_ref),
    );
    let init_set = ThermalLoadSet {
        id: init_set_id,
        name: format!("THERMAL_REF_{init_set_id}"),
        default_temp: Some(t_ref),
        nodal_temps: BTreeMap::new(),
        shell_temp_gradients: BTreeMap::new(),
    };
    case.thermal_load_sets.insert(load_set_id, load_set);
    case.thermal_load_sets.insert(init_set_id, init_set);
    match &mut case.analysis {
        fem_ir::AnalysisSequence::IndependentCases(cases) => {
            for lc in cases {
                lc.temp_load_set_id = Some(load_set_id);
                lc.temp_init_set_id = Some(init_set_id);
            }
        }
        fem_ir::AnalysisSequence::SequentialSteps(steps) => {
            for st in steps {
                st.temp_load_set_id = Some(load_set_id);
                st.temp_init_set_id = Some(init_set_id);
            }
        }
    }
}

fn resolve_thermal_material(
    case: &CaseIR,
    t_mats: &BTreeMap<fem_ir::MaterialId, ThermalMaterialSpec>,
    mat_id: fem_ir::MaterialId,
) -> KernelResult<ThermalMaterialSpec> {
    if let Some(&tm) = t_mats.get(&mat_id) {
        if !tm.conductivity.is_finite() || tm.conductivity <= 0.0 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("Thermal material {:?} conductivity must be > 0", mat_id),
            ));
        }
        return Ok(tm);
    }
    // Fallback: check if CaseIR.materials[mat_id].params defines thermal keys ("k", "cp", "rho")
    if let Some(ms) = case.materials.get(&mat_id) {
        if let Some(&k) = ms.params.get("k").or_else(|| ms.params.get("conductivity")) {
            let cp = ms
                .params
                .get("cp")
                .or_else(|| ms.params.get("specific_heat"))
                .copied()
                .unwrap_or(0.0);
            let rho = ms.params.get("rho").copied().unwrap_or(0.0);
            return Ok(ThermalMaterialSpec {
                id: mat_id,
                conductivity: k,
                specific_heat: cp,
                density: rho,
                convection_h: ms.params.get("h").copied(),
            });
        }
    }
    Err(domain_error(
        DOMAIN_FEM,
        DomainErrorCode::InvalidMaterialParams,
        format!(
            "No MAT4 thermal material property found for {:?}",
            mat_id
        ),
    ))
}

#[allow(clippy::too_many_arguments)]
fn assemble_element_thermal(
    cell_type: CellType,
    conn: &[NodeId],
    coords: &[[f64; 3]],
    thickness: f64,
    k_cond: f64,
    rho_cp: f64,
    q_vol: f64,
    lumped_cap: bool,
    k_b: &mut SparseMatrixBuilder,
    c_b: &mut SparseMatrixBuilder,
    q_load: &mut [f64],
    eid: ElemId,
) -> KernelResult<()> {
    let n_en = conn.len();
    let mut ke = vec![0.0; n_en * n_en];
    let mut ce = vec![0.0; n_en * n_en];
    let mut qe = vec![0.0; n_en];

    let accumulate_2d = |ke: &mut [f64], ce: &mut [f64], qe: &mut [f64], n: &[f64], dn_dx: &[f64], dn_dy: &[f64], dv: f64| {
        for i in 0..n_en {
            qe[i] += q_vol * n[i] * dv;
            for j in 0..n_en {
                ke[i * n_en + j] += k_cond * (dn_dx[i] * dn_dx[j] + dn_dy[i] * dn_dy[j]) * dv;
                ce[i * n_en + j] += rho_cp * n[i] * n[j] * dv;
            }
        }
    };
    let accumulate_3d = |ke: &mut [f64], ce: &mut [f64], qe: &mut [f64], n: &[f64], dn_dx: &[f64], dn_dy: &[f64], dn_dz: &[f64], dv: f64| {
        for i in 0..n_en {
            qe[i] += q_vol * n[i] * dv;
            for j in 0..n_en {
                ke[i * n_en + j] += k_cond
                    * (dn_dx[i] * dn_dx[j] + dn_dy[i] * dn_dy[j] + dn_dz[i] * dn_dz[j])
                    * dv;
                ce[i * n_en + j] += rho_cp * n[i] * n[j] * dv;
            }
        }
    };

    match cell_type {
        CellType::Tri3 => {
            let xy = [
                [coords[conn[0].0][0], coords[conn[0].0][1]],
                [coords[conn[1].0][0], coords[conn[1].0][1]],
                [coords[conn[2].0][0], coords[conn[2].0][1]],
            ];
            let gp = tri3_gauss_point(&xy, Some(eid), None)?;
            let dv = gp.det_j * TRI3_GAUSS_WEIGHT * thickness;
            // Exact consistent Tri3 mass matrix: ∫ N_i N_j dA = (area/12) * (1 + δ_ij)
            for i in 0..3 {
                qe[i] += q_vol * (gp.area * thickness / 3.0);
                for j in 0..3 {
                    ke[i * 3 + j] +=
                        k_cond * (gp.dn_dx[i] * gp.dn_dx[j] + gp.dn_dy[i] * gp.dn_dy[j]) * dv;
                    let m_ij = if i == j { 2.0 } else { 1.0 } * (gp.area * thickness / 12.0);
                    ce[i * 3 + j] += rho_cp * m_ij;
                }
            }
        }
        CellType::Tri6 => {
            let mut xy = [[0.0; 2]; 6];
            for i in 0..6 {
                xy[i] = [coords[conn[i].0][0], coords[conn[i].0][1]];
            }
            let gps = tri6_gauss_points(&xy, Some(eid), None)?;
            for (gp, &w) in gps.iter().zip(TRI6_GAUSS_WEIGHTS.iter()) {
                accumulate_2d(&mut ke, &mut ce, &mut qe, &gp.shape.n, &gp.dn_dx, &gp.dn_dy, gp.det_j * w * thickness);
            }
        }
        CellType::Quad4 => {
            let mut xy = [[0.0; 2]; 4];
            for i in 0..4 {
                xy[i] = [coords[conn[i].0][0], coords[conn[i].0][1]];
            }
            let gps = quad4_gauss_points(&xy, Some(eid), None)?;
            for (gp, &w) in gps.iter().zip(QUAD4_GAUSS_WEIGHTS.iter()) {
                accumulate_2d(&mut ke, &mut ce, &mut qe, &gp.n, &gp.dn_dx, &gp.dn_dy, gp.det_j * w * thickness);
            }
        }
        CellType::Quad8 => {
            let mut xy = [[0.0; 2]; 8];
            for i in 0..8 {
                xy[i] = [coords[conn[i].0][0], coords[conn[i].0][1]];
            }
            let gps = quad8_gauss_points(&xy, Some(eid), None)?;
            for (gp, &w) in gps.iter().zip(QUAD8_GAUSS_WEIGHTS.iter()) {
                accumulate_2d(&mut ke, &mut ce, &mut qe, &gp.n, &gp.dn_dx, &gp.dn_dy, gp.det_j * w * thickness);
            }
        }
        CellType::Tet4 => {
            let mut xyz = [[0.0; 3]; 4];
            for i in 0..4 {
                xyz[i] = coords[conn[i].0];
            }
            let gp = tet4_gauss_point(&xyz, Some(eid), None)?;
            let dv = gp.det_j * TET4_GAUSS_WEIGHT;
            // Exact consistent Tet4 mass matrix: ∫ N_i N_j dV = (vol/20) * (1 + δ_ij)
            for i in 0..4 {
                qe[i] += q_vol * (gp.volume / 4.0);
                for j in 0..4 {
                    ke[i * 4 + j] += k_cond
                        * (gp.dn_dx[i] * gp.dn_dx[j]
                            + gp.dn_dy[i] * gp.dn_dy[j]
                            + gp.dn_dz[i] * gp.dn_dz[j])
                        * dv;
                    let m_ij = if i == j { 2.0 } else { 1.0 } * (gp.volume / 20.0);
                    ce[i * 4 + j] += rho_cp * m_ij;
                }
            }
        }
        CellType::Tet10 => {
            let mut xyz = [[0.0; 3]; 10];
            for i in 0..10 {
                xyz[i] = coords[conn[i].0];
            }
            let gps = tet10_gauss_points(&xyz, Some(eid), None)?;
            for (gp, &w) in gps.iter().zip(TET10_GAUSS_WEIGHTS.iter()) {
                accumulate_3d(&mut ke, &mut ce, &mut qe, &gp.n, &gp.dn_dx, &gp.dn_dy, &gp.dn_dz, gp.det_j * w);
            }
        }
        CellType::Hex8 => {
            let mut xyz = [[0.0; 3]; 8];
            for i in 0..8 {
                xyz[i] = coords[conn[i].0];
            }
            let gps = hex8_gauss_points(&xyz, Some(eid), None)?;
            for (gp, &w) in gps.iter().zip(HEX8_GAUSS_WEIGHTS.iter()) {
                accumulate_3d(&mut ke, &mut ce, &mut qe, &gp.n, &gp.dn_dx, &gp.dn_dy, &gp.dn_dz, gp.det_j * w);
            }
        }
        CellType::Hex20 => {
            let mut xyz = [[0.0; 3]; 20];
            for i in 0..20 {
                xyz[i] = coords[conn[i].0];
            }
            let gps = hex20_gauss_points(&xyz, Some(eid), None)?;
            let (_, weights) = hex20_gauss_rule();
            for (gp, &w) in gps.iter().zip(weights.iter()) {
                accumulate_3d(&mut ke, &mut ce, &mut qe, &gp.n, &gp.dn_dx, &gp.dn_dy, &gp.dn_dz, gp.det_j * w);
            }
        }
        CellType::Wedge6 => {
            let mut xyz = [[0.0; 3]; 6];
            for i in 0..6 {
                xyz[i] = coords[conn[i].0];
            }
            let gps = wedge6_gauss_points(&xyz, Some(eid), None)?;
            for (gp, &w) in gps.iter().zip(WEDGE6_GAUSS_WEIGHTS.iter()) {
                accumulate_3d(&mut ke, &mut ce, &mut qe, &gp.n, &gp.dn_dx, &gp.dn_dy, &gp.dn_dz, gp.det_j * w);
            }
        }
        CellType::Wedge15 => {
            let mut xyz = [[0.0; 3]; 15];
            for i in 0..15 {
                xyz[i] = coords[conn[i].0];
            }
            let gps = wedge15_gauss_points(&xyz, Some(eid), None)?;
            let rule = wedge15_gauss_rule();
            for (gp, &(_, w)) in gps.iter().zip(rule.iter()) {
                accumulate_3d(&mut ke, &mut ce, &mut qe, &gp.n, &gp.dn_dx, &gp.dn_dy, &gp.dn_dz, gp.det_j * w);
            }
        }
        CellType::Pyramid5 => {
            let mut xyz = [[0.0; 3]; 5];
            for i in 0..5 {
                xyz[i] = coords[conn[i].0];
            }
            let gps = pyramid5_gauss_points(&xyz, Some(eid), None)?;
            for (gp, &w) in gps.iter().zip(PYRAMID5_GAUSS_WEIGHTS.iter()) {
                accumulate_3d(&mut ke, &mut ce, &mut qe, &gp.n, &gp.dn_dx, &gp.dn_dy, &gp.dn_dz, gp.det_j * w);
            }
        }
        CellType::Line2 => {
            let p0 = coords[conn[0].0];
            let p1 = coords[conn[1].0];
            let len = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2)).sqrt();
            if len > 1e-15 {
                let ka = k_cond * thickness / len;
                ke[0] = ka;
                ke[1] = -ka;
                ke[2] = -ka;
                ke[3] = ka;
                let ca = rho_cp * thickness * len / 6.0;
                ce[0] = 2.0 * ca;
                ce[1] = ca;
                ce[2] = ca;
                ce[3] = 2.0 * ca;
                qe[0] = 0.5 * q_vol * thickness * len;
                qe[1] = 0.5 * q_vol * thickness * len;
            }
        }
    }

    if lumped_cap {
        for i in 0..n_en {
            let row_sum: f64 = (0..n_en).map(|j| ce[i * n_en + j]).sum();
            for j in 0..n_en {
                ce[i * n_en + j] = if i == j { row_sum } else { 0.0 };
            }
        }
    }

    for i in 0..n_en {
        let ni = conn[i].0;
        if qe[i] != 0.0 {
            q_load[ni] += qe[i];
        }
        for j in 0..n_en {
            let nj = conn[j].0;
            let kv = ke[i * n_en + j];
            if kv != 0.0 {
                k_b.add(ni, nj, kv);
            }
            let cv = ce[i * n_en + j];
            if cv != 0.0 {
                c_b.add(ni, nj, cv);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn assemble_face_robin_or_flux(
    fnodes: &[NodeId],
    coords: &[[f64; 3]],
    elem_dim: usize,
    thickness: f64,
    robin: Option<(f64, f64)>,
    flux: Option<f64>,
    k_b: &mut SparseMatrixBuilder,
    q_load: &mut [f64],
) -> KernelResult<()> {
    let nf = fnodes.len();
    let mut add_gp = |n: &[f64], da: f64| {
        if let Some((h, t_inf)) = robin {
            for i in 0..nf {
                let ni = fnodes[i].0;
                q_load[ni] += h * t_inf * n[i] * da;
                for j in 0..nf {
                    let nj = fnodes[j].0;
                    k_b.add(ni, nj, h * n[i] * n[j] * da);
                }
            }
        }
        if let Some(qn) = flux {
            for i in 0..nf {
                q_load[fnodes[i].0] += qn * n[i] * da;
            }
        }
    };

    if elem_dim == 2 {
        match nf {
            2 => {
                let p0 = coords[fnodes[0].0];
                let p1 = coords[fnodes[1].0];
                let len = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2)).sqrt();
                for &xi in &[-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                    let n = [0.5 * (1.0 - xi), 0.5 * (1.0 + xi)];
                    add_gp(&n, 0.5 * len * thickness);
                }
            }
            3 => {
                let p0 = coords[fnodes[0].0];
                let p1 = coords[fnodes[1].0];
                let p2 = coords[fnodes[2].0];
                for (&xi, &w) in GAUSS_1D_3PT_NODES.iter().zip(GAUSS_1D_3PT_WEIGHTS.iter()) {
                    let n = [0.5 * xi * (xi - 1.0), 0.5 * xi * (xi + 1.0), 1.0 - xi * xi];
                    let dn = [xi - 0.5, xi + 0.5, -2.0 * xi];
                    let dx = dn[0] * p0[0] + dn[1] * p1[0] + dn[2] * p2[0];
                    let dy = dn[0] * p0[1] + dn[1] * p1[1] + dn[2] * p2[1];
                    let ds = (dx * dx + dy * dy).sqrt() * w * thickness;
                    add_gp(&n, ds);
                }
            }
            _ => {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Unsupported 2D thermal boundary edge with {nf} nodes"),
                ));
            }
        }
    } else {
        match nf {
            3 => {
                let p0 = coords[fnodes[0].0];
                let p1 = coords[fnodes[1].0];
                let p2 = coords[fnodes[2].0];
                let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let two_a = cross_norm(e1, e2);
                for (&(r, s), &w) in TRI6_GAUSS_6PT_POINTS
                    .iter()
                    .zip(TRI6_GAUSS_6PT_WEIGHTS.iter())
                {
                    let n = [1.0 - r - s, r, s];
                    add_gp(&n, two_a * w);
                }
            }
            4 => {
                let pts: [[f64; 3]; 4] = [
                    coords[fnodes[0].0],
                    coords[fnodes[1].0],
                    coords[fnodes[2].0],
                    coords[fnodes[3].0],
                ];
                for (&(xi, eta), &w) in crate::quad4::QUAD4_GAUSS_POINTS
                    .iter()
                    .zip(QUAD4_GAUSS_WEIGHTS.iter())
                {
                    let s = quad4_shape(xi, eta);
                    let mut dx_dxi = [0.0; 3];
                    let mut dx_deta = [0.0; 3];
                    for a in 0..4 {
                        for k in 0..3 {
                            dx_dxi[k] += s.dn_dxi[a] * pts[a][k];
                            dx_deta[k] += s.dn_deta[a] * pts[a][k];
                        }
                    }
                    add_gp(&s.n, cross_norm(dx_dxi, dx_deta) * w);
                }
            }
            6 => {
                let pts: Vec<[f64; 3]> = fnodes.iter().map(|n| coords[n.0]).collect();
                for (&(r, s), &w) in TRI6_GAUSS_6PT_POINTS
                    .iter()
                    .zip(TRI6_GAUSS_6PT_WEIGHTS.iter())
                {
                    let sh = tri6_shape(r, s);
                    let mut dx_dr = [0.0; 3];
                    let mut dx_ds = [0.0; 3];
                    for a in 0..6 {
                        for k in 0..3 {
                            dx_dr[k] += sh.dn_dr[a] * pts[a][k];
                            dx_ds[k] += sh.dn_ds[a] * pts[a][k];
                        }
                    }
                    add_gp(&sh.n, cross_norm(dx_dr, dx_ds) * w);
                }
            }
            8 => {
                let pts: Vec<[f64; 3]> = fnodes.iter().map(|n| coords[n.0]).collect();
                for (&(xi, eta), &w) in crate::quad8::QUAD8_GAUSS_POINTS
                    .iter()
                    .zip(QUAD8_GAUSS_WEIGHTS.iter())
                {
                    let sh = quad8_shape(xi, eta);
                    let mut dx_dxi = [0.0; 3];
                    let mut dx_deta = [0.0; 3];
                    for a in 0..8 {
                        for k in 0..3 {
                            dx_dxi[k] += sh.dn_dxi[a] * pts[a][k];
                            dx_deta[k] += sh.dn_deta[a] * pts[a][k];
                        }
                    }
                    add_gp(&sh.n, cross_norm(dx_dxi, dx_deta) * w);
                }
            }
            _ => {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Unsupported 3D thermal boundary face with {nf} nodes"),
                ));
            }
        }
    }
    Ok(())
}

fn cross_norm(a: [f64; 3], b: [f64; 3]) -> f64 {
    let c = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
}

fn build_free_map(
    n: usize,
    dirichlet: &BTreeMap<usize, f64>,
    k_cond: &CscMatrix,
    c_cap: Option<&CscMatrix>,
) -> (Vec<usize>, Vec<Option<usize>>) {
    let mut free_to_full = Vec::with_capacity(n);
    let mut full_to_free = vec![None; n];
    for i in 0..n {
        if dirichlet.contains_key(&i) {
            continue;
        }
        // Exclude unattached reference/ambient nodes (e.g., NASTRAN CONV TA1 grids) whose
        // conductivity and capacitance columns are structurally empty.
        let has_k = k_cond.col_ptrs()[i] < k_cond.col_ptrs()[i + 1];
        let has_c = c_cap.is_some_and(|c| c.col_ptrs()[i] < c.col_ptrs()[i + 1]);
        if has_k || has_c {
            full_to_free[i] = Some(free_to_full.len());
            free_to_full.push(i);
        }
    }
    (free_to_full, full_to_free)
}

fn extract_free_system(
    k: &CscMatrix,
    q: &[f64],
    dirichlet: &BTreeMap<usize, f64>,
    free_to_full: &[usize],
    full_to_free: &[Option<usize>],
) -> KernelResult<(CscMatrix, Vec<f64>)> {
    let (k_ff, shift) =
        extract_free_matrix_and_dirichlet_shift(k, dirichlet, free_to_full, full_to_free)?;
    let mut rhs = vec![0.0; free_to_full.len()];
    for (fi, &full_i) in free_to_full.iter().enumerate() {
        rhs[fi] = q[full_i] - shift[fi];
    }
    Ok((k_ff, rhs))
}

fn extract_free_matrix_and_dirichlet_shift(
    a: &CscMatrix,
    dirichlet: &BTreeMap<usize, f64>,
    free_to_full: &[usize],
    full_to_free: &[Option<usize>],
) -> KernelResult<(CscMatrix, Vec<f64>)> {
    let n_free = free_to_full.len();
    let mut b = SparseMatrixBuilder::new(n_free, n_free, MatrixStorage::General);
    let mut shift = vec![0.0; n_free];
    for col in 0..a.ncols() {
        let start = a.col_ptrs()[col];
        let end = a.col_ptrs()[col + 1];
        if let Some(fc) = full_to_free[col] {
            for idx in start..end {
                let row = a.row_indices()[idx];
                if let Some(fr) = full_to_free[row] {
                    b.add(fr, fc, a.values()[idx]);
                }
            }
        } else if let Some(&t_val) = dirichlet.get(&col) {
            if t_val != 0.0 {
                for idx in start..end {
                    let row = a.row_indices()[idx];
                    if let Some(fr) = full_to_free[row] {
                        shift[fr] += a.values()[idx] * t_val;
                    }
                }
            }
        }
    }
    Ok((b.freeze()?, shift))
}

fn combine_csc(a: &CscMatrix, alpha: f64, b: &CscMatrix, beta: f64) -> KernelResult<CscMatrix> {
    let mut out = SparseMatrixBuilder::with_capacity(
        a.nrows(),
        a.ncols(),
        MatrixStorage::General,
        a.nnz() + b.nnz(),
    );
    if alpha != 0.0 {
        for col in 0..a.ncols() {
            let s = a.col_ptrs()[col];
            let e = a.col_ptrs()[col + 1];
            for idx in s..e {
                out.add(a.row_indices()[idx], col, alpha * a.values()[idx]);
            }
        }
    }
    if beta != 0.0 {
        for col in 0..b.ncols() {
            let s = b.col_ptrs()[col];
            let e = b.col_ptrs()[col + 1];
            for idx in s..e {
                out.add(b.row_indices()[idx], col, beta * b.values()[idx]);
            }
        }
    }
    out.freeze()
}
