//! 3D 1D Structural Member Element Formulations (`CROD`/`CONROD`, `CBAR`/`CBEAM`):
//! - 2-node 3D axial + torsional rod (`CROD` / `CONROD` + `PROD`): exact `EA/L` axial + `GJ/L` torsion.
//! - 2-node 3D Euler-Bernoulli / Timoshenko beam (`CBAR` / `CBEAM` + `PBAR`/`PBARL`/`PBEAM`/`PBEAML`):
//!   - NASTRAN QRG Plane 1/2 convention:
//!     - `e1 = normalize((x_B + w_B) - (x_A + w_A))`
//!     - `e3 = normalize(e1 × v_orient)`
//!     - `e2 = e3 × e1` (Plane 1 is `e1-e2`, bending about `e3` using `I1`, `K1`;
//!       Plane 2 is `e1-e3`, bending about `e2` using `I2`, `K2` with `v_3' = -θ_2`).
//!   - Exact closed-form Timoshenko shear flexibility (`Φ = 12 EI / (G K A L^2)`) — zero shear locking
//!     and exact nodal displacements for any mesh density!
//!   - Exact coupled `I12 != 0` bending stiffness (with or without `K1`/`K2`) via exact 4×4 cantilever
//!     flexibility inversion `K_bend = E_eq^T F_BB^{-1} E_eq`.
//!   - Exact pin-flag static condensation (`PA`, `PB`) via symmetric eigendecomposition pseudoinverse
//!     (handles singular double-released modes cleanly with zero NaNs), consistently applied to
//!     both stiffness `K_cond` and equivalent nodal loads `f_cond`.
//!   - Exact rigid-link end-offset transformation `H^T K_ends H` (`u_end = u_grid + θ_grid × w`).
//!   - Exact `PLOAD1` consistent nodal forces & fixed-end moments for concentrated & trapezoidal
//!     linearly varying forces/moments in basic (`FX..MZ`) or element (`FXE..MZE`) coordinates
//!     under `LE`, `FR`, `LEPR`, and `FRPR` scaling.
//!   - Variationallly exact internal force recovery `f_int = K_glob u_e` (`eq_F, eq_M < 1e-12`).

use kernel::telemetry::KernelResult;
use continuum::{EngineeringStrain, Stress};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use fem_ir::{ElemId, LineDistributedLoad, LineLoadScale, LineLoadType};

const DEGENERATE_LEN_TOL: f64 = 1e-15;

/// Linear elastic moduli for 1D structural members (`E` and explicit or derived `G`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamMaterial {
    pub e: f64,
    pub g: f64,
}

/// Section parameters for a 2-node 3D axial + torsional rod (`CROD` / `CONROD`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RodProperties {
    pub area: f64,
    pub j: f64,
    pub stress_coeff_c: f64,
    pub nsm: f64,
}

/// Section parameters for a 2-node 3D Euler-Bernoulli / Timoshenko beam (`CBAR` / `CBEAM`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamProperties {
    pub area: f64,
    /// Bending inertia in Plane 1 (`e1-e2` plane, about `e3`).
    pub i1: f64,
    /// Bending inertia in Plane 2 (`e1-e3` plane, about `e2`).
    pub i2: f64,
    /// Torsional constant `J`.
    pub j: f64,
    /// Product of inertia `I12 = ∫ y z dA`.
    pub i12: f64,
    /// Timoshenko shear area factor in Plane 1 (`None` = rigid shear).
    pub k1: Option<f64>,
    /// Timoshenko shear area factor in Plane 2 (`None` = rigid shear).
    pub k2: Option<f64>,
    /// Non-structural mass per unit length.
    pub nsm: f64,
    /// Neutral-axis / shear-center offset `[N1(A), N2(A)]` in local `(e2, e3)` coordinates at End A.
    pub neutral_axis_offset_a: [f64; 2],
    /// Neutral-axis / shear-center offset `[N1(B), N2(B)]` in local `(e2, e3)` coordinates at End B.
    pub neutral_axis_offset_b: [f64; 2],
}

impl BeamProperties {
    /// Returns `true` if either end has a non-zero neutral-axis offset (`N1/N2 != 0`).
    #[inline]
    pub fn has_neutral_axis_offset(&self) -> bool {
        self.neutral_axis_offset_a[0] != 0.0
            || self.neutral_axis_offset_a[1] != 0.0
            || self.neutral_axis_offset_b[0] != 0.0
            || self.neutral_axis_offset_b[1] != 0.0
    }
}

/// Geometry of a 2-node 3D rod element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RodGeometry {
    pub length: f64,
    pub e1: [f64; 3],
    pub midpoint: [f64; 3],
}

/// Geometry, local frame, offsets, and pin flags of a 2-node 3D beam element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamGeometry {
    pub length: f64,
    pub e1: [f64; 3],
    pub e2: [f64; 3],
    pub e3: [f64; 3],
    pub midpoint: [f64; 3],
    pub wa: [f64; 3],
    pub wb: [f64; 3],
    pub pa: u8,
    pub pb: u8,
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn degenerate_1d_error(
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
    msg: String,
) -> kernel::telemetry::DiagnosticError {
    let mut err = domain_error(DOMAIN_FEM, DomainErrorCode::NegativeJacobian, msg);
    if let Some(eid) = elem_id {
        err = err.with_context_usize("elem_id", eid.0);
    }
    if let Some(ext) = external_elem_id {
        err = err.with_context_i64("external_elem_id", ext);
    }
    err
}

/// Computes `RodGeometry` from end coordinates `[x_A, x_B]`.
pub fn rod_geometry(
    coords: &[[f64; 3]; 2],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<RodGeometry> {
    let d = sub3(coords[1], coords[0]);
    let length = norm3(d);
    if !length.is_finite() || length <= DEGENERATE_LEN_TOL {
        return Err(degenerate_1d_error(
            elem_id,
            external_elem_id,
            format!("Degenerate 1D rod element length ({length:.3e})"),
        ));
    }
    let e1 = [d[0] / length, d[1] / length, d[2] / length];
    let midpoint = [
        0.5 * (coords[0][0] + coords[1][0]),
        0.5 * (coords[0][1] + coords[1][1]),
        0.5 * (coords[0][2] + coords[1][2]),
    ];
    Ok(RodGeometry {
        length,
        e1,
        midpoint,
    })
}

/// Computes exact 6×6 global stiffness for a pure axial 3D rod (`[u_A, u_B]`).
pub fn rod_stiffness_6x6(geom: &RodGeometry, mat: BeamMaterial, props: RodProperties) -> [[f64; 6]; 6] {
    let ka = mat.e * props.area / geom.length;
    let e = geom.e1;
    let mut ke = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            let v = ka * e[i] * e[j];
            ke[i][j] = v;
            ke[i][3 + j] = -v;
            ke[3 + i][j] = -v;
            ke[3 + i][3 + j] = v;
        }
    }
    ke
}

/// Computes exact 12×12 global stiffness for an axial + torsional 3D rod (`[u_A, θ_A, u_B, θ_B]`).
pub fn rod_stiffness_12x12(
    geom: &RodGeometry,
    mat: BeamMaterial,
    props: RodProperties,
) -> [[f64; 12]; 12] {
    let ka = mat.e * props.area / geom.length;
    let kt = if props.j > 0.0 {
        mat.g * props.j / geom.length
    } else {
        0.0
    };
    let e = geom.e1;
    let mut ke = [[0.0; 12]; 12];
    for i in 0..3 {
        for j in 0..3 {
            let va = ka * e[i] * e[j];
            ke[i][j] = va;
            ke[i][6 + j] = -va;
            ke[6 + i][j] = -va;
            ke[6 + i][6 + j] = va;

            let vt = kt * e[i] * e[j];
            ke[3 + i][3 + j] = vt;
            ke[3 + i][9 + j] = -vt;
            ke[9 + i][3 + j] = -vt;
            ke[9 + i][9 + j] = vt;
        }
    }
    ke
}

/// Consistent body force vector for a 6-DOF rod given force per unit length `f_line = (ρA + nsm) * g`.
pub fn rod_body_forces_6(geom: &RodGeometry, f_line_global: [f64; 3]) -> [f64; 6] {
    let half_l = 0.5 * geom.length;
    [
        half_l * f_line_global[0],
        half_l * f_line_global[1],
        half_l * f_line_global[2],
        half_l * f_line_global[0],
        half_l * f_line_global[1],
        half_l * f_line_global[2],
    ]
}

/// Consistent body force vector for a 12-DOF rod given force per unit length `f_line = (ρA + nsm) * g`.
pub fn rod_body_forces_12(geom: &RodGeometry, f_line_global: [f64; 3]) -> [f64; 12] {
    let half_l = 0.5 * geom.length;
    [
        half_l * f_line_global[0],
        half_l * f_line_global[1],
        half_l * f_line_global[2],
        0.0,
        0.0,
        0.0,
        half_l * f_line_global[0],
        half_l * f_line_global[1],
        half_l * f_line_global[2],
        0.0,
        0.0,
        0.0,
    ]
}

/// Consistent thermal load vector for a 6-DOF rod (`N_th = E A α ΔT_avg`).
///
/// Positive `ΔT` pushes end A toward `-e1` and end B toward `+e1` (`[-N_th e1, +N_th e1]`).
pub fn rod_thermal_loads_6(
    geom: &RodGeometry,
    mat: BeamMaterial,
    props: RodProperties,
    alpha: f64,
    delta_t_avg: f64,
) -> [f64; 6] {
    let n_th = mat.e * props.area * alpha * delta_t_avg;
    let e = geom.e1;
    [
        -n_th * e[0],
        -n_th * e[1],
        -n_th * e[2],
        n_th * e[0],
        n_th * e[1],
        n_th * e[2],
    ]
}

/// Consistent thermal load vector for a 12-DOF rod (`N_th = E A α ΔT_avg`).
pub fn rod_thermal_loads_12(
    geom: &RodGeometry,
    mat: BeamMaterial,
    props: RodProperties,
    alpha: f64,
    delta_t_avg: f64,
) -> [f64; 12] {
    let n_th = mat.e * props.area * alpha * delta_t_avg;
    let e = geom.e1;
    [
        -n_th * e[0],
        -n_th * e[1],
        -n_th * e[2],
        0.0,
        0.0,
        0.0,
        n_th * e[0],
        n_th * e[1],
        n_th * e[2],
        0.0,
        0.0,
        0.0,
    ]
}

/// Recovers internal nodal forces `f_int = K_e u_e`, axial strain, and axial/torsional stress for a 6-DOF rod.
pub fn rod_recover_6(
    geom: &RodGeometry,
    mat: BeamMaterial,
    props: RodProperties,
    u_e: &[f64; 6],
) -> ([f64; 6], EngineeringStrain, Stress) {
    rod_recover_6_with_thermal(geom, mat, props, u_e, 0.0, 0.0)
}

/// Thermal-aware recovery for a 6-DOF rod (`f_int = K_e u_e - f_th`, `σ = E (ε - α ΔT)`).
pub fn rod_recover_6_with_thermal(
    geom: &RodGeometry,
    mat: BeamMaterial,
    props: RodProperties,
    u_e: &[f64; 6],
    alpha: f64,
    delta_t_avg: f64,
) -> ([f64; 6], EngineeringStrain, Stress) {
    let ke = rod_stiffness_6x6(geom, mat, props);
    let f_th = rod_thermal_loads_6(geom, mat, props, alpha, delta_t_avg);
    let mut f_int = [0.0; 6];
    for i in 0..6 {
        let mut s = 0.0;
        for j in 0..6 {
            s += ke[i][j] * u_e[j];
        }
        f_int[i] = s - f_th[i];
    }
    let du = [u_e[3] - u_e[0], u_e[4] - u_e[1], u_e[5] - u_e[2]];
    let eps_axial = dot3(du, geom.e1) / geom.length;
    let sig_axial = mat.e * (eps_axial - alpha * delta_t_avg);
    (
        f_int,
        EngineeringStrain([eps_axial, 0.0, 0.0, 0.0, 0.0, 0.0]),
        Stress([sig_axial, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )
}

/// Recovers internal nodal forces `f_int = K_e u_e`, axial/torsional strain, and stress for a 12-DOF rod.
pub fn rod_recover_12(
    geom: &RodGeometry,
    mat: BeamMaterial,
    props: RodProperties,
    u_e: &[f64; 12],
) -> ([f64; 12], EngineeringStrain, Stress) {
    rod_recover_12_with_thermal(geom, mat, props, u_e, 0.0, 0.0)
}

/// Thermal-aware recovery for a 12-DOF rod (`f_int = K_e u_e - f_th`, `σ = E (ε - α ΔT)`).
pub fn rod_recover_12_with_thermal(
    geom: &RodGeometry,
    mat: BeamMaterial,
    props: RodProperties,
    u_e: &[f64; 12],
    alpha: f64,
    delta_t_avg: f64,
) -> ([f64; 12], EngineeringStrain, Stress) {
    let ke = rod_stiffness_12x12(geom, mat, props);
    let f_th = rod_thermal_loads_12(geom, mat, props, alpha, delta_t_avg);
    let mut f_int = [0.0; 12];
    for i in 0..12 {
        let mut s = 0.0;
        for j in 0..12 {
            s += ke[i][j] * u_e[j];
        }
        f_int[i] = s - f_th[i];
    }
    let du = [u_e[6] - u_e[0], u_e[7] - u_e[1], u_e[8] - u_e[2]];
    let dth = [u_e[9] - u_e[3], u_e[10] - u_e[4], u_e[11] - u_e[5]];
    let eps_axial = dot3(du, geom.e1) / geom.length;
    let sig_axial = mat.e * (eps_axial - alpha * delta_t_avg);
    let dphi_dx = dot3(dth, geom.e1) / geom.length;
    let tau_torsion = if props.j > 0.0 && props.stress_coeff_c > 0.0 {
        props.stress_coeff_c * mat.g * props.j * dphi_dx
    } else {
        0.0
    };
    let gamma_torsion = if mat.g > 0.0 { tau_torsion / mat.g } else { 0.0 };
    (
        f_int,
        EngineeringStrain([eps_axial, 0.0, 0.0, gamma_torsion, 0.0, 0.0]),
        Stress([sig_axial, 0.0, 0.0, tau_torsion, 0.0, 0.0]),
    )
}

/// Builds the NASTRAN QRG local beam frame `(e1, e2, e3)` after applying global end offsets `(wa, wb)`.
pub fn beam_geometry(
    coords: &[[f64; 3]; 2],
    v_orient: [f64; 3],
    wa: [f64; 3],
    wb: [f64; 3],
    pa: u8,
    pb: u8,
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<BeamGeometry> {
    let pa_pos = add3(coords[0], wa);
    let pb_pos = add3(coords[1], wb);
    let d = sub3(pb_pos, pa_pos);
    let length = norm3(d);
    if !length.is_finite() || length <= DEGENERATE_LEN_TOL {
        return Err(degenerate_1d_error(
            elem_id,
            external_elem_id,
            format!("Degenerate 1D beam element length ({length:.3e}) after end offsets"),
        ));
    }
    let e1 = [d[0] / length, d[1] / length, d[2] / length];
    let v_norm = norm3(v_orient);
    if !v_norm.is_finite() || v_norm <= DEGENERATE_LEN_TOL {
        return Err(degenerate_1d_error(
            elem_id,
            external_elem_id,
            "1D beam element has zero or non-finite orientation vector v_orient".to_string(),
        ));
    }
    let e3_raw = cross3(e1, v_orient);
    let e3_norm = norm3(e3_raw);
    if !e3_norm.is_finite() || e3_norm <= 1e-12 * v_norm {
        return Err(degenerate_1d_error(
            elem_id,
            external_elem_id,
            "1D beam orientation vector v_orient is collinear with beam axis e1".to_string(),
        ));
    }
    let e3 = [
        e3_raw[0] / e3_norm,
        e3_raw[1] / e3_norm,
        e3_raw[2] / e3_norm,
    ];
    let e2 = cross3(e3, e1);
    let midpoint = [
        0.5 * (pa_pos[0] + pb_pos[0]),
        0.5 * (pa_pos[1] + pb_pos[1]),
        0.5 * (pa_pos[2] + pb_pos[2]),
    ];
    Ok(BeamGeometry {
        length,
        e1,
        e2,
        e3,
        midpoint,
        wa,
        wb,
        pa,
        pb,
    })
}

/// Computes the exact 12×12 local elastic beam stiffness matrix in local DOFs
/// `[u1_A, v2_A, v3_A, th1_A, th2_A, th3_A, u1_B, v2_B, v3_B, th1_B, th2_B, th3_B]`.
///
/// Supports:
/// - Exact Euler-Bernoulli (`k1/k2 = None`) and Timoshenko (`k1/k2 = Some(k > 0)`) bending.
/// - Exact coupled bending (`i12 != 0`) with or without shear flexibility via 4×4 cantilever
///   flexibility inversion `K_bend = E_eq^T F_BB^{-1} E_eq`.
/// - Graceful handling of zero `area`, `j`, `i1`, or `i2`.
pub fn beam_local_stiffness(
    length: f64,
    mat: BeamMaterial,
    props: BeamProperties,
) -> [[f64; 12]; 12] {
    let mut k = [[0.0; 12]; 12];
    let l = length;
    let l2 = l * l;
    let l3 = l2 * l;

    // 1. Axial (DOFs 0, 6)
    if props.area > 0.0 && mat.e > 0.0 {
        let ka = mat.e * props.area / l;
        k[0][0] = ka;
        k[0][6] = -ka;
        k[6][0] = -ka;
        k[6][6] = ka;
    }

    // 2. Torsion (DOFs 3, 9)
    if props.j > 0.0 && mat.g > 0.0 {
        let kt = mat.g * props.j / l;
        k[3][3] = kt;
        k[3][9] = -kt;
        k[9][3] = -kt;
        k[9][9] = kt;
    }

    // 3. Bending + Timoshenko Shear
    let det_i = props.i1 * props.i2 - props.i12 * props.i12;
    if props.i12.abs() > 0.0 && det_i > 1e-30 * (props.i1 * props.i2).max(1e-30) && mat.e > 0.0 {
        // Exact coupled 4×4 cantilever flexibility matrix in [v2_B, v3_B, th3_B, -th2_B]
        // D_b^{-1} = (1 / (E * det_i)) * [[I2, -I12], [-I12, I1]]
        let inv_e_det = 1.0 / (mat.e * det_i);
        let d_inv = [
            [props.i2 * inv_e_det, -props.i12 * inv_e_det],
            [-props.i12 * inv_e_det, props.i1 * inv_e_det],
        ];
        let shear1 = match props.k1 {
            Some(k1) if k1 > 0.0 && props.area > 0.0 && mat.g > 0.0 => l / (mat.g * k1 * props.area),
            _ => 0.0,
        };
        let shear2 = match props.k2 {
            Some(k2) if k2 > 0.0 && props.area > 0.0 && mat.g > 0.0 => l / (mat.g * k2 * props.area),
            _ => 0.0,
        };

        let mut f_bb = [[0.0; 4]; 4];
        for a in 0..2 {
            for b in 0..2 {
                f_bb[a][b] = (l3 / 3.0) * d_inv[a][b];
                f_bb[a][2 + b] = (l2 / 2.0) * d_inv[a][b];
                f_bb[2 + a][b] = (l2 / 2.0) * d_inv[a][b];
                f_bb[2 + a][2 + b] = l * d_inv[a][b];
            }
        }
        f_bb[0][0] += shear1;
        f_bb[1][1] += shear2;

        if let Some(k_bb) = invert_4x4_spd(&f_bb) {
            // Equilibrium mapping from 8 bending DOFs q = [v2_A, v3_A, th3_A, -th2_A, v2_B, v3_B, th3_B, -th2_B]
            // to relative tip deformations d_rel = [v2_B - v2_A - L*th3_A, v3_B - v3_A - L*(-th2_A), th3_B - th3_A, (-th2_B) - (-th2_A)]
            let mut e_eq = [[0.0; 8]; 4];
            // row 0: v2_B - v2_A - L*th3_A
            e_eq[0][0] = -1.0;
            e_eq[0][2] = -l;
            e_eq[0][4] = 1.0;
            // row 1: v3_B - v3_A - L*(-th2_A)
            e_eq[1][1] = -1.0;
            e_eq[1][3] = -l;
            e_eq[1][5] = 1.0;
            // row 2: th3_B - th3_A
            e_eq[2][2] = -1.0;
            e_eq[2][6] = 1.0;
            // row 3: (-th2_B) - (-th2_A)
            e_eq[3][3] = -1.0;
            e_eq[3][7] = 1.0;

            // K_8 = E_eq^T K_BB E_eq
            let mut k8 = [[0.0; 8]; 8];
            let mut tmp = [[0.0; 8]; 4];
            for r in 0..4 {
                for c in 0..8 {
                    let mut s = 0.0;
                    for m in 0..4 {
                        s += k_bb[r][m] * e_eq[m][c];
                    }
                    tmp[r][c] = s;
                }
            }
            for r in 0..8 {
                for c in 0..8 {
                    let mut s = 0.0;
                    for m in 0..4 {
                        s += e_eq[m][r] * tmp[m][c];
                    }
                    k8[r][c] = s;
                }
            }

            // Map q = [v2_A, v3_A, th3_A, -th2_A, v2_B, v3_B, th3_B, -th2_B]
            // to local 12-DOF indices with signs (+1 except -1 for th2_A at 4 and th2_B at 10)
            let dof_map: [(usize, f64); 8] = [
                (1, 1.0),
                (2, 1.0),
                (5, 1.0),
                (4, -1.0),
                (7, 1.0),
                (8, 1.0),
                (11, 1.0),
                (10, -1.0),
            ];
            for a in 0..8 {
                let (ia, sa) = dof_map[a];
                for b in 0..8 {
                    let (ib, sb) = dof_map[b];
                    k[ia][ib] += sa * sb * k8[a][b];
                }
            }
            // Enforce exact bitwise symmetry
            for i in 0..12 {
                for j in (i + 1)..12 {
                    let avg = 0.5 * (k[i][j] + k[j][i]);
                    k[i][j] = avg;
                    k[j][i] = avg;
                }
            }
            return k;
        }
    }

    // Uncoupled Plane 1 bending: [v2_A, th3_A, v2_B, th3_B] = [1, 5, 7, 11]
    if props.i1 > 0.0 && mat.e > 0.0 {
        let phi1 = shear_param(mat, props.area, props.i1, props.k1, l);
        let c1 = mat.e * props.i1 / ((1.0 + phi1) * l3);
        let k1 = [
            [12.0, 6.0 * l, -12.0, 6.0 * l],
            [6.0 * l, (4.0 + phi1) * l2, -6.0 * l, (2.0 - phi1) * l2],
            [-12.0, -6.0 * l, 12.0, -6.0 * l],
            [6.0 * l, (2.0 - phi1) * l2, -6.0 * l, (4.0 + phi1) * l2],
        ];
        let idx1 = [1, 5, 7, 11];
        for a in 0..4 {
            for b in 0..4 {
                k[idx1[a]][idx1[b]] += c1 * k1[a][b];
            }
        }
    }

    // Uncoupled Plane 2 bending: [v3_A, th2_A, v3_B, th2_B] = [2, 4, 8, 10] (v3' = -th2)
    if props.i2 > 0.0 && mat.e > 0.0 {
        let phi2 = shear_param(mat, props.area, props.i2, props.k2, l);
        let c2 = mat.e * props.i2 / ((1.0 + phi2) * l3);
        let k2 = [
            [12.0, -6.0 * l, -12.0, -6.0 * l],
            [-6.0 * l, (4.0 + phi2) * l2, 6.0 * l, (2.0 - phi2) * l2],
            [-12.0, 6.0 * l, 12.0, 6.0 * l],
            [-6.0 * l, (2.0 - phi2) * l2, 6.0 * l, (4.0 + phi2) * l2],
        ];
        let idx2 = [2, 4, 8, 10];
        for a in 0..4 {
            for b in 0..4 {
                k[idx2[a]][idx2[b]] += c2 * k2[a][b];
            }
        }
    }

    k
}

#[inline]
fn shear_param(mat: BeamMaterial, area: f64, inertia: f64, k_factor: Option<f64>, length: f64) -> f64 {
    match k_factor {
        Some(kf) if kf > 0.0 && area > 0.0 && mat.g > 0.0 => {
            (12.0 * mat.e * inertia) / (mat.g * kf * area * length * length)
        }
        _ => 0.0,
    }
}

/// Exact static condensation of released local end DOFs (`PA`, `PB` bitmasks, bits 0..5).
///
/// Uses symmetric Jacobi eigendecomposition pseudoinverse on `K_rr` so singular released
/// subspaces (e.g. double axial release `PA=1, PB=1` or zero-inertia released DOFs)
/// condense cleanly to zero stiffness without NaNs.
pub fn beam_condense_pins(
    k_loc: &[[f64; 12]; 12],
    f_loc: Option<&[f64; 12]>,
    pa: u8,
    pb: u8,
) -> ([[f64; 12]; 12], [f64; 12]) {
    let pa_mask = pa & 0x3F;
    let pb_mask = pb & 0x3F;
    let f_in = f_loc.copied().unwrap_or([0.0; 12]);
    if pa_mask == 0 && pb_mask == 0 {
        return (*k_loc, f_in);
    }

    let mut released = Vec::with_capacity(12);
    let mut kept = Vec::with_capacity(12);
    for i in 0..6 {
        if (pa_mask & (1u8 << i)) != 0 {
            released.push(i);
        } else {
            kept.push(i);
        }
    }
    for i in 0..6 {
        if (pb_mask & (1u8 << i)) != 0 {
            released.push(6 + i);
        } else {
            kept.push(6 + i);
        }
    }

    let nr = released.len();
    let nc = kept.len();
    if nr == 0 {
        return (*k_loc, f_in);
    }
    if nc == 0 {
        return ([[0.0; 12]; 12], [0.0; 12]);
    }

    // Extract symmetric nr x nr K_rr
    let mut k_rr = vec![vec![0.0; nr]; nr];
    for a in 0..nr {
        for b in 0..nr {
            k_rr[a][b] = k_loc[released[a]][released[b]];
        }
    }

    // Compute symmetric pseudoinverse K_rr^+ via Jacobi eigendecomposition
    let k_rr_pinv = symmetric_pseudoinverse(&k_rr, 1e-12);

    // K_cr: nc x nr, tmp = K_cr * K_rr^+ (nc x nr)
    let mut k_cr_pinv = vec![vec![0.0; nr]; nc];
    for a in 0..nc {
        for b in 0..nr {
            let mut s = 0.0;
            for m in 0..nr {
                s += k_loc[kept[a]][released[m]] * k_rr_pinv[m][b];
            }
            k_cr_pinv[a][b] = s;
        }
    }

    let mut k_out = [[0.0; 12]; 12];
    for a in 0..nc {
        let ia = kept[a];
        for b in 0..nc {
            let ib = kept[b];
            let mut sub = 0.0;
            for m in 0..nr {
                sub += k_cr_pinv[a][m] * k_loc[released[m]][ib];
            }
            k_out[ia][ib] = k_loc[ia][ib] - sub;
        }
    }
    // Enforce exact symmetry on kept block
    for i in 0..12 {
        for j in (i + 1)..12 {
            let avg = 0.5 * (k_out[i][j] + k_out[j][i]);
            k_out[i][j] = avg;
            k_out[j][i] = avg;
        }
    }

    let mut f_out = [0.0; 12];
    if f_loc.is_some() {
        for a in 0..nc {
            let ia = kept[a];
            let mut sub = 0.0;
            for m in 0..nr {
                sub += k_cr_pinv[a][m] * f_in[released[m]];
            }
            f_out[ia] = f_in[ia] - sub;
        }
    }

    (k_out, f_out)
}

/// Builds the exact 12×12 elastic pin-condensation projection matrix `P` such that
/// `u_full = P * u_kept` (zeroing released columns), `P^T K_loc P == K_cond`,
/// and any secondary local matrix `A_loc` (e.g. `K_g_loc`, consistent `M_loc`)
/// condenses consistently as `A_cond = P^T A_loc P`.
pub fn beam_pin_condensation_operator(
    k_loc: &[[f64; 12]; 12],
    pa: u8,
    pb: u8,
) -> [[f64; 12]; 12] {
    let pa_mask = pa & 0x3F;
    let pb_mask = pb & 0x3F;
    let mut p = [[0.0; 12]; 12];
    if pa_mask == 0 && pb_mask == 0 {
        for i in 0..12 {
            p[i][i] = 1.0;
        }
        return p;
    }

    let mut released = Vec::with_capacity(12);
    let mut kept = Vec::with_capacity(12);
    for i in 0..6 {
        if (pa_mask & (1u8 << i)) != 0 {
            released.push(i);
        } else {
            kept.push(i);
        }
    }
    for i in 0..6 {
        if (pb_mask & (1u8 << i)) != 0 {
            released.push(6 + i);
        } else {
            kept.push(6 + i);
        }
    }

    let nr = released.len();
    let nc = kept.len();
    if nc == 0 {
        return p;
    }

    let mut k_rr = vec![vec![0.0; nr]; nr];
    for a in 0..nr {
        for b in 0..nr {
            k_rr[a][b] = k_loc[released[a]][released[b]];
        }
    }
    let k_rr_pinv = symmetric_pseudoinverse(&k_rr, 1e-12);

    for &ia in &kept {
        p[ia][ia] = 1.0;
    }
    for a in 0..nr {
        let ir = released[a];
        for &ik in &kept {
            let mut acc = 0.0;
            for b in 0..nr {
                acc += k_rr_pinv[a][b] * k_loc[released[b]][ik];
            }
            p[ir][ik] = -acc;
        }
    }
    p
}

/// Builds the combined 12×12 transformation matrix `M = T * H` mapping global grid DOFs
/// `[u_A, θ_A, u_B, θ_B]` to local offset-end DOFs `[u_A'_loc, θ_A_loc, u_B'_loc, θ_B_loc]`.
///
/// Rigid-link offset kinematics: `u_end = u_grid + θ_grid × w = u_grid - skew(w) * θ_grid`.
pub fn beam_transform_matrix(geom: &BeamGeometry) -> [[f64; 12]; 12] {
    let r = [geom.e1, geom.e2, geom.e3];
    let mut m = [[0.0; 12]; 12];

    // End A: u'_A_loc = R * u_A + R * (-skew(wa)) * th_A; th_A_loc = R * th_A
    let neg_skew_a = [
        [0.0, geom.wa[2], -geom.wa[1]],
        [-geom.wa[2], 0.0, geom.wa[0]],
        [geom.wa[1], -geom.wa[0], 0.0],
    ];
    let neg_skew_b = [
        [0.0, geom.wb[2], -geom.wb[1]],
        [-geom.wb[2], 0.0, geom.wb[0]],
        [geom.wb[1], -geom.wb[0], 0.0],
    ];

    for i in 0..3 {
        for j in 0..3 {
            // Diagonal R blocks
            m[i][j] = r[i][j];
            m[3 + i][3 + j] = r[i][j];
            m[6 + i][6 + j] = r[i][j];
            m[9 + i][9 + j] = r[i][j];

            // Offset coupling blocks R * (-skew(w))
            let mut sa = 0.0;
            let mut sb = 0.0;
            for k in 0..3 {
                sa += r[i][k] * neg_skew_a[k][j];
                sb += r[i][k] * neg_skew_b[k][j];
            }
            m[i][3 + j] = sa;
            m[6 + i][9 + j] = sb;
        }
    }
    m
}

/// Builds the exact 12×12 local rigid-arm neutral-axis / shear-center offset transformation
/// matrix `T_off` mapping local shear-center/reference-axis DOFs `q_sc` to local neutral-axis
/// DOFs `q_na = T_off * q_sc`:
///
/// At each end `k ∈ {A, B}` with neutral-axis offset `r_k = [0, N1(k), N2(k)]` in local `(e1, e2, e3)`:
/// `u_na = u_sc + θ × r_k`:
/// - `u1_na = u1_sc + N2 * θ2 - N1 * θ3`
/// - `v2_na = v2_sc - N2 * θ1`
/// - `v3_na = v3_sc + N1 * θ1`
/// - `θ_na  = θ_sc`
pub fn beam_offset_transform_matrix(offset_a: [f64; 2], offset_b: [f64; 2]) -> [[f64; 12]; 12] {
    let mut t = [[0.0; 12]; 12];
    for i in 0..12 {
        t[i][i] = 1.0;
    }
    let [n1a, n2a] = offset_a;
    t[0][4] = n2a;
    t[0][5] = -n1a;
    t[1][3] = -n2a;
    t[2][3] = n1a;

    let [n1b, n2b] = offset_b;
    t[6][10] = n2b;
    t[6][11] = -n1b;
    t[7][9] = -n2b;
    t[8][9] = n1b;
    t
}

/// Builds the combined 12×12 transformation `M_eff = T_off * M` mapping global grid DOFs
/// `[u_A, θ_A, u_B, θ_B]` to local neutral-axis DOFs (incorporating both global end offsets
/// `wa`/`wb` and `PBEAM` local neutral-axis offsets `N1`/`N2`).
pub fn beam_effective_transform_matrix(
    geom: &BeamGeometry,
    props: BeamProperties,
) -> [[f64; 12]; 12] {
    let m = beam_transform_matrix(geom);
    if !props.has_neutral_axis_offset() {
        return m;
    }
    let t_off = beam_offset_transform_matrix(
        props.neutral_axis_offset_a,
        props.neutral_axis_offset_b,
    );
    let mut out = [[0.0; 12]; 12];
    for i in 0..12 {
        for j in 0..12 {
            let mut s = 0.0;
            for k in 0..12 {
                s += t_off[i][k] * m[k][j];
            }
            out[i][j] = s;
        }
    }
    out
}

/// Computes the exact 12×12 global stiffness matrix `K_glob = M^T (T_off^T K_cond T_off) M`
/// for a 3D beam element (supporting non-zero `PBEAM` `N1`/`N2` neutral-axis offsets).
pub fn beam_global_stiffness(
    geom: &BeamGeometry,
    mat: BeamMaterial,
    props: BeamProperties,
) -> [[f64; 12]; 12] {
    let k_loc = beam_local_stiffness(geom.length, mat, props);
    let (k_cond, _) = beam_condense_pins(&k_loc, None, geom.pa, geom.pb);
    let m = beam_effective_transform_matrix(geom, props);

    // tmp = K_cond * M_eff
    let mut tmp = [[0.0; 12]; 12];
    for i in 0..12 {
        for j in 0..12 {
            let mut s = 0.0;
            for k in 0..12 {
                s += k_cond[i][k] * m[k][j];
            }
            tmp[i][j] = s;
        }
    }

    // K_glob = M_eff^T * tmp
    let mut k_glob = [[0.0; 12]; 12];
    for i in 0..12 {
        for j in i..12 {
            let mut s = 0.0;
            for k in 0..12 {
                s += m[k][i] * tmp[k][j];
            }
            k_glob[i][j] = s;
            k_glob[j][i] = s;
        }
    }
    k_glob
}

/// Transforms a local neutral-axis load vector `f_loc` (after applying pin condensation!)
/// into the 12-DOF global grid force/moment vector `f_glob = M_eff^T f_cond`.
fn beam_local_load_to_global(
    geom: &BeamGeometry,
    mat: BeamMaterial,
    props: BeamProperties,
    f_loc: &[f64; 12],
) -> [f64; 12] {
    let f_cond = if (geom.pa & 0x3F) != 0 || (geom.pb & 0x3F) != 0 {
        let k_loc = beam_local_stiffness(geom.length, mat, props);
        let (_, fc) = beam_condense_pins(&k_loc, Some(f_loc), geom.pa, geom.pb);
        fc
    } else {
        *f_loc
    };
    let m = beam_effective_transform_matrix(geom, props);
    let mut f_glob = [0.0; 12];
    for i in 0..12 {
        let mut s = 0.0;
        for k in 0..12 {
            s += m[k][i] * f_cond[k];
        }
        f_glob[i] = s;
    }
    f_glob
}

/// Evaluates exact Timoshenko/Hermite displacement shape functions `[N_vA, N_thA, N_vB, N_thB]`
/// at fractional coordinate `xi ∈ [0, 1]`.
#[inline]
fn timoshenko_disp_shapes(xi: f64, length: f64, phi: f64) -> [f64; 4] {
    let mu = 1.0 / (1.0 + phi);
    let xi2 = xi * xi;
    let xi3 = xi2 * xi;
    let n_va = mu * ((1.0 - 3.0 * xi2 + 2.0 * xi3) + phi * (1.0 - xi));
    let n_tha = mu * length * ((xi - 2.0 * xi2 + xi3) + 0.5 * phi * (xi - xi2));
    let n_vb = mu * ((3.0 * xi2 - 2.0 * xi3) + phi * xi);
    let n_thb = mu * length * ((-xi2 + xi3) - 0.5 * phi * (xi - xi2));
    [n_va, n_tha, n_vb, n_thb]
}

/// Evaluates exact Timoshenko/Hermite rotation shape functions `[Th_vA, Th_thA, Th_vB, Th_thB]`
/// at fractional coordinate `xi ∈ [0, 1]`.
#[inline]
fn timoshenko_rot_shapes(xi: f64, length: f64, phi: f64) -> [f64; 4] {
    let mu = 1.0 / (1.0 + phi);
    let xi2 = xi * xi;
    let th_va = (mu / length) * (6.0 * xi * (xi - 1.0));
    let th_tha = mu * ((1.0 - 4.0 * xi + 3.0 * xi2) + phi * (1.0 - xi));
    let th_vb = (mu / length) * (6.0 * xi * (1.0 - xi));
    let th_thb = mu * ((-2.0 * xi + 3.0 * xi2) + phi * xi);
    [th_va, th_tha, th_vb, th_thb]
}

/// Accumulates a local concentrated force `[fx, fy, fz]` and moment `[mx, my, mz]`
/// applied at fractional coordinate `xi ∈ [0, 1]` into the 12-DOF local load vector `f_loc`.
fn accum_local_point_load(
    f_loc: &mut [f64; 12],
    xi: f64,
    length: f64,
    phi1: f64,
    phi2: f64,
    f_local: [f64; 3],
    m_local: [f64; 3],
) {
    // Axial force along e1
    if f_local[0] != 0.0 {
        f_loc[0] += f_local[0] * (1.0 - xi);
        f_loc[6] += f_local[0] * xi;
    }
    // Torsional moment about e1
    if m_local[0] != 0.0 {
        f_loc[3] += m_local[0] * (1.0 - xi);
        f_loc[9] += m_local[0] * xi;
    }
    // Plane 1 transverse force (e2) -> [v2_A=1, th3_A=5, v2_B=7, th3_B=11]
    if f_local[1] != 0.0 {
        let n = timoshenko_disp_shapes(xi, length, phi1);
        f_loc[1] += f_local[1] * n[0];
        f_loc[5] += f_local[1] * n[1];
        f_loc[7] += f_local[1] * n[2];
        f_loc[11] += f_local[1] * n[3];
    }
    // Plane 1 bending moment (about e3) -> [v2_A=1, th3_A=5, v2_B=7, th3_B=11]
    if m_local[2] != 0.0 {
        let th = timoshenko_rot_shapes(xi, length, phi1);
        f_loc[1] += m_local[2] * th[0];
        f_loc[5] += m_local[2] * th[1];
        f_loc[7] += m_local[2] * th[2];
        f_loc[11] += m_local[2] * th[3];
    }
    // Plane 2 transverse force (e3) -> [v3_A=2, th2_A=4, v3_B=8, th2_B=10] (v3' = -th2)
    if f_local[2] != 0.0 {
        let n = timoshenko_disp_shapes(xi, length, phi2);
        f_loc[2] += f_local[2] * n[0];
        f_loc[4] += -f_local[2] * n[1];
        f_loc[8] += f_local[2] * n[2];
        f_loc[10] += -f_local[2] * n[3];
    }
    // Plane 2 bending moment (about e2) -> virtual work m_y * th_2 = (-m_y) * (-th_2)
    if m_local[1] != 0.0 {
        let th = timoshenko_rot_shapes(xi, length, phi2);
        f_loc[2] += -m_local[1] * th[0];
        f_loc[4] += m_local[1] * th[1];
        f_loc[8] += -m_local[1] * th[2];
        f_loc[10] += m_local[1] * th[3];
    }
}

/// Computes exact consistent 12-DOF global nodal load vector for a `PLOAD1` card on a `CBAR`/`CBEAM`.
pub fn beam_pload1_global(
    geom: &BeamGeometry,
    mat: BeamMaterial,
    props: BeamProperties,
    load: &LineDistributedLoad,
) -> KernelResult<[f64; 12]> {
    if !load.x1.is_finite()
        || !load.p1.is_finite()
        || !load.p2.is_finite()
        || load.x2.map(|v| !v.is_finite()).unwrap_or(false)
    {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite parameter in LineDistributedLoad (PLOAD1)",
        ));
    }

    let l = geom.length;
    let (is_moment, dir_local, dir_global_for_proj) = match load.load_type {
        LineLoadType::Fxe => (false, [1.0, 0.0, 0.0], geom.e1),
        LineLoadType::Fye => (false, [0.0, 1.0, 0.0], geom.e2),
        LineLoadType::Fze => (false, [0.0, 0.0, 1.0], geom.e3),
        LineLoadType::Mxe => (true, [1.0, 0.0, 0.0], geom.e1),
        LineLoadType::Mye => (true, [0.0, 1.0, 0.0], geom.e2),
        LineLoadType::Mze => (true, [0.0, 0.0, 1.0], geom.e3),
        LineLoadType::Fx => (
            false,
            [geom.e1[0], geom.e2[0], geom.e3[0]],
            [1.0, 0.0, 0.0],
        ),
        LineLoadType::Fy => (
            false,
            [geom.e1[1], geom.e2[1], geom.e3[1]],
            [0.0, 1.0, 0.0],
        ),
        LineLoadType::Fz => (
            false,
            [geom.e1[2], geom.e2[2], geom.e3[2]],
            [0.0, 0.0, 1.0],
        ),
        LineLoadType::Mx => (
            true,
            [geom.e1[0], geom.e2[0], geom.e3[0]],
            [1.0, 0.0, 0.0],
        ),
        LineLoadType::My => (
            true,
            [geom.e1[1], geom.e2[1], geom.e3[1]],
            [0.0, 1.0, 0.0],
        ),
        LineLoadType::Mz => (
            true,
            [geom.e1[2], geom.e2[2], geom.e3[2]],
            [0.0, 0.0, 1.0],
        ),
    };

    let proj_sin = norm3(cross3(geom.e1, dir_global_for_proj));
    let (xi1, xi2_opt, intensity_scale) = match load.scale {
        LineLoadScale::Fr => (load.x1, load.x2, 1.0),
        LineLoadScale::Le => (load.x1 / l, load.x2.map(|x| x / l), 1.0),
        LineLoadScale::Frpr => (load.x1, load.x2, proj_sin),
        LineLoadScale::Lepr => {
            let l_proj = l * proj_sin;
            if l_proj <= DEGENERATE_LEN_TOL {
                return Ok([0.0; 12]);
            }
            (load.x1 / l_proj, load.x2.map(|x| x / l_proj), proj_sin)
        }
    };

    let tol = 1e-9;
    if xi1 < -tol || xi1 > 1.0 + tol {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("PLOAD1 normalized position X1 ({xi1:.6}) outside [0, 1]"),
        ));
    }
    let xi1 = xi1.clamp(0.0, 1.0);

    let phi1 = if props.i1 > 0.0 && mat.e > 0.0 {
        shear_param(mat, props.area, props.i1, props.k1, l)
    } else {
        0.0
    };
    let phi2 = if props.i2 > 0.0 && mat.e > 0.0 {
        shear_param(mat, props.area, props.i2, props.k2, l)
    } else {
        0.0
    };

    let mut f_loc = [0.0; 12];
    match xi2_opt {
        None => {
            // Concentrated point force or moment at xi1
            let mag = load.p1;
            let v = [mag * dir_local[0], mag * dir_local[1], mag * dir_local[2]];
            if is_moment {
                accum_local_point_load(&mut f_loc, xi1, l, phi1, phi2, [0.0; 3], v);
            } else {
                accum_local_point_load(&mut f_loc, xi1, l, phi1, phi2, v, [0.0; 3]);
            }
        }
        Some(xi2_raw) => {
            if xi2_raw < -tol || xi2_raw > 1.0 + tol {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("PLOAD1 normalized position X2 ({xi2_raw:.6}) outside [0, 1]"),
                ));
            }
            let xi2 = xi2_raw.clamp(0.0, 1.0);
            if (xi2 - xi1).abs() <= 1e-14 {
                // Degenerate interval X2 == X1 -> concentrated load P1 per NASTRAN QRG
                let mag = load.p1;
                let v = [mag * dir_local[0], mag * dir_local[1], mag * dir_local[2]];
                if is_moment {
                    accum_local_point_load(&mut f_loc, xi1, l, phi1, phi2, [0.0; 3], v);
                } else {
                    accum_local_point_load(&mut f_loc, xi1, l, phi1, phi2, v, [0.0; 3]);
                }
            } else {
                // Exact 3-point Gauss-Legendre integration over [xi1, xi2] (exact up to degree 5;
                // linear p(xi) * cubic N(xi) has degree 4!).
                let (a, b, pa_v, pb_v) = if xi2 > xi1 {
                    (xi1, xi2, load.p1 * intensity_scale, load.p2 * intensity_scale)
                } else {
                    (xi2, xi1, load.p2 * intensity_scale, load.p1 * intensity_scale)
                };
                let g_pts = [-(0.6_f64).sqrt(), 0.0, (0.6_f64).sqrt()];
                let g_wts = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];
                let half = 0.5 * (b - a);
                let mid = 0.5 * (a + b);
                let dx_dxi = l;

                for k in 0..3 {
                    let xi = mid + half * g_pts[k];
                    let t = (xi - a) / (b - a);
                    let p_val = pa_v + (pb_v - pa_v) * t;
                    let w_ds = p_val * g_wts[k] * half * dx_dxi;
                    let v = [w_ds * dir_local[0], w_ds * dir_local[1], w_ds * dir_local[2]];
                    if is_moment {
                        accum_local_point_load(&mut f_loc, xi, l, phi1, phi2, [0.0; 3], v);
                    } else {
                        accum_local_point_load(&mut f_loc, xi, l, phi1, phi2, v, [0.0; 3]);
                    }
                }
            }
        }
    }

    Ok(beam_local_load_to_global(geom, mat, props, &f_loc))
}

/// Computes 12-DOF global body force vector for uniform gravity per unit length
/// `f_line_global = (ρA + nsm) * accel_g` along the beam following NASTRAN default
/// lumped-mass gravity (`COUPMASS = -1`: half weight at each offset end `(p_A, p_B)`
/// transformed via rigid-link offset matrix `H^T` so `m_grid = w × f_end`, satisfying
/// exact static force and moment equilibrium `eq_F, eq_M < 1e-12`).
pub fn beam_body_forces_global(
    geom: &BeamGeometry,
    _mat: BeamMaterial,
    props: BeamProperties,
    f_line_global: [f64; 3],
) -> [f64; 12] {
    let half_l = 0.5 * geom.length;
    let f_end = [
        half_l * f_line_global[0],
        half_l * f_line_global[1],
        half_l * f_line_global[2],
    ];
    let [n1a, n2a] = props.neutral_axis_offset_a;
    let [n1b, n2b] = props.neutral_axis_offset_b;
    let ra = [
        geom.wa[0] + n1a * geom.e2[0] + n2a * geom.e3[0],
        geom.wa[1] + n1a * geom.e2[1] + n2a * geom.e3[1],
        geom.wa[2] + n1a * geom.e2[2] + n2a * geom.e3[2],
    ];
    let rb = [
        geom.wb[0] + n1b * geom.e2[0] + n2b * geom.e3[0],
        geom.wb[1] + n1b * geom.e2[1] + n2b * geom.e3[1],
        geom.wb[2] + n1b * geom.e2[2] + n2b * geom.e3[2],
    ];
    let m_a = cross3(ra, f_end);
    let m_b = cross3(rb, f_end);
    [
        f_end[0], f_end[1], f_end[2], m_a[0], m_a[1], m_a[2], f_end[0], f_end[1], f_end[2],
        m_b[0], m_b[1], m_b[2],
    ]
}

/// Recovers local neutral-axis end forces and moments
/// `[N_A, V2_A, V3_A, T_A, M2_A, M3_A, N_B, V2_B, V3_B, T_B, M2_B, M3_B]`
/// from global grid displacements `u_e`, accounting for `PBEAM` neutral-axis offsets `N1`/`N2`
/// and pin condensation (`PA`/`PB`).
pub fn beam_neutral_axis_end_forces(
    geom: &BeamGeometry,
    mat: BeamMaterial,
    props: BeamProperties,
    u_e: &[f64; 12],
) -> [f64; 12] {
    let k_loc = beam_local_stiffness(geom.length, mat, props);
    let (k_cond, _) = beam_condense_pins(&k_loc, None, geom.pa, geom.pb);
    let m = beam_effective_transform_matrix(geom, props);
    let mut u_na = [0.0; 12];
    for i in 0..12 {
        let mut s = 0.0;
        for j in 0..12 {
            s += m[i][j] * u_e[j];
        }
        u_na[i] = s;
    }
    let mut f_na = [0.0; 12];
    for i in 0..12 {
        let mut s = 0.0;
        for j in 0..12 {
            s += k_cond[i][j] * u_na[j];
        }
        f_na[i] = s;
    }
    f_na
}

/// Recovers variationally exact global internal forces `f_int = K_glob u_e`, midpoint axial strain,
/// and midpoint axial stress for a 3D beam element.
pub fn beam_recover(
    geom: &BeamGeometry,
    mat: BeamMaterial,
    props: BeamProperties,
    u_e: &[f64; 12],
) -> ([f64; 12], EngineeringStrain, Stress) {
    let k_glob = beam_global_stiffness(geom, mat, props);
    let mut f_int = [0.0; 12];
    for i in 0..12 {
        let mut s = 0.0;
        for j in 0..12 {
            s += k_glob[i][j] * u_e[j];
        }
        f_int[i] = s;
    }

    // Map global grid DOFs to local neutral-axis DOFs u_na = M_eff * u_e
    let m = beam_effective_transform_matrix(geom, props);
    let mut u_loc = [0.0; 12];
    for i in 0..12 {
        let mut s = 0.0;
        for j in 0..12 {
            s += m[i][j] * u_e[j];
        }
        u_loc[i] = s;
    }
    let eps_axial = if (geom.pa & 1) != 0 || (geom.pb & 1) != 0 {
        0.0
    } else {
        (u_loc[6] - u_loc[0]) / geom.length
    };
    let sig_axial = mat.e * eps_axial;
    (
        f_int,
        EngineeringStrain([eps_axial, 0.0, 0.0, 0.0, 0.0, 0.0]),
        Stress([sig_axial, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )
}

/// Consistent 12-DOF global thermal load vector for a 3D beam (`N_th = E A α ΔT_avg`)
/// accounting for pin releases (`PA`/`PB`) and rigid end offsets (`wa`/`wb`, generating exact `w × N_th` moments).
pub fn beam_thermal_loads_global(
    geom: &BeamGeometry,
    mat: BeamMaterial,
    props: BeamProperties,
    alpha: f64,
    delta_t_avg: f64,
) -> [f64; 12] {
    let n_th = mat.e * props.area * alpha * delta_t_avg;
    if n_th == 0.0 {
        return [0.0; 12];
    }
    let mut f_loc = [0.0; 12];
    f_loc[0] = -n_th;
    f_loc[6] = n_th;
    beam_local_load_to_global(geom, mat, props, &f_loc)
}

/// Thermal-aware recovery for a 3D beam (`f_int = K_glob u_e - f_th`, `σ = E (ε - α ΔT)`).
pub fn beam_recover_with_thermal(
    geom: &BeamGeometry,
    mat: BeamMaterial,
    props: BeamProperties,
    u_e: &[f64; 12],
    alpha: f64,
    delta_t_avg: f64,
) -> ([f64; 12], EngineeringStrain, Stress) {
    let (mut f_int, eps, _) = beam_recover(geom, mat, props, u_e);
    let f_th = beam_thermal_loads_global(geom, mat, props, alpha, delta_t_avg);
    for i in 0..12 {
        f_int[i] -= f_th[i];
    }
    let sig_axial = if (geom.pa & 1) != 0 || (geom.pb & 1) != 0 {
        0.0
    } else {
        mat.e * (eps.0[0] - alpha * delta_t_avg)
    };
    (f_int, eps, Stress([sig_axial, 0.0, 0.0, 0.0, 0.0, 0.0]))
}

/// Exact 4×4 SPD matrix inverse via Gauss-Jordan elimination with partial pivoting.
fn invert_4x4_spd(a: &[[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut aug = [[0.0; 8]; 4];
    for i in 0..4 {
        for j in 0..4 {
            aug[i][j] = a[i][j];
        }
        aug[i][4 + i] = 1.0;
    }
    for col in 0..4 {
        let mut piv_row = col;
        let mut max_v = aug[col][col].abs();
        for r in (col + 1)..4 {
            if aug[r][col].abs() > max_v {
                max_v = aug[r][col].abs();
                piv_row = r;
            }
        }
        if !max_v.is_finite() || max_v <= 1e-30 {
            return None;
        }
        if piv_row != col {
            aug.swap(col, piv_row);
        }
        let piv = aug[col][col];
        for j in col..8 {
            aug[col][j] /= piv;
        }
        for r in 0..4 {
            if r == col {
                continue;
            }
            let f = aug[r][col];
            if f != 0.0 {
                for j in col..8 {
                    aug[r][j] -= f * aug[col][j];
                }
            }
        }
    }
    let mut inv = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            inv[i][j] = 0.5 * (aug[i][4 + j] + aug[j][4 + i]);
        }
    }
    Some(inv)
}

/// Symmetric Moore-Penrose pseudoinverse via cyclic Jacobi eigendecomposition.
fn symmetric_pseudoinverse(a_in: &[Vec<f64>], rel_tol: f64) -> Vec<Vec<f64>> {
    let n = a_in.len();
    let mut a = a_in.to_vec();
    let mut v = vec![vec![0.0; n]; n];
    for i in 0..n {
        v[i][i] = 1.0;
    }

    for _sweep in 0..100 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p][q].abs());
            }
        }
        if max_off <= 1e-15 * a.iter().enumerate().map(|(i, row)| row[i].abs()).fold(1.0_f64, f64::max) {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.abs() < 1e-30 {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r][p];
                    let arq = a[r][q];
                    a[r][p] = c * arp - s * arq;
                    a[p][r] = a[r][p];
                    a[r][q] = s * arp + c * arq;
                    a[q][r] = a[r][q];
                }
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..n {
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let max_eig = (0..n).map(|i| a[i][i].abs()).fold(0.0_f64, f64::max);
    let thresh = rel_tol * max_eig;
    let mut inv_eigs = vec![0.0; n];
    for i in 0..n {
        if a[i][i].abs() > thresh && max_eig > 0.0 {
            inv_eigs[i] = 1.0 / a[i][i];
        }
    }

    let mut pinv = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += v[i][k] * inv_eigs[k] * v[j][k];
            }
            pinv[i][j] = s;
        }
    }
    pinv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beam_3d_rotated_with_offsets_and_i12_has_exact_six_rigid_body_modes() {
        let coords = [[0.2, -0.5, 0.7], [3.4, 2.1, 5.9]];
        let geom = beam_geometry(
            &coords,
            [0.3, 0.9, -0.2],
            [0.4, -0.3, 0.5],
            [-0.2, 0.6, -0.1],
            0,
            0,
            Some(ElemId(0)),
            Some(1),
        )
        .unwrap();
        let mat = BeamMaterial { e: 70e3, g: 26.3e3 };
        let props = BeamProperties {
            area: 12.0,
            i1: 45.0,
            i2: 28.0,
            j: 33.0,
            i12: 14.0,
            k1: Some(0.85),
            k2: Some(0.72),
            nsm: 0.0,
            neutral_axis_offset_a: [0.0; 2],
            neutral_axis_offset_b: [0.0; 2],
        };
        let ke = beam_global_stiffness(&geom, mat, props);
        let ke_norm: f64 = ke.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();

        // Check exact symmetry
        for i in 0..12 {
            for j in 0..12 {
                assert!((ke[i][j] - ke[j][i]).abs() < 1e-13 * ke_norm);
            }
        }

        // Check all 6 3D rigid body modes at grid points
        let mut rbms = [[0.0; 12]; 6];
        for a in 0..2 {
            let [x, y, z] = coords[a];
            rbms[0][6 * a] = 1.0;
            rbms[1][6 * a + 1] = 1.0;
            rbms[2][6 * a + 2] = 1.0;
            rbms[3][6 * a + 1] = -z;
            rbms[3][6 * a + 2] = y;
            rbms[3][6 * a + 3] = 1.0;
            rbms[4][6 * a] = z;
            rbms[4][6 * a + 2] = -x;
            rbms[4][6 * a + 4] = 1.0;
            rbms[5][6 * a] = -y;
            rbms[5][6 * a + 1] = x;
            rbms[5][6 * a + 5] = 1.0;
        }
        for (m, mode) in rbms.iter().enumerate() {
            let mut ku = [0.0; 12];
            for i in 0..12 {
                for j in 0..12 {
                    ku[i] += ke[i][j] * mode[j];
                }
            }
            let res = ku.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(res < 1e-12 * ke_norm, "RBM {m} residual = {res:.3e}");
        }
    }

    #[test]
    fn pload1_distributed_and_concentrated_satisfy_exact_static_equilibrium() {
        let coords = [[1.0, 2.0, -0.5], [4.0, 6.0, 2.5]];
        let geom = beam_geometry(
            &coords,
            [0.0, 0.0, 1.0],
            [0.2, -0.1, 0.3],
            [-0.1, 0.4, -0.2],
            0,
            0,
            Some(ElemId(0)),
            Some(1),
        )
        .unwrap();
        let mat = BeamMaterial { e: 200e3, g: 80e3 };
        let props = BeamProperties {
            area: 5.0,
            i1: 12.0,
            i2: 8.0,
            j: 10.0,
            i12: 0.0,
            k1: Some(5.0 / 6.0),
            k2: Some(5.0 / 6.0),
            nsm: 0.0,
            neutral_axis_offset_a: [0.0; 2],
            neutral_axis_offset_b: [0.0; 2],
        };

        // Trapezoidal global FY load from xi=0.2 (p1=10) to xi=0.8 (p2=40)
        let load = LineDistributedLoad {
            elem: ElemId(0),
            load_type: LineLoadType::Fy,
            scale: LineLoadScale::Fr,
            x1: 0.2,
            p1: 10.0,
            x2: Some(0.8),
            p2: 40.0,
        };
        let fg = beam_pload1_global(&geom, mat, props, &load).unwrap();
        let total_f = 0.5 * (10.0 + 40.0) * (0.6 * geom.length);
        assert!((fg[0] + fg[6]).abs() < 1e-12 * total_f);
        assert!(((fg[1] + fg[7]) - total_f).abs() < 1e-12 * total_f);
        assert!((fg[2] + fg[8]).abs() < 1e-12 * total_f);

        // Net moment about origin must equal integral of r(xi) x (p(xi) e_y) ds!
        let pa = add3(coords[0], geom.wa);
        let pb = add3(coords[1], geom.wb);
        // Centroid of trapezoid [0.2, 0.8] with heights (10, 40):
        // xi_c = 0.2 + 0.6 * (10 + 2*40) / (3*(10 + 40)) = 0.2 + 0.6 * 90/150 = 0.56
        let xi_c = 0.56;
        let r_c = [
            pa[0] + xi_c * (pb[0] - pa[0]),
            pa[1] + xi_c * (pb[1] - pa[1]),
            pa[2] + xi_c * (pb[2] - pa[2]),
        ];
        let m_expected = cross3(r_c, [0.0, total_f, 0.0]);
        let m_a = add3(cross3(coords[0], [fg[0], fg[1], fg[2]]), [fg[3], fg[4], fg[5]]);
        let m_b = add3(cross3(coords[1], [fg[6], fg[7], fg[8]]), [fg[9], fg[10], fg[11]]);
        let m_got = add3(m_a, m_b);
        for k in 0..3 {
            assert!(
                (m_got[k] - m_expected[k]).abs() < 1e-11 * total_f * geom.length,
                "Moment mismatch component {k}: got {}, expected {}",
                m_got[k],
                m_expected[k]
            );
        }
    }
}
