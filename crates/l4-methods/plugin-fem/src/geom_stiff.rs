//! Global & element geometric (differential) stiffness matrix assembly `K_g(u_static)`
//! for Linear Buckling (`SOL 105`: `(K + λ K_g) φ = 0`):
//!
//! ## Sign Convention
//! - Positive tensile preload (`N > 0`, `σ > 0`) produces positive semi-definite `K_g` (stress stiffening).
//! - Negative compressive preload (`N < 0`, `σ < 0`) produces negative semi-definite `K_g`, so
//!   `(K + λ K_g) φ = 0` yields positive critical buckling load factors `λ > 0`!
//!
//! ## Formulations
//! - **1D Rods (`CROD`/`CONROD`)**: exact axial force `N = E A (Δu_axial/L - α ΔT)` and transverse
//!   string geometric stiffness `(N/L) * [P_perp, -P_perp; -P_perp, P_perp]`.
//! - **1D Beams (`CBAR`/`CBEAM`)**: exact axial force `N` (with pin-release & thermal strain
//!   subtraction), exact 12×12 Hermite cubic geometric stiffness in Plane 1 (`v2, th3`) and
//!   Plane 2 (`v3, th2` with right-hand rule sign flip), elastic pin condensation `P^T K_g P`,
//!   and rigid end-offset global transform `T^T K_g_cond T`.
//! - **3D Shells (`Tri3`, `Quad4`, `Quad8` — `PSHELL` & `PCOMP`)**: exact membrane stress
//!   resultants `(N_xx, N_yy, N_xy) = D_m ε_m + D_mb κ - N_th` at each Gauss point, integrated
//!   over local translational displacement gradients `(∂u/∂x, ∂u/∂y), (∂v/∂x, ∂v/∂y), (∂w/∂x, ∂w/∂y)`
//!   (`G_ab = ∫ (∇N_a)^T [N_xx, N_xy; N_xy, N_yy] (∇N_b) dA` on `u, v, w` for full 3D plate,
//!   column, flange, and LTB buckling!) with rigid-link warping/`ZOFFS` and 3D global rotation.
//! - **2D & 3D Solids (`Tri3`, `Quad4`, `Quad8`, `Tet4`, `Tet10`, `Hex8`, `Hex20`, `Wedge6`,
//!   `Wedge15`, `Pyramid5`)**: Gauss-point Cauchy stress `σ` (with full anisotropic `CORDM`,
//!   thermal strain subtraction, and `Hex8` B-bar/EAS/Bubble recovery) integrated as
//!   `K_g = ∫ (∇N)^T σ (∇N) ⊗ I_d dV`.

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::telemetry::KernelResult;
use continuum::Stress;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use fem_ir::{
    CaseIR, CellType, DofKind, DofLayout, NodeId, SectionSpec,
};

use crate::assembly::{FemAssembler, SparseMatrixBuilder};
use crate::beam::{
    beam_effective_transform_matrix, beam_geometry, beam_local_stiffness,
    beam_pin_condensation_operator, beam_recover_with_thermal, rod_geometry, BeamGeometry,
    BeamMaterial, BeamProperties, RodGeometry, RodProperties,
};
use crate::hex20::{hex20_gauss_points, hex20_gauss_rule};
use crate::hex8::{hex8_gauss_points, HEX8_GAUSS_WEIGHTS};
use crate::mass::congruence_12x12;
use crate::pyramid5::{pyramid5_gauss_points, PYRAMID5_GAUSS_WEIGHTS};
use crate::quad4::{quad4_gauss_points, quad4_shape, QUAD4_GAUSS_POINTS, QUAD4_GAUSS_WEIGHTS};
use crate::quad8::{quad8_gauss_points, quad8_shape, QUAD8_GAUSS_POINTS, QUAD8_GAUSS_WEIGHTS};
use crate::shell::{
    apply_rigid_link_disp, apply_rigid_link_stiffness, jacobian_2d,
    mitc4_plus_membrane, quad4_qm6_gauss_strain_additions, quad4_shell_geometry, quad4_sri_shear_row,
    quad8_shell_geometry, shell_element_theta_rad, transform_stiffness_local_to_global,
    transform_vec_global_to_local, tri3_shell_geometry, tri6_shell_geometry, Quad4ShellGeometry,
    Quad8ShellGeometry, Mitc8, ShellConstitutive, ShellElemThermal, Tri3ShellGeometry,
    Tri6ShellGeometry,
};
use crate::tet10::{tet10_gauss_points, TET10_GAUSS_WEIGHTS};
use crate::tet4::{tet4_gauss_point, TET4_GAUSS_WEIGHT};
use crate::tri3::{tri3_gauss_point, TRI3_GAUSS_WEIGHT};
use crate::tri6::{tri6_gauss_points, tri6_shape, TRI6_GAUSS_POINTS, TRI6_GAUSS_WEIGHTS};
use crate::wedge15::{wedge15_gauss_points, wedge15_gauss_rule};
use crate::wedge6::{wedge6_gauss_points, WEDGE6_GAUSS_WEIGHTS};

const TRANS_DOFS: [DofKind; 3] = [DofKind::Tx, DofKind::Ty, DofKind::Tz];
const ALL_6_DOFS: [DofKind; 6] = [
    DofKind::Tx,
    DofKind::Ty,
    DofKind::Tz,
    DofKind::Rx,
    DofKind::Ry,
    DofKind::Rz,
];

/// Computes exact 12×12 local Hermite cubic geometric stiffness for a 3D beam under axial
/// tension force `n_axial` (positive = tension, negative = compression) in local DOFs
/// `[u1_A, v2_A, v3_A, th1_A, th2_A, th3_A, u1_B, v2_B, v3_B, th1_B, th2_B, th3_B]`.
pub fn beam_local_geom_stiffness(length: f64, n_axial: f64) -> [[f64; 12]; 12] {
    let mut kg = [[0.0; 12]; 12];
    if n_axial == 0.0 {
        return kg;
    }
    let c = n_axial / length;
    let l = length;
    let l2 = l * l;

    // Plane 1: [v2_A=1, th3_A=5, v2_B=7, th3_B=11] (v2' = +th3)
    let p1 = [1usize, 5, 7, 11];
    let g1 = [
        [6.0 / 5.0, l / 10.0, -6.0 / 5.0, l / 10.0],
        [l / 10.0, 2.0 * l2 / 15.0, -l / 10.0, -l2 / 30.0],
        [-6.0 / 5.0, -l / 10.0, 6.0 / 5.0, -l / 10.0],
        [l / 10.0, -l2 / 30.0, -l / 10.0, 2.0 * l2 / 15.0],
    ];
    for a in 0..4 {
        for b in 0..4 {
            kg[p1[a]][p1[b]] += c * g1[a][b];
        }
    }

    // Plane 2: [v3_A=2, th2_A=4, v3_B=8, th2_B=10] (v3' = -th2 -> sign flip on th2!)
    let p2 = [2usize, 4, 8, 10];
    let g2 = [
        [6.0 / 5.0, -l / 10.0, -6.0 / 5.0, -l / 10.0],
        [-l / 10.0, 2.0 * l2 / 15.0, l / 10.0, -l2 / 30.0],
        [-6.0 / 5.0, l / 10.0, 6.0 / 5.0, l / 10.0],
        [-l / 10.0, -l2 / 30.0, l / 10.0, 2.0 * l2 / 15.0],
    ];
    for a in 0..4 {
        for b in 0..4 {
            kg[p2[a]][p2[b]] += c * g2[a][b];
        }
    }

    kg
}

/// Computes exact 12×12 global geometric stiffness `K_g_glob = T^T (P^T K_g_loc P) T` for a 3D beam,
/// including axial force recovery (with thermal strain subtraction & pin flags), elastic pin
/// condensation, and rigid end-offset transformation.
pub fn beam_global_geom_stiffness(
    geom: &BeamGeometry,
    mat: BeamMaterial,
    props: BeamProperties,
    u_e: &[f64; 12],
    alpha_axial: f64,
    delta_t_avg: f64,
) -> [[f64; 12]; 12] {
    // Recover exact axial stress from beam_recover_with_thermal (already handles end offsets,
    // pin flags, and thermal strain subtraction!).
    let (_, _, sig) = beam_recover_with_thermal(geom, mat, props, u_e, alpha_axial, delta_t_avg);
    // If axial DOF is pinned at either end, axial force is zero; otherwise N = sig_xx * A.
    let axial_pinned = ((geom.pa & 1) != 0) || ((geom.pb & 1) != 0);
    let n_axial = if axial_pinned {
        0.0
    } else {
        sig.0[0] * props.area
    };
    if n_axial == 0.0 {
        return [[0.0; 12]; 12];
    }
    let kg_loc = beam_local_geom_stiffness(geom.length, n_axial);
    let kg_cond = if (geom.pa & 0x3F) != 0 || (geom.pb & 0x3F) != 0 {
        let k_loc = beam_local_stiffness(geom.length, mat, props);
        let p = beam_pin_condensation_operator(&k_loc, geom.pa, geom.pb);
        congruence_12x12(&p, &kg_loc)
    } else {
        kg_loc
    };
    let t = beam_effective_transform_matrix(geom, props);
    congruence_12x12(&t, &kg_cond)
}

/// Computes exact 6×6 global transverse string geometric stiffness for a 3D rod under axial force `N`.
pub fn rod_geom_stiffness_6x6(
    geom: &RodGeometry,
    mat: BeamMaterial,
    props: RodProperties,
    u_e: &[f64; 6],
    alpha_axial: f64,
    delta_t_avg: f64,
) -> [[f64; 6]; 6] {
    let du = [u_e[3] - u_e[0], u_e[4] - u_e[1], u_e[5] - u_e[2]];
    let eps_axial = (du[0] * geom.e1[0] + du[1] * geom.e1[1] + du[2] * geom.e1[2]) / geom.length;
    let n_axial = mat.e * props.area * (eps_axial - alpha_axial * delta_t_avg);
    let mut kg = [[0.0; 6]; 6];
    if n_axial == 0.0 {
        return kg;
    }
    let c = n_axial / geom.length;
    let e = geom.e1;
    for i in 0..3 {
        for j in 0..3 {
            let p_perp = (if i == j { 1.0 } else { 0.0 }) - e[i] * e[j];
            let v = c * p_perp;
            kg[i][j] = v;
            kg[i][3 + j] = -v;
            kg[3 + i][j] = -v;
            kg[3 + i][3 + j] = v;
        }
    }
    kg
}

/// Computes exact 12×12 global transverse string geometric stiffness for a 12-DOF 3D rod.
pub fn rod_geom_stiffness_12x12(
    geom: &RodGeometry,
    mat: BeamMaterial,
    props: RodProperties,
    u_e: &[f64; 12],
    alpha_axial: f64,
    delta_t_avg: f64,
) -> [[f64; 12]; 12] {
    let u6 = [u_e[0], u_e[1], u_e[2], u_e[6], u_e[7], u_e[8]];
    let kg6 = rod_geom_stiffness_6x6(geom, mat, props, &u6, alpha_axial, delta_t_avg);
    let mut kg = [[0.0; 12]; 12];
    for i in 0..3 {
        for j in 0..3 {
            kg[i][j] = kg6[i][j];
            kg[i][6 + j] = kg6[i][3 + j];
            kg[6 + i][j] = kg6[3 + i][j];
            kg[6 + i][6 + j] = kg6[3 + i][3 + j];
        }
    }
    kg
}

#[inline]
fn mat3_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Computes membrane stress resultants `N = D_m ε_m + D_mb κ - N_th`.
#[inline]
fn shell_membrane_resultant(
    mat: &ShellConstitutive,
    eps_m: [f64; 3],
    kappa: [f64; 3],
    pt_thermal: Option<(f64, Option<f64>, f64)>,
) -> [f64; 3] {
    let mut n_res = if mat.has_membrane {
        mat3_vec3(&mat.d_m, eps_m)
    } else {
        [0.0; 3]
    };
    if mat.has_coupling {
        let bk = mat3_vec3(&mat.d_mb, kappa);
        for k in 0..3 {
            n_res[k] += bk[k];
        }
    }
    if let Some((t_val, t_init, t_prime)) = pt_thermal {
        if mat.has_thermal_expansion() {
            let (n_th, _) = mat.thermal_resultants(t_val, t_init, t_prime);
            for k in 0..3 {
                n_res[k] -= n_th[k];
            }
        }
    }
    n_res
}

/// Projects a global 3D Voigt initial stress tensor into a shell's local in-plane
/// membrane resultant `[N_xx0, N_yy0, N_xy0] = t * [e1^T σ e1, e2^T σ e2, e1^T σ e2]`.
#[inline]
fn shell_initial_membrane_resultant(
    frame: &crate::shell::ShellFrame,
    thickness: f64,
    sig0: Option<&Stress>,
) -> [f64; 3] {
    let Some(s) = sig0 else {
        return [0.0; 3];
    };
    let [sxx, syy, szz, txy, tyz, tzx] = s.0;
    let m = [[sxx, txy, tzx], [txy, syy, tyz], [tzx, tyz, szz]];
    let e1 = frame.basis[0];
    let e2 = frame.basis[1];
    let quad = |u: [f64; 3], v: [f64; 3]| -> f64 {
        let mut acc = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                acc += u[i] * m[i][j] * v[j];
            }
        }
        acc
    };
    [
        thickness * quad(e1, e1),
        thickness * quad(e2, e2),
        thickness * quad(e1, e2),
    ]
}

/// Computes the 18×18 global geometric stiffness for a `Tri3` shell element.
fn tri3_shell_geom_stiffness(
    geom: &Tri3ShellGeometry,
    mat: &ShellConstitutive,
    u_glob: &[f64; 18],
    thermal: Option<&ShellElemThermal<3>>,
    n_init: [f64; 3],
) -> [[f64; 18]; 18] {
    let mut u_loc = transform_vec_global_to_local::<3, 18>(&geom.frame, u_glob);
    if mat.z_offset != 0.0 {
        apply_rigid_link_disp::<3, 18>(&mut u_loc, &[mat.z_offset; 3]);
    }

    let xy = geom.local_xy;
    let two_a = 2.0 * geom.area;
    let dn_dx = [
        (xy[1][1] - xy[2][1]) / two_a,
        (xy[2][1] - xy[0][1]) / two_a,
        (xy[0][1] - xy[1][1]) / two_a,
    ];
    let dn_dy = [
        (xy[2][0] - xy[1][0]) / two_a,
        (xy[0][0] - xy[2][0]) / two_a,
        (xy[1][0] - xy[0][0]) / two_a,
    ];

    let mut eps_m = [0.0; 3];
    let mut kappa = [0.0; 3];
    for a in 0..3 {
        let c = 6 * a;
        let u = u_loc[c];
        let v = u_loc[c + 1];
        let rx = u_loc[c + 3];
        let ry = u_loc[c + 4];
        eps_m[0] += dn_dx[a] * u;
        eps_m[1] += dn_dy[a] * v;
        eps_m[2] += dn_dy[a] * u + dn_dx[a] * v;
        kappa[0] += dn_dx[a] * ry;
        kappa[1] -= dn_dy[a] * rx;
        kappa[2] += dn_dy[a] * ry - dn_dx[a] * rx;
    }

    let pt_thermal = thermal.and_then(|th| {
        let (tv, tp) = if let Some(tp1) = th.tempp1 {
            (tp1.t_avg, tp1.t_prime)
        } else if let Some(tn) = th.t_nodes {
            ((tn[0] + tn[1] + tn[2]) / 3.0, 0.0)
        } else {
            return None;
        };
        let ti = th.t_init_nodes.map(|tin| (tin[0] + tin[1] + tin[2]) / 3.0);
        Some((tv, ti, tp))
    });
    let [nxx0, nyy0, nxy0] = shell_membrane_resultant(mat, eps_m, kappa, pt_thermal);
    let [nxx, nyy, nxy] = [nxx0 + n_init[0], nyy0 + n_init[1], nxy0 + n_init[2]];

    let mut kg_loc = [[0.0; 18]; 18];
    for a in 0..3 {
        for b in 0..3 {
            let g_ab = geom.area
                * (dn_dx[a] * (nxx * dn_dx[b] + nxy * dn_dy[b])
                    + dn_dy[a] * (nxy * dn_dx[b] + nyy * dn_dy[b]));
            for comp in 0..3 {
                kg_loc[6 * a + comp][6 * b + comp] = g_ab;
            }
        }
    }
    if mat.z_offset != 0.0 {
        apply_rigid_link_stiffness::<3, 18>(&mut kg_loc, &[mat.z_offset; 3]);
    }
    transform_stiffness_local_to_global::<3, 18>(&geom.frame, &kg_loc)
}

/// Computes the 24×24 global geometric stiffness for a `Quad4` shell element.
fn quad4_shell_geom_stiffness(
    geom: &Quad4ShellGeometry,
    mat: &ShellConstitutive,
    u_glob: &[f64; 24],
    thermal: Option<&ShellElemThermal<4>>,
    n_init: [f64; 3],
) -> [[f64; 24]; 24] {
    let mut u_loc = transform_vec_global_to_local::<4, 24>(&geom.frame, u_glob);
    let mut dz = [0.0; 4];
    for a in 0..4 {
        dz[a] = mat.z_offset - geom.local_z[a];
    }
    apply_rigid_link_disp::<4, 24>(&mut u_loc, &dz);

    let qm6_eps = quad4_qm6_gauss_strain_additions(geom, mat, &u_loc, thermal);
    let assumed = mitc4_plus_membrane(geom, mat);
    let sri_gamma_xy = mat.quad4_formulation.uses_sri_shear().then(|| {
        let row = quad4_sri_shear_row(geom);
        let mut g = 0.0;
        for i in 0..24 {
            g += row[i] * u_loc[i];
        }
        g
    });
    let pt_thermal = thermal.and_then(|th| th.element_thermal());
    let mut kg_loc = [[0.0; 24]; 24];
    for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let s = quad4_shape(xi, eta);
        let (det_j, j_inv) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
        let w = det_j * QUAD4_GAUSS_WEIGHTS[gp];
        let mut dn_dx = [0.0; 4];
        let mut dn_dy = [0.0; 4];
        for a in 0..4 {
            dn_dx[a] = j_inv[0][0] * s.dn_dxi[a] + j_inv[0][1] * s.dn_deta[a];
            dn_dy[a] = j_inv[1][0] * s.dn_dxi[a] + j_inv[1][1] * s.dn_deta[a];
        }

        let mut eps_m = qm6_eps[gp];
        let mut kappa = [0.0; 3];
        for a in 0..4 {
            let dax = dn_dx[a];
            let day = dn_dy[a];
            let c = 6 * a;
            let u = u_loc[c];
            let v = u_loc[c + 1];
            let rx = u_loc[c + 3];
            let ry = u_loc[c + 4];
            eps_m[0] += dax * u;
            eps_m[1] += day * v;
            eps_m[2] += day * u + dax * v;
            kappa[0] += dax * ry;
            kappa[1] -= day * rx;
            kappa[2] += day * ry - dax * rx;
        }
        if let Some(ref rows) = assumed {
            eps_m = rows[gp].map(|row| row.iter().zip(&u_loc).map(|(b, u)| b * u).sum());
        } else if let Some(g_bar) = sri_gamma_xy {
            eps_m[2] = g_bar;
        }

        let [nxx0, nyy0, nxy0] = shell_membrane_resultant(mat, eps_m, kappa, pt_thermal);
        let [nxx, nyy, nxy] = [nxx0 + n_init[0], nyy0 + n_init[1], nxy0 + n_init[2]];

        for a in 0..4 {
            let dax = dn_dx[a];
            let day = dn_dy[a];
            for b in 0..4 {
                let dbx = dn_dx[b];
                let dby = dn_dy[b];
                let g_ab = w * (dax * (nxx * dbx + nxy * dby) + day * (nxy * dbx + nyy * dby));
                for comp in 0..3 {
                    kg_loc[6 * a + comp][6 * b + comp] += g_ab;
                }
            }
        }
    }

    apply_rigid_link_stiffness::<4, 24>(&mut kg_loc, &dz);
    transform_stiffness_local_to_global::<4, 24>(&geom.frame, &kg_loc)
}

/// Computes the 48×48 global geometric stiffness for a `Quad8` shell element.
fn quad8_shell_geom_stiffness(
    geom: &Quad8ShellGeometry,
    mat: &ShellConstitutive,
    u_glob: &[f64; 48],
    thermal: Option<&ShellElemThermal<8>>,
    n_init: [f64; 3],
) -> [[f64; 48]; 48] {
    let mut u_loc = transform_vec_global_to_local::<8, 48>(&geom.frame, u_glob);
    let mut dz = [0.0; 8];
    for a in 0..8 {
        dz[a] = mat.z_offset - geom.local_z[a];
    }
    apply_rigid_link_disp::<8, 48>(&mut u_loc, &dz);

    let mitc = Mitc8::new(geom);
    let mut kg_loc = [[0.0; 48]; 48];
    for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let (det_j, j_inv) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
        let w = det_j * QUAD8_GAUSS_WEIGHTS[gp];
        let mut dn_dx = [0.0; 8];
        let mut dn_dy = [0.0; 8];
        for a in 0..8 {
            dn_dx[a] = j_inv[0][0] * s.dn_dxi[a] + j_inv[0][1] * s.dn_deta[a];
            dn_dy[a] = j_inv[1][0] * s.dn_dxi[a] + j_inv[1][1] * s.dn_deta[a];
        }

        let mut eps_m = [0.0; 3];
        let mut kappa = [0.0; 3];
        for a in 0..8 {
            let dax = dn_dx[a];
            let day = dn_dy[a];
            let c = 6 * a;
            let u = u_loc[c];
            let v = u_loc[c + 1];
            let rx = u_loc[c + 3];
            let ry = u_loc[c + 4];
            eps_m[0] += dax * u;
            eps_m[1] += day * v;
            eps_m[2] += day * u + dax * v;
            kappa[0] += dax * ry;
            kappa[1] -= day * rx;
            kappa[2] += day * ry - dax * rx;
        }

        if let Some(ref field) = mitc {
            (eps_m, kappa) = field.strains(xi, eta, &u_loc);
        }
        // Use the same element temperature as the load and recovery operators.
        let pt_thermal = thermal.and_then(|th| th.element_thermal());
        let [nxx0, nyy0, nxy0] = shell_membrane_resultant(mat, eps_m, kappa, pt_thermal);
        let [nxx, nyy, nxy] = [nxx0 + n_init[0], nyy0 + n_init[1], nxy0 + n_init[2]];

        for a in 0..8 {
            let dax = dn_dx[a];
            let day = dn_dy[a];
            for b in 0..8 {
                let dbx = dn_dx[b];
                let dby = dn_dy[b];
                let g_ab = w * (dax * (nxx * dbx + nxy * dby) + day * (nxy * dbx + nyy * dby));
                for comp in 0..3 {
                    kg_loc[6 * a + comp][6 * b + comp] += g_ab;
                }
            }
        }
    }

    apply_rigid_link_stiffness::<8, 48>(&mut kg_loc, &dz);
    transform_stiffness_local_to_global::<8, 48>(&geom.frame, &kg_loc)
}

/// Computes the 36×36 global geometric stiffness for a `Tri6` shell element.
fn tri6_shell_geom_stiffness(
    geom: &Tri6ShellGeometry,
    mat: &ShellConstitutive,
    u_glob: &[f64; 36],
    thermal: Option<&ShellElemThermal<6>>,
    n_init: [f64; 3],
) -> [[f64; 36]; 36] {
    let mut u_loc = transform_vec_global_to_local::<6, 36>(&geom.frame, u_glob);
    let mut dz = [0.0; 6];
    for a in 0..6 {
        dz[a] = mat.z_offset - geom.local_z[a];
    }
    apply_rigid_link_disp::<6, 36>(&mut u_loc, &dz);

    let mut kg_loc = [[0.0; 36]; 36];
    for (gp, &(r, s)) in TRI6_GAUSS_POINTS.iter().enumerate() {
        let sh = tri6_shape(r, s);
        let (det_j, j_inv) = jacobian_2d(&sh.dn_dr, &sh.dn_ds, &geom.local_xy);
        let w = det_j * TRI6_GAUSS_WEIGHTS[gp];
        let mut dn_dx = [0.0; 6];
        let mut dn_dy = [0.0; 6];
        for a in 0..6 {
            dn_dx[a] = j_inv[0][0] * sh.dn_dr[a] + j_inv[0][1] * sh.dn_ds[a];
            dn_dy[a] = j_inv[1][0] * sh.dn_dr[a] + j_inv[1][1] * sh.dn_ds[a];
        }
        let mut eps_m = [0.0; 3];
        let mut kappa = [0.0; 3];
        for a in 0..6 {
            let dax = dn_dx[a];
            let day = dn_dy[a];
            let c = 6 * a;
            eps_m[0] += dax * u_loc[c];
            eps_m[1] += day * u_loc[c + 1];
            eps_m[2] += day * u_loc[c] + dax * u_loc[c + 1];
            kappa[0] += dax * u_loc[c + 4];
            kappa[1] -= day * u_loc[c + 3];
            kappa[2] += day * u_loc[c + 4] - dax * u_loc[c + 3];
        }
        let pt_thermal = thermal.and_then(|th| th.element_thermal());
        let [nxx0, nyy0, nxy0] = shell_membrane_resultant(mat, eps_m, kappa, pt_thermal);
        let [nxx, nyy, nxy] = [nxx0 + n_init[0], nyy0 + n_init[1], nxy0 + n_init[2]];
        for a in 0..6 {
            let dax = dn_dx[a];
            let day = dn_dy[a];
            for b in 0..6 {
                let dbx = dn_dx[b];
                let dby = dn_dy[b];
                let g_ab = w * (dax * (nxx * dbx + nxy * dby) + day * (nxy * dbx + nyy * dby));
                for comp in 0..3 {
                    kg_loc[6 * a + comp][6 * b + comp] += g_ab;
                }
            }
        }
    }
    apply_rigid_link_stiffness::<6, 36>(&mut kg_loc, &dz);
    transform_stiffness_local_to_global::<6, 36>(&geom.frame, &kg_loc)
}

/// Accumulates 2D solid geometric stiffness `G_ab = (∇N_a)^T σ (∇N_b) * t * w * det_j`
/// into an `N x N` nodal scalar matrix.
#[inline]
fn accum_solid_2d_gp<const N: usize>(
    g_node: &mut [[f64; N]; N],
    dn_dx: &[f64; N],
    dn_dy: &[f64; N],
    sig: Stress,
    w: f64,
) {
    let sxx = sig.0[0];
    let syy = sig.0[1];
    let sxy = sig.0[3];
    for a in 0..N {
        let ax = dn_dx[a];
        let ay = dn_dy[a];
        let sax = sxx * ax + sxy * ay;
        let say = sxy * ax + syy * ay;
        for b in 0..N {
            g_node[a][b] += w * (sax * dn_dx[b] + say * dn_dy[b]);
        }
    }
}

/// Accumulates 3D solid geometric stiffness `G_ab = (∇N_a)^T σ (∇N_b) * w * det_j`
/// into an `N x N` nodal scalar matrix (Voigt order `[sxx, syy, szz, sxy, syz, sxz]`).
#[inline]
fn accum_solid_3d_gp<const N: usize>(
    g_node: &mut [[f64; N]; N],
    dn_dx: &[f64; N],
    dn_dy: &[f64; N],
    dn_dz: &[f64; N],
    sig: Stress,
    w: f64,
) {
    let sxx = sig.0[0];
    let syy = sig.0[1];
    let szz = sig.0[2];
    let sxy = sig.0[3];
    let syz = sig.0[4];
    let sxz = sig.0[5];
    for a in 0..N {
        let ax = dn_dx[a];
        let ay = dn_dy[a];
        let az = dn_dz[a];
        let sax = sxx * ax + sxy * ay + sxz * az;
        let say = sxy * ax + syy * ay + syz * az;
        let saz = sxz * ax + syz * ay + szz * az;
        for b in 0..N {
            g_node[a][b] += w * (sax * dn_dx[b] + say * dn_dy[b] + saz * dn_dz[b]);
        }
    }
}

/// Scatters `G_ab ⊗ I_D` into the global `SparseMatrixBuilder`.
fn scatter_kronecker<const N: usize, const D: usize>(
    builder: &mut SparseMatrixBuilder,
    dofs: &[usize],
    g_node: &[[f64; N]; N],
) {
    debug_assert_eq!(dofs.len(), N * D);
    for a in 0..N {
        for b in 0..N {
            let v = g_node[a][b];
            if v != 0.0 {
                for c in 0..D {
                    builder.add_entry(dofs[D * a + c], dofs[D * b + c], v);
                }
            }
        }
    }
}

fn collect_dofs<const D: usize>(
    layout: &DofLayout,
    nodes: &[NodeId],
    kinds: &[DofKind; D],
) -> KernelResult<Vec<usize>> {
    let mut out = Vec::with_capacity(nodes.len() * D);
    for &nid in nodes {
        for &dk in kinds {
            let idx = layout.node_dof(nid, dk).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Geometric stiffness missing active DOF ({nid:?}, {dk:?})"),
                )
            })?;
            out.push(idx);
        }
    }
    Ok(out)
}

fn coords_2d<const N: usize>(case: &CaseIR, nodes: &[NodeId]) -> [[f64; 2]; N] {
    let mut out = [[0.0; 2]; N];
    for a in 0..N {
        let c = case.mesh.coord(nodes[a]);
        out[a] = [c[0], c[1]];
    }
    out
}

fn coords_3d<const N: usize>(case: &CaseIR, nodes: &[NodeId]) -> [[f64; 3]; N] {
    let mut out = [[0.0; 3]; N];
    for a in 0..N {
        out[a] = case.mesh.coord(nodes[a]);
    }
    out
}

fn gather<const N: usize>(u: &[f64], dofs: &[usize; N]) -> [f64; N] {
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = u[dofs[i]];
    }
    out
}

fn resolve_elem_shell_thermal<const N: usize>(
    case: &CaseIR,
    nodes: &[NodeId],
    elem_id: fem_ir::ElemId,
    temp_load_set_id: Option<u32>,
    temp_init_set_id: Option<u32>,
) -> Option<ShellElemThermal<N>> {
    let tls = temp_load_set_id.and_then(|id| case.thermal_load_sets.get(&id))?;
    let init_set = temp_init_set_id.and_then(|id| case.thermal_load_sets.get(&id));
    let tempp1 = tls.shell_temp_gradients.get(&elem_id).copied();
    let t_nodes = if tempp1.is_some() {
        None
    } else {
        let mut arr = [0.0; N];
        let mut any = false;
        for a in 0..N {
            if let Some(t) = tls.node_temp(nodes[a]) {
                arr[a] = t;
                any = true;
            }
        }
        if any { Some(arr) } else { None }
    };
    if tempp1.is_none() && t_nodes.is_none() {
        return None;
    }
    let t_init_nodes = init_set.and_then(|is| {
        let mut arr = [0.0; N];
        let mut any = false;
        for a in 0..N {
            if let Some(t) = is.node_temp(nodes[a]) {
                arr[a] = t;
                any = true;
            }
        }
        if any { Some(arr) } else { None }
    });
    Some(ShellElemThermal {
        t_nodes,
        t_init_nodes,
        tempp1,
    })
}

fn resolve_line2_dt(
    case: &CaseIR,
    nodes: &[NodeId],
    mat_tref: f64,
    temp_load_set_id: Option<u32>,
    temp_init_set_id: Option<u32>,
) -> f64 {
    let Some(tls) = temp_load_set_id.and_then(|id| case.thermal_load_sets.get(&id)) else {
        return 0.0;
    };
    let init_set = temp_init_set_id.and_then(|id| case.thermal_load_sets.get(&id));
    let mut sum = 0.0;
    let mut count = 0usize;
    for &nid in nodes {
        if let Some(t) = tls.node_temp(nid) {
            let tref = init_set.and_then(|is| is.node_temp(nid)).unwrap_or(mat_tref);
            sum += t - tref;
            count += 1;
        }
    }
    if count > 0 {
        sum / (count as f64)
    } else {
        0.0
    }
}

/// Assembles the global physical-space symmetric geometric stiffness matrix `K_g(u_static)`
/// for `SOL 105` Linear Buckling, accounting for optional thermal preload sets.
pub fn assemble_geometric_stiffness_matrix(
    assembler: &FemAssembler,
    case: &CaseIR,
    layout: &DofLayout,
    u_static: &[f64],
    temp_load_set_id: Option<u32>,
    temp_init_set_id: Option<u32>,
    storage: MatrixStorage,
) -> KernelResult<CscMatrix> {
    case.validate()?;
    let n_dofs = layout.num_dofs();
    if u_static.len() != n_dofs {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!(
                "u_static length {} != DofLayout num_dofs {}",
                u_static.len(),
                n_dofs
            ),
        ));
    }
    if u_static.iter().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite entry in u_static passed to assemble_geometric_stiffness",
        ));
    }

    // Recover exact Gauss-point Cauchy stresses for all solid blocks in one consistent pass
    // (automatically handling isotropic/anisotropic/CORDM materials, thermal strain subtraction,
    // and Hex8 B-bar/EAS/Bubble internal modes!).
    let has_solids = case.mesh.blocks.iter().any(|b| {
        matches!(
            case.properties.get(&b.property_id).map(|p| &p.section),
            Some(
                SectionSpec::Solid2DPlaneStress { .. }
                    | SectionSpec::Solid2DPlaneStrain
                    | SectionSpec::Solid2DPlaneStrainThick { .. }
                    | SectionSpec::Solid3D
            )
        )
    });
    let recovered_blocks = if has_solids {
        Some(assembler.compute_block_gauss_recovery_with_thermal(
            case,
            layout,
            u_static,
            temp_load_set_id,
            temp_init_set_id,
        )?)
    } else {
        None
    };

    let init_stresses_map = if case.has_initial_stresses() {
        Some(case.initial_stresses())
    } else {
        None
    };

    let mut builder = SparseMatrixBuilder::new(n_dofs, n_dofs, storage);

    for (block_index, block) in case.mesh.blocks.iter().enumerate() {
        let prop = case.properties.get(&block.property_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing PropertySpec for {:?}", block.property_id),
            )
        })?;
        let num_elems = block.num_elems();

        match (&block.cell_type, &prop.section) {
            // ----------------------------------------------------------------
            // 1D Rods (CROD / CONROD)
            // ----------------------------------------------------------------
            (
                CellType::Line2,
                SectionSpec::Rod {
                    area,
                    torsional_constant,
                    stress_coeff_c,
                    nsm,
                },
            ) => {
                let mat = assembler.resolve_1d_material_pub(case, prop.material_id)?;
                let mat_spec = case.materials.get(&prop.material_id);
                let alpha = mat_spec.map(|m| m.thermal_expansion_axial()).unwrap_or(0.0);
                let tref = mat_spec.map(|m| m.tref()).unwrap_or(0.0);
                let props = RodProperties {
                    area: *area,
                    j: *torsional_constant,
                    stress_coeff_c: *stress_coeff_c,
                    nsm: *nsm,
                };
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let c = coords_3d::<2>(case, nodes);
                    let geom = rod_geometry(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let dt = resolve_line2_dt(case, nodes, tref, temp_load_set_id, temp_init_set_id);
                    let sig0_axial = init_stresses_map
                        .as_ref()
                        .and_then(|m| m.get(&block.elem_ids[e]))
                        .map(|s| s.0[0])
                        .unwrap_or(0.0);
                    let eps_pre_eff =
                        alpha * dt - if mat.e > 0.0 { sig0_axial / mat.e } else { 0.0 };
                    if *torsional_constant > 0.0 {
                        let dofs_vec = collect_dofs(layout, nodes, &ALL_6_DOFS)?;
                        let dofs: [usize; 12] = dofs_vec.try_into().expect("12 DOFs");
                        let u_e = gather(u_static, &dofs);
                        let kg = rod_geom_stiffness_12x12(&geom, mat, props, &u_e, 1.0, eps_pre_eff);
                        builder.add_element_matrix(&dofs, &kg);
                    } else {
                        let dofs_vec = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                        let dofs: [usize; 6] = dofs_vec.try_into().expect("6 DOFs");
                        let u_e = gather(u_static, &dofs);
                        let kg = rod_geom_stiffness_6x6(&geom, mat, props, &u_e, 1.0, eps_pre_eff);
                        builder.add_element_matrix(&dofs, &kg);
                    }
                }
            }

            // ----------------------------------------------------------------
            // 1D Beams (CBAR / CBEAM)
            // ----------------------------------------------------------------
            (
                CellType::Line2,
                SectionSpec::Beam {
                    area,
                    iy,
                    iz,
                    j,
                    i12,
                    k1,
                    k2,
                    nsm,
                    neutral_axis_offset_a,
                    neutral_axis_offset_b,
                },
            ) => {
                let mat = assembler.resolve_1d_material_pub(case, prop.material_id)?;
                let mat_spec = case.materials.get(&prop.material_id);
                let alpha = mat_spec.map(|m| m.thermal_expansion_axial()).unwrap_or(0.0);
                let tref = mat_spec.map(|m| m.tref()).unwrap_or(0.0);
                let props = BeamProperties {
                    area: *area,
                    i1: *iy,
                    i2: *iz,
                    j: *j,
                    i12: *i12,
                    k1: *k1,
                    k2: *k2,
                    nsm: *nsm,
                    neutral_axis_offset_a: *neutral_axis_offset_a,
                    neutral_axis_offset_b: *neutral_axis_offset_b,
                };
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs_vec = collect_dofs(layout, nodes, &ALL_6_DOFS)?;
                    let dofs: [usize; 12] = dofs_vec.try_into().expect("12 DOFs");
                    let c = coords_3d::<2>(case, nodes);
                    let aux = block.line2_aux_of(e).copied().unwrap_or_default();
                    let geom = beam_geometry(
                        &c,
                        aux.v_orient,
                        aux.wa,
                        aux.wb,
                        aux.pa,
                        aux.pb,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let dt = resolve_line2_dt(case, nodes, tref, temp_load_set_id, temp_init_set_id);
                    let sig0_axial = init_stresses_map
                        .as_ref()
                        .and_then(|m| m.get(&block.elem_ids[e]))
                        .map(|s| s.0[0])
                        .unwrap_or(0.0);
                    let eps_pre_eff =
                        alpha * dt - if mat.e > 0.0 { sig0_axial / mat.e } else { 0.0 };
                    let u_e = gather(u_static, &dofs);
                    let kg = beam_global_geom_stiffness(&geom, mat, props, &u_e, 1.0, eps_pre_eff);
                    builder.add_element_matrix(&dofs, &kg);
                }
            }

            // ----------------------------------------------------------------
            // 3D Shells (Tri3, Quad4, Quad8 — PSHELL & PCOMP)
            // ----------------------------------------------------------------
            (
                CellType::Tri3,
                SectionSpec::Shell { .. } | SectionSpec::CompositeShell { .. },
            ) => {
                let (base_mat, _) = assembler.resolve_shell_constitutive_pub(case, block.property_id)?;
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs_vec = collect_dofs(layout, nodes, &ALL_6_DOFS)?;
                    let dofs: [usize; 18] = dofs_vec.try_into().expect("18 DOFs");
                    let c = coords_3d::<3>(case, nodes);
                    let geom = tri3_shell_geometry(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let edge01 = [
                        geom.local_xy[1][0] - geom.local_xy[0][0],
                        geom.local_xy[1][1] - geom.local_xy[0][1],
                    ];
                    let orient = block.shell_orient_of(e);
                    let th_rad =
                        shell_element_theta_rad(&geom.frame, edge01, orient, &case.mesh.frames)?;
                    let elem_mat = base_mat.rotated(th_rad);
                    let u_e = gather(u_static, &dofs);
                    let th = resolve_elem_shell_thermal::<3>(
                        case,
                        nodes,
                        block.elem_ids[e],
                        temp_load_set_id,
                        temp_init_set_id,
                    );
                    let n_init = shell_initial_membrane_resultant(
                        &geom.frame,
                        elem_mat.thickness,
                        init_stresses_map
                            .as_ref()
                            .and_then(|m| m.get(&block.elem_ids[e])),
                    );
                    let kg = tri3_shell_geom_stiffness(&geom, &elem_mat, &u_e, th.as_ref(), n_init);
                    builder.add_element_matrix(&dofs, &kg);
                }
            }
            (
                CellType::Tri6,
                SectionSpec::Shell { .. } | SectionSpec::CompositeShell { .. },
            ) => {
                let (base_mat, _) = assembler.resolve_shell_constitutive_pub(case, block.property_id)?;
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs_vec = collect_dofs(layout, nodes, &ALL_6_DOFS)?;
                    let dofs: [usize; 36] = dofs_vec.try_into().expect("36 DOFs");
                    let c = coords_3d::<6>(case, nodes);
                    let geom = tri6_shell_geometry(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let edge01 = [
                        geom.local_xy[1][0] - geom.local_xy[0][0],
                        geom.local_xy[1][1] - geom.local_xy[0][1],
                    ];
                    let orient = block.shell_orient_of(e);
                    let th_rad =
                        shell_element_theta_rad(&geom.frame, edge01, orient, &case.mesh.frames)?;
                    let elem_mat = base_mat.rotated(th_rad);
                    let u_e = gather(u_static, &dofs);
                    let th = resolve_elem_shell_thermal::<6>(
                        case,
                        nodes,
                        block.elem_ids[e],
                        temp_load_set_id,
                        temp_init_set_id,
                    );
                    let n_init = shell_initial_membrane_resultant(
                        &geom.frame,
                        elem_mat.thickness,
                        init_stresses_map
                            .as_ref()
                            .and_then(|m| m.get(&block.elem_ids[e])),
                    );
                    let kg = tri6_shell_geom_stiffness(&geom, &elem_mat, &u_e, th.as_ref(), n_init);
                    builder.add_element_matrix(&dofs, &kg);
                }
            }
            (
                CellType::Quad4,
                SectionSpec::Shell { .. } | SectionSpec::CompositeShell { .. },
            ) => {
                let (mut base_mat, _) = assembler.resolve_shell_constitutive_pub(case, block.property_id)?;
                base_mat.quad4_formulation = block.quad4_formulation;
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs_vec = collect_dofs(layout, nodes, &ALL_6_DOFS)?;
                    let dofs: [usize; 24] = dofs_vec.try_into().expect("24 DOFs");
                    let c = coords_3d::<4>(case, nodes);
                    let geom = quad4_shell_geometry(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let edge01 = [
                        geom.local_xy[1][0] - geom.local_xy[0][0],
                        geom.local_xy[1][1] - geom.local_xy[0][1],
                    ];
                    let orient = block.shell_orient_of(e);
                    let th_rad =
                        shell_element_theta_rad(&geom.frame, edge01, orient, &case.mesh.frames)?;
                    let elem_mat = base_mat.rotated(th_rad);
                    let u_e = gather(u_static, &dofs);
                    let th = resolve_elem_shell_thermal::<4>(
                        case,
                        nodes,
                        block.elem_ids[e],
                        temp_load_set_id,
                        temp_init_set_id,
                    );
                    let n_init = shell_initial_membrane_resultant(
                        &geom.frame,
                        elem_mat.thickness,
                        init_stresses_map
                            .as_ref()
                            .and_then(|m| m.get(&block.elem_ids[e])),
                    );
                    let kg = quad4_shell_geom_stiffness(&geom, &elem_mat, &u_e, th.as_ref(), n_init);
                    builder.add_element_matrix(&dofs, &kg);
                }
            }
            (
                CellType::Quad8,
                SectionSpec::Shell { .. } | SectionSpec::CompositeShell { .. },
            ) => {
                let (base_mat, _) = assembler.resolve_shell_constitutive_pub(case, block.property_id)?;
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs_vec = collect_dofs(layout, nodes, &ALL_6_DOFS)?;
                    let dofs: [usize; 48] = dofs_vec.try_into().expect("48 DOFs");
                    let c = coords_3d::<8>(case, nodes);
                    let geom = quad8_shell_geometry(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?.with_formulation(block.quad8_formulation)?;
                    let edge01 = [
                        geom.local_xy[1][0] - geom.local_xy[0][0],
                        geom.local_xy[1][1] - geom.local_xy[0][1],
                    ];
                    let orient = block.shell_orient_of(e);
                    let th_rad =
                        shell_element_theta_rad(&geom.frame, edge01, orient, &case.mesh.frames)?;
                    let elem_mat = base_mat.rotated(th_rad);
                    let u_e = gather(u_static, &dofs);
                    let th = resolve_elem_shell_thermal::<8>(
                        case,
                        nodes,
                        block.elem_ids[e],
                        temp_load_set_id,
                        temp_init_set_id,
                    );
                    let n_init = shell_initial_membrane_resultant(
                        &geom.frame,
                        elem_mat.thickness,
                        init_stresses_map
                            .as_ref()
                            .and_then(|m| m.get(&block.elem_ids[e])),
                    );
                    let kg = quad8_shell_geom_stiffness(&geom, &elem_mat, &u_e, th.as_ref(), n_init);
                    builder.add_element_matrix(&dofs, &kg);
                }
            }

            // ----------------------------------------------------------------
            // 2D Solids (Tri3, Quad4, Quad8)
            // ----------------------------------------------------------------
            (
                CellType::Tri3,
                SectionSpec::Solid2DPlaneStress { .. }
                | SectionSpec::Solid2DPlaneStrain
                | SectionSpec::Solid2DPlaneStrainThick { .. },
            ) => {
                let rec = &recovered_blocks.as_ref().expect("solids recovered")[block_index];
                let t = prop.section.solid2d_thickness().unwrap_or(1.0);
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &[DofKind::Tx, DofKind::Ty])?;
                    let c = coords_2d::<3>(case, nodes);
                    let g = tri3_gauss_point(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let (_, stresses) = rec.element_slice(e);
                    let mut g_node = [[0.0; 3]; 3];
                    accum_solid_2d_gp(
                        &mut g_node,
                        &g.dn_dx,
                        &g.dn_dy,
                        stresses[0],
                        t * g.det_j * TRI3_GAUSS_WEIGHT,
                    );
                    scatter_kronecker::<3, 2>(&mut builder, &dofs, &g_node);
                }
            }
            (
                CellType::Tri6,
                SectionSpec::Solid2DPlaneStress { .. }
                | SectionSpec::Solid2DPlaneStrain
                | SectionSpec::Solid2DPlaneStrainThick { .. },
            ) => {
                let rec = &recovered_blocks.as_ref().expect("solids recovered")[block_index];
                let t = prop.section.solid2d_thickness().unwrap_or(1.0);
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &[DofKind::Tx, DofKind::Ty])?;
                    let c = coords_2d::<6>(case, nodes);
                    let gps = tri6_gauss_points(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let (_, stresses) = rec.element_slice(e);
                    let mut g_node = [[0.0; 6]; 6];
                    for (gp, g) in gps.iter().enumerate() {
                        accum_solid_2d_gp(
                            &mut g_node,
                            &g.dn_dx,
                            &g.dn_dy,
                            stresses[gp],
                            t * g.det_j * TRI6_GAUSS_WEIGHTS[gp],
                        );
                    }
                    scatter_kronecker::<6, 2>(&mut builder, &dofs, &g_node);
                }
            }
            (
                CellType::Quad4,
                SectionSpec::Solid2DPlaneStress { .. }
                | SectionSpec::Solid2DPlaneStrain
                | SectionSpec::Solid2DPlaneStrainThick { .. },
            ) => {
                let rec = &recovered_blocks.as_ref().expect("solids recovered")[block_index];
                let t = prop.section.solid2d_thickness().unwrap_or(1.0);
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &[DofKind::Tx, DofKind::Ty])?;
                    let c = coords_2d::<4>(case, nodes);
                    let gps = quad4_gauss_points(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let (_, stresses) = rec.element_slice(e);
                    let mut g_node = [[0.0; 4]; 4];
                    for (gp, g) in gps.iter().enumerate() {
                        accum_solid_2d_gp(
                            &mut g_node,
                            &g.dn_dx,
                            &g.dn_dy,
                            stresses[gp],
                            t * g.det_j * QUAD4_GAUSS_WEIGHTS[gp],
                        );
                    }
                    scatter_kronecker::<4, 2>(&mut builder, &dofs, &g_node);
                }
            }
            (
                CellType::Quad8,
                SectionSpec::Solid2DPlaneStress { .. }
                | SectionSpec::Solid2DPlaneStrain
                | SectionSpec::Solid2DPlaneStrainThick { .. },
            ) => {
                let rec = &recovered_blocks.as_ref().expect("solids recovered")[block_index];
                let t = prop.section.solid2d_thickness().unwrap_or(1.0);
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &[DofKind::Tx, DofKind::Ty])?;
                    let c = coords_2d::<8>(case, nodes);
                    let gps = quad8_gauss_points(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let (_, stresses) = rec.element_slice(e);
                    let mut g_node = [[0.0; 8]; 8];
                    for (gp, g) in gps.iter().enumerate() {
                        accum_solid_2d_gp(
                            &mut g_node,
                            &g.dn_dx,
                            &g.dn_dy,
                            stresses[gp],
                            t * g.det_j * QUAD8_GAUSS_WEIGHTS[gp],
                        );
                    }
                    scatter_kronecker::<8, 2>(&mut builder, &dofs, &g_node);
                }
            }

            // ----------------------------------------------------------------
            // 3D Solids (Tet4, Tet10, Hex8, Hex20, Wedge6, Wedge15, Pyramid5)
            // ----------------------------------------------------------------
            (CellType::Tet4, SectionSpec::Solid3D) => {
                let rec = &recovered_blocks.as_ref().expect("solids recovered")[block_index];
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                    let c = coords_3d::<4>(case, nodes);
                    let g = tet4_gauss_point(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let (_, stresses) = rec.element_slice(e);
                    let mut g_node = [[0.0; 4]; 4];
                    accum_solid_3d_gp(
                        &mut g_node,
                        &g.dn_dx,
                        &g.dn_dy,
                        &g.dn_dz,
                        stresses[0],
                        g.det_j * TET4_GAUSS_WEIGHT,
                    );
                    scatter_kronecker::<4, 3>(&mut builder, &dofs, &g_node);
                }
            }
            (CellType::Tet10, SectionSpec::Solid3D) => {
                let rec = &recovered_blocks.as_ref().expect("solids recovered")[block_index];
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                    let c = coords_3d::<10>(case, nodes);
                    let gps = tet10_gauss_points(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let (_, stresses) = rec.element_slice(e);
                    let mut g_node = [[0.0; 10]; 10];
                    for (gp, g) in gps.iter().enumerate() {
                        accum_solid_3d_gp(
                            &mut g_node,
                            &g.dn_dx,
                            &g.dn_dy,
                            &g.dn_dz,
                            stresses[gp],
                            g.det_j * TET10_GAUSS_WEIGHTS[gp],
                        );
                    }
                    scatter_kronecker::<10, 3>(&mut builder, &dofs, &g_node);
                }
            }
            (CellType::Hex8, SectionSpec::Solid3D) => {
                let rec = &recovered_blocks.as_ref().expect("solids recovered")[block_index];
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                    let c = coords_3d::<8>(case, nodes);
                    let gps = hex8_gauss_points(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let (_, stresses) = rec.element_slice(e);
                    let mut g_node = [[0.0; 8]; 8];
                    for (gp, g) in gps.iter().enumerate() {
                        accum_solid_3d_gp(
                            &mut g_node,
                            &g.dn_dx,
                            &g.dn_dy,
                            &g.dn_dz,
                            stresses[gp],
                            g.det_j * HEX8_GAUSS_WEIGHTS[gp],
                        );
                    }
                    scatter_kronecker::<8, 3>(&mut builder, &dofs, &g_node);
                }
            }
            (CellType::Hex20, SectionSpec::Solid3D) => {
                let rec = &recovered_blocks.as_ref().expect("solids recovered")[block_index];
                let (_, weights) = hex20_gauss_rule();
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                    let c = coords_3d::<20>(case, nodes);
                    let gps = hex20_gauss_points(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let (_, stresses) = rec.element_slice(e);
                    let mut g_node = [[0.0; 20]; 20];
                    for (gp, g) in gps.iter().enumerate() {
                        accum_solid_3d_gp(
                            &mut g_node,
                            &g.dn_dx,
                            &g.dn_dy,
                            &g.dn_dz,
                            stresses[gp],
                            g.det_j * weights[gp],
                        );
                    }
                    scatter_kronecker::<20, 3>(&mut builder, &dofs, &g_node);
                }
            }
            (CellType::Wedge6, SectionSpec::Solid3D) => {
                let rec = &recovered_blocks.as_ref().expect("solids recovered")[block_index];
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                    let c = coords_3d::<6>(case, nodes);
                    let gps = wedge6_gauss_points(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let (_, stresses) = rec.element_slice(e);
                    let mut g_node = [[0.0; 6]; 6];
                    for (gp, g) in gps.iter().enumerate() {
                        accum_solid_3d_gp(
                            &mut g_node,
                            &g.dn_dx,
                            &g.dn_dy,
                            &g.dn_dz,
                            stresses[gp],
                            g.det_j * WEDGE6_GAUSS_WEIGHTS[gp],
                        );
                    }
                    scatter_kronecker::<6, 3>(&mut builder, &dofs, &g_node);
                }
            }
            (CellType::Wedge15, SectionSpec::Solid3D) => {
                let rec = &recovered_blocks.as_ref().expect("solids recovered")[block_index];
                let rule = wedge15_gauss_rule();
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                    let c = coords_3d::<15>(case, nodes);
                    let gps = wedge15_gauss_points(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let (_, stresses) = rec.element_slice(e);
                    let mut g_node = [[0.0; 15]; 15];
                    for (gp, g) in gps.iter().enumerate() {
                        accum_solid_3d_gp(
                            &mut g_node,
                            &g.dn_dx,
                            &g.dn_dy,
                            &g.dn_dz,
                            stresses[gp],
                            g.det_j * rule[gp].1,
                        );
                    }
                    scatter_kronecker::<15, 3>(&mut builder, &dofs, &g_node);
                }
            }
            (CellType::Pyramid5, SectionSpec::Solid3D) => {
                let rec = &recovered_blocks.as_ref().expect("solids recovered")[block_index];
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                    let c = coords_3d::<5>(case, nodes);
                    let gps = pyramid5_gauss_points(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let (_, stresses) = rec.element_slice(e);
                    let mut g_node = [[0.0; 5]; 5];
                    for (gp, g) in gps.iter().enumerate() {
                        accum_solid_3d_gp(
                            &mut g_node,
                            &g.dn_dx,
                            &g.dn_dy,
                            &g.dn_dz,
                            stresses[gp],
                            g.det_j * PYRAMID5_GAUSS_WEIGHTS[gp],
                        );
                    }
                    scatter_kronecker::<5, 3>(&mut builder, &dofs, &g_node);
                }
            }
            (ct, sec) => {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Unsupported (CellType={ct:?}, SectionSpec={sec:?}) combination in geometric stiffness assembly"),
                ));
            }
        }
    }

    builder.freeze()
}
