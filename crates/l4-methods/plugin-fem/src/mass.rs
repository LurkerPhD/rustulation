//! Global & element mass matrix assembly (`SOL 103` normal modes / dynamics):
//! - Lumped mass (`COUPMASS <= 0`, default): strictly positive HRZ diagonal scaling
//!   (`m_a = M_total * M_aa / Σ M_bb`) for all linear & quadratic 2D/3D solids and shells,
//!   exact half-length translational lumping with rigid end-offsets for 1D rods/beams.
//! - Consistent (coupled) mass (`COUPMASS > 0`): exact Gauss-integrated `∫ ρ N^T N dV`
//!   for all 2D/3D solids (including exact analytical `Tri3`/`Tet4`, 14-point degree-5
//!   positive-weight `Tet10`, and 3×3×3 Duffy `Pyramid5`), shells with rotational inertia
//!   `I_ρ` and rigid-link warping/`ZOFFS`, and 12×12 Euler-Bernoulli consistent beam mass.
//! - Discrete masses: exact 6×6 rigid-body `CONM2` with offset & inertia tensor,
//!   local-`CD`-projected `CMASS1-4`, and `PBUSH` lumped mass — all scaled by `CaseIR.wtmass`
//!   without any absolute threshold filtering (unit-independent down to micro/nano scale!).

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::telemetry::KernelResult;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use fem_ir::{
    CaseIR, CellType, DofKind, DofLayout, ElemId, NodeId, PointMassElement, PropertySpec,
    ScalarMassElement, SectionSpec,
};

use crate::assembly::SparseMatrixBuilder;
use crate::beam::{
    beam_effective_transform_matrix, beam_geometry, beam_local_stiffness,
    beam_pin_condensation_operator, rod_geometry, BeamGeometry, BeamMaterial, BeamProperties,
    RodGeometry, RodProperties,
};
use crate::discrete::spring_end_projection;
use crate::hex20::{hex20_gauss_points, hex20_gauss_rule};
use crate::hex8::{hex8_gauss_points, HEX8_GAUSS_WEIGHTS};
use crate::pyramid5::pyramid5_geometry_at;
use crate::quad4::{quad4_gauss_points, quad4_shape, QUAD4_GAUSS_POINTS, QUAD4_GAUSS_WEIGHTS};
use crate::quad8::{
    quad8_gauss_points, quad8_shape, GAUSS_1D_3PT_NODES, GAUSS_1D_3PT_WEIGHTS, QUAD8_GAUSS_POINTS,
    QUAD8_GAUSS_WEIGHTS,
};
use crate::shell::{
    apply_rigid_link_stiffness, jacobian_2d, quad4_shell_geometry, quad8_shell_geometry,
    transform_stiffness_local_to_global, tri3_shell_geometry, tri6_shell_geometry,
    Quad4ShellGeometry, Quad8ShellGeometry, Tri3ShellGeometry, Tri6ShellGeometry,
};
use crate::tet10::tet10_geometry_at;
use crate::tet4::tet4_gauss_point;
use crate::tri3::tri3_gauss_point;
use crate::tri6::{
    tri6_gauss_points, tri6_shape, TRI6_GAUSS_6PT_POINTS, TRI6_GAUSS_6PT_WEIGHTS,
    TRI6_GAUSS_WEIGHTS,
};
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

/// 14-point degree-5 strictly positive-weight Keast/Shunn-Ham quadrature on the reference
/// tetrahedron (exact for all degree <= 5 polynomials, including `Tet10` `N_a N_b` degree 4).
/// Weights sum to `1/6` (reference tetrahedron volume, matching `tet10_geometry_at`).
fn tet10_mass_quadrature() -> [([f64; 3], f64); 14] {
    const B1: f64 = 0.092_735_250_310_891_23;
    const A1: f64 = 1.0 - 3.0 * B1;
    const W1: f64 = 0.073_493_043_116_361_94 / 6.0;

    const B2: f64 = 0.310_885_919_263_300_61;
    const A2: f64 = 1.0 - 3.0 * B2;
    const W2: f64 = 0.112_687_925_718_015_85 / 6.0;

    const C: f64 = 0.045_503_704_125_649_65;
    const D: f64 = 0.5 - C;
    const W3: f64 = 0.042_546_020_777_081_47 / 6.0;

    [
        ([A1, B1, B1], W1),
        ([B1, A1, B1], W1),
        ([B1, B1, A1], W1),
        ([B1, B1, B1], W1),
        ([A2, B2, B2], W2),
        ([B2, A2, B2], W2),
        ([B2, B2, A2], W2),
        ([B2, B2, B2], W2),
        ([C, C, D], W3),
        ([C, D, C], W3),
        ([D, C, C], W3),
        ([C, D, D], W3),
        ([D, C, D], W3),
        ([D, D, C], W3),
    ]
}

/// Computes HRZ strictly positive lumped nodal masses `m_a = M_tot * d_a / Σ d_b` from
/// total element mass `m_total` and positive consistent diagonal entries `diag_consistent`.
#[inline]
fn hrz_lump<const N: usize>(m_total: f64, diag_consistent: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    if m_total == 0.0 {
        return out;
    }
    let sum_diag: f64 = diag_consistent.iter().sum();
    if sum_diag > 0.0 {
        let scale = m_total / sum_diag;
        for a in 0..N {
            out[a] = diag_consistent[a] * scale;
        }
    } else {
        let uniform = m_total / (N as f64);
        out = [uniform; N];
    }
    out
}

/// Scatters a scalar `N x N` nodal mass matrix `m_node` identically onto `D` translational
/// components per node (`Tx, Ty` for `D=2`; `Tx, Ty, Tz` for `D=3`).
fn scatter_iso_mass<const N: usize, const D: usize>(
    builder: &mut SparseMatrixBuilder,
    dofs: &[usize],
    m_node: &[[f64; N]; N],
    coupled: bool,
) {
    debug_assert_eq!(dofs.len(), N * D);
    if coupled {
        for a in 0..N {
            for b in 0..N {
                let v = m_node[a][b];
                if v != 0.0 {
                    for c in 0..D {
                        builder.add_entry(dofs[D * a + c], dofs[D * b + c], v);
                    }
                }
            }
        }
    } else {
        for a in 0..N {
            let v = m_node[a][a];
            if v != 0.0 {
                for c in 0..D {
                    builder.add_entry(dofs[D * a + c], dofs[D * a + c], v);
                }
            }
        }
    }
}

/// Scatters diagonal lumped masses `m_diag[a]` onto `D` translational components per node.
fn scatter_lumped_trans<const N: usize, const D: usize>(
    builder: &mut SparseMatrixBuilder,
    dofs: &[usize],
    m_diag: &[f64; N],
) {
    debug_assert_eq!(dofs.len(), N * D);
    for a in 0..N {
        let v = m_diag[a];
        if v != 0.0 {
            for c in 0..D {
                builder.add_entry(dofs[D * a + c], dofs[D * a + c], v);
            }
        }
    }
}

/// Computes the exact 6×6 rigid-body mass matrix of a `CONM2` point mass in global Cartesian
/// coordinates `[Tx, Ty, Tz, Rx, Ry, Rz]`, scaled by `wtmass`:
///
/// ```text
/// M = wtmass * [  m I_3,              -m [r]_x                       ]
///              [  m [r]_x,   J_cg + m (||r||^2 I_3 - r r^T)          ]
/// ```
/// where `r = pm.offset_global` is `x_cg - x_node` and `[r]_x v = r × v`.
pub fn conm2_mass_6x6(pm: &PointMassElement, wtmass: f64) -> [[f64; 6]; 6] {
    let m = wtmass * pm.mass;
    let [rx, ry, rz] = pm.offset_global;
    let r2 = rx * rx + ry * ry + rz * rz;
    let j = pm.inertia_cg_global;

    // Skew matrix [r]_x = [[0, -rz, ry], [rz, 0, -rx], [-ry, rx, 0]]
    // Upper-right block: -m [r]_x = m * [[0, rz, -ry], [-rz, 0, rx], [ry, -rx, 0]]
    let mut mat = [[0.0; 6]; 6];
    mat[0][0] = m;
    mat[1][1] = m;
    mat[2][2] = m;

    // Upper-right -m [r]_x and symmetric lower-left +m [r]_x
    mat[0][4] = m * rz;
    mat[0][5] = -m * ry;
    mat[1][3] = -m * rz;
    mat[1][5] = m * rx;
    mat[2][3] = m * ry;
    mat[2][4] = -m * rx;

    mat[4][0] = m * rz;
    mat[5][0] = -m * ry;
    mat[3][1] = -m * rz;
    mat[5][1] = m * rx;
    mat[3][2] = m * ry;
    mat[4][2] = -m * rx;

    // Lower-right block: wtmass * J_cg + m * (||r||^2 I - r r^T)
    let r = [rx, ry, rz];
    for a in 0..3 {
        for b in 0..3 {
            let delta = if a == b { r2 } else { 0.0 };
            mat[3 + a][3 + b] = wtmass * j[a][b] + m * (delta - r[a] * r[b]);
        }
    }
    // Enforce exact floating-point symmetry
    for a in 0..6 {
        for b in (a + 1)..6 {
            let avg = 0.5 * (mat[a][b] + mat[b][a]);
            mat[a][b] = avg;
            mat[b][a] = avg;
        }
    }
    mat
}

/// Computes the 6×6 global mass matrix for a pure-axial 3D rod (`CROD`/`CONROD`).
pub fn rod_mass_6x6(
    geom: &RodGeometry,
    rho_phys: f64,
    props: RodProperties,
    wtmass: f64,
    coupled: bool,
) -> [[f64; 6]; 6] {
    let m_line = rho_phys * props.area + wtmass * props.nsm;
    let m_tot = m_line * geom.length;
    let mut mat = [[0.0; 6]; 6];
    if m_tot == 0.0 {
        return mat;
    }
    if coupled {
        let diag = m_tot / 3.0;
        let off = m_tot / 6.0;
        for c in 0..3 {
            mat[c][c] = diag;
            mat[3 + c][3 + c] = diag;
            mat[c][3 + c] = off;
            mat[3 + c][c] = off;
        }
    } else {
        let half = 0.5 * m_tot;
        for c in 0..3 {
            mat[c][c] = half;
            mat[3 + c][3 + c] = half;
        }
    }
    mat
}

/// Computes the 12×12 global mass matrix for an axial + torsional 3D rod (`CROD`/`CONROD`).
pub fn rod_mass_12x12(
    geom: &RodGeometry,
    rho_phys: f64,
    props: RodProperties,
    wtmass: f64,
    coupled: bool,
) -> [[f64; 12]; 12] {
    let m_line = rho_phys * props.area + wtmass * props.nsm;
    let m_tot = m_line * geom.length;
    let mut mat = [[0.0; 12]; 12];
    if coupled {
        let diag = m_tot / 3.0;
        let off = m_tot / 6.0;
        for c in 0..3 {
            mat[c][c] = diag;
            mat[6 + c][6 + c] = diag;
            mat[c][6 + c] = off;
            mat[6 + c][c] = off;
        }
        let j_tot = rho_phys * props.j * geom.length;
        if j_tot != 0.0 {
            let jd = j_tot / 3.0;
            let jo = j_tot / 6.0;
            let e = geom.e1;
            for i in 0..3 {
                for j in 0..3 {
                    let ee = e[i] * e[j];
                    mat[3 + i][3 + j] += jd * ee;
                    mat[9 + i][9 + j] += jd * ee;
                    mat[3 + i][9 + j] += jo * ee;
                    mat[9 + i][3 + j] += jo * ee;
                }
            }
        }
    } else {
        let half = 0.5 * m_tot;
        for c in 0..3 {
            mat[c][c] = half;
            mat[6 + c][6 + c] = half;
        }
    }
    mat
}

/// Computes the local 12×12 mass matrix of a 3D beam (`CBAR`/`CBEAM`) in local DOFs
/// `[u1_A, v2_A, v3_A, th1_A, th2_A, th3_A, u1_B, v2_B, v3_B, th1_B, th2_B, th3_B]`.
///
/// - `coupled == false`: lumped translational mass `m_L L / 2` at ends A & B (zero rotational mass).
/// - `coupled == true`: exact Euler-Bernoulli consistent mass matrix in both Plane 1 (`v2, th3`)
///   and Plane 2 (`v3, th2`, with right-hand rule sign flip `v3' = -th2`) plus axial and
///   polar torsional inertia `ρ (I1 + I2) L / 6`.
pub fn beam_local_mass(
    length: f64,
    rho_phys: f64,
    props: BeamProperties,
    wtmass: f64,
    coupled: bool,
) -> [[f64; 12]; 12] {
    let m_line = rho_phys * props.area + wtmass * props.nsm;
    let m_tot = m_line * length;
    let mut m = [[0.0; 12]; 12];
    if !coupled {
        let half = 0.5 * m_tot;
        m[0][0] = half;
        m[1][1] = half;
        m[2][2] = half;
        m[6][6] = half;
        m[7][7] = half;
        m[8][8] = half;
        return m;
    }

    // Axial (0, 6)
    let ma_d = m_tot / 3.0;
    let ma_o = m_tot / 6.0;
    m[0][0] = ma_d;
    m[6][6] = ma_d;
    m[0][6] = ma_o;
    m[6][0] = ma_o;

    // Torsional rotary inertia (3, 9): polar moment I_p = I1 + I2 (fallback to J if both zero)
    let i_polar = if props.i1 + props.i2 > 0.0 {
        props.i1 + props.i2
    } else {
        props.j
    };
    let mt_tot = rho_phys * i_polar * length;
    if mt_tot != 0.0 {
        m[3][3] = mt_tot / 3.0;
        m[9][9] = mt_tot / 3.0;
        m[3][9] = mt_tot / 6.0;
        m[9][3] = mt_tot / 6.0;
    }

    // Plane 1 bending: [v2_A=1, th3_A=5, v2_B=7, th3_B=11] (v2' = +th3)
    let c = m_tot / 420.0;
    let l = length;
    let l2 = l * l;
    let p1 = [1usize, 5, 7, 11];
    let h1 = [
        [156.0, 22.0 * l, 54.0, -13.0 * l],
        [22.0 * l, 4.0 * l2, 13.0 * l, -3.0 * l2],
        [54.0, 13.0 * l, 156.0, -22.0 * l],
        [-13.0 * l, -3.0 * l2, -22.0 * l, 4.0 * l2],
    ];
    for a in 0..4 {
        for b in 0..4 {
            m[p1[a]][p1[b]] += c * h1[a][b];
        }
    }

    // Plane 2 bending: [v3_A=2, th2_A=4, v3_B=8, th2_B=10] (v3' = -th2 -> sign flip on th2!)
    let p2 = [2usize, 4, 8, 10];
    let h2 = [
        [156.0, -22.0 * l, 54.0, 13.0 * l],
        [-22.0 * l, 4.0 * l2, -13.0 * l, -3.0 * l2],
        [54.0, -13.0 * l, 156.0, 22.0 * l],
        [13.0 * l, -3.0 * l2, 22.0 * l, 4.0 * l2],
    ];
    for a in 0..4 {
        for b in 0..4 {
            m[p2[a]][p2[b]] += c * h2[a][b];
        }
    }

    m
}

/// Computes the exact 12×12 global mass matrix `M_glob = T^T M_cond T` for a 3D beam element,
/// including end offsets `(wa, wb)` and optional elastic pin condensation when `coupled == true`.
pub fn beam_global_mass(
    geom: &BeamGeometry,
    mat: Option<BeamMaterial>,
    rho_phys: f64,
    props: BeamProperties,
    wtmass: f64,
    coupled: bool,
) -> [[f64; 12]; 12] {
    let m_loc = beam_local_mass(geom.length, rho_phys, props, wtmass, coupled);
    let m_eff = if coupled && ((geom.pa & 0x3F) != 0 || (geom.pb & 0x3F) != 0) {
        if let Some(bm) = mat {
            let k_loc = beam_local_stiffness(geom.length, bm, props);
            let p = beam_pin_condensation_operator(&k_loc, geom.pa, geom.pb);
            congruence_12x12(&p, &m_loc)
        } else {
            m_loc
        }
    } else {
        m_loc
    };
    let t = beam_effective_transform_matrix(geom, props);
    congruence_12x12(&t, &m_eff)
}

/// Computes symmetric `P^T * A * P` for 12×12 matrices.
#[inline]
pub(crate) fn congruence_12x12(p: &[[f64; 12]; 12], a: &[[f64; 12]; 12]) -> [[f64; 12]; 12] {
    let mut tmp = [[0.0; 12]; 12];
    for i in 0..12 {
        for j in 0..12 {
            let mut s = 0.0;
            for k in 0..12 {
                s += a[i][k] * p[k][j];
            }
            tmp[i][j] = s;
        }
    }
    let mut out = [[0.0; 12]; 12];
    for i in 0..12 {
        for j in i..12 {
            let mut s = 0.0;
            for k in 0..12 {
                s += p[k][i] * tmp[k][j];
            }
            out[i][j] = s;
            out[j][i] = s;
        }
    }
    out
}

/// Computes shell area mass density `m_A` (mass per unit area) and rotational inertia per unit
/// area `i_rot` (both scaled by `case.wtmass`), plus shell `z_offset`.
fn resolve_shell_mass_props(case: &CaseIR, prop: &PropertySpec) -> (f64, f64, f64) {
    let wt = case.wtmass;
    match &prop.section {
        SectionSpec::Shell {
            thickness,
            membrane_material_id,
            bending_material_id,
            z_offset,
            nsm,
            ..
        } => {
            let mat_id = membrane_material_id
                .or(*bending_material_id)
                .unwrap_or(prop.material_id);
            let rho = case.materials.get(&mat_id).map(|m| m.density()).unwrap_or(0.0);
            let m_a = wt * (rho * (*thickness) + *nsm);
            let i_rot = m_a * (*thickness) * (*thickness) / 12.0;
            (m_a, i_rot, *z_offset)
        }
        SectionSpec::CompositeShell {
            z0,
            plies,
            symmetric,
            nsm,
            z_offset,
            ..
        } => {
            let half_t: f64 = plies.iter().map(|p| p.thickness).sum();
            let total_t = if *symmetric { 2.0 * half_t } else { half_t };
            let z_bot = z0.unwrap_or(-0.5 * total_t);

            let mut full_plies: Vec<(f64, f64)> = Vec::with_capacity(if *symmetric {
                2 * plies.len()
            } else {
                plies.len()
            });
            for p in plies {
                let rho = case
                    .materials
                    .get(&p.material_id)
                    .map(|m| m.density())
                    .unwrap_or(0.0);
                full_plies.push((rho, p.thickness));
            }
            if *symmetric {
                for p in plies.iter().rev() {
                    let rho = case
                        .materials
                        .get(&p.material_id)
                        .map(|m| m.density())
                        .unwrap_or(0.0);
                    full_plies.push((rho, p.thickness));
                }
            }

            let mut m_plies = 0.0;
            let mut i_plies = 0.0;
            let mut z_cur = z_bot;
            for (rho, tk) in full_plies {
                let z_next = z_cur + tk;
                m_plies += rho * tk;
                i_plies += rho * (z_next.powi(3) - z_cur.powi(3)) / 3.0;
                z_cur = z_next;
            }
            let m_a = wt * (m_plies + *nsm);
            let i_rot = wt * (i_plies + (*nsm) * total_t * total_t / 12.0);
            (m_a, i_rot, *z_offset)
        }
        _ => (0.0, 0.0, 0.0),
    }
}

/// Computes the 18×18 global mass matrix for a `Tri3` shell element.
fn tri3_shell_mass(
    geom: &Tri3ShellGeometry,
    m_a: f64,
    i_rot: f64,
    z_offset: f64,
    coupled: bool,
) -> [[f64; 18]; 18] {
    let mut m_loc = [[0.0; 18]; 18];
    let m_tot = m_a * geom.area;
    if m_tot == 0.0 && i_rot == 0.0 {
        return m_loc;
    }
    if coupled {
        let c_t = m_tot / 12.0;
        let c_r = i_rot * geom.area / 12.0;
        for a in 0..3 {
            for b in 0..3 {
                let factor = if a == b { 2.0 } else { 1.0 };
                let vt = c_t * factor;
                let vr = c_r * factor;
                for c in 0..3 {
                    m_loc[6 * a + c][6 * b + c] = vt;
                }
                m_loc[6 * a + 3][6 * b + 3] = vr;
                m_loc[6 * a + 4][6 * b + 4] = vr;
            }
        }
    } else {
        let m_node = m_tot / 3.0;
        for a in 0..3 {
            for c in 0..3 {
                m_loc[6 * a + c][6 * a + c] = m_node;
            }
        }
    }
    if z_offset != 0.0 {
        apply_rigid_link_stiffness::<3, 18>(&mut m_loc, &[z_offset; 3]);
    }
    transform_stiffness_local_to_global::<3, 18>(&geom.frame, &m_loc)
}

/// Computes the 24×24 global mass matrix for a `Quad4` shell element.
fn quad4_shell_mass(
    geom: &Quad4ShellGeometry,
    m_a: f64,
    i_rot: f64,
    z_offset: f64,
    coupled: bool,
) -> [[f64; 24]; 24] {
    let mut m_loc = [[0.0; 24]; 24];
    if m_a == 0.0 && i_rot == 0.0 {
        return m_loc;
    }
    let mut n_mat = [[0.0; 4]; 4];
    let mut area_tot = 0.0;
    for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let s = quad4_shape(xi, eta);
        let (det_j, _) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
        let w = det_j * QUAD4_GAUSS_WEIGHTS[gp];
        area_tot += w;
        for a in 0..4 {
            for b in 0..4 {
                n_mat[a][b] += s.n[a] * s.n[b] * w;
            }
        }
    }
    if coupled {
        for a in 0..4 {
            for b in 0..4 {
                let vt = m_a * n_mat[a][b];
                let vr = i_rot * n_mat[a][b];
                for c in 0..3 {
                    m_loc[6 * a + c][6 * b + c] = vt;
                }
                m_loc[6 * a + 3][6 * b + 3] = vr;
                m_loc[6 * a + 4][6 * b + 4] = vr;
            }
        }
        let mut dz = [0.0; 4];
        for a in 0..4 {
            dz[a] = z_offset - geom.local_z[a];
        }
        apply_rigid_link_stiffness::<4, 24>(&mut m_loc, &dz);
        transform_stiffness_local_to_global::<4, 24>(&geom.frame, &m_loc)
    } else {
        let diag = [n_mat[0][0], n_mat[1][1], n_mat[2][2], n_mat[3][3]];
        let m_nodes = hrz_lump(m_a * area_tot, &diag);
        for a in 0..4 {
            for c in 0..3 {
                m_loc[6 * a + c][6 * a + c] = m_nodes[a];
            }
        }
        if z_offset != 0.0 {
            apply_rigid_link_stiffness::<4, 24>(&mut m_loc, &[z_offset; 4]);
            transform_stiffness_local_to_global::<4, 24>(&geom.frame, &m_loc)
        } else {
            // Diagonal isotropic translational mass is invariant under 3D rotation.
            m_loc
        }
    }
}

/// Computes the 48×48 global mass matrix for a curved `Quad8` shell element using exact curved
/// surface area integration `dA = ||g_xi × g_eta|| dξ dη`.
fn quad8_shell_mass(
    geom: &Quad8ShellGeometry,
    m_a: f64,
    i_rot: f64,
    z_offset: f64,
    coupled: bool,
) -> [[f64; 48]; 48] {
    let mut m_glob = [[0.0; 48]; 48];
    if m_a == 0.0 && i_rot == 0.0 {
        return m_glob;
    }
    let mut n_mat = [[0.0; 8]; 8];
    let mut area_tot = 0.0;
    for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let mut g_xi = [0.0; 3];
        let mut g_eta = [0.0; 3];
        for a in 0..8 {
            for k in 0..3 {
                g_xi[k] += s.dn_dxi[a] * geom.coords_3d[a][k];
                g_eta[k] += s.dn_deta[a] * geom.coords_3d[a][k];
            }
        }
        let cx = g_xi[1] * g_eta[2] - g_xi[2] * g_eta[1];
        let cy = g_xi[2] * g_eta[0] - g_xi[0] * g_eta[2];
        let cz = g_xi[0] * g_eta[1] - g_xi[1] * g_eta[0];
        let w = (cx * cx + cy * cy + cz * cz).sqrt() * QUAD8_GAUSS_WEIGHTS[gp];
        area_tot += w;
        for a in 0..8 {
            for b in 0..8 {
                n_mat[a][b] += s.n[a] * s.n[b] * w;
            }
        }
    }
    if coupled {
        for a in 0..8 {
            for b in 0..8 {
                let vt = m_a * n_mat[a][b];
                let vr = i_rot * n_mat[a][b];
                for c in 0..3 {
                    m_glob[6 * a + c][6 * b + c] = vt;
                }
                // Rotational inertia orthogonal to nodal director: I_rot (I_3 - n_a n_b^T)
                // (for planar shells reduces identically to diagonal [vr, vr, 0] in local frame).
                let na = geom.directors[a];
                let nb = geom.directors[b];
                for i in 0..3 {
                    for j in 0..3 {
                        let proj = (if i == j { 1.0 } else { 0.0 }) - na[i] * nb[j];
                        m_glob[6 * a + 3 + i][6 * b + 3 + j] = vr * proj;
                    }
                }
            }
        }
        // Symmetrize
        for i in 0..48 {
            for j in (i + 1)..48 {
                let avg = 0.5 * (m_glob[i][j] + m_glob[j][i]);
                m_glob[i][j] = avg;
                m_glob[j][i] = avg;
            }
        }
        m_glob
    } else {
        let mut diag = [0.0; 8];
        for a in 0..8 {
            diag[a] = n_mat[a][a];
        }
        let m_nodes = hrz_lump(m_a * area_tot, &diag);
        for a in 0..8 {
            for c in 0..3 {
                m_glob[6 * a + c][6 * a + c] = m_nodes[a];
            }
        }
        if z_offset != 0.0 {
            apply_rigid_link_stiffness::<8, 48>(&mut m_glob, &[z_offset; 8]);
            transform_stiffness_local_to_global::<8, 48>(&geom.frame, &m_glob)
        } else {
            m_glob
        }
    }
}

/// Computes the 36×36 global mass matrix for a curved `Tri6` shell element using exact 6-point
/// degree-4 Dunavant triangle quadrature on the curved 3D mid-surface.
fn tri6_shell_mass(
    geom: &Tri6ShellGeometry,
    m_a: f64,
    i_rot: f64,
    z_offset: f64,
    coupled: bool,
) -> [[f64; 36]; 36] {
    let mut m_glob = [[0.0; 36]; 36];
    if m_a == 0.0 && i_rot == 0.0 {
        return m_glob;
    }
    let mut n_mat = [[0.0; 6]; 6];
    let mut area_tot = 0.0;
    for (gp, &(r, s)) in TRI6_GAUSS_6PT_POINTS.iter().enumerate() {
        let sh = tri6_shape(r, s);
        let mut g_r = [0.0; 3];
        let mut g_s = [0.0; 3];
        for a in 0..6 {
            for k in 0..3 {
                g_r[k] += sh.dn_dr[a] * geom.coords_3d[a][k];
                g_s[k] += sh.dn_ds[a] * geom.coords_3d[a][k];
            }
        }
        let cx = g_r[1] * g_s[2] - g_r[2] * g_s[1];
        let cy = g_r[2] * g_s[0] - g_r[0] * g_s[2];
        let cz = g_r[0] * g_s[1] - g_r[1] * g_s[0];
        let w = (cx * cx + cy * cy + cz * cz).sqrt() * TRI6_GAUSS_6PT_WEIGHTS[gp];
        area_tot += w;
        for a in 0..6 {
            for b in 0..6 {
                n_mat[a][b] += sh.n[a] * sh.n[b] * w;
            }
        }
    }
    if coupled {
        for a in 0..6 {
            for b in 0..6 {
                let vt = m_a * n_mat[a][b];
                let vr = i_rot * n_mat[a][b];
                for c in 0..3 {
                    m_glob[6 * a + c][6 * b + c] = vt;
                }
                let na = geom.directors[a];
                let nb = geom.directors[b];
                for i in 0..3 {
                    for j in 0..3 {
                        let proj = (if i == j { 1.0 } else { 0.0 }) - na[i] * nb[j];
                        m_glob[6 * a + 3 + i][6 * b + 3 + j] = vr * proj;
                    }
                }
            }
        }
        for i in 0..36 {
            for j in (i + 1)..36 {
                let avg = 0.5 * (m_glob[i][j] + m_glob[j][i]);
                m_glob[i][j] = avg;
                m_glob[j][i] = avg;
            }
        }
        m_glob
    } else {
        let mut diag = [0.0; 6];
        for a in 0..6 {
            diag[a] = n_mat[a][a];
        }
        let m_nodes = hrz_lump(m_a * area_tot, &diag);
        for a in 0..6 {
            for c in 0..3 {
                m_glob[6 * a + c][6 * a + c] = m_nodes[a];
            }
        }
        if z_offset != 0.0 {
            apply_rigid_link_stiffness::<6, 36>(&mut m_glob, &[z_offset; 6]);
            transform_stiffness_local_to_global::<6, 36>(&geom.frame, &m_glob)
        } else {
            m_glob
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
                    format!("Mass assembly missing active DOF ({nid:?}, {dk:?})"),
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

fn resolve_beam_material_opt(case: &CaseIR, mat_id: fem_ir::MaterialId) -> Option<BeamMaterial> {
    let spec = case.materials.get(&mat_id)?;
    let e = spec.params.get("E").copied()?;
    let g = if let Some(&gv) = spec.params.get("G") {
        gv
    } else if let Some(&nu) = spec.params.get("nu") {
        e / (2.0 * (1.0 + nu))
    } else {
        0.0
    };
    Some(BeamMaterial { e, g })
}

fn scatter_scalar_mass_element(
    case: &CaseIR,
    layout: &DofLayout,
    sm: &ScalarMassElement,
    builder: &mut SparseMatrixBuilder,
) -> KernelResult<()> {
    let m = case.wtmass * sm.mass;
    if m == 0.0 {
        return Ok(());
    }
    // Check that referenced endpoints are active in layout before projecting.
    if layout.node_dof(sm.node1, sm.dof1).is_none() {
        return Ok(());
    }
    let mut terms = spring_end_projection(&case.mesh, layout, sm.node1, sm.dof1, 1.0)?;
    if let Some((n2, d2)) = sm.node2 {
        if layout.node_dof(n2, d2).is_some() {
            let t2 = spring_end_projection(&case.mesh, layout, n2, d2, -1.0)?;
            for (idx, coeff) in t2 {
                if let Some(existing) = terms.iter_mut().find(|(i, _)| *i == idx) {
                    existing.1 += coeff;
                } else {
                    terms.push((idx, coeff));
                }
            }
        }
    }
    terms.retain(|(_, c)| c.abs() > 1e-15);
    for &(r, vr) in &terms {
        for &(c, vc) in &terms {
            builder.add_entry(r, c, m * vr * vc);
        }
    }
    Ok(())
}

/// Assembles the global physical-space symmetric mass matrix `M` (`CscMatrix`) for `case`
/// on `layout`, respecting `case.wtmass` and `coupled` (`PARAM,COUPMASS`).
pub fn assemble_mass_matrix(
    case: &CaseIR,
    layout: &DofLayout,
    storage: MatrixStorage,
    coupled: bool,
) -> KernelResult<CscMatrix> {
    case.validate()?;
    let n_dofs = layout.num_dofs();
    let mut builder = SparseMatrixBuilder::new(n_dofs, n_dofs, storage);

    for block in &case.mesh.blocks {
        let prop = case.properties.get(&block.property_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing PropertySpec for {:?}", block.property_id),
            )
        })?;
        let rho_mat = case
            .materials
            .get(&prop.material_id)
            .map(|m| m.density())
            .unwrap_or(0.0);
        let rho_phys = case.wtmass * rho_mat;
        let num_elems = block.num_elems();

        match (&block.cell_type, &prop.section) {
            // ----------------------------------------------------------------
            // 2D Solids (Tri3, Quad4, Quad8)
            // ----------------------------------------------------------------
            (
                CellType::Tri3,
                SectionSpec::Solid2DPlaneStress { .. }
                | SectionSpec::Solid2DPlaneStrain
                | SectionSpec::Solid2DPlaneStrainThick { .. },
            ) => {
                if rho_phys == 0.0 {
                    continue;
                }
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
                    let m_tot = rho_phys * t * g.area;
                    if coupled {
                        let k = m_tot / 12.0;
                        let m_node = [
                            [2.0 * k, k, k],
                            [k, 2.0 * k, k],
                            [k, k, 2.0 * k],
                        ];
                        scatter_iso_mass::<3, 2>(&mut builder, &dofs, &m_node, true);
                    } else {
                        let m_diag = [m_tot / 3.0; 3];
                        scatter_lumped_trans::<3, 2>(&mut builder, &dofs, &m_diag);
                    }
                }
            }
            (
                CellType::Tri6,
                SectionSpec::Solid2DPlaneStress { .. }
                | SectionSpec::Solid2DPlaneStrain
                | SectionSpec::Solid2DPlaneStrainThick { .. },
            ) => {
                if rho_phys == 0.0 {
                    continue;
                }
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
                    let mut m_node = [[0.0; 6]; 6];
                    let mut vol = 0.0;
                    for (gp, g) in gps.iter().enumerate() {
                        let w = t * g.det_j * TRI6_GAUSS_WEIGHTS[gp];
                        vol += w;
                        for a in 0..6 {
                            for b in 0..6 {
                                m_node[a][b] += rho_phys * g.shape.n[a] * g.shape.n[b] * w;
                            }
                        }
                    }
                    if coupled {
                        scatter_iso_mass::<6, 2>(&mut builder, &dofs, &m_node, true);
                    } else {
                        let mut diag = [0.0; 6];
                        for a in 0..6 {
                            diag[a] = m_node[a][a];
                        }
                        let m_diag = hrz_lump(rho_phys * vol, &diag);
                        scatter_lumped_trans::<6, 2>(&mut builder, &dofs, &m_diag);
                    }
                }
            }
            (
                CellType::Quad4,
                SectionSpec::Solid2DPlaneStress { .. }
                | SectionSpec::Solid2DPlaneStrain
                | SectionSpec::Solid2DPlaneStrainThick { .. },
            ) => {
                if rho_phys == 0.0 {
                    continue;
                }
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
                    let mut m_node = [[0.0; 4]; 4];
                    let mut vol = 0.0;
                    for (gp, g) in gps.iter().enumerate() {
                        let w = t * g.det_j * QUAD4_GAUSS_WEIGHTS[gp];
                        vol += w;
                        for a in 0..4 {
                            for b in 0..4 {
                                m_node[a][b] += rho_phys * g.n[a] * g.n[b] * w;
                            }
                        }
                    }
                    if coupled {
                        scatter_iso_mass::<4, 2>(&mut builder, &dofs, &m_node, true);
                    } else {
                        let diag = [m_node[0][0], m_node[1][1], m_node[2][2], m_node[3][3]];
                        let m_diag = hrz_lump(rho_phys * vol, &diag);
                        scatter_lumped_trans::<4, 2>(&mut builder, &dofs, &m_diag);
                    }
                }
            }
            (
                CellType::Quad8,
                SectionSpec::Solid2DPlaneStress { .. }
                | SectionSpec::Solid2DPlaneStrain
                | SectionSpec::Solid2DPlaneStrainThick { .. },
            ) => {
                if rho_phys == 0.0 {
                    continue;
                }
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
                    let mut m_node = [[0.0; 8]; 8];
                    let mut vol = 0.0;
                    for (gp, g) in gps.iter().enumerate() {
                        let w = t * g.det_j * QUAD8_GAUSS_WEIGHTS[gp];
                        vol += w;
                        for a in 0..8 {
                            for b in 0..8 {
                                m_node[a][b] += rho_phys * g.n[a] * g.n[b] * w;
                            }
                        }
                    }
                    if coupled {
                        scatter_iso_mass::<8, 2>(&mut builder, &dofs, &m_node, true);
                    } else {
                        let mut diag = [0.0; 8];
                        for a in 0..8 {
                            diag[a] = m_node[a][a];
                        }
                        let m_diag = hrz_lump(rho_phys * vol, &diag);
                        scatter_lumped_trans::<8, 2>(&mut builder, &dofs, &m_diag);
                    }
                }
            }

            // ----------------------------------------------------------------
            // 3D Solids (Tet4, Tet10, Hex8, Hex20, Wedge6, Wedge15, Pyramid5)
            // ----------------------------------------------------------------
            (CellType::Tet4, SectionSpec::Solid3D) => {
                if rho_phys == 0.0 {
                    continue;
                }
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                    let c = coords_3d::<4>(case, nodes);
                    let g = tet4_gauss_point(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let m_tot = rho_phys * g.volume;
                    if coupled {
                        let k = m_tot / 20.0;
                        let m_node = [
                            [2.0 * k, k, k, k],
                            [k, 2.0 * k, k, k],
                            [k, k, 2.0 * k, k],
                            [k, k, k, 2.0 * k],
                        ];
                        scatter_iso_mass::<4, 3>(&mut builder, &dofs, &m_node, true);
                    } else {
                        let m_diag = [m_tot / 4.0; 4];
                        scatter_lumped_trans::<4, 3>(&mut builder, &dofs, &m_diag);
                    }
                }
            }
            (CellType::Tet10, SectionSpec::Solid3D) => {
                if rho_phys == 0.0 {
                    continue;
                }
                let rule = tet10_mass_quadrature();
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                    let c = coords_3d::<10>(case, nodes);
                    let eid = Some(block.elem_ids[e]);
                    let ext = case.mesh.external_ids.external_elem_id(block.elem_ids[e]);
                    let mut m_node = [[0.0; 10]; 10];
                    let mut vol = 0.0;
                    for (gp_idx, &([xi, eta, zeta], wt)) in rule.iter().enumerate() {
                        let g = tet10_geometry_at(&c, xi, eta, zeta, eid, ext, Some(gp_idx))?;
                        let w = g.det_j * wt;
                        vol += w;
                        for a in 0..10 {
                            for b in 0..10 {
                                m_node[a][b] += rho_phys * g.n[a] * g.n[b] * w;
                            }
                        }
                    }
                    if coupled {
                        scatter_iso_mass::<10, 3>(&mut builder, &dofs, &m_node, true);
                    } else {
                        let mut diag = [0.0; 10];
                        for a in 0..10 {
                            diag[a] = m_node[a][a];
                        }
                        let m_diag = hrz_lump(rho_phys * vol, &diag);
                        scatter_lumped_trans::<10, 3>(&mut builder, &dofs, &m_diag);
                    }
                }
            }
            (CellType::Hex8, SectionSpec::Solid3D) => {
                if rho_phys == 0.0 {
                    continue;
                }
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                    let c = coords_3d::<8>(case, nodes);
                    let gps = hex8_gauss_points(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let mut m_node = [[0.0; 8]; 8];
                    let mut vol = 0.0;
                    for (gp, g) in gps.iter().enumerate() {
                        let w = g.det_j * HEX8_GAUSS_WEIGHTS[gp];
                        vol += w;
                        for a in 0..8 {
                            for b in 0..8 {
                                m_node[a][b] += rho_phys * g.n[a] * g.n[b] * w;
                            }
                        }
                    }
                    if coupled {
                        scatter_iso_mass::<8, 3>(&mut builder, &dofs, &m_node, true);
                    } else {
                        let mut diag = [0.0; 8];
                        for a in 0..8 {
                            diag[a] = m_node[a][a];
                        }
                        let m_diag = hrz_lump(rho_phys * vol, &diag);
                        scatter_lumped_trans::<8, 3>(&mut builder, &dofs, &m_diag);
                    }
                }
            }
            (CellType::Hex20, SectionSpec::Solid3D) => {
                if rho_phys == 0.0 {
                    continue;
                }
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
                    let mut m_node = [[0.0; 20]; 20];
                    let mut vol = 0.0;
                    for (gp, g) in gps.iter().enumerate() {
                        let w = g.det_j * weights[gp];
                        vol += w;
                        for a in 0..20 {
                            for b in 0..20 {
                                m_node[a][b] += rho_phys * g.n[a] * g.n[b] * w;
                            }
                        }
                    }
                    if coupled {
                        scatter_iso_mass::<20, 3>(&mut builder, &dofs, &m_node, true);
                    } else {
                        let mut diag = [0.0; 20];
                        for a in 0..20 {
                            diag[a] = m_node[a][a];
                        }
                        let m_diag = hrz_lump(rho_phys * vol, &diag);
                        scatter_lumped_trans::<20, 3>(&mut builder, &dofs, &m_diag);
                    }
                }
            }
            (CellType::Wedge6, SectionSpec::Solid3D) => {
                if rho_phys == 0.0 {
                    continue;
                }
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                    let c = coords_3d::<6>(case, nodes);
                    let gps = wedge6_gauss_points(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let mut m_node = [[0.0; 6]; 6];
                    let mut vol = 0.0;
                    for (gp, g) in gps.iter().enumerate() {
                        let w = g.det_j * WEDGE6_GAUSS_WEIGHTS[gp];
                        vol += w;
                        for a in 0..6 {
                            for b in 0..6 {
                                m_node[a][b] += rho_phys * g.n[a] * g.n[b] * w;
                            }
                        }
                    }
                    if coupled {
                        scatter_iso_mass::<6, 3>(&mut builder, &dofs, &m_node, true);
                    } else {
                        let mut diag = [0.0; 6];
                        for a in 0..6 {
                            diag[a] = m_node[a][a];
                        }
                        let m_diag = hrz_lump(rho_phys * vol, &diag);
                        scatter_lumped_trans::<6, 3>(&mut builder, &dofs, &m_diag);
                    }
                }
            }
            (CellType::Wedge15, SectionSpec::Solid3D) => {
                if rho_phys == 0.0 {
                    continue;
                }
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
                    let mut m_node = [[0.0; 15]; 15];
                    let mut vol = 0.0;
                    for (gp, g) in gps.iter().enumerate() {
                        let w = g.det_j * rule[gp].1;
                        vol += w;
                        for a in 0..15 {
                            for b in 0..15 {
                                m_node[a][b] += rho_phys * g.n[a] * g.n[b] * w;
                            }
                        }
                    }
                    if coupled {
                        scatter_iso_mass::<15, 3>(&mut builder, &dofs, &m_node, true);
                    } else {
                        let mut diag = [0.0; 15];
                        for a in 0..15 {
                            diag[a] = m_node[a][a];
                        }
                        let m_diag = hrz_lump(rho_phys * vol, &diag);
                        scatter_lumped_trans::<15, 3>(&mut builder, &dofs, &m_diag);
                    }
                }
            }
            (CellType::Pyramid5, SectionSpec::Solid3D) => {
                if rho_phys == 0.0 {
                    continue;
                }
                // 3×3×3 Gauss rule on Duffy cube integrates Pyramid5 N_a N_b det(J) exactly (deg 5).
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                    let c = coords_3d::<5>(case, nodes);
                    let eid = Some(block.elem_ids[e]);
                    let ext = case.mesh.external_ids.external_elem_id(block.elem_ids[e]);
                    let mut m_node = [[0.0; 5]; 5];
                    let mut vol = 0.0;
                    let mut gp_idx = 0usize;
                    for (iu, &u) in GAUSS_1D_3PT_NODES.iter().enumerate() {
                        for (iv, &v) in GAUSS_1D_3PT_NODES.iter().enumerate() {
                            for (iz, &z) in GAUSS_1D_3PT_NODES.iter().enumerate() {
                                let g = pyramid5_geometry_at(&c, u, v, z, eid, ext, Some(gp_idx))?;
                                gp_idx += 1;
                                let wt = GAUSS_1D_3PT_WEIGHTS[iu]
                                    * GAUSS_1D_3PT_WEIGHTS[iv]
                                    * GAUSS_1D_3PT_WEIGHTS[iz];
                                let w = g.det_j * wt;
                                vol += w;
                                for a in 0..5 {
                                    for b in 0..5 {
                                        m_node[a][b] += rho_phys * g.n[a] * g.n[b] * w;
                                    }
                                }
                            }
                        }
                    }
                    if coupled {
                        scatter_iso_mass::<5, 3>(&mut builder, &dofs, &m_node, true);
                    } else {
                        let mut diag = [0.0; 5];
                        for a in 0..5 {
                            diag[a] = m_node[a][a];
                        }
                        let m_diag = hrz_lump(rho_phys * vol, &diag);
                        scatter_lumped_trans::<5, 3>(&mut builder, &dofs, &m_diag);
                    }
                }
            }

            // ----------------------------------------------------------------
            // 3D 6-DOF Shells (Tri3, Quad4, Quad8 — PSHELL & PCOMP)
            // ----------------------------------------------------------------
            (
                CellType::Tri3,
                SectionSpec::Shell { .. } | SectionSpec::CompositeShell { .. },
            ) => {
                let (m_a, i_rot, z_offset) = resolve_shell_mass_props(case, prop);
                if m_a == 0.0 && i_rot == 0.0 {
                    continue;
                }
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
                    let me = tri3_shell_mass(&geom, m_a, i_rot, z_offset, coupled);
                    builder.add_element_matrix(&dofs, &me);
                }
            }
            (
                CellType::Tri6,
                SectionSpec::Shell { .. } | SectionSpec::CompositeShell { .. },
            ) => {
                let (m_a, i_rot, z_offset) = resolve_shell_mass_props(case, prop);
                if m_a == 0.0 && i_rot == 0.0 {
                    continue;
                }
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
                    let me = tri6_shell_mass(&geom, m_a, i_rot, z_offset, coupled);
                    builder.add_element_matrix(&dofs, &me);
                }
            }
            (
                CellType::Quad4,
                SectionSpec::Shell { .. } | SectionSpec::CompositeShell { .. },
            ) => {
                let (m_a, i_rot, z_offset) = resolve_shell_mass_props(case, prop);
                if m_a == 0.0 && i_rot == 0.0 {
                    continue;
                }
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
                    let me = quad4_shell_mass(&geom, m_a, i_rot, z_offset, coupled);
                    builder.add_element_matrix(&dofs, &me);
                }
            }
            (
                CellType::Quad8,
                SectionSpec::Shell { .. } | SectionSpec::CompositeShell { .. },
            ) => {
                let (m_a, i_rot, z_offset) = resolve_shell_mass_props(case, prop);
                if m_a == 0.0 && i_rot == 0.0 {
                    continue;
                }
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let dofs_vec = collect_dofs(layout, nodes, &ALL_6_DOFS)?;
                    let dofs: [usize; 48] = dofs_vec.try_into().expect("48 DOFs");
                    let c = coords_3d::<8>(case, nodes);
                    let geom = quad8_shell_geometry(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    let me = quad8_shell_mass(&geom, m_a, i_rot, z_offset, coupled);
                    builder.add_element_matrix(&dofs, &me);
                }
            }

            // ----------------------------------------------------------------
            // 1D Rods (CROD / CONROD) & Beams (CBAR / CBEAM)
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
                let props = RodProperties {
                    area: *area,
                    j: *torsional_constant,
                    stress_coeff_c: *stress_coeff_c,
                    nsm: *nsm,
                };
                if rho_phys * props.area + case.wtmass * props.nsm == 0.0
                    && (!coupled || rho_phys * props.j == 0.0)
                {
                    continue;
                }
                for e in 0..num_elems {
                    let nodes = block.nodes_of(e);
                    let c = coords_3d::<2>(case, nodes);
                    let geom = rod_geometry(
                        &c,
                        Some(block.elem_ids[e]),
                        case.mesh.external_ids.external_elem_id(block.elem_ids[e]),
                    )?;
                    if *torsional_constant > 0.0 {
                        let dofs_vec = collect_dofs(layout, nodes, &ALL_6_DOFS)?;
                        let dofs: [usize; 12] = dofs_vec.try_into().expect("12 DOFs");
                        let me = rod_mass_12x12(&geom, rho_phys, props, case.wtmass, coupled);
                        builder.add_element_matrix(&dofs, &me);
                    } else {
                        let dofs_vec = collect_dofs(layout, nodes, &TRANS_DOFS)?;
                        let dofs: [usize; 6] = dofs_vec.try_into().expect("6 DOFs");
                        let me = rod_mass_6x6(&geom, rho_phys, props, case.wtmass, coupled);
                        builder.add_element_matrix(&dofs, &me);
                    }
                }
            }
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
                if rho_phys * props.area + case.wtmass * props.nsm == 0.0
                    && (!coupled || rho_phys * (props.i1 + props.i2 + props.j) == 0.0)
                {
                    continue;
                }
                let mat_opt = resolve_beam_material_opt(case, prop.material_id);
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
                    let me =
                        beam_global_mass(&geom, mat_opt, rho_phys, props, case.wtmass, coupled);
                    builder.add_element_matrix(&dofs, &me);
                }
            }
            (ct, sec) => {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Unsupported (CellType={ct:?}, SectionSpec={sec:?}) combination in mass assembly"),
                ));
            }
        }
    }

    // Discrete 6-DOF rigid point masses (`CONM2`)
    for pm in &case.point_masses {
        let m6 = conm2_mass_6x6(pm, case.wtmass);
        let node_dofs: [Option<usize>; 6] =
            std::array::from_fn(|k| layout.node_dof(pm.node, ALL_6_DOFS[k]));
        for a in 0..6 {
            let Some(ra) = node_dofs[a] else { continue };
            for b in 0..6 {
                let Some(cb) = node_dofs[b] else { continue };
                let v = m6[a][b];
                if v != 0.0 {
                    builder.add_entry(ra, cb, v);
                }
            }
        }
    }

    // Discrete scalar masses (`CMASS1-4`)
    for sm in &case.scalar_masses {
        scatter_scalar_mass_element(case, layout, sm, &mut builder)?;
    }

    // Generalized bushing lumped mass (`PBUSH` M)
    for b in &case.bushings {
        let m = case.wtmass * b.mass;
        if m == 0.0 {
            continue;
        }
        if let Some(nb) = b.node_b {
            let half = 0.5 * m;
            for &nid in &[b.node_a, nb] {
                for &dk in &TRANS_DOFS {
                    if let Some(idx) = layout.node_dof(nid, dk) {
                        builder.add_entry(idx, idx, half);
                    }
                }
            }
        } else {
            for &dk in &TRANS_DOFS {
                if let Some(idx) = layout.node_dof(b.node_a, dk) {
                    builder.add_entry(idx, idx, m);
                }
            }
        }
    }

    builder.freeze()
}

/// Ensures `ElemId` import is used cleanly when needed (helper for tests).
#[allow(dead_code)]
fn _elem_id_marker(_: ElemId) {}
