//! Discrete structural elements (`CELAS1-4` scalar springs, `CBUSH`/`PBUSH` 6-DOF bushings,
//! `CONM2` rigid point masses, `CMASS1-4` scalar masses) and `RFORCE` centrifugal/Euler
//! acceleration helpers.

use kernel::telemetry::KernelResult;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use kits::variational::{
    BushingElement, DofKind, DofLayout, MeshIR, NodeId, PointMassElement, RotationalBodyForce,
    ScalarMassElement, ScalarSpringElement,
};

const TRANS_DOFS: [DofKind; 3] = [DofKind::Tx, DofKind::Ty, DofKind::Tz];
const ROT_DOFS: [DofKind; 3] = [DofKind::Rx, DofKind::Ry, DofKind::Rz];

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// Evaluates global rotational body acceleration at point `x` for an `RFORCE` load:
/// `a(x) = scale * (-omega × (omega × r) + alpha × r)` where `r = x - origin`.
#[inline]
pub fn rforce_acceleration_at(rf: &RotationalBodyForce, x: [f64; 3]) -> [f64; 3] {
    let r = [
        x[0] - rf.origin[0],
        x[1] - rf.origin[1],
        x[2] - rf.origin[2],
    ];
    let wxr = cross3(rf.omega, r);
    let wxwxr = cross3(rf.omega, wxr);
    let axr = cross3(rf.alpha, r);
    [
        rf.scale * (-wxwxr[0] + axr[0]),
        rf.scale * (-wxwxr[1] + axr[1]),
        rf.scale * (-wxwxr[2] + axr[2]),
    ]
}

/// Builds the sparse global DOF projection vector `v` for one end `(node, dof)` of a
/// NASTRAN `CELAS` scalar spring so that after `LocalFrameRotationPass` (`u_glob = T u_loc`),
/// `v^T u_glob == u_{node,loc}[dof]` identically!
///
/// - If `node` has a local `CD` frame AND `LocalFrameRotationPass` rotates the node's
///   translational/rotational triplet (all 3 DOFs active, or 2D `[Tx, Ty]` active),
///   `v` spreads the local-CD unit vector `e_{dof} = Q_node[:, axis]` across the global triplet.
/// - Otherwise (`CD == 0`, or partial scalar DOF not rotated by `LocalFrameRotationPass`),
///   `v` has a single unit entry `(layout.node_dof(node, dof), 1.0)`.
pub fn spring_end_projection(
    mesh: &MeshIR,
    layout: &DofLayout,
    node: NodeId,
    dof: DofKind,
    sign: f64,
) -> KernelResult<Vec<(usize, f64)>> {
    let has_frame = mesh.node_frames.contains_key(&node);
    if has_frame {
        let basis = mesh.node_basis(node)?;
        match dof {
            DofKind::Tx | DofKind::Ty | DofKind::Tz => {
                let axis = match dof {
                    DofKind::Tx => 0,
                    DofKind::Ty => 1,
                    DofKind::Tz => 2,
                    _ => unreachable!(),
                };
                let tx = layout.node_dof(node, DofKind::Tx);
                let ty = layout.node_dof(node, DofKind::Ty);
                let tz = layout.node_dof(node, DofKind::Tz);
                match (tx, ty, tz) {
                    (Some(dx), Some(dy), Some(dz)) => {
                        let e = basis[axis];
                        let mut out = Vec::with_capacity(3);
                        for (idx, comp) in [(dx, e[0]), (dy, e[1]), (dz, e[2])] {
                            if comp.abs() > 1e-15 {
                                out.push((idx, sign * comp));
                            }
                        }
                        return Ok(out);
                    }
                    (Some(dx), Some(dy), None) if axis < 2 => {
                        let e = basis[axis];
                        let mut out = Vec::with_capacity(2);
                        for (idx, comp) in [(dx, e[0]), (dy, e[1])] {
                            if comp.abs() > 1e-15 {
                                out.push((idx, sign * comp));
                            }
                        }
                        return Ok(out);
                    }
                    _ => {}
                }
            }
            DofKind::Rx | DofKind::Ry | DofKind::Rz => {
                let axis = match dof {
                    DofKind::Rx => 0,
                    DofKind::Ry => 1,
                    DofKind::Rz => 2,
                    _ => unreachable!(),
                };
                if let (Some(drx), Some(dry), Some(drz)) = (
                    layout.node_dof(node, DofKind::Rx),
                    layout.node_dof(node, DofKind::Ry),
                    layout.node_dof(node, DofKind::Rz),
                ) {
                    let e = basis[axis];
                    let mut out = Vec::with_capacity(3);
                    for (idx, comp) in [(drx, e[0]), (dry, e[1]), (drz, e[2])] {
                        if comp.abs() > 1e-15 {
                            out.push((idx, sign * comp));
                        }
                    }
                    return Ok(out);
                }
            }
            _ => {}
        }
    }

    let idx = layout.node_dof(node, dof).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("Scalar spring references inactive DOF ({:?}, {:?})", node, dof),
        )
    })?;
    Ok(vec![(idx, sign)])
}

/// Builds the full global-DOF projection vector `v` for a `ScalarSpringElement` such that
/// `K_spring = k * v * v^T` and `f_int_spring = k * (v · u) * v`.
pub fn scalar_spring_vector(
    mesh: &MeshIR,
    layout: &DofLayout,
    sp: &ScalarSpringElement,
) -> KernelResult<Vec<(usize, f64)>> {
    let mut terms = spring_end_projection(mesh, layout, sp.node1, sp.dof1, 1.0)?;
    if let Some((n2, d2)) = sp.node2 {
        let t2 = spring_end_projection(mesh, layout, n2, d2, -1.0)?;
        for (idx, coeff) in t2 {
            if let Some(existing) = terms.iter_mut().find(|(i, _)| *i == idx) {
                existing.1 += coeff;
            } else {
                terms.push((idx, coeff));
            }
        }
    }
    terms.retain(|(_, c)| c.abs() > 1e-15);
    Ok(terms)
}

/// Returns whether a `BushingElement` has non-zero stiffness coupling on translational DOFs
/// and rotational DOFs at `node_a` and `node_b`.
pub fn bushing_active_dof_flags(b: &BushingElement) -> (bool, bool, bool) {
    let k = b.stiffness;
    let has_trans = k[0] != 0.0 || k[1] != 0.0 || k[2] != 0.0;
    let has_rot_direct = k[3] != 0.0 || k[4] != 0.0 || k[5] != 0.0;
    let lever_couples = |r: [f64; 3]| -> bool {
        if norm3(r) <= 1e-12 {
            return false;
        }
        for axis in 0..3 {
            if k[axis] != 0.0 && norm3(cross3(r, b.axes[axis])) > 1e-12 {
                return true;
            }
        }
        false
    };
    let rot_a = has_rot_direct || lever_couples(b.offset_a);
    let rot_b = b.node_b.is_some() && (has_rot_direct || lever_couples(b.offset_b));
    (has_trans, rot_a, rot_b)
}

/// Evaluates the exact kinematic rows `B_i` (`i ∈ 0..6`, corresponding to `K_i`) for a
/// `BushingElement` in global Cartesian coordinates:
///
/// For each local axis `i ∈ 0..3` (`e = axes[i]`):
/// - Translation relative displacement at spring point `x_s`:
///   `δ_i = e · (u_B - r_B × θ_B - u_A + r_A × θ_A)` (or `-e · (u_A - r_A × θ_A)` if grounded)
///   where `e · (θ × r) = (r × e) · θ`.
/// - Rotation relative angle (`i ∈ 3..6`, `e = axes[i-3]`):
///   `δ_i = e · (θ_B - θ_A)` (or `-e · θ_A` if grounded).
///
/// Then `K_glob = Σ_{i=0..6} K_i * b_i * b_i^T` and `f_int = Σ_{i=0..6} K_i * (b_i · u) * b_i`!
pub fn bushing_kinematic_rows(
    layout: &DofLayout,
    b: &BushingElement,
) -> KernelResult<[Vec<(usize, f64)>; 6]> {
    let mut rows: [Vec<(usize, f64)>; 6] = Default::default();
    let k = b.stiffness;

    // Translational bushing axes 0..3
    for axis in 0..3 {
        if k[axis] == 0.0 {
            continue;
        }
        let e = b.axes[axis];
        let mut row = Vec::with_capacity(12);

        // Side A: -e · u_A - (r_A × e) · θ_A
        for c in 0..3 {
            if e[c].abs() > 1e-15 {
                let d = layout.node_dof(b.node_a, TRANS_DOFS[c]).ok_or_else(|| {
                    domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!("CBUSH {:?} missing {:?} on node_a {:?}", b.id, TRANS_DOFS[c], b.node_a),
                    )
                })?;
                row.push((d, -e[c]));
            }
        }
        let ra_x_e = cross3(b.offset_a, e);
        for c in 0..3 {
            if ra_x_e[c].abs() > 1e-15 {
                let d = layout.node_dof(b.node_a, ROT_DOFS[c]).ok_or_else(|| {
                    domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!("CBUSH {:?} missing {:?} on node_a {:?}", b.id, ROT_DOFS[c], b.node_a),
                    )
                })?;
                row.push((d, -ra_x_e[c]));
            }
        }

        // Side B (if not grounded): +e · u_B + (r_B × e) · θ_B
        if let Some(nb) = b.node_b {
            for c in 0..3 {
                if e[c].abs() > 1e-15 {
                    let d = layout.node_dof(nb, TRANS_DOFS[c]).ok_or_else(|| {
                        domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!("CBUSH {:?} missing {:?} on node_b {:?}", b.id, TRANS_DOFS[c], nb),
                        )
                    })?;
                    row.push((d, e[c]));
                }
            }
            let rb_x_e = cross3(b.offset_b, e);
            for c in 0..3 {
                if rb_x_e[c].abs() > 1e-15 {
                    let d = layout.node_dof(nb, ROT_DOFS[c]).ok_or_else(|| {
                        domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!("CBUSH {:?} missing {:?} on node_b {:?}", b.id, ROT_DOFS[c], nb),
                        )
                    })?;
                    row.push((d, rb_x_e[c]));
                }
            }
        }

        rows[axis] = merge_sparse_row(row);
    }

    // Rotational bushing axes 3..6
    for axis in 0..3 {
        if k[3 + axis] == 0.0 {
            continue;
        }
        let e = b.axes[axis];
        let mut row = Vec::with_capacity(6);

        for c in 0..3 {
            if e[c].abs() > 1e-15 {
                let d = layout.node_dof(b.node_a, ROT_DOFS[c]).ok_or_else(|| {
                    domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!("CBUSH {:?} missing {:?} on node_a {:?}", b.id, ROT_DOFS[c], b.node_a),
                    )
                })?;
                row.push((d, -e[c]));
            }
        }
        if let Some(nb) = b.node_b {
            for c in 0..3 {
                if e[c].abs() > 1e-15 {
                    let d = layout.node_dof(nb, ROT_DOFS[c]).ok_or_else(|| {
                        domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!("CBUSH {:?} missing {:?} on node_b {:?}", b.id, ROT_DOFS[c], nb),
                        )
                    })?;
                    row.push((d, e[c]));
                }
            }
        }

        rows[3 + axis] = merge_sparse_row(row);
    }

    Ok(rows)
}

fn merge_sparse_row(terms: Vec<(usize, f64)>) -> Vec<(usize, f64)> {
    let mut out: Vec<(usize, f64)> = Vec::with_capacity(terms.len());
    for (idx, val) in terms {
        if let Some(existing) = out.iter_mut().find(|(i, _)| *i == idx) {
            existing.1 += val;
        } else {
            out.push((idx, val));
        }
    }
    out.retain(|(_, v)| v.abs() > 1e-15);
    out
}

/// Computes the global `[Fx, Fy, Fz, Mx, My, Mz]` nodal force & moment on `pm.node` from
/// a gravity acceleration `accel_g` (`[gx, gy, gz]`), scaled by `wtmass`.
pub fn point_mass_gravity_load(pm: &PointMassElement, wtmass: f64, accel_g: [f64; 3]) -> [f64; 6] {
    let m = wtmass * pm.mass;
    let f = [m * accel_g[0], m * accel_g[1], m * accel_g[2]];
    let mom = cross3(pm.offset_global, f);
    [f[0], f[1], f[2], mom[0], mom[1], mom[2]]
}

/// Computes the global `[Fx, Fy, Fz, Mx, My, Mz]` nodal force & moment on `pm.node` from
/// an `RFORCE` rotational velocity/acceleration load, scaled by `wtmass`.
///
/// Includes:
/// - Centrifugal force `F_cent = -m * ω × (ω × r_cg)` at `x_cg = x_node + offset_global`
/// - Euler tangential force `F_euler = +m * (α × r_cg)`
/// - Offset moment `r_offset × (F_cent + F_euler)`
/// - Rigid-body rotational inertia Euler moment `+J_cg * α` and gyroscopic centrifugal moment `-ω × (J_cg * ω)`
pub fn point_mass_rforce_load(
    pm: &PointMassElement,
    node_pos: [f64; 3],
    wtmass: f64,
    rf: &RotationalBodyForce,
) -> [f64; 6] {
    let m = wtmass * pm.mass;
    let x_cg = [
        node_pos[0] + pm.offset_global[0],
        node_pos[1] + pm.offset_global[1],
        node_pos[2] + pm.offset_global[2],
    ];
    let a_cg = rforce_acceleration_at(rf, x_cg);
    let f = [m * a_cg[0], m * a_cg[1], m * a_cg[2]];
    let m_off = cross3(pm.offset_global, f);

    // Rotational inertia tensor J_phys = wtmass * inertia_cg_global
    let j = pm.inertia_cg_global;
    let j_alpha = [
        wtmass * (j[0][0] * rf.alpha[0] + j[0][1] * rf.alpha[1] + j[0][2] * rf.alpha[2]),
        wtmass * (j[1][0] * rf.alpha[0] + j[1][1] * rf.alpha[1] + j[1][2] * rf.alpha[2]),
        wtmass * (j[2][0] * rf.alpha[0] + j[2][1] * rf.alpha[1] + j[2][2] * rf.alpha[2]),
    ];
    let j_omega = [
        wtmass * (j[0][0] * rf.omega[0] + j[0][1] * rf.omega[1] + j[0][2] * rf.omega[2]),
        wtmass * (j[1][0] * rf.omega[0] + j[1][1] * rf.omega[1] + j[1][2] * rf.omega[2]),
        wtmass * (j[2][0] * rf.omega[0] + j[2][1] * rf.omega[1] + j[2][2] * rf.omega[2]),
    ];
    let wxjw = cross3(rf.omega, j_omega);

    let mom = [
        m_off[0] + rf.scale * (j_alpha[0] - wxjw[0]),
        m_off[1] + rf.scale * (j_alpha[1] - wxjw[1]),
        m_off[2] + rf.scale * (j_alpha[2] - wxjw[2]),
    ];
    [f[0], f[1], f[2], mom[0], mom[1], mom[2]]
}

/// Scatters gravity load from a `ScalarMassElement` (`CMASS1-4`) onto translational DOFs
/// (projecting `accel_g` onto each translational local-`CD` DOF component).
pub fn scatter_scalar_mass_gravity(
    mesh: &MeshIR,
    layout: &DofLayout,
    sm: &ScalarMassElement,
    wtmass: f64,
    accel_g: [f64; 3],
    f_ext: &mut [f64],
) -> KernelResult<()> {
    let m = wtmass * sm.mass;
    if m == 0.0 {
        return Ok(());
    }
    // Only grounded / diagonal scalar masses (or translational endpoints) contribute to GRAV.
    let ends: [(NodeId, DofKind); 1] = [(sm.node1, sm.dof1)];
    for (node, dof) in ends {
        let axis = match dof {
            DofKind::Tx => 0,
            DofKind::Ty => 1,
            DofKind::Tz => 2,
            _ => continue,
        };
        let basis = mesh.node_basis(node)?;
        let e = basis[axis];
        let a_proj = dot3(e, accel_g);
        let f_val = m * a_proj;
        if f_val == 0.0 {
            continue;
        }
        let proj = spring_end_projection(mesh, layout, node, dof, 1.0)?;
        for (idx, coeff) in proj {
            f_ext[idx] += f_val * coeff;
        }
    }
    if let Some((n2, d2)) = sm.node2 {
        let axis = match d2 {
            DofKind::Tx => 0,
            DofKind::Ty => 1,
            DofKind::Tz => 2,
            _ => return Ok(()),
        };
        let basis = mesh.node_basis(n2)?;
        let e = basis[axis];
        let a_proj = dot3(e, accel_g);
        let f_val = m * a_proj;
        if f_val != 0.0 {
            let proj = spring_end_projection(mesh, layout, n2, d2, 1.0)?;
            for (idx, coeff) in proj {
                f_ext[idx] += f_val * coeff;
            }
        }
    }
    Ok(())
}
