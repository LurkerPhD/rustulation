//! Exact MSC NASTRAN `RBE3` weighted least-squares rigid-body interpolation expansion
//! into `ConstraintRowKind::InternalMpc` rows (shared algorithmic specification with
//! `plugin_fem::constraints::expand_rbe3_rows`).

use std::collections::{BTreeMap, HashSet};

use kits::variational::{
    ConstraintId, ConstraintRowKind, ConstraintTerm, DofKind, LinearConstraintRow, MeshIR, NodeId,
};

use crate::error::DeckError;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Rbe3Entry {
    pub node: NodeId,
    pub dof: DofKind,
    pub weight: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn expand_rbe3_to_mpc_rows(
    mesh: &MeshIR,
    eid: i64,
    ref_node: NodeId,
    ref_dofs: &[DofKind],
    independent: &[Rbe3Entry],
    next_cid: &mut u32,
    file: Option<&str>,
    line: usize,
) -> Result<Vec<LinearConstraintRow>, DeckError> {
    if ref_dofs.is_empty() {
        return Err(DeckError::parse_error(
            file,
            line,
            Some("RBE3"),
            format!("RBE3 {eid} has empty REFC dependent component set"),
        ));
    }
    let mut seen_ref = HashSet::new();
    for &d in ref_dofs {
        if !seen_ref.insert(d) {
            return Err(DeckError::parse_error(
                file,
                line,
                Some("RBE3"),
                format!("RBE3 {eid} specifies duplicate REFC component {:?}", d),
            ));
        }
    }

    let mut active: Vec<Rbe3Entry> = Vec::with_capacity(independent.len());
    let mut uniq_nodes: Vec<NodeId> = Vec::new();
    let mut uniq_set: HashSet<NodeId> = HashSet::new();
    for &e in independent {
        if e.node == ref_node && seen_ref.contains(&e.dof) {
            return Err(DeckError::parse_error(
                file,
                line,
                Some("RBE3"),
                format!(
                    "RBE3 {eid} REFGRID {:?} DOF {:?} cannot be both dependent and independent",
                    ref_node, e.dof
                ),
            ));
        }
        if e.weight != 0.0 {
            active.push(e);
            if uniq_set.insert(e.node) {
                uniq_nodes.push(e.node);
            }
        }
    }
    if active.is_empty() {
        return Err(DeckError::parse_error(
            file,
            line,
            Some("RBE3"),
            format!("RBE3 {eid} has no independent DOFs with non-zero weight"),
        ));
    }

    let x_ref = mesh.coord(ref_node);
    let avg_dist_ref: f64 = uniq_nodes
        .iter()
        .map(|&nid| {
            let p = mesh.coord(nid);
            let dx = p[0] - x_ref[0];
            let dy = p[1] - x_ref[1];
            let dz = p[2] - x_ref[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        })
        .sum::<f64>()
        / (uniq_nodes.len() as f64);
    let l_c = if avg_dist_ref > 1e-12 {
        avg_dist_ref
    } else {
        1.0
    };

    let has_trans = active
        .iter()
        .any(|e| matches!(e.dof, DofKind::Tx | DofKind::Ty | DofKind::Tz));
    let mut w_signed_sum = 0.0_f64;
    let mut w_abs_sum = 0.0_f64;
    let mut wx_sum = [0.0_f64; 3];
    for e in &active {
        if has_trans && !matches!(e.dof, DofKind::Tx | DofKind::Ty | DofKind::Tz) {
            continue;
        }
        let p = mesh.coord(e.node);
        w_signed_sum += e.weight;
        w_abs_sum += e.weight.abs();
        for k in 0..3 {
            wx_sum[k] += e.weight * p[k];
        }
    }
    let x_c = if w_signed_sum.abs() > 1e-12 * w_abs_sum.max(1.0) {
        [
            wx_sum[0] / w_signed_sum,
            wx_sum[1] / w_signed_sum,
            wx_sum[2] / w_signed_sum,
        ]
    } else {
        let mut mean = [0.0_f64; 3];
        let inv_n = 1.0 / (uniq_nodes.len() as f64);
        for &nid in &uniq_nodes {
            let p = mesh.coord(nid);
            for k in 0..3 {
                mean[k] += p[k] * inv_n;
            }
        }
        mean
    };

    let mut s_rows: Vec<[f64; 6]> = Vec::with_capacity(active.len());
    let mut a_hat = [[0.0_f64; 6]; 6];
    for e in &active {
        let basis = mesh.node_basis(e.node).map_err(|err| {
            DeckError::parse_error(file, line, Some("RBE3"), err.to_string())
        })?;
        let p = mesh.coord(e.node);
        let r_hat = [
            (p[0] - x_c[0]) / l_c,
            (p[1] - x_c[1]) / l_c,
            (p[2] - x_c[2]) / l_c,
        ];
        let row = match e.dof {
            DofKind::Tx | DofKind::Ty | DofKind::Tz => {
                let axis = match e.dof {
                    DofKind::Tx => 0,
                    DofKind::Ty => 1,
                    DofKind::Tz => 2,
                    _ => unreachable!(),
                };
                let ev = basis[axis];
                let m = cross3(r_hat, ev);
                [ev[0], ev[1], ev[2], m[0], m[1], m[2]]
            }
            DofKind::Rx | DofKind::Ry | DofKind::Rz => {
                let axis = match e.dof {
                    DofKind::Rx => 0,
                    DofKind::Ry => 1,
                    DofKind::Rz => 2,
                    _ => unreachable!(),
                };
                let ev = basis[axis];
                [0.0, 0.0, 0.0, ev[0], ev[1], ev[2]]
            }
            _ => continue,
        };
        for i in 0..6 {
            for j in 0..6 {
                a_hat[i][j] += e.weight * row[i] * row[j];
            }
        }
        s_rows.push(row);
    }

    for i in 0..6 {
        for j in (i + 1)..6 {
            let avg = 0.5 * (a_hat[i][j] + a_hat[j][i]);
            a_hat[i][j] = avg;
            a_hat[j][i] = avg;
        }
    }

    let (eigvals, eigvecs) = symmetric_jacobi_6x6(a_hat);
    let max_abs_eig = eigvals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max_abs_eig <= 1e-30 {
        return Err(DeckError::InvalidModel(format!(
            "RBE3 {eid} has singular zero normal matrix S^T W S"
        )));
    }
    let eig_tol = 1e-12 * max_abs_eig;
    let mut a_pinv = [[0.0_f64; 6]; 6];
    for m in 0..6 {
        let lam = eigvals[m];
        if lam.abs() > eig_tol {
            let inv_lam = 1.0 / lam;
            for i in 0..6 {
                for j in 0..6 {
                    a_pinv[i][j] += inv_lam * eigvecs[i][m] * eigvecs[j][m];
                }
            }
        }
    }

    let basis_ref = mesh.node_basis(ref_node).map_err(|err| {
        DeckError::parse_error(file, line, Some("RBE3"), err.to_string())
    })?;
    let r_ref_hat = [
        (x_ref[0] - x_c[0]) / l_c,
        (x_ref[1] - x_c[1]) / l_c,
        (x_ref[2] - x_c[2]) / l_c,
    ];
    const COEFF_EPS: f64 = 1e-15;

    let mut rows = Vec::with_capacity(ref_dofs.len());
    for &ref_dof in ref_dofs {
        let h = match ref_dof {
            DofKind::Tx | DofKind::Ty | DofKind::Tz => {
                let axis = match ref_dof {
                    DofKind::Tx => 0,
                    DofKind::Ty => 1,
                    DofKind::Tz => 2,
                    _ => unreachable!(),
                };
                let ev = basis_ref[axis];
                let m = cross3(r_ref_hat, ev);
                [ev[0], ev[1], ev[2], m[0], m[1], m[2]]
            }
            DofKind::Rx | DofKind::Ry | DofKind::Rz => {
                let axis = match ref_dof {
                    DofKind::Rx => 0,
                    DofKind::Ry => 1,
                    DofKind::Rz => 2,
                    _ => unreachable!(),
                };
                let ev = basis_ref[axis];
                [0.0, 0.0, 0.0, ev[0] / l_c, ev[1] / l_c, ev[2] / l_c]
            }
            _ => continue,
        };

        let mut p = [0.0_f64; 6];
        for i in 0..6 {
            let mut sum = 0.0;
            for j in 0..6 {
                sum += a_pinv[i][j] * h[j];
            }
            p[i] = sum;
        }

        let mut ind_coeffs: BTreeMap<(NodeId, DofKind), f64> = BTreeMap::new();
        for (entry, s_k) in active.iter().zip(s_rows.iter()) {
            let dot_ps: f64 = (0..6).map(|k| p[k] * s_k[k]).sum();
            let scale_k = match entry.dof {
                DofKind::Rx | DofKind::Ry | DofKind::Rz => l_c,
                _ => 1.0,
            };
            let c_k = -entry.weight * scale_k * dot_ps;
            *ind_coeffs.entry((entry.node, entry.dof)).or_insert(0.0) += c_k;
        }

        let mut terms = Vec::with_capacity(1 + ind_coeffs.len());
        terms.push(ConstraintTerm {
            node: ref_node,
            dof: ref_dof,
            coeff: 1.0,
        });
        for ((nid, dof), coeff) in ind_coeffs {
            if coeff.abs() > COEFF_EPS {
                terms.push(ConstraintTerm {
                    node: nid,
                    dof,
                    coeff,
                });
            }
        }

        rows.push(LinearConstraintRow {
            id: ConstraintId(*next_cid),
            kind: ConstraintRowKind::InternalMpc,
            terms,
            rhs: 0.0,
            label: Some(format!("RBE3:{eid}")),
        });
        *next_cid += 1;
    }

    Ok(rows)
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn symmetric_jacobi_6x6(mut a: [[f64; 6]; 6]) -> ([f64; 6], [[f64; 6]; 6]) {
    let mut v = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        v[i][i] = 1.0;
    }
    for _sweep in 0..100 {
        let mut max_off = 0.0_f64;
        let mut max_diag = 1.0_f64;
        for i in 0..6 {
            max_diag = max_diag.max(a[i][i].abs());
            for j in (i + 1)..6 {
                max_off = max_off.max(a[i][j].abs());
            }
        }
        if max_off <= 1e-15 * max_diag {
            break;
        }
        for p in 0..6 {
            for q in (p + 1)..6 {
                let apq = a[p][q];
                if apq.abs() <= 1e-30 {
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

                for r in 0..6 {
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

                for r in 0..6 {
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut vals = [0.0; 6];
    for i in 0..6 {
        vals[i] = a[i][i];
    }
    (vals, v)
}
