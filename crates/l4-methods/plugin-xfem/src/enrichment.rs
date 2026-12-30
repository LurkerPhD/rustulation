//! Shifted XFEM enrichment basis functions:
//! - Shifted Heaviside step function `H(x) - H(x_I)`
//! - 4 shifted Williams (1957) / Moës-Dolbow-Belytschko (1999) asymptotic crack-tip branch
//!   functions `F_1..F_4(r, theta)` with exact analytical global gradients.

use crate::level_set::CrackTip2D;

/// Standard XFEM generalized Heaviside step function: `+1` for `phi >= 0`, `-1` for `phi < 0`.
#[inline]
pub fn heaviside(phi: f64) -> f64 {
    if phi >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

/// Heaviside step from an explicit side tag (`+1` or `-1`).
#[inline]
pub fn heaviside_side(side: i8) -> f64 {
    if side < 0 {
        -1.0
    } else {
        1.0
    }
}

/// Shifted Heaviside enrichment `H(x) - H(x_I)` preserving the Kronecker-delta property at nodes.
#[inline]
pub fn shifted_heaviside(h_x: f64, h_node: f64) -> f64 {
    h_x - h_node
}

/// Evaluates the 4 Williams LEFM crack-tip asymptotic branch functions at polar `(r, theta)`:
/// - `F_1 = sqrt(r) * sin(theta/2)`
/// - `F_2 = sqrt(r) * cos(theta/2)`
/// - `F_3 = sqrt(r) * sin(theta/2) * sin(theta)`
/// - `F_4 = sqrt(r) * cos(theta/2) * sin(theta)`
#[inline]
pub fn branch_functions(r: f64, theta: f64) -> [f64; 4] {
    if r <= 0.0 {
        return [0.0; 4];
    }
    let sr = r.sqrt();
    let half = 0.5 * theta;
    let s = half.sin();
    let c = half.cos();
    let sin_t = theta.sin();
    [sr * s, sr * c, sr * s * sin_t, sr * c * sin_t]
}

/// Exact analytical tip-local Cartesian gradients `[dF_alpha / dx_loc, dF_alpha / dy_loc]`
/// for the 4 Williams crack-tip branch functions at polar `(r, theta)`.
#[inline]
pub fn branch_gradients_local(r: f64, theta: f64) -> [[f64; 2]; 4] {
    let r_safe = r.max(1e-24);
    let inv = 0.5 / r_safe.sqrt();
    let half = 0.5 * theta;
    let three_half = 1.5 * theta;

    let s = half.sin();
    let c = half.cos();
    let s3 = three_half.sin();
    let c3 = three_half.cos();
    let sin_t = theta.sin();
    let cos_t = theta.cos();

    [
        // F_1 = sqrt(r) sin(theta/2)
        [-inv * s, inv * c],
        // F_2 = sqrt(r) cos(theta/2)
        [inv * c, inv * s],
        // F_3 = sqrt(r) sin(theta/2) sin(theta)
        [-inv * s3 * sin_t, inv * (s + s3 * cos_t)],
        // F_4 = sqrt(r) cos(theta/2) sin(theta)
        [-inv * c3 * sin_t, inv * (c + c3 * cos_t)],
    ]
}

/// Exact analytical global Cartesian gradients `[dF_alpha / dX, dF_alpha / dY]` rotated from
/// the tip-local frame `(tangent, normal)` into global coordinates.
#[inline]
pub fn branch_gradients_global(
    r: f64,
    theta: f64,
    tangent: [f64; 2],
    normal: [f64; 2],
) -> [[f64; 2]; 4] {
    let gl = branch_gradients_local(r, theta);
    let mut gg = [[0.0; 2]; 4];
    for a in 0..4 {
        let df_dx = gl[a][0];
        let df_dy = gl[a][1];
        gg[a][0] = df_dx * tangent[0] + df_dy * normal[0];
        gg[a][1] = df_dx * tangent[1] + df_dy * normal[1];
    }
    gg
}

/// Evaluates branch values `F_alpha(x)` and global gradients `grad F_alpha(x)` at `pos` for `tip`.
#[inline]
pub fn eval_branch_at_point(
    pos: [f64; 2],
    tip: &CrackTip2D,
    side: Option<i8>,
) -> ([f64; 4], [[f64; 2]; 4]) {
    let (r, theta, _, _) = match side {
        Some(s) if s != 0 => tip.local_polar_sided(pos, s),
        _ => tip.local_polar(pos),
    };
    let vals = branch_functions(r, theta);
    let grads = branch_gradients_global(r, theta, tip.tangent, tip.normal);
    (vals, grads)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn branch_global_gradients_match_central_finite_differences() {
        let angle = 0.63_f64; // arbitrary rotated crack angle (~36 deg)
        let t = [angle.cos(), angle.sin()];
        let n = [-t[1], t[0]];
        let tip = CrackTip2D {
            pos: [0.37, 0.81],
            tangent: t,
            normal: n,
            angle_rad: angle,
            is_start: false,
        };

        let eps = 1e-7;
        for &theta in &[-2.4_f64, -1.1, -0.3, 0.45, 1.7, 2.8] {
            let r = 0.17;
            let xl = r * theta.cos();
            let yl = r * theta.sin();
            let p = [
                tip.pos[0] + xl * t[0] + yl * n[0],
                tip.pos[1] + xl * t[1] + yl * n[1],
            ];
            let (_, grad_ana) = eval_branch_at_point(p, &tip, None);

            let (fxp, _) = eval_branch_at_point([p[0] + eps, p[1]], &tip, None);
            let (fxm, _) = eval_branch_at_point([p[0] - eps, p[1]], &tip, None);
            let (fyp, _) = eval_branch_at_point([p[0], p[1] + eps], &tip, None);
            let (fym, _) = eval_branch_at_point([p[0], p[1] - eps], &tip, None);

            for a in 0..4 {
                let fd_x = (fxp[a] - fxm[a]) / (2.0 * eps);
                let fd_y = (fyp[a] - fym[a]) / (2.0 * eps);
                assert!(
                    (grad_ana[a][0] - fd_x).abs() < 1e-7,
                    "F_{} d/dX mismatch at theta={theta}: ana={}, fd={fd_x}",
                    a + 1,
                    grad_ana[a][0]
                );
                assert!(
                    (grad_ana[a][1] - fd_y).abs() < 1e-7,
                    "F_{} d/dY mismatch at theta={theta}: ana={}, fd={fd_y}",
                    a + 1,
                    grad_ana[a][1]
                );
            }
        }
        // Check discontinuity of F_1 across theta = +-pi
        let f_pos = branch_functions(0.25, PI);
        let f_neg = branch_functions(0.25, -PI);
        assert!((f_pos[0] - 0.5).abs() < 1e-14);
        assert!((f_neg[0] + 0.5).abs() < 1e-14);
        assert!(f_pos[1].abs() < 1e-14 && f_neg[1].abs() < 1e-14);
    }
}
