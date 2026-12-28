//! Planar MITC8, using the mixed tensor interpolation of Dvorkin & Bathe
//! (1986). The constant shell normal permits all in-layer projections to
//! be performed in the same orthonormal 2D frame.
use super::{jacobian_2d, quad8_shape, shell_geom_error, Quad8ShellGeometry, DEGENERATE_SHELL_TOL};
use crate::quad4::GAUSS_1D_2PT as G;
use kernel::telemetry::KernelResult;
use kits::variational::Quad8Formulation;

type Layer = [[f64; 16]; 3];
type Shear = [[f64; 24]; 2];
type Rows = [[f64; 48]; 3];
const LAYER: [(f64, f64); 8] = [
    (-G, -G),
    (G, -G),
    (G, G),
    (-G, G),
    (0., -G),
    (G, 0.),
    (0., G),
    (-G, 0.),
];
// Each shear field has four boundary samples and one interior coefficient
// obtained from a pair of compatible covariant strains at ±G.
const SHEAR: [(f64, f64); 6] = [(-G, -1.), (G, -1.), (G, 1.), (-G, 1.), (-G, 0.), (G, 0.)];

impl Quad8ShellGeometry {
    /// Select a shell formulation before computing any element operators.
    pub fn with_formulation(mut self, form: Quad8Formulation) -> KernelResult<Self> {
        if form == Quad8Formulation::Mitc8 {
            let radius = self
                .local_xy
                .iter()
                .map(|p| p[0].hypot(p[1]))
                .fold(0., f64::max);
            if self.local_z.iter().any(|z| z.abs() > 1e-12 * radius) {
                return Err(shell_geom_error(
                    "Planar MITC8 requires coplanar nodes; curved shell directors are unavailable",
                    self.elem_id,
                    self.external_elem_id,
                ));
            }
            for (r, s) in LAYER
                .into_iter()
                .chain(SHEAR)
                .chain(SHEAR.map(|(r, s)| (s, r)))
            {
                let n = quad8_shape(r, s);
                let (det, _) = jacobian_2d(&n.dn_dxi, &n.dn_deta, &self.local_xy);
                if !det.is_finite() || det <= DEGENERATE_SHELL_TOL {
                    return Err(shell_geom_error(
                        format!("Invalid MITC8 Jacobian at tying point ({r}, {s})"),
                        self.elem_id,
                        self.external_elem_id,
                    ));
                }
            }
        }
        self.formulation = form;
        Ok(self)
    }
}

pub(crate) struct Mitc8 {
    layer: [Layer; 8],
    shear: [[Shear; 5]; 2],
}

fn tangent(geom: &Quad8ShellGeometry, derivative: &[f64; 8]) -> [f64; 2] {
    [0, 1].map(|k| {
        derivative
            .iter()
            .zip(&geom.local_xy)
            .map(|(d, p)| d * p[k])
            .sum()
    })
}

impl Mitc8 {
    pub(crate) fn new(geom: &Quad8ShellGeometry) -> Option<Self> {
        if geom.formulation != Quad8Formulation::Mitc8 {
            return None;
        }
        let mut layer = LAYER.map(|(r, s)| {
            let n = quad8_shape(r, s);
            let (_, inv) = jacobian_2d(&n.dn_dxi, &n.dn_deta, &geom.local_xy);
            let mut b = [[0.; 16]; 3];
            for i in 0..8 {
                let [dx, dy] = inv.map(|[x, y]| x * n.dn_dxi[i] + y * n.dn_deta[i]);
                b[0][2 * i] = dx;
                b[1][2 * i + 1] = dy;
                b[2][2 * i] = dy;
                b[2][2 * i + 1] = dx;
            }
            b
        });
        // Project only the retained normal component of the compatible
        // strain onto the average of the neighbouring corner tensors:
        // E_mid = E_avg + (n . (E_compat - E_avg) . n) n ⊗ n.
        for i in 0..4 {
            let (r, s) = LAYER[4 + i];
            let shape = quad8_shape(r, s);
            let [x, y] = tangent(
                geom,
                if i % 2 == 0 {
                    &shape.dn_deta
                } else {
                    &shape.dn_dxi
                },
            );
            let norm = x.hypot(y);
            let (x, y) = (x / norm, y / norm);
            for c in 0..16 {
                let avg = [0, 1, 2].map(|k| 0.5 * (layer[i][k][c] + layer[(i + 1) % 4][k][c]));
                let [xx, yy, xy] = [0, 1, 2].map(|k| layer[4 + i][k][c] - avg[k]);
                let delta = x * x * xx + y * y * yy + x * y * xy;
                for (k, f) in [x * x, y * y, 2. * x * y].into_iter().enumerate() {
                    layer[4 + i][k][c] = avg[k] + f * delta;
                }
            }
        }
        let shear = [0, 1].map(|axis| {
            let mut samples = [[[0.; 24]; 2]; 5];
            for (i, (r, s)) in SHEAR.into_iter().enumerate() {
                let n = if axis == 0 {
                    quad8_shape(r, s)
                } else {
                    quad8_shape(s, r)
                };
                let deriv = if axis == 0 { &n.dn_dxi } else { &n.dn_deta };
                let [x, y] = tangent(geom, deriv);
                let basis = if i < 4 { n } else { quad8_shape(0., 0.) };
                let (_, inv) = jacobian_2d(&basis.dn_dxi, &basis.dn_deta, &geom.local_xy);
                for k in 0..2 {
                    let factor = inv[k][axis] * if i < 4 { 1. } else { 0.5 };
                    let row = &mut samples[i.min(4)][k];
                    for j in 0..8 {
                        row[3 * j] += factor * deriv[j];
                        row[3 * j + 1] -= factor * y * n.n[j];
                        row[3 * j + 2] += factor * x * n.n[j];
                    }
                }
            }
            samples
        });
        Some(Self { layer, shear })
    }

    pub(crate) fn in_layer(&self, r: f64, s: f64) -> (Rows, Rows) {
        let weights = quad8_shape(r / G, s / G).n;
        let mut bm = [[0.; 48]; 3];
        let mut bb = [[0.; 48]; 3];
        for (sample, w) in self.layer.iter().zip(weights) {
            for k in 0..3 {
                for i in 0..8 {
                    let x = w * sample[k][2 * i];
                    let y = w * sample[k][2 * i + 1];
                    bm[k][6 * i] += x;
                    bm[k][6 * i + 1] += y;
                    bb[k][6 * i + 4] += x;
                    bb[k][6 * i + 3] -= y;
                }
            }
        }
        (bm, bb)
    }

    pub(crate) fn strains(&self, r: f64, s: f64, u: &[f64; 48]) -> ([f64; 3], [f64; 3]) {
        let (bm, bb) = self.in_layer(r, s);
        let eval = |b: Rows| b.map(|row| row.iter().zip(u).map(|(v, u)| v * u).sum());
        (eval(bm), eval(bb))
    }

    pub(super) fn shear(&self, r: f64, s: f64) -> [[f64; 48]; 2] {
        let mut bs = [[0.; 48]; 2];
        for (samples, (x, y)) in self.shear.iter().zip([(r / G, s), (s / G, r)]) {
            let bubble = (1. - x * x) * (1. - y * y);
            let corners = crate::quad4::quad4_shape(x, y).n.map(|w| w - 0.25 * bubble);
            for (sample, w) in samples.iter().zip(corners.into_iter().chain([bubble])) {
                for k in 0..2 {
                    for i in 0..8 {
                        for j in 0..3 {
                            bs[k][6 * i + j + 2] += w * sample[k][3 * i + j];
                        }
                    }
                }
            }
        }
        bs
    }
}
