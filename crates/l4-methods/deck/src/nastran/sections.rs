//! NASTRAN standard cross-section property library (`PBARL` / `PBEAML`).
//!
//! Computes exact `(A, I1, I2, I12, J, K1, K2)` following MSC NASTRAN QRG conventions:
//! - Plane 1 (`y` along local `e2`): `I1 = ∫ y^2 dA`
//! - Plane 2 (`z` along local `e3`): `I2 = ∫ z^2 dA`
//! - Product of inertia: `I12 = ∫ y z dA`

use std::f64::consts::PI;

/// Computed beam cross-section properties for a `PBARL` / `PBEAML` shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StandardSectionProps {
    pub area: f64,
    pub i1: f64,
    pub i2: f64,
    pub i12: f64,
    pub j: f64,
    pub k1: Option<f64>,
    pub k2: Option<f64>,
}

/// Returns the required number of dimension fields `DIM1..DIMn` for a NASTRAN `PBARL`/`PBEAML` `TYPE`.
pub fn required_dim_count(shape_type: &str) -> Option<usize> {
    match shape_type {
        "ROD" => Some(1),
        "TUBE" | "BAR" => Some(2),
        "HEXA" => Some(3),
        "BOX" | "I1" | "CHAN" | "CHAN1" | "CHAN2" | "T" | "T1" | "T2" | "L" | "H" | "Z"
        | "CROSS" | "HAT" => Some(4),
        "I" => Some(6),
        _ => None,
    }
}

/// Axis-aligned rectangle `[y_min, y_max] × [z_min, z_max]` in the cross-section `(y, z)` plane.
#[derive(Debug, Clone, Copy)]
struct Rect {
    y0: f64,
    y1: f64,
    z0: f64,
    z1: f64,
}

impl Rect {
    fn new(y0: f64, y1: f64, z0: f64, z1: f64) -> Self {
        Self { y0, y1, z0, z1 }
    }
}

/// Exact parallel-axis-theorem properties `(A, I1, I2, I12)` for a disjoint union of axis-aligned rectangles.
fn rect_union_properties(rects: &[Rect]) -> (f64, f64, f64, f64) {
    let mut area = 0.0;
    let mut sum_ay = 0.0;
    let mut sum_az = 0.0;
    for r in rects {
        let dy = r.y1 - r.y0;
        let dz = r.z1 - r.z0;
        let a = dy * dz;
        let yc = 0.5 * (r.y0 + r.y1);
        let zc = 0.5 * (r.z0 + r.z1);
        area += a;
        sum_ay += a * yc;
        sum_az += a * zc;
    }
    if area <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let yc_tot = sum_ay / area;
    let zc_tot = sum_az / area;

    let mut i1 = 0.0;
    let mut i2 = 0.0;
    let mut i12 = 0.0;
    for r in rects {
        let dy = r.y1 - r.y0;
        let dz = r.z1 - r.z0;
        let a = dy * dz;
        let yc = 0.5 * (r.y0 + r.y1) - yc_tot;
        let zc = 0.5 * (r.z0 + r.z1) - zc_tot;
        i1 += dz * dy * dy * dy / 12.0 + a * yc * yc;
        i2 += dy * dz * dz * dz / 12.0 + a * zc * zc;
        i12 += a * yc * zc;
    }
    // Suppress sub-machine-epsilon noise on symmetric cross-sections
    if i12.abs() <= 1e-14 * (i1 * i2).sqrt().max(1e-30) {
        i12 = 0.0;
    }
    (area, i1, i2, i12)
}

/// MSC NASTRAN QRG / Roark torsional constant `J` for a solid `w × h` rectangle.
fn rect_torsion_j(w: f64, h: f64) -> f64 {
    let (a, b) = if w >= h { (w, h) } else { (h, w) };
    if a <= 0.0 || b <= 0.0 {
        return 0.0;
    }
    let r = b / a;
    a * b * b * b * (1.0 / 3.0 - 0.21 * r * (1.0 - r.powi(4) / 12.0))
}

/// Computes exact NASTRAN QRG `PBARL` / `PBEAML` section properties for `shape_type` and `dims`.
pub fn compute_standard_section(
    shape_type: &str,
    dims: &[f64],
) -> Result<StandardSectionProps, String> {
    let expected = required_dim_count(shape_type)
        .ok_or_else(|| format!("unsupported PBARL/PBEAML cross-section type `{shape_type}`"))?;
    if dims.len() < expected {
        return Err(format!(
            "PBARL/PBEAML `{shape_type}` requires {expected} dimensions, got {}",
            dims.len()
        ));
    }
    let d = &dims[..expected];
    if d.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(format!(
            "PBARL/PBEAML `{shape_type}` has negative or non-finite dimensions {d:?}"
        ));
    }

    match shape_type {
        "ROD" => {
            let r = d[0];
            if r <= 0.0 {
                return Err("ROD requires DIM1 (radius) > 0".to_string());
            }
            let a = PI * r * r;
            let i = 0.25 * PI * r * r * r * r;
            Ok(StandardSectionProps {
                area: a,
                i1: i,
                i2: i,
                i12: 0.0,
                j: 2.0 * i,
                k1: Some(0.9),
                k2: Some(0.9),
            })
        }
        "TUBE" => {
            let ro = d[0];
            let ri = d[1];
            if ro <= 0.0 || ri >= ro {
                return Err(format!(
                    "TUBE requires 0 <= DIM2 ({ri}) < DIM1 ({ro})"
                ));
            }
            let a = PI * (ro * ro - ri * ri);
            let i = 0.25 * PI * (ro.powi(4) - ri.powi(4));
            let k = if ri <= 0.0 { 0.9 } else { 0.5 };
            Ok(StandardSectionProps {
                area: a,
                i1: i,
                i2: i,
                i12: 0.0,
                j: 2.0 * i,
                k1: Some(k),
                k2: Some(k),
            })
        }
        "BAR" => {
            let w = d[0]; // width along z (Plane 2)
            let h = d[1]; // height along y (Plane 1)
            if w <= 0.0 || h <= 0.0 {
                return Err(format!("BAR requires DIM1 ({w}) > 0 and DIM2 ({h}) > 0"));
            }
            let a = w * h;
            let i1 = w * h * h * h / 12.0;
            let i2 = h * w * w * w / 12.0;
            let j = rect_torsion_j(w, h);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12: 0.0,
                j,
                k1: Some(5.0 / 6.0),
                k2: Some(5.0 / 6.0),
            })
        }
        "BOX" => {
            let (w, h, th, tv) = (d[0], d[1], d[2], d[3]);
            let wi = w - 2.0 * tv;
            let hi = h - 2.0 * th;
            if w <= 0.0 || h <= 0.0 || th <= 0.0 || tv <= 0.0 || wi < 0.0 || hi < 0.0 {
                return Err(format!("BOX has invalid dimensions {d:?}"));
            }
            let a = w * h - wi * hi;
            let i1 = (w * h.powi(3) - wi * hi.powi(3)) / 12.0;
            let i2 = (h * w.powi(3) - hi * wi.powi(3)) / 12.0;
            let denom = w * tv + h * th - tv * tv - th * th;
            let j = if denom > 0.0 && wi > 0.0 && hi > 0.0 {
                2.0 * th * tv * (w - tv).powi(2) * (h - th).powi(2) / denom
            } else {
                rect_torsion_j(w, h)
            };
            let k1 = (2.0 * tv * h / a).min(1.0);
            let k2 = (2.0 * th * w / a).min(1.0);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12: 0.0,
                j,
                k1: Some(k1),
                k2: Some(k2),
            })
        }
        "I" => {
            let (h, b_bot, b_top, tw, t_bot, t_top) = (d[0], d[1], d[2], d[3], d[4], d[5]);
            let h_web = h - t_bot - t_top;
            if h <= 0.0 || b_bot <= 0.0 || b_top <= 0.0 || tw <= 0.0 || t_bot <= 0.0 || t_top <= 0.0 || h_web < 0.0 {
                return Err(format!("I section has invalid dimensions {d:?}"));
            }
            let rects = [
                Rect::new(0.0, t_bot, -0.5 * b_bot, 0.5 * b_bot),
                Rect::new(t_bot, h - t_top, -0.5 * tw, 0.5 * tw),
                Rect::new(h - t_top, h, -0.5 * b_top, 0.5 * b_top),
            ];
            let (a, i1, i2, i12) = rect_union_properties(&rects);
            let j = (b_bot * t_bot.powi(3) + b_top * t_top.powi(3) + h_web * tw.powi(3)) / 3.0;
            let k1 = (h_web * tw / a).clamp(1e-6, 1.0);
            let k2 = ((5.0 / 6.0) * (b_bot * t_bot + b_top * t_top) / a).clamp(1e-6, 1.0);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12,
                j,
                k1: Some(k1),
                k2: Some(k2),
            })
        }
        "I1" => {
            let (b_gap, tw, h_in, h_all) = (d[0], d[1], d[2], d[3]);
            let tf = 0.5 * (h_all - h_in);
            let bf = b_gap + tw;
            if bf <= 0.0 || tw <= 0.0 || h_in < 0.0 || tf <= 0.0 {
                return Err(format!("I1 section has invalid dimensions {d:?}"));
            }
            let rects = [
                Rect::new(0.0, tf, -0.5 * bf, 0.5 * bf),
                Rect::new(tf, h_all - tf, -0.5 * tw, 0.5 * tw),
                Rect::new(h_all - tf, h_all, -0.5 * bf, 0.5 * bf),
            ];
            let (a, i1, i2, i12) = rect_union_properties(&rects);
            let j = (2.0 * bf * tf.powi(3) + h_in * tw.powi(3)) / 3.0;
            let k1 = (h_in * tw / a).clamp(1e-6, 1.0);
            let k2 = ((5.0 / 6.0) * (2.0 * bf * tf) / a).clamp(1e-6, 1.0);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12,
                j,
                k1: Some(k1),
                k2: Some(k2),
            })
        }
        "CHAN" => {
            let (w, h, tw, tf) = (d[0], d[1], d[2], d[3]);
            let h_web = h - 2.0 * tf;
            if w <= 0.0 || h <= 0.0 || tw <= 0.0 || tf <= 0.0 || h_web < 0.0 || tw > w {
                return Err(format!("CHAN section has invalid dimensions {d:?}"));
            }
            let rects = [
                Rect::new(0.0, tf, 0.0, w),
                Rect::new(tf, h - tf, 0.0, tw),
                Rect::new(h - tf, h, 0.0, w),
            ];
            let (a, i1, i2, i12) = rect_union_properties(&rects);
            // NASTRAN QRG / MYSTRAN open channel torsion factor (1.12)
            let j = 1.12 * (2.0 * w * tf.powi(3) + h_web * tw.powi(3)) / 3.0;
            let k1 = (h_web * tw / a).clamp(1e-6, 1.0);
            let k2 = ((5.0 / 6.0) * (2.0 * w * tf) / a).clamp(1e-6, 1.0);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12,
                j,
                k1: Some(k1),
                k2: Some(k2),
            })
        }
        "CHAN1" => {
            let (b_out, tw, h_in, h_all) = (d[0], d[1], d[2], d[3]);
            let tf = 0.5 * (h_all - h_in);
            let w = b_out + tw;
            if w <= 0.0 || tw <= 0.0 || h_in < 0.0 || tf <= 0.0 {
                return Err(format!("CHAN1 section has invalid dimensions {d:?}"));
            }
            let rects = [
                Rect::new(0.0, tf, 0.0, w),
                Rect::new(tf, h_all - tf, 0.0, tw),
                Rect::new(h_all - tf, h_all, 0.0, w),
            ];
            let (a, i1, i2, i12) = rect_union_properties(&rects);
            let j = (2.0 * w * tf.powi(3) + h_in * tw.powi(3)) / 3.0;
            let k1 = (h_in * tw / a).clamp(1e-6, 1.0);
            let k2 = ((5.0 / 6.0) * (2.0 * w * tf) / a).clamp(1e-6, 1.0);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12,
                j,
                k1: Some(k1),
                k2: Some(k2),
            })
        }
        "CHAN2" => {
            let (tf, tw, h, w) = (d[0], d[1], d[2], d[3]);
            let w_in = w - 2.0 * tf;
            if tf <= 0.0 || tw <= 0.0 || h <= tw || w_in < 0.0 {
                return Err(format!("CHAN2 section has invalid dimensions {d:?}"));
            }
            let rects = [
                Rect::new(0.0, tw, 0.0, w),
                Rect::new(tw, h, 0.0, tf),
                Rect::new(tw, h, w - tf, w),
            ];
            let (a, i1, i2, i12) = rect_union_properties(&rects);
            let j = (w * tw.powi(3) + 2.0 * (h - tw) * tf.powi(3)) / 3.0;
            let k1 = ((5.0 / 6.0) * (2.0 * (h - tw) * tf) / a).clamp(1e-6, 1.0);
            let k2 = (w * tw / a).clamp(1e-6, 1.0);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12,
                j,
                k1: Some(k1),
                k2: Some(k2),
            })
        }
        "T" | "T2" => {
            let (wf, h, tf, tw) = (d[0], d[1], d[2], d[3]);
            let hw = h - tf;
            if wf <= 0.0 || h <= 0.0 || tf <= 0.0 || tw <= 0.0 || hw < 0.0 || tw > wf {
                return Err(format!("{shape_type} section has invalid dimensions {d:?}"));
            }
            let rects = if shape_type == "T" {
                [
                    Rect::new(h - tf, h, -0.5 * wf, 0.5 * wf),
                    Rect::new(0.0, h - tf, -0.5 * tw, 0.5 * tw),
                ]
            } else {
                [
                    Rect::new(0.0, tf, -0.5 * wf, 0.5 * wf),
                    Rect::new(tf, h, -0.5 * tw, 0.5 * tw),
                ]
            };
            let (a, i1, i2, i12) = rect_union_properties(&rects);
            let j = (wf * tf.powi(3) + hw * tw.powi(3)) / 3.0;
            let k1 = (hw * tw / a).clamp(1e-6, 1.0);
            let k2 = ((5.0 / 6.0) * wf * tf / a).clamp(1e-6, 1.0);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12,
                j,
                k1: Some(k1),
                k2: Some(k2),
            })
        }
        "T1" => {
            let (h_all, b_foot, tw, tf) = (d[0], d[1], d[2], d[3]);
            if h_all <= 0.0 || b_foot <= 0.0 || tw <= 0.0 || tf <= 0.0 || tw > h_all {
                return Err(format!("T1 section has invalid dimensions {d:?}"));
            }
            let rects = [
                Rect::new(-0.5 * h_all, 0.5 * h_all, 0.0, tf),
                Rect::new(-0.5 * tw, 0.5 * tw, tf, tf + b_foot),
            ];
            let (a, i1, i2, i12) = rect_union_properties(&rects);
            let j = (h_all * tf.powi(3) + b_foot * tw.powi(3)) / 3.0;
            let k1 = ((5.0 / 6.0) * h_all * tf / a).clamp(1e-6, 1.0);
            let k2 = (b_foot * tw / a).clamp(1e-6, 1.0);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12,
                j,
                k1: Some(k1),
                k2: Some(k2),
            })
        }
        "L" => {
            let (wf, h, tf, tw) = (d[0], d[1], d[2], d[3]);
            let hw = h - tf;
            if wf <= 0.0 || h <= 0.0 || tf <= 0.0 || tw <= 0.0 || hw < 0.0 || tw > wf {
                return Err(format!("L section has invalid dimensions {d:?}"));
            }
            let rects = [
                Rect::new(0.0, tf, 0.0, wf),
                Rect::new(tf, h, 0.0, tw),
            ];
            let (a, i1, i2, i12) = rect_union_properties(&rects);
            let j = (wf * tf.powi(3) + hw * tw.powi(3)) / 3.0;
            let k1 = (hw * tw / a).clamp(1e-6, 1.0);
            let k2 = (wf * tf / a).clamp(1e-6, 1.0);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12,
                j,
                k1: Some(k1),
                k2: Some(k2),
            })
        }
        "H" => {
            let (w_in, w_out, h_all, h_in) = (d[0], d[1], d[2], d[3]);
            let tf = 0.5 * w_out;
            let tw = h_all - h_in;
            if w_in <= 0.0 || tf <= 0.0 || h_all <= 0.0 || tw <= 0.0 || h_in < 0.0 {
                return Err(format!("H section has invalid dimensions {d:?}"));
            }
            let half_w = 0.5 * w_in + tf;
            let rects = [
                Rect::new(-0.5 * h_all, 0.5 * h_all, -half_w, -0.5 * w_in),
                Rect::new(-0.5 * tw, 0.5 * tw, -0.5 * w_in, 0.5 * w_in),
                Rect::new(-0.5 * h_all, 0.5 * h_all, 0.5 * w_in, half_w),
            ];
            let (a, i1, i2, i12) = rect_union_properties(&rects);
            let j = (2.0 * h_all * tf.powi(3) + w_in * tw.powi(3)) / 3.0;
            let k1 = ((5.0 / 6.0) * 2.0 * h_all * tf / a).clamp(1e-6, 1.0);
            let k2 = (w_in * tw / a).clamp(1e-6, 1.0);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12,
                j,
                k1: Some(k1),
                k2: Some(k2),
            })
        }
        "Z" => {
            let (b_foot, tw, h_in, h_all) = (d[0], d[1], d[2], d[3]);
            let tf = 0.5 * (h_all - h_in);
            if b_foot <= 0.0 || tw <= 0.0 || h_in < 0.0 || tf <= 0.0 {
                return Err(format!("Z section has invalid dimensions {d:?}"));
            }
            let rects = [
                Rect::new(0.0, tf, -0.5 * tw - b_foot, 0.5 * tw),
                Rect::new(tf, h_all - tf, -0.5 * tw, 0.5 * tw),
                Rect::new(h_all - tf, h_all, -0.5 * tw, 0.5 * tw + b_foot),
            ];
            let (a, i1, i2, i12) = rect_union_properties(&rects);
            let j = (2.0 * (b_foot + tw) * tf.powi(3) + h_in * tw.powi(3)) / 3.0;
            let k1 = (h_in * tw / a).clamp(1e-6, 1.0);
            let k2 = ((5.0 / 6.0) * 2.0 * (b_foot + tw) * tf / a).clamp(1e-6, 1.0);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12,
                j,
                k1: Some(k1),
                k2: Some(k2),
            })
        }
        "CROSS" => {
            let (b_arm_2x, tv, h_all, th) = (d[0], d[1], d[2], d[3]);
            let arm = 0.5 * b_arm_2x;
            if arm <= 0.0 || tv <= 0.0 || h_all <= 0.0 || th <= 0.0 || th > h_all {
                return Err(format!("CROSS section has invalid dimensions {d:?}"));
            }
            let rects = [
                Rect::new(-0.5 * h_all, 0.5 * h_all, -0.5 * tv, 0.5 * tv),
                Rect::new(-0.5 * th, 0.5 * th, -0.5 * tv - arm, -0.5 * tv),
                Rect::new(-0.5 * th, 0.5 * th, 0.5 * tv, 0.5 * tv + arm),
            ];
            let (a, i1, i2, i12) = rect_union_properties(&rects);
            let j = (h_all * tv.powi(3) + b_arm_2x * th.powi(3)) / 3.0;
            let k1 = (h_all * tv / a).clamp(1e-6, 1.0);
            let k2 = ((b_arm_2x + tv) * th / a).clamp(1e-6, 1.0);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12,
                j,
                k1: Some(k1),
                k2: Some(k2),
            })
        }
        "HEXA" => {
            let (w_tri, w_all, h_all) = (d[0], d[1], d[2]);
            let w_c = w_all - 2.0 * w_tri;
            if w_all <= 0.0 || h_all <= 0.0 || w_c < 0.0 {
                return Err(format!("HEXA section has invalid dimensions {d:?}"));
            }
            let a = (w_all - w_tri) * h_all;
            let i1 = (w_all - 1.5 * w_tri) * h_all.powi(3) / 12.0;
            let a_tri = 0.5 * w_tri * h_all;
            let zc_tri = 0.5 * w_c + w_tri / 3.0;
            let i2 = h_all * w_c.powi(3) / 12.0
                + 2.0 * (h_all * w_tri.powi(3) / 36.0 + a_tri * zc_tri * zc_tri);
            let j = a.powi(4) / (4.0 * PI * PI * (i1 + i2));
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12: 0.0,
                j,
                k1: Some(5.0 / 6.0),
                k2: Some(5.0 / 6.0),
            })
        }
        "HAT" => {
            let (h_all, t, w_mid, b_foot) = (d[0], d[1], d[2], d[3]);
            let hw = h_all - t;
            if h_all <= 0.0 || t <= 0.0 || hw <= 0.0 || w_mid <= 2.0 * t || b_foot < 0.0 {
                return Err(format!("HAT section has invalid dimensions {d:?}"));
            }
            let half_m = 0.5 * w_mid;
            let rects = [
                Rect::new(h_all - t, h_all, -half_m, half_m),
                Rect::new(0.0, h_all - t, -half_m, -half_m + t),
                Rect::new(0.0, h_all - t, half_m - t, half_m),
                Rect::new(0.0, t, -half_m - b_foot, -half_m),
                Rect::new(0.0, t, half_m, half_m + b_foot),
            ];
            let (a, i1, i2, i12) = rect_union_properties(&rects);
            let total_len = w_mid + 2.0 * hw + 2.0 * b_foot;
            let j = total_len * t.powi(3) / 3.0;
            let k1 = (2.0 * hw * t / a).clamp(1e-6, 1.0);
            let k2 = ((w_mid + 2.0 * b_foot) * t / a).clamp(1e-6, 1.0);
            Ok(StandardSectionProps {
                area: a,
                i1,
                i2,
                i12,
                j,
                k1: Some(k1),
                k2: Some(k2),
            })
        }
        other => Err(format!("unsupported PBARL/PBEAML cross-section type `{other}`")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pbarl_standard_shapes_match_mystran_golden_values() {
        // Exact values verified from MYSTRAN `NAS S30 beam section shapes no shear_2.F06`:
        let cases: &[(&str, &[f64], (f64, f64, f64, f64))] = &[
            ("CHAN", &[0.1, 0.1, 0.01, 0.01], (2.8e-3, 4.493333e-6, 2.830476e-6, 1.045333e-7)),
            ("T", &[0.1, 0.11, 0.01, 0.01], (2.0e-3, 2.354167e-6, 8.416667e-7, 6.666667e-8)),
            ("I1", &[0.09, 0.01, 0.18, 0.2], (3.8e-3, 2.292667e-5, 1.681667e-6, 1.266667e-7)),
            ("BAR", &[0.2, 0.15], (3.0e-2, 5.625e-5, 1.0e-4, 1.214907e-4)),
            ("BOX", &[0.2, 0.3, 0.01, 0.01], (9.6e-3, 1.2072e-4, 6.392e-5, 1.265004e-4)),
            ("ROD", &[0.1], (3.141593e-2, 7.853982e-5, 7.853982e-5, 1.570796e-4)),
            ("TUBE", &[0.04, 0.01], (4.712389e-3, 2.002765e-6, 2.002765e-6, 4.005531e-6)),
        ];
        for &(shape, dims, (ea, ei1, ei2, ej)) in cases {
            let p = compute_standard_section(shape, dims).unwrap();
            assert!((p.area - ea).abs() / ea < 1e-5, "{shape} A: {} vs {ea}", p.area);
            assert!((p.i1 - ei1).abs() / ei1 < 1e-5, "{shape} I1: {} vs {ei1}", p.i1);
            assert!((p.i2 - ei2).abs() / ei2 < 1e-5, "{shape} I2: {} vs {ei2}", p.i2);
            assert!((p.j - ej).abs() / ej < 1e-5, "{shape} J: {} vs {ej}", p.j);
        }
    }
}
