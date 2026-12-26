//! Full-context `evaluate_target` scoring & mismatch rejection (§6.2 & §7.2-7.3)
//! plus `TrialTable` types for parallel `batch_evaluate`.

use std::collections::BTreeMap;

use kernel::data_plane::LocationTag;
use kernel::pass::VersionChain;
use kernel::session::{SnapshotId, ThreadBudgetPlan};
use kernel::telemetry::{DiagnosticError, KernelResult};
use kits::diagnostics::{LOC_ELEMENT_CENTER, LOC_GAUSS_POINT, LOC_NODE};
use kits::variational::PropertyId;
use plugin_io::{MemoryProbeSink, LOC_NODE_SMOOTHED};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::{control_error, control_error_code};
use crate::mutation::ModelMutation;
use crate::solver_runner::SubcaseResult;

/// Stress/field smoothing mode enforced strictly during target evaluation (§6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmoothingMode {
    Raw,
    PerPropertyGroup,
    GlobalAverage,
}

/// Strict reference context that MUST match the evaluated result before any score is computed (§6.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvaluationContext {
    pub units_tag: String,
    pub coord_frame: String,
    pub subcase_id: u32,
    pub step_id: u32,
    pub location: LocationTag,
    pub component_order: Vec<String>,
    pub smoothing_mode: SmoothingMode,
    /// Required and strictly validated when `smoothing_mode == SmoothingMode::PerPropertyGroup`.
    pub property_group: Option<u32>,
}

/// Three-tier validation tolerance level per §7.3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToleranceTier {
    L1,
    L2,
    L3,
}

/// Per-quantity tolerance criterion `|q - q*| <= abs_tol + rel_tol * |q*|` (§7.3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ToleranceSpec {
    /// Positive absolute tolerance `a > 0` (also governs zero-reference entries).
    pub abs_tol: f64,
    /// Non-negative relative tolerance `r >= 0`.
    pub rel_tol: f64,
    /// Reference magnitude floor `> 0`; `MaxRelErr` only includes entries with `|q*| >= ref_floor`.
    pub ref_floor: f64,
    pub tier: Option<ToleranceTier>,
}

impl ToleranceSpec {
    pub fn validate(&self) -> KernelResult<()> {
        if !self.abs_tol.is_finite() || self.abs_tol <= 0.0 {
            return Err(control_error(
                control_error_code::INVALID_MUTATION,
                format!("ToleranceSpec.abs_tol must be finite and > 0, got {}", self.abs_tol),
            ));
        }
        if !self.rel_tol.is_finite() || self.rel_tol < 0.0 {
            return Err(control_error(
                control_error_code::INVALID_MUTATION,
                format!("ToleranceSpec.rel_tol must be finite and >= 0, got {}", self.rel_tol),
            ));
        }
        if !self.ref_floor.is_finite() || self.ref_floor <= 0.0 {
            return Err(control_error(
                control_error_code::INVALID_MUTATION,
                format!(
                    "ToleranceSpec.ref_floor must be finite and > 0, got {}",
                    self.ref_floor
                ),
            ));
        }
        Ok(())
    }

    pub fn is_within(&self, actual: f64, reference: f64) -> bool {
        (actual - reference).abs() <= self.abs_tol + self.rel_tol * reference.abs()
    }
}

/// Single experimental or benchmark reference sample keyed by original external ID (`ExternalIdMap`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetSample {
    pub external_id: i64,
    /// Required when `location == GaussPoint` (0-based GP index within the element).
    pub gp_index: Option<usize>,
    /// Reference component values aligned with `EvaluationContext.component_order`.
    pub values: Vec<f64>,
}

/// Reference target for one physical quantity (e.g., `"displacement"`, `"reaction"`, `"stress_elem"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantityTarget {
    pub quantity_name: String,
    pub context: EvaluationContext,
    pub tolerance: ToleranceSpec,
    pub samples: Vec<TargetSample>,
    pub top_k: usize,
}

/// Complete golden benchmark / experimental calibration target bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoldenTarget {
    pub name: String,
    pub quantities: Vec<QuantityTarget>,
}

/// Physical interpretation of a deviation direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviationDirection {
    TooStiff,
    TooSoft,
    PositiveBias,
    NegativeBias,
    Exact,
}

/// Single entry in the Top-K deviation diagnostic report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopDeviation {
    pub external_id: i64,
    pub component: String,
    pub actual: f64,
    pub reference: f64,
    pub signed_delta: f64,
    pub abs_err: f64,
    pub rel_err: Option<f64>,
    pub direction: DeviationDirection,
    pub within_tolerance: bool,
}

/// Per-quantity evaluation report with RMSE, `MaxRelErr` (or `None` if all refs below floor),
/// zero-reference absolute stats, and Top-K deviations with direction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantityEvalReport {
    pub quantity_name: String,
    pub passed: bool,
    pub sample_count: usize,
    pub component_count: usize,
    pub rmse: f64,
    pub max_abs_err: f64,
    /// `None` (N/A) when no reference value meets `|q*| >= ref_floor` (§7.3).
    pub max_rel_err: Option<f64>,
    pub zero_ref_count: usize,
    pub zero_ref_max_abs_err: Option<f64>,
    pub overall_direction: DeviationDirection,
    pub top_k_deviations: Vec<TopDeviation>,
}

/// Complete evaluation report for a `GoldenTarget`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetEvalReport {
    pub target_name: String,
    pub passed: bool,
    pub quantities: Vec<QuantityEvalReport>,
}

/// Evaluates `result` against `golden` by aligning samples via `ExternalIdMap` and strictly
/// validating `(units_tag, coord_frame, subcase/step, location, component_order, smoothing_mode,
/// property_group)`.
///
/// Refuses to score and returns a detailed `EVALUATION_CONTEXT_MISMATCH` diagnostic if ANY
/// context field is missing, ambiguous, or mismatched (§6.2).
pub fn evaluate_target(
    result: &SubcaseResult,
    golden: &GoldenTarget,
) -> KernelResult<TargetEvalReport> {
    evaluate_target_for_step(result, 0, golden)
}

/// Same as `evaluate_target` with an explicit `step_id` (0 for linear SOL 101 subcases).
pub fn evaluate_target_for_step(
    result: &SubcaseResult,
    actual_step_id: u32,
    golden: &GoldenTarget,
) -> KernelResult<TargetEvalReport> {
    if golden.quantities.is_empty() {
        return Err(control_error(
            control_error_code::INVALID_MUTATION,
            format!("GoldenTarget '{}' has no quantities to evaluate", golden.name),
        ));
    }

    let mut reports = Vec::with_capacity(golden.quantities.len());
    let mut all_passed = true;

    for qty in &golden.quantities {
        let rep = evaluate_single_quantity(result, actual_step_id, qty)?;
        all_passed &= rep.passed;
        reports.push(rep);
    }

    Ok(TargetEvalReport {
        target_name: golden.name.clone(),
        passed: all_passed,
        quantities: reports,
    })
}

fn evaluate_single_quantity(
    result: &SubcaseResult,
    actual_step_id: u32,
    qty: &QuantityTarget,
) -> KernelResult<QuantityEvalReport> {
    qty.tolerance.validate()?;
    if qty.samples.is_empty() {
        return Err(control_error(
            control_error_code::INVALID_MUTATION,
            format!(
                "QuantityTarget '{}' contains no reference samples",
                qty.quantity_name
            ),
        ));
    }

    let ctx = &qty.context;
    let mut mismatches: BTreeMap<String, Value> = BTreeMap::new();

    // 1. Validate units_tag (strictly non-empty and exact match).
    match &result.units_tag {
        Some(actual_u) if actual_u == &ctx.units_tag && !ctx.units_tag.is_empty() => {}
        other => {
            mismatches.insert(
                "units_tag".to_string(),
                json!({ "expected": ctx.units_tag, "actual": other }),
            );
        }
    }

    // 2. Validate coord_frame.
    if result.coord_frame != ctx.coord_frame || ctx.coord_frame.is_empty() {
        mismatches.insert(
            "coord_frame".to_string(),
            json!({ "expected": ctx.coord_frame, "actual": result.coord_frame }),
        );
    }

    // 3. Validate subcase_id and step_id.
    if result.subcase_id != ctx.subcase_id {
        mismatches.insert(
            "subcase_id".to_string(),
            json!({ "expected": ctx.subcase_id, "actual": result.subcase_id }),
        );
    }
    if actual_step_id != ctx.step_id {
        mismatches.insert(
            "step_id".to_string(),
            json!({ "expected": ctx.step_id, "actual": actual_step_id }),
        );
    }

    // 4. Resolve source field, canonical location, canonical component order, and smoothing mode.
    let field_resolution = resolve_result_field(result, qty, &mut mismatches);

    if !mismatches.is_empty() {
        return Err(control_error(
            control_error_code::EVALUATION_CONTEXT_MISMATCH,
            format!(
                "Evaluation context mismatch for quantity '{}': refusing to score ({} mismatched field(s): {})",
                qty.quantity_name,
                mismatches.len(),
                mismatches.keys().cloned().collect::<Vec<_>>().join(", ")
            ),
        )
        .with_context_str("quantity_name", &qty.quantity_name)
        .with_context("mismatches", Value::Object(mismatches.into_iter().collect())));
    }

    let (field_slice, stride, is_node_carrier, gpe_opt) = field_resolution?;

    let is_disp_quantity = matches!(
        qty.quantity_name.as_str(),
        "displacement" | "u" | "disp"
    );

    let mut sum_sq = 0.0_f64;
    let mut total_entries = 0usize;
    let mut max_abs_err = 0.0_f64;
    let mut max_rel_err: Option<f64> = None;
    let mut zero_ref_count = 0usize;
    let mut zero_ref_max_abs: Option<f64> = None;
    let mut all_within_tol = true;
    let mut all_devs: Vec<TopDeviation> = Vec::with_capacity(qty.samples.len() * ctx.component_order.len());
    let mut stiffer_votes = 0usize;
    let mut softer_votes = 0usize;
    let mut pos_votes = 0usize;
    let mut neg_votes = 0usize;

    for sample in &qty.samples {
        if sample.values.len() != ctx.component_order.len() {
            return Err(control_error(
                control_error_code::EVALUATION_CONTEXT_MISMATCH,
                format!(
                    "Sample for external_id {} has {} values, expected {} matching component_order",
                    sample.external_id,
                    sample.values.len(),
                    ctx.component_order.len()
                ),
            ));
        }
        if sample.values.iter().any(|v| !v.is_finite()) {
            return Err(control_error(
                "NON_FINITE_VALUE",
                format!(
                    "Non-finite reference value in sample for external_id {}",
                    sample.external_id
                ),
            ));
        }

        let tuple_idx = if is_node_carrier {
            result
                .external_ids
                .internal_node_id(sample.external_id)
                .ok_or_else(|| {
                    control_error(
                        control_error_code::ENTITY_NOT_FOUND,
                        format!(
                            "External node ID {} not found in ExternalIdMap during evaluate_target",
                            sample.external_id
                        ),
                    )
                    .with_context_i64("external_node_id", sample.external_id)
                })?
                .0
        } else {
            let elem_idx = result
                .external_ids
                .internal_elem_id(sample.external_id)
                .ok_or_else(|| {
                    control_error(
                        control_error_code::ENTITY_NOT_FOUND,
                        format!(
                            "External element ID {} not found in ExternalIdMap during evaluate_target",
                            sample.external_id
                        ),
                    )
                    .with_context_i64("external_elem_id", sample.external_id)
                })?
                .0;
            if let Some(gpe) = gpe_opt {
                let gp = sample.gp_index.ok_or_else(|| {
                    control_error(
                        control_error_code::EVALUATION_CONTEXT_MISMATCH,
                        format!(
                            "GaussPoint sample for external_elem_id {} missing gp_index",
                            sample.external_id
                        ),
                    )
                })?;
                if gp >= gpe {
                    return Err(control_error(
                        control_error_code::ENTITY_NOT_FOUND,
                        format!("gp_index {gp} out of bounds (gauss_points_per_elem = {gpe})"),
                    ));
                }
                elem_idx * gpe + gp
            } else {
                elem_idx
            }
        };

        let base_offset = tuple_idx * stride;
        if base_offset + ctx.component_order.len() > field_slice.len() {
            return Err(control_error(
                control_error_code::ENTITY_NOT_FOUND,
                format!(
                    "Field slice index out of bounds for external_id {} (tuple {})",
                    sample.external_id, tuple_idx
                ),
            ));
        }

        for (c_idx, (comp_name, &ref_val)) in ctx
            .component_order
            .iter()
            .zip(sample.values.iter())
            .enumerate()
        {
            let act_val = field_slice[base_offset + c_idx];
            if !act_val.is_finite() {
                return Err(control_error(
                    "NON_FINITE_VALUE",
                    format!(
                        "Non-finite actual value for external_id {} component '{}'",
                        sample.external_id, comp_name
                    ),
                ));
            }

            let signed_delta = act_val - ref_val;
            let abs_err = signed_delta.abs();
            sum_sq += abs_err * abs_err;
            total_entries += 1;
            max_abs_err = max_abs_err.max(abs_err);

            let rel_err = if ref_val.abs() >= qty.tolerance.ref_floor {
                let r = abs_err / ref_val.abs();
                max_rel_err = Some(max_rel_err.map_or(r, |prev| prev.max(r)));
                Some(r)
            } else {
                zero_ref_count += 1;
                zero_ref_max_abs = Some(zero_ref_max_abs.map_or(abs_err, |prev| prev.max(abs_err)));
                None
            };

            let within = qty.tolerance.is_within(act_val, ref_val);
            all_within_tol &= within;

            let dir = classify_direction(is_disp_quantity, act_val, ref_val);
            match dir {
                DeviationDirection::TooStiff => stiffer_votes += 1,
                DeviationDirection::TooSoft => softer_votes += 1,
                DeviationDirection::PositiveBias => pos_votes += 1,
                DeviationDirection::NegativeBias => neg_votes += 1,
                DeviationDirection::Exact => {}
            }

            all_devs.push(TopDeviation {
                external_id: sample.external_id,
                component: comp_name.clone(),
                actual: act_val,
                reference: ref_val,
                signed_delta,
                abs_err,
                rel_err,
                direction: dir,
                within_tolerance: within,
            });
        }
    }

    // Sort descending by abs_err, tie-breaking deterministically by external_id & component.
    all_devs.sort_by(|a, b| {
        b.abs_err
            .total_cmp(&a.abs_err)
            .then_with(|| a.external_id.cmp(&b.external_id))
            .then_with(|| a.component.cmp(&b.component))
    });
    let top_k = qty.top_k.max(1);
    all_devs.truncate(top_k);

    let rmse = (sum_sq / (total_entries.max(1) as f64)).sqrt();
    let overall_direction = if is_disp_quantity {
        if stiffer_votes > softer_votes {
            DeviationDirection::TooStiff
        } else if softer_votes > stiffer_votes {
            DeviationDirection::TooSoft
        } else if pos_votes > neg_votes {
            DeviationDirection::PositiveBias
        } else if neg_votes > pos_votes {
            DeviationDirection::NegativeBias
        } else {
            DeviationDirection::Exact
        }
    } else if pos_votes > neg_votes {
        DeviationDirection::PositiveBias
    } else if neg_votes > pos_votes {
        DeviationDirection::NegativeBias
    } else {
        DeviationDirection::Exact
    };

    Ok(QuantityEvalReport {
        quantity_name: qty.quantity_name.clone(),
        passed: all_within_tol,
        sample_count: qty.samples.len(),
        component_count: ctx.component_order.len(),
        rmse,
        max_abs_err,
        max_rel_err,
        zero_ref_count,
        zero_ref_max_abs_err: zero_ref_max_abs,
        overall_direction,
        top_k_deviations: all_devs,
    })
}

fn classify_direction(is_disp: bool, actual: f64, reference: f64) -> DeviationDirection {
    let delta = actual - reference;
    if delta.abs() <= 1e-15 {
        return DeviationDirection::Exact;
    }
    if is_disp && reference.abs() > 1e-15 {
        if actual.abs() < reference.abs() {
            DeviationDirection::TooStiff
        } else if actual.abs() > reference.abs() {
            DeviationDirection::TooSoft
        } else if delta > 0.0 {
            DeviationDirection::PositiveBias
        } else {
            DeviationDirection::NegativeBias
        }
    } else if delta > 0.0 {
        DeviationDirection::PositiveBias
    } else {
        DeviationDirection::NegativeBias
    }
}

fn resolve_result_field<'a>(
    result: &'a SubcaseResult,
    qty: &QuantityTarget,
    mismatches: &mut BTreeMap<String, Value>,
) -> KernelResult<(&'a [f64], usize, bool, Option<usize>)> {
    let ctx = &qty.context;
    let qname = qty.quantity_name.as_str();

    // Canonical definitions per quantity.
    match qname {
        "displacement" | "u" | "disp" => {
            check_expected_location(&ctx.location, LOC_NODE, mismatches);
            check_expected_smoothing(ctx.smoothing_mode, SmoothingMode::Raw, mismatches);
            check_expected_property_group(ctx.property_group, None, mismatches);
            let allowed = [
                vec!["Tx", "Ty", "Tz"],
                vec!["Tx", "Ty"],
                vec!["ux", "uy", "uz"],
                vec!["ux", "uy"],
            ];
            check_component_order(&ctx.component_order, &allowed, mismatches);
            Ok((result.displacement_field.as_f64_slice()?, 3, true, None))
        }
        "reaction" | "r" => {
            check_expected_location(&ctx.location, LOC_NODE, mismatches);
            check_expected_smoothing(ctx.smoothing_mode, SmoothingMode::Raw, mismatches);
            check_expected_property_group(ctx.property_group, None, mismatches);
            let allowed = [
                vec!["Fx", "Fy", "Fz"],
                vec!["Fx", "Fy"],
                vec!["Rx", "Ry", "Rz"],
                vec!["Rx", "Ry"],
            ];
            check_component_order(&ctx.component_order, &allowed, mismatches);
            Ok((result.reaction_field.as_f64_slice()?, 3, true, None))
        }
        "stress_elem" | "element_stress" => {
            check_expected_location(&ctx.location, LOC_ELEMENT_CENTER, mismatches);
            check_expected_smoothing(ctx.smoothing_mode, SmoothingMode::Raw, mismatches);
            check_expected_property_group(ctx.property_group, None, mismatches);
            let allowed = [vec!["xx", "yy", "zz", "xy", "yz", "zx"]];
            check_component_order(&ctx.component_order, &allowed, mismatches);
            Ok((result.stress_elem_field.as_f64_slice()?, 6, false, None))
        }
        "von_mises" => {
            check_expected_location(&ctx.location, LOC_ELEMENT_CENTER, mismatches);
            check_expected_smoothing(ctx.smoothing_mode, SmoothingMode::Raw, mismatches);
            check_expected_property_group(ctx.property_group, None, mismatches);
            let allowed = [vec!["von_mises"], vec!["vm"]];
            check_component_order(&ctx.component_order, &allowed, mismatches);
            Ok((result.von_mises_elem_field.as_f64_slice()?, 1, false, None))
        }
        "stress" | "stress_gp" => {
            if ctx.smoothing_mode == SmoothingMode::PerPropertyGroup {
                check_expected_location(&ctx.location, LOC_NODE_SMOOTHED, mismatches);
                let allowed = [vec!["xx", "yy", "zz", "xy", "yz", "zx"]];
                check_component_order(&ctx.component_order, &allowed, mismatches);
                match ctx.property_group {
                    None => {
                        mismatches.insert(
                            "property_group".to_string(),
                            json!({
                                "expected": "Some(property_id)",
                                "actual": null,
                                "reason": "PerPropertyGroup smoothing requires explicit property_group"
                            }),
                        );
                        Ok((&[], 6, true, None))
                    }
                    Some(pid) => match result.smoothed_stress_by_property.get(&PropertyId(pid)) {
                        Some(buf) => Ok((buf.as_f64_slice()?, 6, true, None)),
                        None => {
                            let avail: Vec<u32> = result
                                .smoothed_stress_by_property
                                .keys()
                                .map(|p| p.0)
                                .collect();
                            mismatches.insert(
                                "property_group".to_string(),
                                json!({ "expected": pid, "available": avail }),
                            );
                            Ok((&[], 6, true, None))
                        }
                    },
                }
            } else {
                check_expected_location(&ctx.location, LOC_GAUSS_POINT, mismatches);
                check_expected_smoothing(ctx.smoothing_mode, SmoothingMode::Raw, mismatches);
                check_expected_property_group(ctx.property_group, None, mismatches);
                let allowed = [vec!["xx", "yy", "zz", "xy", "yz", "zx"]];
                check_component_order(&ctx.component_order, &allowed, mismatches);
                let slice = result.stress_gp_field.as_f64_slice()?;
                let num_elems = result.external_ids.elem_int_to_ext.len().max(1);
                let total_gp = slice.len() / 6;
                let gpe = (total_gp / num_elems).max(1);
                Ok((slice, 6, false, Some(gpe)))
            }
        }
        "strain" | "strain_gp" => {
            check_expected_location(&ctx.location, LOC_GAUSS_POINT, mismatches);
            check_expected_smoothing(ctx.smoothing_mode, SmoothingMode::Raw, mismatches);
            check_expected_property_group(ctx.property_group, None, mismatches);
            let allowed = [vec!["xx", "yy", "zz", "xy", "yz", "zx"]];
            check_component_order(&ctx.component_order, &allowed, mismatches);
            let slice = result.strain_gp_field.as_f64_slice()?;
            let num_elems = result.external_ids.elem_int_to_ext.len().max(1);
            let total_gp = slice.len() / 6;
            let gpe = (total_gp / num_elems).max(1);
            Ok((slice, 6, false, Some(gpe)))
        }
        other => {
            mismatches.insert(
                "quantity_name".to_string(),
                json!({
                    "expected": other,
                    "available": ["displacement", "reaction", "stress", "stress_elem", "strain", "von_mises"]
                }),
            );
            Ok((&[], 1, true, None))
        }
    }
}

fn check_expected_location(
    actual: &LocationTag,
    expected: &str,
    mismatches: &mut BTreeMap<String, Value>,
) {
    if actual.as_str() != expected {
        mismatches.insert(
            "location".to_string(),
            json!({ "expected_by_result": expected, "target_requested": actual.as_str() }),
        );
    }
}

fn check_expected_smoothing(
    requested: SmoothingMode,
    actual: SmoothingMode,
    mismatches: &mut BTreeMap<String, Value>,
) {
    if requested != actual {
        mismatches.insert(
            "smoothing_mode".to_string(),
            json!({ "expected_by_result": actual, "target_requested": requested }),
        );
    }
}

fn check_expected_property_group(
    requested: Option<u32>,
    actual: Option<u32>,
    mismatches: &mut BTreeMap<String, Value>,
) {
    if requested != actual {
        mismatches.insert(
            "property_group".to_string(),
            json!({ "expected_by_result": actual, "target_requested": requested }),
        );
    }
}

fn check_component_order(
    requested: &[String],
    allowed_orders: &[Vec<&str>],
    mismatches: &mut BTreeMap<String, Value>,
) {
    let matches_any = allowed_orders.iter().any(|order| {
        order.len() == requested.len()
            && order.iter().zip(requested.iter()).all(|(a, b)| a == b)
    });
    if !matches_any {
        mismatches.insert(
            "component_order".to_string(),
            json!({
                "target_requested": requested,
                "allowed": allowed_orders
            }),
        );
    }
}

// ============================================================================
// Batch evaluation types (`batch_evaluate` -> `TrialTable` in MemoryProbeSink)
// ============================================================================

/// Single parameter-override candidate submitted to `batch_evaluate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchCandidate {
    pub label: String,
    pub mutations: Vec<ModelMutation>,
}

/// Execution outcome status of one candidate in `TrialTable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialStatus {
    Succeeded,
    Failed,
    Cancelled,
}

/// Single row in a `TrialTable` returned by `batch_evaluate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchTrialRow {
    pub index: usize,
    pub label: String,
    pub status: TrialStatus,
    pub snapshot_id: Option<SnapshotId>,
    pub versions: Option<VersionChain>,
    pub subcase_id: Option<u32>,
    pub max_displacement: Option<f64>,
    pub max_von_mises: Option<f64>,
    pub equilibrium_force_error: Option<f64>,
    pub equilibrium_moment_error: Option<f64>,
    pub backward_error: Option<f64>,
    pub symbolic_reused: bool,
    pub factorization_reused: bool,
    pub target_eval: Option<TargetEvalReport>,
    pub error: Option<DiagnosticError>,
    pub elapsed_ms: f64,
}

/// In-memory batch trial summary table backed by `MemoryProbeSink` (§6.2).
#[derive(Debug, Clone)]
pub struct TrialTable {
    pub base_snapshot: SnapshotId,
    pub thread_plan: ThreadBudgetPlan,
    pub max_observed_concurrent: usize,
    pub rows: Vec<BatchTrialRow>,
    pub probe: MemoryProbeSink,
}

impl TrialTable {
    pub fn succeeded_count(&self) -> usize {
        self.rows
            .iter()
            .filter(|r| r.status == TrialStatus::Succeeded)
            .count()
    }

    pub fn cancelled_count(&self) -> usize {
        self.rows
            .iter()
            .filter(|r| r.status == TrialStatus::Cancelled)
            .count()
    }
}
