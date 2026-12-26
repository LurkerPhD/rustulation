//! Declarative strong-typed `ModelMutation`, read-only `preview_mutation`, transactional
//! mutation application, and `diff_snapshots` (§6.2).

use std::collections::{BTreeMap, BTreeSet};

use kernel::pass::{VersionChain, VersionLayer};
use kernel::plugin::PluginRegistry;
use kernel::session::SnapshotId;
use kernel::telemetry::KernelResult;
use kits::variational::{
    AnalysisSequence, CaseIR, ConstraintId, ConstraintRowKind, ConstraintSet, ConstraintTerm,
    DofKind, LinearConstraintRow, MaterialId, NodalLoad, NodeId, PropertyId,
};
use plugin_materials::constitutive_model_from_spec;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::{control_error, control_error_code};
use crate::registry::{EntityKind, EntityRegistry, EntitySelector};
use crate::solver_runner::{
    build_default_plugin_registry, validate_subcase_solve_config, ConstraintMethod,
    LinearSolverChoice, SubcaseResult, SubcaseSolveConfig,
};

/// Declarative strong-typed model modification addressed by name/alias, external ID, or internal ID.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ModelMutation {
    /// Updates or replaces boundary condition (SPC) rows inside a named `ConstraintSet`.
    UpdateBc {
        target: EntitySelector,
        /// Optional physical region/group selecting which nodes receive the BC.
        node_group: Option<EntitySelector>,
        /// Optional explicit external node IDs (from `ExternalIdMap`) receiving the BC.
        external_node_ids: Option<Vec<i64>>,
        /// DOFs to constrain on the selected nodes.
        dofs: Vec<DofKind>,
        /// Prescribed displacement value `g`.
        value: f64,
        /// When `true`, replaces all existing Support rows in the target `ConstraintSet`;
        /// when `false`, updates matching `(node, dof)` rows in place or appends new rows.
        replace_existing: bool,
    },
    /// Removes Support rows from a named `ConstraintSet` (optionally filtered by region and/or DOFs).
    RemoveBc {
        target: EntitySelector,
        node_group: Option<EntitySelector>,
        dofs: Option<Vec<DofKind>>,
    },
    /// Scales all nodal loads, surface tractions, and body forces in a named `LoadSet` by `factor`.
    ScaleLoad {
        target: EntitySelector,
        factor: f64,
    },
    /// Sets (or adds) a concentrated nodal load on an external node ID inside a named `LoadSet`.
    SetNodalLoad {
        target: EntitySelector,
        external_node_id: i64,
        dof: DofKind,
        value: f64,
    },
    /// Updates a scalar constitutive parameter (e.g. `"E"`, `"nu"`) on a named `MaterialSpec`.
    UpdateMaterialParam {
        target: EntitySelector,
        param: String,
        value: f64,
    },
    /// Reassigns a named `Property` (or all properties backing a named `Region`) to another `Material`.
    SwapRegionMaterial {
        region_or_property: EntitySelector,
        new_material: EntitySelector,
    },
    /// Changes the constraint enforcement pass (`Elimination`, `Penalty`, `Lagrange`) for a subcase.
    SetSubcaseConstraintMethod {
        subcase: EntitySelector,
        method: ConstraintMethod,
    },
    /// Changes the linear solver backend for a subcase.
    SetSubcaseSolver {
        subcase: EntitySelector,
        solver: LinearSolverChoice,
    },
    /// Rebinds a subcase's `load_set_id` and/or `constraint_set_id`.
    SetSubcaseSets {
        subcase: EntitySelector,
        load_set: Option<Option<EntitySelector>>,
        constraint_set: Option<Option<EntitySelector>>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarningSeverity {
    Info,
    Warning,
    Error,
}

/// Structured warning emitted by `preview_mutation` (e.g. under-constrained model or invalid params).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutationWarning {
    pub code: String,
    pub severity: WarningSeverity,
    pub message: String,
}

/// Exact before/after diff entry for one modified field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MutationDiffEntry {
    pub field: String,
    pub before: Value,
    pub after: Value,
}

/// Dry-run impact analysis returned by `preview_mutation` (§6.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MutationPreview {
    pub mutation: ModelMutation,
    pub valid: bool,
    pub diffs: Vec<MutationDiffEntry>,
    pub impacted_nodes: usize,
    pub impacted_elements: usize,
    pub earliest_invalidated_layer: VersionLayer,
    pub invalidates_sparsity_pattern: bool,
    pub warnings: Vec<MutationWarning>,
}

/// Quantitative comparison between two solved snapshots for a given subcase (§6.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotDiff {
    pub snapshot_a: SnapshotId,
    pub snapshot_b: SnapshotId,
    pub subcase_id: u32,
    pub max_displacement_a: f64,
    pub max_displacement_b: f64,
    pub delta_max_displacement: f64,
    pub max_displacement_node_a: Option<i64>,
    pub max_displacement_node_b: Option<i64>,
    pub displacement_extrema_migrated: bool,
    pub max_von_mises_a: f64,
    pub max_von_mises_b: f64,
    pub delta_max_von_mises: f64,
    pub max_von_mises_elem_a: Option<i64>,
    pub max_von_mises_elem_b: Option<i64>,
    pub stress_extrema_migrated: bool,
    pub equilibrium_force_err_a: f64,
    pub equilibrium_force_err_b: f64,
    pub delta_equilibrium_force_err: f64,
    pub equilibrium_moment_err_a: f64,
    pub equilibrium_moment_err_b: f64,
    pub delta_equilibrium_moment_err: f64,
    pub backward_error_a: f64,
    pub backward_error_b: f64,
    pub field_l2_deltas: BTreeMap<String, f64>,
}

/// Computes `SnapshotDiff` between two solved `SubcaseResult`s.
pub fn diff_subcase_results(
    snap_a: SnapshotId,
    res_a: &SubcaseResult,
    snap_b: SnapshotId,
    res_b: &SubcaseResult,
) -> KernelResult<SnapshotDiff> {
    if res_a.subcase_id != res_b.subcase_id {
        return Err(control_error(
            control_error_code::INVALID_MUTATION,
            format!(
                "Cannot diff different subcases: {} vs {}",
                res_a.subcase_id, res_b.subcase_id
            ),
        ));
    }

    let mut field_l2_deltas = BTreeMap::new();
    for (name, a_slice, b_slice) in [
        (
            "displacement",
            res_a.displacement_field.as_f64_slice()?,
            res_b.displacement_field.as_f64_slice()?,
        ),
        (
            "reaction",
            res_a.reaction_field.as_f64_slice()?,
            res_b.reaction_field.as_f64_slice()?,
        ),
        (
            "stress_elem",
            res_a.stress_elem_field.as_f64_slice()?,
            res_b.stress_elem_field.as_f64_slice()?,
        ),
        (
            "von_mises",
            res_a.von_mises_elem_field.as_f64_slice()?,
            res_b.von_mises_elem_field.as_f64_slice()?,
        ),
    ] {
        if a_slice.len() == b_slice.len() {
            let l2 = a_slice
                .iter()
                .zip(b_slice.iter())
                .map(|(x, y)| (y - x) * (y - x))
                .sum::<f64>()
                .sqrt();
            field_l2_deltas.insert(name.to_string(), l2);
        }
    }

    Ok(SnapshotDiff {
        snapshot_a: snap_a,
        snapshot_b: snap_b,
        subcase_id: res_a.subcase_id,
        max_displacement_a: res_a.max_displacement,
        max_displacement_b: res_b.max_displacement,
        delta_max_displacement: res_b.max_displacement - res_a.max_displacement,
        max_displacement_node_a: res_a.max_displacement_ext_node,
        max_displacement_node_b: res_b.max_displacement_ext_node,
        displacement_extrema_migrated: res_a.max_displacement_ext_node
            != res_b.max_displacement_ext_node,
        max_von_mises_a: res_a.max_von_mises,
        max_von_mises_b: res_b.max_von_mises,
        delta_max_von_mises: res_b.max_von_mises - res_a.max_von_mises,
        max_von_mises_elem_a: res_a.max_von_mises_ext_elem,
        max_von_mises_elem_b: res_b.max_von_mises_ext_elem,
        stress_extrema_migrated: res_a.max_von_mises_ext_elem != res_b.max_von_mises_ext_elem,
        equilibrium_force_err_a: res_a.equilibrium.force_error,
        equilibrium_force_err_b: res_b.equilibrium.force_error,
        delta_equilibrium_force_err: res_b.equilibrium.force_error - res_a.equilibrium.force_error,
        equilibrium_moment_err_a: res_a.equilibrium.moment_error,
        equilibrium_moment_err_b: res_b.equilibrium.moment_error,
        delta_equilibrium_moment_err: res_b.equilibrium.moment_error
            - res_a.equilibrium.moment_error,
        backward_error_a: res_a.backward_error,
        backward_error_b: res_b.backward_error,
        field_l2_deltas,
    })
}

/// Pure read-only dry-run preview of a `ModelMutation` against a `CaseIR`, solve configs, and `EntityRegistry`.
pub fn preview_case_mutation(
    case: &CaseIR,
    solve_configs: &BTreeMap<u32, SubcaseSolveConfig>,
    default_config: &SubcaseSolveConfig,
    registry: &EntityRegistry,
    mutation: &ModelMutation,
) -> KernelResult<MutationPreview> {
    let (_new_case, _new_configs, _layer, preview) = simulate_case_mutation(
        case,
        solve_configs,
        default_config,
        registry,
        mutation,
        false,
    )?;
    Ok(preview)
}

/// Applies a `ModelMutation` transactionally to cloned `(CaseIR, solve_configs, VersionChain)`.
///
/// Fails with a structured `DiagnosticError` if the mutation produces invalid physics or
/// invalid topology/references (leaving caller state untouched).
pub fn apply_case_mutation(
    case: &CaseIR,
    solve_configs: &BTreeMap<u32, SubcaseSolveConfig>,
    default_config: &SubcaseSolveConfig,
    versions: VersionChain,
    registry: &EntityRegistry,
    mutation: &ModelMutation,
) -> KernelResult<(CaseIR, BTreeMap<u32, SubcaseSolveConfig>, VersionChain, MutationPreview)> {
    let (new_case, new_configs, layer, preview) = simulate_case_mutation(
        case,
        solve_configs,
        default_config,
        registry,
        mutation,
        true,
    )?;
    let new_versions = versions.bump_from(layer);
    Ok((new_case, new_configs, new_versions, preview))
}

fn simulate_case_mutation(
    case: &CaseIR,
    solve_configs: &BTreeMap<u32, SubcaseSolveConfig>,
    default_config: &SubcaseSolveConfig,
    registry: &EntityRegistry,
    mutation: &ModelMutation,
    strict_validate: bool,
) -> KernelResult<(CaseIR, BTreeMap<u32, SubcaseSolveConfig>, VersionLayer, MutationPreview)> {
    let mut new_case = case.clone();
    let mut new_configs = solve_configs.clone();
    let mut diffs = Vec::new();
    let mut warnings = Vec::new();
    let mut valid = true;
    let impacted_nodes: usize;
    let impacted_elements: usize;
    let earliest_layer: VersionLayer;

    match mutation {
        ModelMutation::UpdateBc {
            target,
            node_group,
            external_node_ids,
            dofs,
            value,
            replace_existing,
        } => {
            if !value.is_finite() {
                valid = false;
                warnings.push(MutationWarning {
                    code: "NON_FINITE_BC_VALUE".to_string(),
                    severity: WarningSeverity::Error,
                    message: format!("Prescribed BC value must be finite, got {value}"),
                });
                if strict_validate {
                    return Err(control_error(
                        control_error_code::INVALID_MUTATION,
                        format!("Prescribed BC value must be finite, got {value}"),
                    ));
                }
            }
            if dofs.is_empty() {
                valid = false;
                warnings.push(MutationWarning {
                    code: "EMPTY_BC_DOFS".to_string(),
                    severity: WarningSeverity::Error,
                    message: "UpdateBc requires at least one DofKind".to_string(),
                });
                if strict_validate {
                    return Err(control_error(
                        control_error_code::INVALID_MUTATION,
                        "UpdateBc requires at least one DofKind",
                    ));
                }
            }

            let rec = registry.resolve(EntityKind::ConstraintSet, target)?;
            let cid = rec.internal_id as u32;
            let cset = new_case.constraint_sets.get_mut(&cid).ok_or_else(|| {
                control_error(
                    control_error_code::ENTITY_NOT_FOUND,
                    format!("ConstraintSet {cid} missing from CaseIR"),
                )
            })?;

            // Determine target nodes: explicit external_node_ids, node_group, or existing constrained nodes.
            let target_nodes: Vec<NodeId> = if let Some(ext_ids) = external_node_ids {
                let mut out = Vec::with_capacity(ext_ids.len());
                for &ext in ext_ids {
                    let nid = case.mesh.external_ids.internal_node_id(ext).ok_or_else(|| {
                        control_error(
                            control_error_code::ENTITY_NOT_FOUND,
                            format!("External node ID {ext} not found in ExternalIdMap"),
                        )
                    })?;
                    out.push(nid);
                }
                out
            } else if let Some(grp_sel) = node_group {
                let grp_rec = registry.resolve(EntityKind::Region, grp_sel)?;
                let grp = case
                    .mesh
                    .groups
                    .iter()
                    .find(|g| u64::from(g.id.0) == grp_rec.internal_id)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::ENTITY_NOT_FOUND,
                            format!("PhysicalGroup {} missing from MeshIR", grp_rec.name),
                        )
                    })?;
                grp.nodes.clone()
            } else {
                let mut existing = BTreeSet::new();
                for r in cset.support_rows() {
                    for t in &r.terms {
                        existing.insert(t.node);
                    }
                }
                existing.into_iter().collect()
            };

            let before_summary = summarize_constraint_set(cset);
            let before_constrained_set = constrained_dof_signature(cset);

            let mut next_row_id = cset.rows.iter().map(|r| r.id.0).max().unwrap_or(0) + 1;
            if *replace_existing {
                // Keep internal MPC rows untouched; replace only Support rows.
                cset.rows.retain(|r| r.kind != ConstraintRowKind::Support);
                for &nid in &target_nodes {
                    for &dof in dofs {
                        cset.rows.push(LinearConstraintRow {
                            id: ConstraintId(next_row_id),
                            kind: ConstraintRowKind::Support,
                            terms: vec![ConstraintTerm {
                                node: nid,
                                dof,
                                coeff: 1.0,
                            }],
                            rhs: *value,
                            label: None,
                        });
                        next_row_id += 1;
                    }
                }
            } else {
                for &nid in &target_nodes {
                    for &dof in dofs {
                        if let Some(existing) = cset.rows.iter_mut().find(|r| {
                            r.kind == ConstraintRowKind::Support
                                && r.terms.len() == 1
                                && r.terms[0].node == nid
                                && r.terms[0].dof == dof
                        }) {
                            existing.rhs = *value * existing.terms[0].coeff;
                        } else {
                            cset.rows.push(LinearConstraintRow {
                                id: ConstraintId(next_row_id),
                                kind: ConstraintRowKind::Support,
                                terms: vec![ConstraintTerm {
                                    node: nid,
                                    dof,
                                    coeff: 1.0,
                                }],
                                rhs: *value,
                                label: None,
                            });
                            next_row_id += 1;
                        }
                    }
                }
            }

            let after_summary = summarize_constraint_set(cset);
            let after_constrained_set = constrained_dof_signature(cset);

            diffs.push(MutationDiffEntry {
                field: format!("constraint_set.{}.support_rows", rec.name),
                before: before_summary,
                after: after_summary,
            });

            impacted_nodes = target_nodes.len();
            impacted_elements = count_elements_touching_nodes(&case.mesh, &target_nodes);

            // If the set of constrained (node, dof) pairs changed, DOF elimination layout &
            // sparsity pattern are invalidated! If ONLY the prescribed value `g` changed on
            // the exact same constrained DOFs, only RHS (`f_f - K_fc g`) is invalidated!
            earliest_layer = if before_constrained_set != after_constrained_set {
                VersionLayer::DofLayout
            } else {
                VersionLayer::RhsOnly
            };

            check_under_constrained_warnings(&new_case, cid, &mut warnings);
        }

        ModelMutation::RemoveBc {
            target,
            node_group,
            dofs,
        } => {
            let rec = registry.resolve(EntityKind::ConstraintSet, target)?;
            let cid = rec.internal_id as u32;
            let cset = new_case.constraint_sets.get_mut(&cid).ok_or_else(|| {
                control_error(
                    control_error_code::ENTITY_NOT_FOUND,
                    format!("ConstraintSet {cid} missing from CaseIR"),
                )
            })?;

            let filter_nodes: Option<BTreeSet<NodeId>> = if let Some(grp_sel) = node_group {
                let grp_rec = registry.resolve(EntityKind::Region, grp_sel)?;
                let grp = case
                    .mesh
                    .groups
                    .iter()
                    .find(|g| u64::from(g.id.0) == grp_rec.internal_id)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::ENTITY_NOT_FOUND,
                            format!("PhysicalGroup {} missing from MeshIR", grp_rec.name),
                        )
                    })?;
                Some(grp.nodes.iter().copied().collect())
            } else {
                None
            };

            let before_summary = summarize_constraint_set(cset);
            let mut removed_nodes = BTreeSet::new();
            cset.rows.retain(|row| {
                if row.kind != ConstraintRowKind::Support {
                    return true;
                }
                let node_match = match &filter_nodes {
                    None => true,
                    Some(set) => row.terms.iter().all(|t| set.contains(&t.node)),
                };
                let dof_match = match dofs {
                    None => true,
                    Some(list) => row.terms.iter().all(|t| list.contains(&t.dof)),
                };
                if node_match && dof_match {
                    for t in &row.terms {
                        removed_nodes.insert(t.node);
                    }
                    false
                } else {
                    true
                }
            });
            let after_summary = summarize_constraint_set(cset);
            diffs.push(MutationDiffEntry {
                field: format!("constraint_set.{}.support_rows", rec.name),
                before: before_summary,
                after: after_summary,
            });

            let removed_vec: Vec<NodeId> = removed_nodes.into_iter().collect();
            impacted_nodes = removed_vec.len();
            impacted_elements = count_elements_touching_nodes(&case.mesh, &removed_vec);
            earliest_layer = VersionLayer::DofLayout;

            check_under_constrained_warnings(&new_case, cid, &mut warnings);
        }

        ModelMutation::ScaleLoad { target, factor } => {
            if !factor.is_finite() {
                valid = false;
                warnings.push(MutationWarning {
                    code: "NON_FINITE_LOAD_SCALE".to_string(),
                    severity: WarningSeverity::Error,
                    message: format!("Load scale factor must be finite, got {factor}"),
                });
                if strict_validate {
                    return Err(control_error(
                        control_error_code::INVALID_MUTATION,
                        format!("Load scale factor must be finite, got {factor}"),
                    ));
                }
            }
            if *factor == 0.0 {
                warnings.push(MutationWarning {
                    code: "ZERO_LOAD_SCALE".to_string(),
                    severity: WarningSeverity::Warning,
                    message: "Scaling load set by 0.0 zeroes all external loads in this LoadSet"
                        .to_string(),
                });
            }

            let rec = registry.resolve(EntityKind::LoadSet, target)?;
            let lid = rec.internal_id as u32;
            let lset = new_case.load_sets.get_mut(&lid).ok_or_else(|| {
                control_error(
                    control_error_code::ENTITY_NOT_FOUND,
                    format!("LoadSet {lid} missing from CaseIR"),
                )
            })?;

            let before_sum = load_set_magnitude_summary(lset);
            let mut touched_nodes = BTreeSet::new();
            let mut touched_elems = BTreeSet::new();
            for nl in &mut lset.nodal_loads {
                nl.value *= *factor;
                touched_nodes.insert(nl.node);
            }
            for tr in &mut lset.tractions {
                for v in &mut tr.traction {
                    *v *= *factor;
                }
                touched_elems.insert(tr.elem);
            }
            for vtr in &mut lset.varying_tractions {
                for corner in &mut vtr.corner_tractions {
                    for v in corner {
                        *v *= *factor;
                    }
                }
                touched_elems.insert(vtr.elem);
            }
            for bf in &mut lset.body_forces {
                for v in &mut bf.force_per_vol {
                    *v *= *factor;
                }
            }
            let after_sum = load_set_magnitude_summary(lset);

            diffs.push(MutationDiffEntry {
                field: format!("load_set.{}.scale", rec.name),
                before: before_sum,
                after: after_sum,
            });
            impacted_nodes = touched_nodes.len();
            impacted_elements = touched_elems.len();
            // Linear load scaling touches ONLY the right-hand side -> factorization reusable!
            earliest_layer = VersionLayer::RhsOnly;
        }

        ModelMutation::SetNodalLoad {
            target,
            external_node_id,
            dof,
            value,
        } => {
            if !value.is_finite() {
                valid = false;
                warnings.push(MutationWarning {
                    code: "NON_FINITE_LOAD_VALUE".to_string(),
                    severity: WarningSeverity::Error,
                    message: format!("Nodal load value must be finite, got {value}"),
                });
                if strict_validate {
                    return Err(control_error(
                        control_error_code::INVALID_MUTATION,
                        format!("Nodal load value must be finite, got {value}"),
                    ));
                }
            }
            let rec = registry.resolve(EntityKind::LoadSet, target)?;
            let lid = rec.internal_id as u32;
            let nid = case
                .mesh
                .external_ids
                .internal_node_id(*external_node_id)
                .ok_or_else(|| {
                    control_error(
                        control_error_code::ENTITY_NOT_FOUND,
                        format!("External node ID {external_node_id} not found in ExternalIdMap"),
                    )
                })?;
            let lset = new_case.load_sets.get_mut(&lid).ok_or_else(|| {
                control_error(
                    control_error_code::ENTITY_NOT_FOUND,
                    format!("LoadSet {lid} missing from CaseIR"),
                )
            })?;

            let before_val = lset
                .nodal_loads
                .iter()
                .find(|nl| nl.node == nid && nl.dof == *dof)
                .map(|nl| nl.value);
            if let Some(existing) = lset
                .nodal_loads
                .iter_mut()
                .find(|nl| nl.node == nid && nl.dof == *dof)
            {
                existing.value = *value;
            } else {
                lset.nodal_loads.push(NodalLoad {
                    node: nid,
                    dof: *dof,
                    value: *value,
                });
            }

            diffs.push(MutationDiffEntry {
                field: format!("load_set.{}.node_{}.{:?}", rec.name, external_node_id, dof),
                before: json!(before_val),
                after: json!(value),
            });
            impacted_nodes = 1;
            impacted_elements = count_elements_touching_nodes(&case.mesh, &[nid]);
            earliest_layer = VersionLayer::RhsOnly;
        }

        ModelMutation::UpdateMaterialParam {
            target,
            param,
            value,
        } => {
            let rec = registry.resolve(EntityKind::Material, target)?;
            let mid = MaterialId(rec.internal_id as u32);
            let mspec = new_case.materials.get_mut(&mid).ok_or_else(|| {
                control_error(
                    control_error_code::ENTITY_NOT_FOUND,
                    format!("Material {:?} missing from CaseIR", mid),
                )
            })?;

            let before_val = mspec.params.get(param).copied();
            mspec.params.insert(param.clone(), *value);

            // Validate physical constitutive bounds (e.g. E > 0, -1 < nu < 0.5).
            if let Err(err) = constitutive_model_from_spec(mspec) {
                valid = false;
                warnings.push(MutationWarning {
                    code: err.code.as_str().to_string(),
                    severity: WarningSeverity::Error,
                    message: err.message.clone(),
                });
                if strict_validate {
                    return Err(err);
                }
            }

            diffs.push(MutationDiffEntry {
                field: format!("material.{}.{param}", rec.name),
                before: json!(before_val),
                after: json!(value),
            });

            let (n_nodes, n_elems) = count_entities_using_material(&case.mesh, case, mid);
            impacted_nodes = n_nodes;
            impacted_elements = n_elems;
            // Changing constitutive scalar values preserves sparsity pattern; invalidates Numeric!
            earliest_layer = VersionLayer::Numeric;
        }

        ModelMutation::SwapRegionMaterial {
            region_or_property,
            new_material,
        } => {
            let mat_rec = registry.resolve(EntityKind::Material, new_material)?;
            let new_mid = MaterialId(mat_rec.internal_id as u32);

            // Try Property first; fall back to Region (finding all properties of elements in region).
            let target_props: Vec<PropertyId> =
                if let Ok(prop_rec) = registry.resolve(EntityKind::Property, region_or_property) {
                    vec![PropertyId(prop_rec.internal_id as u32)]
                } else {
                    let grp_rec = registry.resolve(EntityKind::Region, region_or_property)?;
                    let grp = case
                        .mesh
                        .groups
                        .iter()
                        .find(|g| u64::from(g.id.0) == grp_rec.internal_id)
                        .ok_or_else(|| {
                            control_error(
                                control_error_code::ENTITY_NOT_FOUND,
                                format!("Region '{}' not found in MeshIR", grp_rec.name),
                            )
                        })?;
                    let elem_set: BTreeSet<_> = grp.elements.iter().copied().collect();
                    let mut pids = BTreeSet::new();
                    for block in &case.mesh.blocks {
                        if block.elem_ids.iter().any(|e| elem_set.contains(e)) {
                            pids.insert(block.property_id);
                        }
                    }
                    if pids.is_empty() {
                        return Err(control_error(
                            control_error_code::INVALID_MUTATION,
                            format!(
                                "Region '{}' contains no elements mapped to any Property",
                                grp_rec.name
                            ),
                        ));
                    }
                    pids.into_iter().collect()
                };

            let mut touched_nodes = BTreeSet::new();
            let mut elem_count = 0usize;
            for pid in &target_props {
                let pspec = new_case.properties.get_mut(pid).ok_or_else(|| {
                    control_error(
                        control_error_code::ENTITY_NOT_FOUND,
                        format!("Property {:?} missing from CaseIR", pid),
                    )
                })?;
                let old_mid = pspec.material_id;
                pspec.material_id = new_mid;
                diffs.push(MutationDiffEntry {
                    field: format!("property.{}.material_id", pspec.name),
                    before: json!(old_mid.0),
                    after: json!(new_mid.0),
                });
                for block in &case.mesh.blocks {
                    if block.property_id == *pid {
                        elem_count += block.num_elems();
                        for &n in &block.connectivity {
                            touched_nodes.insert(n);
                        }
                    }
                }
            }

            impacted_nodes = touched_nodes.len();
            impacted_elements = elem_count;
            earliest_layer = VersionLayer::Numeric;
        }

        ModelMutation::SetSubcaseConstraintMethod { subcase, method } => {
            let sc_rec = registry.resolve(EntityKind::Subcase, subcase)?;
            let sc_id = sc_rec.internal_id as u32;
            let cfg = new_configs
                .entry(sc_id)
                .or_insert_with(|| default_config.clone());
            let before = json!(cfg.constraint_method);
            cfg.constraint_method = *method;
            let after = json!(cfg.constraint_method);

            if let ConstraintMethod::Penalty { alpha, .. } = method {
                if !alpha.is_finite() || *alpha <= 0.0 {
                    valid = false;
                    warnings.push(MutationWarning {
                        code: "INVALID_PENALTY_ALPHA".to_string(),
                        severity: WarningSeverity::Error,
                        message: format!("Penalty alpha must be finite and > 0, got {alpha}"),
                    });
                    if strict_validate {
                        return Err(control_error(
                            control_error_code::INVALID_MUTATION,
                            format!("Penalty alpha must be finite and > 0, got {alpha}"),
                        ));
                    }
                }
            }

            check_solver_constraint_compatibility(cfg, &mut warnings);

            diffs.push(MutationDiffEntry {
                field: format!("subcase.{}.constraint_method", sc_rec.name),
                before,
                after,
            });
            impacted_nodes = case.mesh.num_nodes();
            impacted_elements = case.mesh.num_elements();
            // Changing Elimination <-> Penalty <-> Lagrange changes active DOF count & pattern!
            earliest_layer = VersionLayer::Pattern;
        }

        ModelMutation::SetSubcaseSolver { subcase, solver } => {
            let sc_rec = registry.resolve(EntityKind::Subcase, subcase)?;
            let sc_id = sc_rec.internal_id as u32;
            let cfg = new_configs
                .entry(sc_id)
                .or_insert_with(|| default_config.clone());
            let before = json!(cfg.solver);
            cfg.solver = *solver;
            let after = json!(cfg.solver);

            check_solver_constraint_compatibility(cfg, &mut warnings);

            diffs.push(MutationDiffEntry {
                field: format!("subcase.{}.solver", sc_rec.name),
                before,
                after,
            });
            impacted_nodes = 0;
            impacted_elements = 0;
            earliest_layer = VersionLayer::SolverConfig;
        }

        ModelMutation::SetSubcaseSets {
            subcase,
            load_set,
            constraint_set,
        } => {
            let sc_rec = registry.resolve(EntityKind::Subcase, subcase)?;
            let sc_id = sc_rec.internal_id as u32;

            let new_load_id = match load_set {
                None => None,
                Some(None) => Some(None),
                Some(Some(sel)) => {
                    let lr = registry.resolve(EntityKind::LoadSet, sel)?;
                    Some(Some(lr.internal_id as u32))
                }
            };
            let new_cset_id = match constraint_set {
                None => None,
                Some(None) => Some(None),
                Some(Some(sel)) => {
                    let cr = registry.resolve(EntityKind::ConstraintSet, sel)?;
                    Some(Some(cr.internal_id as u32))
                }
            };

            let mut bc_changed = false;
            match &mut new_case.analysis {
                AnalysisSequence::IndependentCases(cases) => {
                    let lc = cases.iter_mut().find(|c| c.id == sc_id).ok_or_else(|| {
                        control_error(
                            control_error_code::ENTITY_NOT_FOUND,
                            format!("Subcase {sc_id} not found in CaseIR"),
                        )
                    })?;
                    if let Some(lid) = new_load_id {
                        diffs.push(MutationDiffEntry {
                            field: format!("subcase.{}.load_set_id", sc_rec.name),
                            before: json!(lc.load_set_id),
                            after: json!(lid),
                        });
                        lc.load_set_id = lid;
                    }
                    if let Some(cid) = new_cset_id {
                        if lc.constraint_set_id != cid {
                            bc_changed = true;
                        }
                        diffs.push(MutationDiffEntry {
                            field: format!("subcase.{}.constraint_set_id", sc_rec.name),
                            before: json!(lc.constraint_set_id),
                            after: json!(cid),
                        });
                        lc.constraint_set_id = cid;
                    }
                }
                AnalysisSequence::SequentialSteps(steps) => {
                    let st = steps.iter_mut().find(|s| s.id == sc_id).ok_or_else(|| {
                        control_error(
                            control_error_code::ENTITY_NOT_FOUND,
                            format!("Step {sc_id} not found in CaseIR"),
                        )
                    })?;
                    if let Some(lid) = new_load_id {
                        diffs.push(MutationDiffEntry {
                            field: format!("step.{}.load_set_id", sc_rec.name),
                            before: json!(st.load_set_id),
                            after: json!(lid),
                        });
                        st.load_set_id = lid;
                    }
                    if let Some(cid) = new_cset_id {
                        if st.constraint_set_id != cid {
                            bc_changed = true;
                        }
                        diffs.push(MutationDiffEntry {
                            field: format!("step.{}.constraint_set_id", sc_rec.name),
                            before: json!(st.constraint_set_id),
                            after: json!(cid),
                        });
                        st.constraint_set_id = cid;
                    }
                }
            }

            impacted_nodes = case.mesh.num_nodes();
            impacted_elements = 0;
            earliest_layer = if bc_changed {
                VersionLayer::DofLayout
            } else {
                VersionLayer::RhsOnly
            };
        }
    }

    if strict_validate {
        new_case.validate()?;
    } else if let Err(err) = new_case.validate() {
        valid = false;
        warnings.push(MutationWarning {
            code: err.code.as_str().to_string(),
            severity: WarningSeverity::Error,
            message: err.message,
        });
    }

    let invalidates_sparsity_pattern = earliest_layer <= VersionLayer::Pattern;
    let preview = MutationPreview {
        mutation: mutation.clone(),
        valid,
        diffs,
        impacted_nodes,
        impacted_elements,
        earliest_invalidated_layer: earliest_layer,
        invalidates_sparsity_pattern,
        warnings,
    };

    Ok((new_case, new_configs, earliest_layer, preview))
}

fn summarize_constraint_set(cset: &ConstraintSet) -> Value {
    let support_count = cset.support_rows().count();
    let mpc_count = cset.mpc_rows().count();
    let sample_values: Vec<f64> = cset.support_rows().take(8).map(|r| r.rhs).collect();
    json!({
        "support_rows": support_count,
        "mpc_rows": mpc_count,
        "sample_rhs": sample_values
    })
}

fn constrained_dof_signature(cset: &ConstraintSet) -> BTreeSet<(usize, DofKind)> {
    let mut set = BTreeSet::new();
    for r in &cset.rows {
        for t in &r.terms {
            set.insert((t.node.0, t.dof));
        }
    }
    set
}

fn load_set_magnitude_summary(lset: &kits::variational::LoadSet) -> Value {
    let nodal_sum: f64 = lset.nodal_loads.iter().map(|n| n.value.abs()).sum();
    let traction_sum: f64 = lset
        .tractions
        .iter()
        .map(|t| (t.traction[0].powi(2) + t.traction[1].powi(2) + t.traction[2].powi(2)).sqrt())
        .sum::<f64>()
        + lset
            .varying_tractions
            .iter()
            .map(|vt| {
                let n = vt.corner_tractions.len().max(1) as f64;
                vt.corner_tractions
                    .iter()
                    .map(|t| (t[0].powi(2) + t[1].powi(2) + t[2].powi(2)).sqrt())
                    .sum::<f64>()
                    / n
            })
            .sum::<f64>();
    let body_sum: f64 = lset
        .body_forces
        .iter()
        .map(|b| {
            (b.force_per_vol[0].powi(2) + b.force_per_vol[1].powi(2) + b.force_per_vol[2].powi(2))
                .sqrt()
        })
        .sum();
    json!({
        "nodal_abs_sum": nodal_sum,
        "traction_mag_sum": traction_sum,
        "body_force_mag_sum": body_sum
    })
}

fn count_elements_touching_nodes(mesh: &kits::variational::MeshIR, nodes: &[NodeId]) -> usize {
    let node_set: BTreeSet<NodeId> = nodes.iter().copied().collect();
    let mut count = 0usize;
    for block in &mesh.blocks {
        for e in 0..block.num_elems() {
            if block.nodes_of(e).iter().any(|n| node_set.contains(n)) {
                count += 1;
            }
        }
    }
    count
}

fn count_entities_using_material(
    mesh: &kits::variational::MeshIR,
    case: &CaseIR,
    mid: MaterialId,
) -> (usize, usize) {
    let prop_ids: BTreeSet<PropertyId> = case
        .properties
        .iter()
        .filter(|(_, p)| p.material_id == mid)
        .map(|(&pid, _)| pid)
        .collect();
    let mut nodes = BTreeSet::new();
    let mut elems = 0usize;
    for block in &mesh.blocks {
        if prop_ids.contains(&block.property_id) {
            elems += block.num_elems();
            for &n in &block.connectivity {
                nodes.insert(n);
            }
        }
    }
    (nodes.len(), elems)
}

fn check_under_constrained_warnings(
    case: &CaseIR,
    cid: u32,
    warnings: &mut Vec<MutationWarning>,
) {
    let Some(cset) = case.constraint_sets.get(&cid) else {
        return;
    };
    let is_3d = case
        .mesh
        .blocks
        .iter()
        .any(|b| b.cell_type.dimension() == 3);
    let min_rbm = if is_3d { 6 } else { 3 };
    let support_count = cset.support_rows().count();
    if support_count < min_rbm {
        warnings.push(MutationWarning {
            code: control_error_code::UNDER_CONSTRAINED.to_string(),
            severity: WarningSeverity::Warning,
            message: format!(
                "ConstraintSet '{}' has only {} support row(s), fewer than {} rigid-body modes for a {}D model; stiffness matrix may be singular",
                cset.name,
                support_count,
                min_rbm,
                if is_3d { 3 } else { 2 }
            ),
        });
    }
}

fn check_solver_constraint_compatibility(
    cfg: &SubcaseSolveConfig,
    warnings: &mut Vec<MutationWarning>,
) {
    if let Err(diag) = validate_subcase_solve_config(cfg) {
        warnings.push(MutationWarning {
            code: diag.code.as_str().to_string(),
            severity: WarningSeverity::Warning,
            message: diag.message,
        });
    }
    if matches!(cfg.constraint_method, ConstraintMethod::Lagrange)
        && matches!(
            cfg.solver,
            LinearSolverChoice::FaerLlt | LinearSolverChoice::Pcg { .. }
        )
    {
        // Confirm via real PluginRegistry capability check if available.
        let mut msg = format!(
            "Lagrange multiplier saddle-point systems are indefinite and incompatible with '{}'; switch to 'solver.faer_lu' or 'solver.minres'",
            cfg.solver.plugin_id()
        );
        if let Ok(reg) = build_default_plugin_registry() {
            let mut props = kernel::plugin::SystemProperties::default();
            props.is_saddle_point = true;
            props.expected_definiteness = kernel::plugin::ExpectedDefiniteness::Indefinite;
            props.needs_pivoting = kernel::plugin::NeedsPivoting::Partial;
            props.symmetry = kernel::plugin::Symmetry::Symmetric;
            if let Err(diag) = reg.validate_solver_compatibility(
                &props,
                cfg.solver.plugin_id(),
                cfg.solver.precond_id(),
            ) {
                msg = diag.message;
            }
        }
        warnings.push(MutationWarning {
            code: "CAPABILITY_MISMATCH".to_string(),
            severity: WarningSeverity::Warning,
            message: msg,
        });
    }
}

/// Convenience helper for testing registry availability directly.
pub fn plugin_registry() -> KernelResult<PluginRegistry> {
    build_default_plugin_registry()
}
