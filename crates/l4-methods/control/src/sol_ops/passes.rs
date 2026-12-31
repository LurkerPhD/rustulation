use super::*;

// ============================================================================
// 4. `pass.apply`
// ============================================================================

#[derive(Debug, Default)]
pub struct PassApplyOperator;

impl WorkflowOperator for PassApplyOperator {
    fn op_id(&self) -> &str {
        "pass.apply"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'pass.apply' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;

        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'pass.apply' missing physical system in slot '{phys_slot}'"),
                )
            })?
            .clone();

        let out_slot = slot_out(ctx, "algebraic", "sol.algebraic").to_string();

        // Short-circuit if this is a cached SOL 105 preload hit.
        if let Some(hit_id) = phys.preload_cache_hit {
            let alg = AlgebraicSystemArtifact {
                subcase_id: phys.subcase_id,
                reduced: phys.physical.into_initial_reduced(),
                companion_matrix: None,
                companion_coupled_mass: false,
                companion_preload_subcase_id: None,
                frames: Vec::new(),
                rot_pass: None,
                spc_pass_for_cache: None,
                elim_mpc_for_mult: None,
                auto_spc_for_vec: None,
                support_dof_mask: Vec::new(),
                constraint_method: ConstraintMethod::Elimination,
                enable_local_rotation: false,
                enable_auto_spc: false,
                auto_spc_tol: 1e-12,
                enable_scaling: false,
                enable_reordering: false,
                fast_path_num_key: None,
                preload_cache_hit: Some(hit_id),
                custom_pass_modified: false,
                pre_custom_versions: None,
            };
            ctx.state_bag.insert(out_slot, Arc::new(alg));
            return Ok(serde_json::json!({
                "subcase_id": phys.subcase_id,
                "preload_cache_hit": true,
            }));
        }

        // Load existing AlgebraicSystemArtifact or initialize from PhysicalSystem.
        let mut alg = if let Some(alg_slot) = ctx.inputs.get("algebraic") {
            if let Some(existing) = ctx.state_bag.get::<AlgebraicSystemArtifact>(alg_slot) {
                existing.clone()
            } else {
                init_algebraic_from_physical(&phys, ctx)
            }
        } else {
            init_algebraic_from_physical(&phys, ctx)
        };

        // Attach companion matrix (M or K_g) if explicitly provided as input and not yet attached.
        if alg.companion_matrix.is_none() {
            if let Some(comp_slot) = ctx.inputs.get("companion") {
                if let Some(mat_art) = ctx.state_bag.get::<MatrixArtifact>(comp_slot) {
                    alg.companion_matrix = Some((*mat_art.matrix).clone());
                    alg.companion_coupled_mass = mat_art.coupled_mass;
                    alg.companion_preload_subcase_id = mat_art.preload_subcase_id;
                }
            }
        }

        let pass_raw = param_str(ctx.params, "pass", "").trim().to_ascii_lowercase();
        let homogeneous = param_bool(ctx.params, "homogeneous_constraints", false);

        // Determine effective pass behavior respecting `phys.effective_config` (SOL 101) or
        // `Sol103Config`/`Sol105Config`/`Sol108Config`/`Sol111Config` overrides when present.
        let sol103_ov = ctx
            .state_bag
            .get::<Sol103ConfigArtifact>(SLOT_SOL103_CONFIG_OVERRIDE);
        let sol105_ov = ctx
            .state_bag
            .get::<Sol105ConfigArtifact>(SLOT_SOL105_CONFIG_OVERRIDE);
        let sol108_ov = ctx
            .state_bag
            .get::<Sol108ConfigArtifact>(SLOT_SOL108_CONFIG_OVERRIDE);
        let sol109_ov = ctx
            .state_bag
            .get::<Sol109ConfigArtifact>(SLOT_SOL109_CONFIG_OVERRIDE);
        let sol111_ov = ctx
            .state_bag
            .get::<Sol111ConfigArtifact>(SLOT_SOL111_CONFIG_OVERRIDE);
        let sol112_ov = ctx
            .state_bag
            .get::<Sol112ConfigArtifact>(SLOT_SOL112_CONFIG_OVERRIDE);

        let applied = match pass_raw.as_str() {
            "local_rotation" | "local_frame_rotation" => {
                let enabled = if let Some(cfg) = &phys.effective_config {
                    cfg.enable_local_rotation
                } else if homogeneous {
                    if let Some(ov) = sol103_ov {
                        ov.0.enable_local_rotation
                    } else if let Some(ov) = sol105_ov {
                        ov.0.enable_local_rotation
                    } else if let Some(ov) = sol108_ov {
                        ov.0.enable_local_rotation
                    } else if let Some(ov) = sol109_ov {
                        ov.0.enable_local_rotation
                    } else if let Some(ov) = sol111_ov {
                        ov.0.enable_local_rotation
                    } else if let Some(ov) = sol112_ov {
                        ov.0.enable_local_rotation
                    } else {
                        param_bool(ctx.params, "enabled", true)
                    }
                } else {
                    param_bool(ctx.params, "enabled", true)
                };
                alg.enable_local_rotation = enabled;
                if enabled && !case.mesh.node_frames.is_empty() {
                    let rot = LocalFrameRotationPass::try_new(
                        fem_ir::extract_local_frame_blocks(&case.mesh, &phys.physical.dof_layout)?,
                    )?;
                    if !rot.is_empty() {
                        let rot_arc = Arc::new(rot);
                        let (next, tok) = rot_arc.forward(alg.reduced)?;
                        if let Some(ref b) = alg.companion_matrix {
                            alg.companion_matrix = Some(rot_arc.transform_matrix(b)?);
                        }
                        alg.reduced = next;
                        alg.frames
                            .push((Arc::clone(&rot_arc) as Arc<dyn SystemPass>, tok));
                        alg.rot_pass = Some(rot_arc);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            "constraint" | "elimination" | "penalty" | "lagrange" => {
                let eff_method = if homogeneous {
                    ConstraintMethod::Elimination
                } else if let Some(cfg) = &phys.effective_config {
                    cfg.constraint_method
                } else {
                    match pass_raw.as_str() {
                        "penalty" => ConstraintMethod::Penalty {
                            alpha: param_f64(ctx.params, "alpha", 1e8),
                            cond_warn_threshold: param_f64(
                                ctx.params,
                                "cond_warn_threshold",
                                1e10,
                            ),
                        },
                        "lagrange" => ConstraintMethod::Lagrange,
                        _ => ConstraintMethod::Elimination,
                    }
                };
                alg.constraint_method = eff_method;

                match eff_method {
                    ConstraintMethod::Elimination => {
                        if phys.is_pure_spc {
                            if !homogeneous {
                                // Check pure-SPC RHS-only SolverCache fast path!
                                if let Some(ref num_key) = phys.fast_path_num_key {
                                    if let Some(entry) = session.solver_cache().get_factor(num_key)
                                    {
                                        let base_token = entry
                                            .base_spc_token
                                            .as_ref()
                                            .expect("fast path has base token");
                                        let current_spc = match &phys.constraint_set {
                                            Some(cs) => Arc::new(
                                                SpcEliminationPass::try_new(
                                                    fem_ir::extract_spc_prescribed(
                                                        cs,
                                                        &phys.physical.dof_layout,
                                                    )?,
                                                )?,
                                            ),
                                            None => Arc::new(SpcEliminationPass::try_new(Vec::new())?),
                                        };
                                        let (rhs_f, sc_token) = current_spc.transform_rhs_only(
                                            &phys.physical.stiffness,
                                            &phys.physical.f_ext,
                                            base_token,
                                            phys.subcase_id,
                                            phys.physical.versions,
                                        )?;
                                        let n_free = rhs_f.len();
                                        alg.reduced = ReducedSystem {
                                            versions: sc_token.after_versions,
                                            subcase_id: phys.subcase_id,
                                            matrix: entry.reduced_matrix.clone(),
                                            rhs: rhs_f,
                                            properties: alg.reduced.properties.clone(),
                                            active_dof_count: n_free,
                                        };
                                        alg.reduced.properties.dim = Some((n_free, n_free));
                                        alg.spc_pass_for_cache =
                                            Some((Arc::clone(&current_spc), sc_token.clone()));
                                        alg.frames.push((current_spc, sc_token));
                                        alg.fast_path_num_key = Some(num_key.clone());
                                        ctx.state_bag.insert(out_slot, Arc::new(alg));
                                        return Ok(serde_json::json!({
                                            "pass": "elimination",
                                            "applied": true,
                                            "fast_path_rhs_only": true,
                                        }));
                                    }
                                }
                            }

                            let pass = if homogeneous {
                                let prescribed_zero: Vec<(usize, f64)> =
                                    match &phys.constraint_set {
                                        Some(cs) => {
                                            let raw_spc = SpcEliminationPass::try_new(
                                                fem_ir::extract_spc_prescribed(
                                                    cs,
                                                    &phys.physical.dof_layout,
                                                )?,
                                            )?;
                                            raw_spc
                                                .prescribed()
                                                .iter()
                                                .map(|&(d, _)| (d, 0.0))
                                                .collect()
                                        }
                                        None => Vec::new(),
                                    };
                                Arc::new(SpcEliminationPass::try_new(prescribed_zero)?)
                            } else {
                                match &phys.constraint_set {
                                    Some(cs) => Arc::new(SpcEliminationPass::try_new(
                                        fem_ir::extract_spc_prescribed(
                                            cs,
                                            &phys.physical.dof_layout,
                                        )?,
                                    )?),
                                    None => Arc::new(SpcEliminationPass::try_new(Vec::new())?),
                                }
                            };
                            let (next, tok) = pass.forward(alg.reduced)?;
                            if let Some(ref b) = alg.companion_matrix {
                                alg.companion_matrix = Some(pass.transform_matrix(b, &tok)?);
                            }
                            alg.reduced = next;
                            alg.spc_pass_for_cache = Some((Arc::clone(&pass), tok.clone()));
                            alg.frames.push((pass, tok));
                        } else {
                            let (c_s, c_m) = if homogeneous {
                                (
                                    phys.physical
                                        .constraints_support
                                        .as_ref()
                                        .map(|(c, g)| (c.clone(), vec![0.0; g.len()])),
                                    phys.physical
                                        .constraints_mpc
                                        .as_ref()
                                        .map(|(c, g)| (c.clone(), vec![0.0; g.len()])),
                                )
                            } else {
                                (
                                    phys.physical.constraints_support.clone(),
                                    phys.physical.constraints_mpc.clone(),
                                )
                            };
                            let pass = Arc::new(EliminationConstraintPass::try_new(c_s, c_m)?);
                            let (next, tok) = pass.forward(alg.reduced)?;
                            if let Some(ref b) = alg.companion_matrix {
                                alg.companion_matrix = Some(pass.transform_matrix(b, &tok)?);
                            }
                            alg.reduced = next;
                            alg.elim_mpc_for_mult = Some((Arc::clone(&pass), tok.clone()));
                            alg.frames.push((pass, tok));
                        }
                        true
                    }
                    ConstraintMethod::Penalty {
                        alpha,
                        cond_warn_threshold,
                    } => {
                        let pass = Arc::new(PenaltyConstraintPass::with_threshold(
                            alpha,
                            cond_warn_threshold,
                            phys.physical.constraints_support.clone(),
                            phys.physical.constraints_mpc.clone(),
                        )?);
                        let (next, tok) = pass.forward(alg.reduced)?;
                        alg.reduced = next;
                        alg.frames.push((pass, tok));
                        true
                    }
                    ConstraintMethod::Lagrange => {
                        let pass = Arc::new(LagrangeConstraintPass::try_new(
                            phys.physical.constraints_support.clone(),
                            phys.physical.constraints_mpc.clone(),
                        )?);
                        let (next, tok) = pass.forward(alg.reduced)?;
                        alg.reduced = next;
                        alg.frames.push((pass, tok));
                        true
                    }
                }
            }
            "auto_spc" => {
                let (enabled, tol) = if let Some(cfg) = &phys.effective_config {
                    (cfg.enable_auto_spc, cfg.auto_spc_tol)
                } else if homogeneous {
                    let en = sol103_ov
                        .and_then(|c| c.0.enable_auto_spc)
                        .or_else(|| sol105_ov.and_then(|c| c.0.enable_auto_spc))
                        .or_else(|| sol108_ov.and_then(|c| c.0.enable_auto_spc))
                        .or_else(|| sol109_ov.and_then(|c| c.0.enable_auto_spc))
                        .or_else(|| sol111_ov.and_then(|c| c.0.enable_auto_spc))
                        .or_else(|| sol112_ov.and_then(|c| c.0.enable_auto_spc))
                        .or_else(|| param_opt_bool(ctx.params, "enabled"))
                        .unwrap_or_else(|| case.auto_spc == Some(true));
                    let t = sol103_ov
                        .map(|c| c.0.auto_spc_tol)
                        .or_else(|| sol105_ov.map(|c| c.0.auto_spc_tol))
                        .or_else(|| sol108_ov.map(|c| c.0.auto_spc_tol))
                        .or_else(|| sol109_ov.map(|c| c.0.auto_spc_tol))
                        .or_else(|| sol111_ov.map(|c| c.0.auto_spc_tol))
                        .or_else(|| sol112_ov.map(|c| c.0.auto_spc_tol))
                        .unwrap_or_else(|| param_f64(ctx.params, "tol", 1e-15));
                    (en, t)
                } else {
                    let en = param_opt_bool(ctx.params, "enabled")
                        .unwrap_or_else(|| case.auto_spc == Some(true));
                    let t = param_f64(ctx.params, "tol", 1e-12);
                    (en, t)
                };

                alg.enable_auto_spc = enabled;
                alg.auto_spc_tol = tol;

                if enabled {
                    // Enforce P0-1 guard directly even if called standalone!
                    if matches!(alg.constraint_method, ConstraintMethod::Lagrange)
                        || alg.reduced.properties.is_saddle_point
                    {
                        let mut dummy_cfg = SubcaseSolveConfig::default();
                        dummy_cfg.constraint_method = ConstraintMethod::Lagrange;
                        dummy_cfg.enable_auto_spc = true;
                        validate_subcase_solve_config(&dummy_cfg)?;
                    }

                    let reduced_to_full: Option<Vec<usize>> =
                        if let Some((_, ref tok)) = alg.spc_pass_for_cache {
                            match &tok.payload {
                                UndoPayload::DofElimination { free_to_full, .. } => {
                                    Some(free_to_full.clone())
                                }
                                _ => None,
                            }
                        } else if let Some((_, ref tok)) = alg.elim_mpc_for_mult {
                            EliminationConstraintPass::master_to_full_dofs(tok)
                        } else {
                            None
                        };

                    let nodal_blocks = reduced_to_full
                        .as_deref()
                        .map(|r2f| build_reduced_nodal_blocks(&phys.physical.dof_layout, r2f))
                        .unwrap_or_default();

                    let ratio_tol = case.auto_spc_eps.unwrap_or(tol.max(1e-8));
                    let mut pass_obj = AutoSpcPass::try_new(tol)?;
                    if !nodal_blocks.is_empty() {
                        pass_obj = pass_obj.with_nodal_blocks(nodal_blocks, ratio_tol);
                    }
                    let pass = Arc::new(pass_obj);
                    let (next, tok) = pass.forward(alg.reduced)?;
                    if let Some(ref b) = alg.companion_matrix {
                        alg.companion_matrix = Some(pass.transform_matrix(b, &tok)?);
                    }
                    if let (Some(report), Some(r2f)) =
                        (pass.last_report(), reduced_to_full.as_deref())
                    {
                        for &(red_dof, _) in &report.constrained_dofs {
                            if let Some(&phys_dof) = r2f.get(red_dof) {
                                if phys_dof < alg.support_dof_mask.len() {
                                    alg.support_dof_mask[phys_dof] = true;
                                }
                            }
                        }
                    }
                    alg.reduced = next;
                    alg.auto_spc_for_vec = Some((Arc::clone(&pass), tok.clone()));
                    alg.frames.push((pass, tok));
                    true
                } else {
                    false
                }
            }
            "scaling" | "equilibration_scaling" => {
                let enabled = phys
                    .effective_config
                    .as_ref()
                    .map(|c| c.enable_scaling)
                    .unwrap_or_else(|| param_bool(ctx.params, "enabled", false));
                alg.enable_scaling = enabled;
                if enabled {
                    let min_diag = param_f64(ctx.params, "tol", 1e-30);
                    let pass = Arc::new(EquilibrationScalingPass::try_new(min_diag)?);
                    let (next, tok) = pass.forward(alg.reduced)?;
                    alg.reduced = next;
                    alg.frames.push((pass, tok));
                    true
                } else {
                    false
                }
            }
            "reordering" => {
                let enabled = phys
                    .effective_config
                    .as_ref()
                    .map(|c| c.enable_reordering)
                    .unwrap_or_else(|| param_bool(ctx.params, "enabled", false));
                alg.enable_reordering = enabled;
                if enabled {
                    let pass = Arc::new(ReorderingPass::new());
                    let (next, tok) = pass.forward(alg.reduced)?;
                    alg.reduced = next;
                    alg.frames.push((pass, tok));
                    true
                } else {
                    false
                }
            }
            "expand_symmetry" => {
                let solver_choice = phys
                    .effective_config
                    .as_ref()
                    .map(|c| c.solver)
                    .unwrap_or(parse_solver_choice(ctx.params)?);
                let explicit = param_opt_bool(ctx.params, "enabled");
                let needs_general = match explicit {
                    Some(flag) => flag,
                    None => solver_choice.requires_general_storage(),
                };
                if needs_general && alg.reduced.matrix.storage() != MatrixStorage::General {
                    let pass = Arc::new(ExpandSymmetryPass::new());
                    let (next, tok) = pass.forward(alg.reduced)?;
                    alg.reduced = next;
                    alg.frames.push((pass, tok));
                    true
                } else {
                    false
                }
            }
            other => {
                return Err(control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Unknown pass '{other}' in 'pass.apply'"),
                ));
            }
        };

        let active_dofs = alg.reduced.active_dof_count;
        ctx.state_bag.insert(out_slot, Arc::new(alg));
        Ok(serde_json::json!({
            "pass": pass_raw,
            "applied": applied,
            "active_dof_count": active_dofs,
        }))
    }
}

fn init_algebraic_from_physical(
    phys: &PhysicalSystemArtifact,
    ctx: &OperatorContext<'_>,
) -> AlgebraicSystemArtifact {
    let mut comp = None;
    let mut coupled = false;
    let mut preload_id = None;
    if let Some(comp_slot) = ctx.inputs.get("companion") {
        if let Some(mat_art) = ctx.state_bag.get::<MatrixArtifact>(comp_slot) {
            comp = Some((*mat_art.matrix).clone());
            coupled = mat_art.coupled_mass;
            preload_id = mat_art.preload_subcase_id;
        }
    }
    AlgebraicSystemArtifact {
        subcase_id: phys.subcase_id,
        reduced: phys.physical.into_initial_reduced(),
        companion_matrix: comp,
        companion_coupled_mass: coupled,
        companion_preload_subcase_id: preload_id,
        frames: Vec::new(),
        rot_pass: None,
        spc_pass_for_cache: None,
        elim_mpc_for_mult: None,
        auto_spc_for_vec: None,
        support_dof_mask: phys.support_dof_mask.clone(),
        constraint_method: phys
            .effective_config
            .as_ref()
            .map(|c| c.constraint_method)
            .unwrap_or(ConstraintMethod::Elimination),
        enable_local_rotation: phys
            .effective_config
            .as_ref()
            .map(|c| c.enable_local_rotation)
            .unwrap_or(true),
        enable_auto_spc: phys
            .effective_config
            .as_ref()
            .map(|c| c.enable_auto_spc)
            .unwrap_or(false),
        auto_spc_tol: phys
            .effective_config
            .as_ref()
            .map(|c| c.auto_spc_tol)
            .unwrap_or(1e-12),
        enable_scaling: phys
            .effective_config
            .as_ref()
            .map(|c| c.enable_scaling)
            .unwrap_or(false),
        enable_reordering: phys
            .effective_config
            .as_ref()
            .map(|c| c.enable_reordering)
            .unwrap_or(false),
        fast_path_num_key: None,
        preload_cache_hit: None,
        custom_pass_modified: false,
        pre_custom_versions: None,
    }
}


// ============================================================================
// 4d. Cross-Method Zero-Copy Field Transfer (`transfer.map_field`) &
//     Thermal Injection (`fem.apply_nodal_temperature`) for FVM x FEM Coupling
// ============================================================================

/// Domain-agnostic field transfer micro-operator (`transfer.map_field`).
///
/// Maps a [`PointCloudFieldArtifact`] from any source solver (e.g. FVM cell temperatures or MPM
/// particle fields) onto target coordinates (either an explicit `PointCloudFieldArtifact` target
/// slot OR the active FEM `ControlSession`'s mesh nodes) using [`kits::transfer::FieldTransferPlan`].
/// Stores the resulting zero-copy [`FieldBufferArtifact`] in `StateBag`.
#[derive(Debug, Default)]
pub struct TransferMapFieldOperator;

impl WorkflowOperator for TransferMapFieldOperator {
    fn op_id(&self) -> &str {
        "transfer.map_field"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let src_slot = slot_in(ctx, "source", "fvm.phi_cloud");
        let dst_pts_slot = ctx.inputs.get("target_points").map(String::as_str);
        let out_slot = slot_out(ctx, "mapped", "transfer.mapped_field").to_string();

        let src = ctx
            .state_bag
            .get::<PointCloudFieldArtifact>(src_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'transfer.map_field' missing PointCloudFieldArtifact in slot '{src_slot}'"
                    ),
                )
            })?
            .clone();

        let (dst_points, default_loc): (Vec<[f64; 3]>, LocationTag) = if let Some(slot) =
            dst_pts_slot
        {
            let target = ctx
                .state_bag
                .get::<PointCloudFieldArtifact>(slot)
                .ok_or_else(|| {
                    control_error(
                        control_error_code::INVALID_WORKFLOW,
                        format!(
                            "Operator 'transfer.map_field' missing target PointCloudFieldArtifact in slot '{slot}'"
                        ),
                    )
                })?;
            (target.points.to_vec(), target.field.meta().location.clone())
        } else if let Some(session) = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()) {
            let case = session.current_case()?;
            (case.mesh.coords.clone(), LocationTag::new("Node"))
        } else {
            return Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'transfer.map_field' requires either inputs['target_points'] or an active ControlSession",
            ));
        };

        let method = match param_str(ctx.params, "method", "inverse_distance")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "nearest" => kits::transfer::TransferMethod::Nearest,
            "shepard" | "shepard_radius" => kits::transfer::TransferMethod::ShepardRadius {
                radius: param_f64(ctx.params, "radius", 1.0),
                power: param_f64(ctx.params, "power", 2.0),
            },
            _ => kits::transfer::TransferMethod::InverseDistance {
                k: param_usize(ctx.params, "k", 4).max(1),
                power: param_f64(ctx.params, "power", 2.0),
            },
        };

        let dst_name = param_str(ctx.params, "field_name", "mapped_temperature");
        let dst_loc = ctx
            .params
            .get("location")
            .and_then(|v| v.as_str())
            .map(LocationTag::new)
            .unwrap_or(default_loc);

        let plan = kits::transfer::FieldTransferPlan::build(&src.points, &dst_points, method)?;
        let (mapped_buf, report) = plan.apply(&src.field, dst_name, dst_loc)?;

        let out_json = serde_json::to_value(&report).map_err(|e| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Failed to serialize TransferReport: {e}"),
            )
        })?;
        ctx.state_bag.insert(
            out_slot,
            Arc::new(FieldBufferArtifact {
                field: mapped_buf,
                transfer_report: Some(report),
            }),
        );
        Ok(out_json)
    }
}

/// Injects a mapped nodal temperature `FieldBufferArtifact` from `StateBag` into the active FEM
/// `ControlSession` as a `ThermalLoadSet` (bumping `rhs_version` only so existing stiffness
/// symbolic/numeric factorizations stay warm across coupled FVM->FEM steps!).
#[derive(Debug, Default)]
pub struct FemApplyNodalTemperatureOperator;

impl WorkflowOperator for FemApplyNodalTemperatureOperator {
    fn op_id(&self) -> &str {
        "fem.apply_nodal_temperature"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let field_slot = slot_in(ctx, "temperature", "transfer.mapped_field");
        let field_art = ctx
            .state_bag
            .get::<FieldBufferArtifact>(field_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'fem.apply_nodal_temperature' missing FieldBufferArtifact in slot '{field_slot}'"
                    ),
                )
            })?
            .clone();

        let vals = field_art.field.as_f64_slice()?;
        let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.apply_nodal_temperature' requires an active ControlSession",
            )
        })?;
        let n_nodes = session.current_case()?.mesh.num_nodes();
        if vals.len() != n_nodes {
            return Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!(
                    "Mapped temperature field length {} != FEM mesh node count {n_nodes}",
                    vals.len()
                ),
            ));
        }

        let scale = param_f64(ctx.params, "scale", 1.0);
        let offset = param_f64(ctx.params, "offset", 0.0);
        let thermal_set_id = param_opt_u32(ctx.params, "thermal_set_id").unwrap_or(9001);
        let bind_subcases = param_bool(ctx.params, "bind_subcases", true);

        let mut nodal_temps = BTreeMap::new();
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for (i, &v) in vals.iter().enumerate() {
            let t = v * scale + offset;
            t_min = t_min.min(t);
            t_max = t_max.max(t);
            nodal_temps.insert(fem_ir::NodeId(i), t);
        }

        let snap_id = session.apply_nodal_temperatures(
            thermal_set_id,
            nodal_temps,
            None,
            bind_subcases,
            format!("apply_nodal_temperature(set={thermal_set_id})"),
        )?;

        Ok(serde_json::json!({
            "snapshot_id": snap_id.0,
            "thermal_set_id": thermal_set_id,
            "num_nodes": n_nodes,
            "t_min": t_min,
            "t_max": t_max,
        }))
    }
}


// ============================================================================
// 7. `pass.recover`
// ============================================================================

#[derive(Debug, Default)]
pub struct PassRecoverOperator;

impl WorkflowOperator for PassRecoverOperator {
    fn op_id(&self) -> &str {
        "pass.recover"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'pass.recover' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let mode = param_str(ctx.params, "mode", "displacement")
            .trim()
            .to_ascii_lowercase();

        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'pass.recover' missing algebraic system in slot '{alg_slot}'"),
                )
            })?
            .clone();

        let mut stack = RecoveryStack::new();
        for (p, tok) in &alg.frames {
            stack.push(Arc::clone(p), tok.clone());
        }

        match mode.as_str() {
            "displacement" => {
                let sol_slot = slot_in(ctx, "solution", "sol.solution");
                let out_slot = slot_out(ctx, "u_phys", "sol.u_phys").to_string();
                let sol = ctx
                    .state_bag
                    .get::<LinearSolutionArtifact>(sol_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::INVALID_WORKFLOW,
                            format!("Operator 'pass.recover' missing linear solution in slot '{sol_slot}'"),
                        )
                    })?
                    .clone();

                if let Some(hit_id) = sol.preload_cache_hit.or(alg.preload_cache_hit) {
                    ctx.state_bag.insert(
                        out_slot,
                        Arc::new(RecoveredDisplacementArtifact {
                            subcase_id: sol.subcase_id,
                            u_full: Vec::new(),
                            lambda_mpc: None,
                            backward_error: 0.0,
                            symbolic_reused: true,
                            factorization_reused: true,
                            preload_cache_hit: Some(hit_id),
                        }),
                    );
                    return Ok(serde_json::json!({
                        "subcase_id": sol.subcase_id,
                        "preload_cache_hit": true,
                    }));
                }

                let recovered = stack.recover(SystemSolution {
                    versions: sol.versions,
                    subcase_id: sol.subcase_id,
                    u: sol.u_red,
                    lambda_support: None,
                    lambda_mpc: None,
                })?;
                let n_full = recovered.u.len();
                ctx.state_bag.insert(
                    out_slot,
                    Arc::new(RecoveredDisplacementArtifact {
                        subcase_id: sol.subcase_id,
                        u_full: recovered.u,
                        lambda_mpc: recovered.lambda_mpc,
                        backward_error: sol.backward_error,
                        symbolic_reused: sol.symbolic_reused,
                        factorization_reused: sol.factorization_reused,
                        preload_cache_hit: None,
                    }),
                );
                Ok(serde_json::json!({
                    "subcase_id": sol.subcase_id,
                    "num_dofs": n_full,
                }))
            }
            "eigenmodes" | "buckling_modes" => {
                let phys_slot = slot_in(ctx, "physical", "sol103.physical");
                let eig_slot = slot_in(ctx, "eigen_solution", "sol103.eigen_solution");
                let phys = ctx
                    .state_bag
                    .get::<PhysicalSystemArtifact>(phys_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::INVALID_WORKFLOW,
                            format!("Operator 'pass.recover' missing physical system in slot '{phys_slot}'"),
                        )
                    })?
                    .clone();
                let eig = ctx
                    .state_bag
                    .get::<EigenSolutionArtifact>(eig_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::INVALID_WORKFLOW,
                            format!("Operator 'pass.recover' missing eigen solution in slot '{eig_slot}'"),
                        )
                    })?
                    .clone();

                let is_buckling = mode == "buckling_modes";
                let prefix = if is_buckling { "buckling_mode" } else { "mode" };

                let mut recovered_modes = Vec::with_capacity(eig.solution.modes.len());
                for (idx, m) in eig.solution.modes.iter().enumerate() {
                    let rec = stack.recover(SystemSolution {
                        versions: alg.reduced.versions,
                        subcase_id: alg.reduced.subcase_id,
                        u: m.eigenvector.clone(),
                        lambda_support: None,
                        lambda_mpc: None,
                    })?;
                    let (field, _, _) = build_nodal_vector_field(
                        &format!("{prefix}_{}", idx + 1),
                        case,
                        &phys.physical.dof_layout,
                        &rec.u,
                        &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
                    )?;
                    recovered_modes.push(RecoveredEigenMode {
                        mode_number: idx + 1,
                        eigenvalue: m.eigenvalue,
                        frequency_hz: if is_buckling { 0.0 } else { m.frequency_hz },
                        generalized_mass: m.generalized_norm,
                        residual: m.residual,
                        backward_error: m.backward_error,
                        phi_full: Arc::from(rec.u),
                        mode_shape_field: field,
                    });
                }

                let max_eigen_residual = eig.solution.stats.max_residual;
                let num_modes = recovered_modes.len();

                if let Some(sink) = session.event_sink() {
                    sink.emit(Event {
                        seq: 1,
                        timestamp_ms: phys.start_instant.elapsed().as_millis() as u64,
                        source: if is_buckling {
                            "control.sol105"
                        } else {
                            "control.sol103"
                        }
                        .to_string(),
                        kind: EventKind::Metric {
                            name: if is_buckling {
                                "buckling.max_residual"
                            } else {
                                "eigen.max_residual"
                            }
                            .to_string(),
                            value: max_eigen_residual,
                            unit: None,
                            tags: BTreeMap::from([(
                                "subcase".to_string(),
                                phys.subcase_id.to_string(),
                            )]),
                        },
                    });
                }

                if is_buckling {
                    let preload_slot = slot_in(ctx, "preload_result", "sol105.preload_result");
                    let preload_res = ctx
                        .state_bag
                        .get::<SubcaseResultArtifact>(preload_slot)
                        .ok_or_else(|| {
                            control_error(
                                control_error_code::INVALID_WORKFLOW,
                                format!("Operator 'pass.recover(buckling_modes)' missing preload result in '{preload_slot}'"),
                            )
                        })?
                        .result
                        .clone();
                    let sc_res = Sol105SubcaseResult {
                        subcase_id: phys.subcase_id,
                        preload_subcase_id: preload_res.subcase_id,
                        dof_layout: phys.physical.dof_layout.clone(),
                        external_ids: case.mesh.external_ids.clone(),
                        preload_result: preload_res,
                        modes: recovered_modes,
                        eigen_stats: eig.solution.stats.clone(),
                        max_eigen_residual,
                    };
                    let mut accum = ctx
                        .state_bag
                        .get::<Sol105AccumulatorArtifact>(SLOT_SOL105_ACCUMULATOR)
                        .cloned()
                        .unwrap_or_else(|| Sol105AccumulatorArtifact {
                            versions: phys.versions,
                            start_instant: phys.start_instant,
                            subcases: BTreeMap::new(),
                        });
                    accum.subcases.insert(phys.subcase_id, sc_res);
                    ctx.state_bag
                        .insert(SLOT_SOL105_ACCUMULATOR, Arc::new(accum));
                } else {
                    let sc_res = Sol103SubcaseResult {
                        subcase_id: phys.subcase_id,
                        dof_layout: phys.physical.dof_layout.clone(),
                        external_ids: case.mesh.external_ids.clone(),
                        coupled_mass: eig.coupled_mass,
                        modes: recovered_modes,
                        eigen_stats: eig.solution.stats.clone(),
                        max_eigen_residual,
                    };
                    let mut accum = ctx
                        .state_bag
                        .get::<Sol103AccumulatorArtifact>(SLOT_SOL103_ACCUMULATOR)
                        .cloned()
                        .unwrap_or_else(|| Sol103AccumulatorArtifact {
                            versions: phys.versions,
                            start_instant: phys.start_instant,
                            subcases: BTreeMap::new(),
                        });
                    accum.subcases.insert(phys.subcase_id, sc_res);
                    ctx.state_bag
                        .insert(SLOT_SOL103_ACCUMULATOR, Arc::new(accum));
                }

                Ok(serde_json::json!({
                    "subcase_id": phys.subcase_id,
                    "mode": mode,
                    "num_modes": num_modes,
                    "max_eigen_residual": max_eigen_residual,
                }))
            }
            other => Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!(
                    "Unknown pass.recover mode '{other}' (expected 'displacement', 'eigenmodes', or 'buckling_modes')"
                ),
            )),
        }
    }
}

