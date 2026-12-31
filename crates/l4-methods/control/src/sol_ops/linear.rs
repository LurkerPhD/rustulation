use super::*;

// ============================================================================
// 1. `fem.assemble_linear`
// ============================================================================

#[derive(Debug, Default)]
pub struct AssembleLinearOperator;

impl WorkflowOperator for AssembleLinearOperator {
    fn op_id(&self) -> &str {
        "fem.assemble_linear"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.assemble_linear' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        case.validate()?;
        let versions = session.current_versions();
        let thread_budget = session.budget().max_threads.max(1);

        let use_preload = param_bool(ctx.params, "use_preload_subcase", false);
        let include_loads = param_bool(ctx.params, "include_loads", true);

        let lc = if let Some(active) = ctx.state_bag.get::<ActiveSubcaseArtifact>(SLOT_ACTIVE_SUBCASE)
        {
            if use_preload {
                active
                    .preload_load_case
                    .clone()
                    .unwrap_or_else(|| active.load_case.clone())
            } else {
                active.load_case.clone()
            }
        } else {
            let req = param_opt_u32(ctx.params, "subcase_id").map(|id| vec![id]);
            resolve_subcases_to_run(case, req.as_deref())?
                .into_iter()
                .next()
                .expect("non-empty")
        };

        let out_slot = slot_out(ctx, "physical", "sol.physical").to_string();

        // Check SOL 105 preload cache hit (shared STATSUB across buckling subcases).
        if use_preload {
            if let Some(pcache) =
                ctx.state_bag.get::<Sol105PreloadCacheArtifact>(SLOT_SOL105_PRELOAD_CACHE)
            {
                if pcache.preloads.contains_key(&lc.id) {
                    let dummy_phys = PhysicalSystem {
                        versions,
                        subcase_id: lc.id,
                        dof_layout: pcache.preloads[&lc.id].1.dof_layout.clone(),
                        stiffness: CscMatrix::from_triplets(0, 0, MatrixStorage::SymmetricLower, &[])?,
                        f_ext: Vec::new(),
                        constraints_support: None,
                        constraints_mpc: None,
                        properties: kernel::plugin::SystemProperties::default(),
                    };
                    let art = PhysicalSystemArtifact {
                        subcase_id: lc.id,
                        load_case: lc.clone(),
                        physical: Arc::new(dummy_phys),
                        constraint_set: None,
                        is_pure_spc: true,
                        support_dof_mask: Vec::new(),
                        deterministic: true,
                        versions,
                        storage: MatrixStorage::SymmetricLower,
                        fast_path_num_key: None,
                        preload_cache_hit: Some(lc.id),
                        effective_config: None,
                        start_instant: Instant::now(),
                    };
                    ctx.state_bag.insert(out_slot, Arc::new(art));
                    return Ok(serde_json::json!({
                        "subcase_id": lc.id,
                        "preload_cache_hit": true,
                    }));
                }
            }
        }

        let effective_config = if include_loads {
            Some(resolve_effective_sol101_config(
                session,
                ctx.state_bag,
                case,
                lc.id,
                ctx.params,
                use_preload,
            )?)
        } else {
            None
        };

        let storage = effective_config
            .as_ref()
            .map(|c| c.storage)
            .unwrap_or(parse_storage(param_str(ctx.params, "storage", "SymmetricLower"))?);
        let deterministic = effective_config
            .as_ref()
            .map(|c| c.deterministic)
            .unwrap_or_else(|| {
                if let Some(ov) = ctx.state_bag.get::<Sol103ConfigArtifact>(SLOT_SOL103_CONFIG_OVERRIDE)
                {
                    ov.0.deterministic
                } else if let Some(ov) =
                    ctx.state_bag.get::<Sol105ConfigArtifact>(SLOT_SOL105_CONFIG_OVERRIDE)
                {
                    ov.0.deterministic
                } else if let Some(ov) =
                    ctx.state_bag.get::<Sol108ConfigArtifact>(SLOT_SOL108_CONFIG_OVERRIDE)
                {
                    ov.0.deterministic
                } else if let Some(ov) =
                    ctx.state_bag.get::<Sol111ConfigArtifact>(SLOT_SOL111_CONFIG_OVERRIDE)
                {
                    ov.0.deterministic
                } else if let Some(ov) =
                    ctx.state_bag.get::<Sol109ConfigArtifact>(SLOT_SOL109_CONFIG_OVERRIDE)
                {
                    ov.0.deterministic
                } else if let Some(ov) =
                    ctx.state_bag.get::<Sol112ConfigArtifact>(SLOT_SOL112_CONFIG_OVERRIDE)
                {
                    ov.0.deterministic
                } else {
                    param_bool(ctx.params, "deterministic", false)
                }
            });
        let eff_det = deterministic || thread_budget <= 1;

        let expanded_case = crate::solver_runner::expand_case_ties_if_present(case)?;
        let case = expanded_case.as_ref();
        let effective_cid = lc.constraint_set_id.or_else(|| {
            match &case.analysis {
                fem_ir::AnalysisSequence::IndependentCases(lcs) => lcs
                    .iter()
                    .find(|c| c.id == lc.id)
                    .and_then(|c| c.constraint_set_id),
                fem_ir::AnalysisSequence::SequentialSteps(steps) => steps
                    .iter()
                    .find(|s| s.id == lc.id)
                    .and_then(|s| s.constraint_set_id),
            }
        });

        let cset = match effective_cid {
            Some(cid) => Some(
                case.constraint_sets
                    .get(&cid)
                    .ok_or_else(|| {
                        domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::InvalidTopology,
                            format!("ConstraintSet {cid} not found"),
                        )
                    })?
                    .clone(),
            ),
            None => None,
        };
        let is_pure_spc = is_pure_spc_cset(cset.as_ref());
        let has_local_frames = !case.mesh.node_frames.is_empty();

        // Check SolverCache RHS-only fast path for SOL 101 multi-subcase reuse!
        let mut fast_path_num_key = None;
        let mut cached_entry = None;
        if let Some(cfg) = &effective_config {
            if can_use_rhs_only_fast_path(cfg, is_pure_spc, has_local_frames) {
                let (_sym_key, num_key) =
                    build_cache_keys(versions, cfg, cset.as_ref(), has_local_frames, thread_budget);
                if let Some(entry) = session.solver_cache().get_factor(&num_key) {
                    fast_path_num_key = Some(num_key);
                    cached_entry = Some(entry);
                }
            }
        }

        let assembler = build_fem_assembler(case, storage, eff_det, lc.id)?;
        let mut physical = assembler.assemble_physical_system_with_thermal(
            case,
            if include_loads { lc.load_set_id } else { None },
            &ExtraNeumannLoads::default(),
            lc.constraint_set_id,
            if include_loads { lc.temp_load_set_id } else { None },
            if include_loads { lc.temp_init_set_id } else { None },
            versions,
        )?;
        if let Some(entry) = cached_entry {
            physical.stiffness = entry.physical_k.clone();
            physical.dof_layout = entry.physical_dof_layout.clone();
        }

        let n_dofs = physical.dof_layout.num_dofs();
        let mut support_dof_mask = vec![false; n_dofs];
        if let Some(cs) = &cset {
            for row in cs.support_rows() {
                for term in &row.terms {
                    if let Some(idx) = physical.dof_layout.node_dof(term.node, term.dof) {
                        support_dof_mask[idx] = true;
                    }
                }
            }
        }

        let nnz = physical.stiffness.nnz();
        let cache_hit = fast_path_num_key.is_some();
        let art = PhysicalSystemArtifact {
            subcase_id: lc.id,
            load_case: lc.clone(),
            physical: Arc::new(physical),
            constraint_set: cset,
            is_pure_spc,
            support_dof_mask,
            deterministic: eff_det,
            versions,
            storage,
            fast_path_num_key,
            preload_cache_hit: None,
            effective_config,
            start_instant: Instant::now(),
        };
        ctx.state_bag.insert(out_slot, Arc::new(art));

        Ok(serde_json::json!({
            "subcase_id": lc.id,
            "num_dofs": n_dofs,
            "nnz": nnz,
            "cache_fast_path_hit": cache_hit,
        }))
    }
}

// ============================================================================
// 2. `fem.assemble_mass`
// ============================================================================

#[derive(Debug, Default)]
pub struct AssembleMassOperator;

impl WorkflowOperator for AssembleMassOperator {
    fn op_id(&self) -> &str {
        "fem.assemble_mass"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.assemble_mass' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let phys_slot = slot_in(ctx, "physical", "sol103.physical");
        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'fem.assemble_mass' missing physical system in slot '{phys_slot}'"),
                )
            })?
            .clone();

        let sol103_ov = ctx
            .state_bag
            .get::<Sol103ConfigArtifact>(SLOT_SOL103_CONFIG_OVERRIDE);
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
        let coupled_mass = sol103_ov
            .and_then(|c| c.0.coupled_mass)
            .or_else(|| sol108_ov.and_then(|c| c.0.coupled_mass))
            .or_else(|| sol109_ov.and_then(|c| c.0.coupled_mass))
            .or_else(|| sol111_ov.and_then(|c| c.0.coupled_mass))
            .or_else(|| sol112_ov.and_then(|c| c.0.coupled_mass))
            .or_else(|| param_opt_bool(ctx.params, "coupled_mass"))
            .unwrap_or(case.coupled_mass);
        let storage = parse_storage(param_str(ctx.params, "storage", "SymmetricLower"))?;
        let assembler = build_fem_assembler(case, storage, phys.deterministic, phys.subcase_id)?;
        let mass = assembler.assemble_mass(case, &phys.physical.dof_layout, coupled_mass)?;
        let nrows = mass.nrows();
        let nnz = mass.nnz();

        let out_slot = slot_out(ctx, "mass", "sol103.mass").to_string();
        ctx.state_bag.insert(
            out_slot,
            Arc::new(MatrixArtifact {
                matrix: Arc::new(mass),
                coupled_mass,
                preload_subcase_id: None,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "coupled_mass": coupled_mass,
            "nrows": nrows,
            "nnz": nnz,
        }))
    }
}

// ============================================================================
// 3. `fem.assemble_geometric_stiffness`
// ============================================================================

#[derive(Debug, Default)]
pub struct AssembleGeometricStiffnessOperator;

impl WorkflowOperator for AssembleGeometricStiffnessOperator {
    fn op_id(&self) -> &str {
        "fem.assemble_geometric_stiffness"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.assemble_geometric_stiffness' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let phys_slot = slot_in(ctx, "physical", "sol105.physical");
        let preload_slot = slot_in(ctx, "preload_result", "sol105.preload_result");

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'fem.assemble_geometric_stiffness' missing physical system in slot '{phys_slot}'"
                    ),
                )
            })?
            .clone();
        let preload = ctx
            .state_bag
            .get::<SubcaseResultArtifact>(preload_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'fem.assemble_geometric_stiffness' missing preload result in slot '{preload_slot}'"
                    ),
                )
            })?
            .result
            .clone();

        let (temp_load_id, temp_init_id) = ctx
            .state_bag
            .get::<Sol105PreloadCacheArtifact>(SLOT_SOL105_PRELOAD_CACHE)
            .and_then(|pc| pc.preloads.get(&preload.subcase_id))
            .map(|(lc, _)| (lc.temp_load_set_id, lc.temp_init_set_id))
            .or_else(|| {
                ctx.state_bag
                    .get::<ActiveSubcaseArtifact>(SLOT_ACTIVE_SUBCASE)
                    .and_then(|a| a.preload_load_case.as_ref())
                    .map(|lc| (lc.temp_load_set_id, lc.temp_init_set_id))
            })
            .unwrap_or((None, None));

        let storage = parse_storage(param_str(ctx.params, "storage", "SymmetricLower"))?;
        let assembler = build_fem_assembler(case, storage, phys.deterministic, phys.subcase_id)?;
        let u_static_mapped = remap_dof_vector(
            &preload.u_full,
            &preload.dof_layout,
            &phys.physical.dof_layout,
        );
        let k_g = assembler.assemble_geometric_stiffness_with_thermal(
            case,
            &phys.physical.dof_layout,
            &u_static_mapped,
            temp_load_id,
            temp_init_id,
        )?;
        let nrows = k_g.nrows();
        let nnz = k_g.nnz();

        let out_slot = slot_out(ctx, "geom_stiffness", "sol105.geom_stiffness").to_string();
        ctx.state_bag.insert(
            out_slot,
            Arc::new(MatrixArtifact {
                matrix: Arc::new(k_g),
                coupled_mass: false,
                preload_subcase_id: Some(preload.subcase_id),
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "preload_subcase_id": preload.subcase_id,
            "nrows": nrows,
            "nnz": nnz,
        }))
    }
}


// ============================================================================
// 8. `fem.recover_fields`
// ============================================================================

#[derive(Debug, Default)]
pub struct RecoverFieldsOperator;

impl WorkflowOperator for RecoverFieldsOperator {
    fn op_id(&self) -> &str {
        "fem.recover_fields"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.recover_fields' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;

        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let u_slot = slot_in(ctx, "u_phys", "sol.u_phys");
        let out_slot = slot_out(ctx, "subcase_result", "sol.subcase_result").to_string();

        let store_as_preload = param_bool(ctx.params, "store_as_preload", false);
        let smooth_stress = param_bool(ctx.params, "smooth_stress", true);

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'fem.recover_fields' missing physical system in '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'fem.recover_fields' missing algebraic system in '{alg_slot}'"),
                )
            })?
            .clone();
        let rec_disp = ctx
            .state_bag
            .get::<RecoveredDisplacementArtifact>(u_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'fem.recover_fields' missing recovered displacement in '{u_slot}'"),
                )
            })?
            .clone();

        // Handle cached SOL 105 preload hit cleanly.
        if let Some(hit_id) = phys
            .preload_cache_hit
            .or(alg.preload_cache_hit)
            .or(rec_disp.preload_cache_hit)
        {
            let cached_res = ctx
                .state_bag
                .get::<Sol105PreloadCacheArtifact>(SLOT_SOL105_PRELOAD_CACHE)
                .and_then(|pc| pc.preloads.get(&hit_id))
                .map(|(_, r)| r.clone())
                .ok_or_else(|| {
                    control_error(
                        control_error_code::ENTITY_NOT_FOUND,
                        format!("Preload cache hit for subcase {hit_id} missing from StateBag"),
                    )
                })?;
            ctx.state_bag.insert(
                out_slot,
                Arc::new(SubcaseResultArtifact {
                    result: cached_res,
                    recovery: None,
                }),
            );
            return Ok(serde_json::json!({
                "subcase_id": hit_id,
                "preload_cache_hit": true,
            }));
        }

        let lc = &phys.load_case;
        let cfg = phys
            .effective_config
            .clone()
            .unwrap_or_else(|| SubcaseSolveConfig {
                constraint_method: alg.constraint_method,
                storage: phys.storage,
                deterministic: phys.deterministic,
                enable_local_rotation: alg.enable_local_rotation,
                enable_auto_spc: alg.enable_auto_spc,
                auto_spc_tol: alg.auto_spc_tol,
                enable_scaling: alg.enable_scaling,
                enable_reordering: alg.enable_reordering,
                ..SubcaseSolveConfig::default()
            });

        let assembler = build_fem_assembler(case, phys.storage, phys.deterministic, lc.id)?;
        let recovery = assembler.compute_internal_forces_with_thermal(
            case,
            &phys.physical,
            &rec_disp.u_full,
            lc.temp_load_set_id,
            lc.temp_init_set_id,
        )?;

        let mut f_mech_glob: Vec<f64> = if lc.temp_load_set_id.is_some() {
            let f_th = assembler.assemble_thermal_load_vector(
                case,
                &phys.physical.dof_layout,
                lc.temp_load_set_id,
                lc.temp_init_set_id,
            )?;
            phys.physical
                .f_ext
                .iter()
                .zip(f_th.iter())
                .map(|(&fe, &ft)| fe - ft)
                .collect()
        } else {
            phys.physical.f_ext.clone()
        };
        if case.has_initial_stresses() {
            let f_init =
                assembler.assemble_initial_stress_load_vector(case, &phys.physical.dof_layout)?;
            for (fm, &fi) in f_mech_glob.iter_mut().zip(f_init.iter()) {
                *fm -= fi;
            }
        }

        let (f_int_loc, f_ext_loc) = match &alg.rot_pass {
            Some(rot) => (
                rot.global_to_local(&recovery.f_int)?,
                rot.global_to_local(&f_mech_glob)?,
            ),
            None => (recovery.f_int.clone(), f_mech_glob.clone()),
        };
        let lambda_mpc = if let Some((elim_pass, tok)) = &alg.elim_mpc_for_mult {
            let (_ls, lm) = elim_pass.recover_multipliers(&f_int_loc, &f_ext_loc, tok)?;
            lm
        } else {
            rec_disp.lambda_mpc.clone()
        };

        let r_s_loc = compute_support_reactions(
            &f_int_loc,
            &f_ext_loc,
            phys.physical.constraints_mpc.as_ref().map(|(c, _)| c),
            lambda_mpc.as_deref(),
        )?;
        let reactions_vec = match &alg.rot_pass {
            Some(rot) => rot.local_to_global(&r_s_loc)?,
            None => r_s_loc.clone(),
        };
        let r_s_support_loc: Vec<f64> = r_s_loc
            .iter()
            .zip(alg.support_dof_mask.iter())
            .map(|(&val, &is_sup)| if is_sup { val } else { 0.0 })
            .collect();
        let r_s_support_glob = match &alg.rot_pass {
            Some(rot) => rot.local_to_global(&r_s_support_loc)?,
            None => r_s_support_loc.clone(),
        };

        let r_discrete_all = assembler.compute_discrete_ground_reactions(
            case,
            &phys.physical.dof_layout,
            &rec_disp.u_full,
            true,
        )?;
        let r_s_with_ground_glob: Vec<f64> = r_s_support_glob
            .iter()
            .zip(r_discrete_all.iter())
            .map(|(&rs, &rg)| rs + rg)
            .collect();

        let equilibrium = compute_case_equilibrium(
            case,
            &phys.physical.dof_layout,
            &phys.physical.stiffness,
            &rec_disp.u_full,
            &f_mech_glob,
            &r_s_with_ground_glob,
        )?;

        let equilibrium_with_mpc = if let (Some((cm, _)), Some(lm)) = (
            phys.physical.constraints_mpc.as_ref(),
            lambda_mpc.as_deref(),
        ) {
            let mut cm_t_lm = vec![0.0_f64; f_int_loc.len()];
            cm.spmv_transpose(lm, &mut cm_t_lm)?;
            let total_reac_loc: Vec<f64> = r_s_support_loc
                .iter()
                .zip(cm_t_lm.iter())
                .map(|(&rs, &cm_l)| rs - cm_l)
                .collect();
            let mut total_reac_glob = match &alg.rot_pass {
                Some(rot) => rot.local_to_global(&total_reac_loc)?,
                None => total_reac_loc,
            };
            for (dst, &rd) in total_reac_glob.iter_mut().zip(r_discrete_all.iter()) {
                *dst += rd;
            }
            compute_case_equilibrium(
                case,
                &phys.physical.dof_layout,
                &phys.physical.stiffness,
                &rec_disp.u_full,
                &f_mech_glob,
                &total_reac_glob,
            )?
        } else {
            equilibrium
        };

        let u_loc_owned = match &alg.rot_pass {
            Some(rot) => Some(rot.global_to_local(&rec_disp.u_full)?),
            None => None,
        };
        let u_loc: &[f64] = u_loc_owned.as_deref().unwrap_or(&rec_disp.u_full);

        // Mandatory P0-1 physical verification gate before accepting any subcase result!
        let max_constraint_residual = verify_subcase_physics(
            lc.id,
            &cfg,
            &rec_disp.u_full,
            u_loc,
            &reactions_vec,
            phys.physical.constraints_support.as_ref(),
            phys.physical.constraints_mpc.as_ref(),
            &equilibrium_with_mpc,
        )?;

        let (displacement_field, max_displacement, max_displacement_ext_node) =
            build_nodal_vector_field(
                "displacement",
                case,
                &phys.physical.dof_layout,
                &rec_disp.u_full,
                &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
            )?;
        let (reaction_field, _, _) = build_nodal_vector_field(
            "reaction",
            case,
            &phys.physical.dof_layout,
            &reactions_vec,
            &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
        )?;
        let (
            stress_gp_field,
            strain_gp_field,
            stress_elem_field,
            von_mises_elem_field,
            max_von_mises,
            max_von_mises_ext_elem,
            gp_ranges,
        ) = build_stress_and_strain_fields(case, &recovery)?;

        let mut smoothed_stress_by_property = BTreeMap::new();
        if smooth_stress {
            let smoothed = smooth_element_field_per_property(&case.mesh, &stress_elem_field)?;
            for (pid, sm) in smoothed {
                smoothed_stress_by_property.insert(pid, sm.field);
            }
        }

        if let Some(sink) = session.event_sink() {
            let now_ms = phys.start_instant.elapsed().as_millis() as u64;
            sink.emit(Event {
                seq: 1,
                timestamp_ms: now_ms,
                source: "control.sol101".to_string(),
                kind: EventKind::Metric {
                    name: "equilibrium.force_error".to_string(),
                    value: equilibrium.force_error,
                    unit: None,
                    tags: BTreeMap::from([("subcase".to_string(), lc.id.to_string())]),
                },
            });
            sink.emit(Event {
                seq: 2,
                timestamp_ms: now_ms,
                source: "control.sol101".to_string(),
                kind: EventKind::Timing {
                    name: format!("sol101.subcase_{}", lc.id),
                    duration_ms: phys.start_instant.elapsed().as_secs_f64() * 1000.0,
                },
            });
        }

        let attempt_id = ctx
            .state_bag
            .get::<AttemptIdArtifact>(SLOT_SOL101_ATTEMPT_ID)
            .map(|a| a.attempt_id)
            .or_else(|| {
                ctx.state_bag
                    .get::<ActiveSubcaseArtifact>(SLOT_ACTIVE_SUBCASE)
                    .map(|a| a.attempt_id)
            })
            .unwrap_or(0);

        let sc_res = SubcaseResult {
            subcase_id: lc.id,
            attempt_id,
            effective_config: cfg.clone(),
            versions: phys.versions,
            units_tag: case.mesh.units_tag.clone(),
            coord_frame: "Global".to_string(),
            dof_layout: phys.physical.dof_layout.clone(),
            external_ids: case.mesh.external_ids.clone(),
            u_full: Arc::from(rec_disp.u_full),
            reactions: Arc::from(reactions_vec),
            displacement_field,
            reaction_field,
            gp_ranges,
            stress_gp_field,
            strain_gp_field,
            stress_elem_field,
            von_mises_elem_field,
            smoothed_stress_by_property,
            equilibrium,
            max_constraint_residual,
            backward_error: rec_disp.backward_error,
            max_displacement,
            max_displacement_ext_node,
            max_von_mises,
            max_von_mises_ext_elem,
            symbolic_reused: rec_disp.symbolic_reused,
            factorization_reused: rec_disp.factorization_reused,
        };

        let recovery_arc = Arc::new(recovery);
        if store_as_preload {
            let mut pcache = ctx
                .state_bag
                .get::<Sol105PreloadCacheArtifact>(SLOT_SOL105_PRELOAD_CACHE)
                .cloned()
                .unwrap_or_default();
            pcache.preloads.insert(lc.id, (lc.clone(), sc_res.clone()));
            ctx.state_bag
                .insert(SLOT_SOL105_PRELOAD_CACHE, Arc::new(pcache));
        } else {
            let start_instant = ctx
                .state_bag
                .get::<AttemptIdArtifact>(SLOT_SOL101_ATTEMPT_ID)
                .map(|a| a.start_instant)
                .unwrap_or(phys.start_instant);
            let mut accum = ctx
                .state_bag
                .get::<Sol101AccumulatorArtifact>(SLOT_SOL101_ACCUMULATOR)
                .cloned()
                .unwrap_or_else(|| Sol101AccumulatorArtifact {
                    attempt_id,
                    versions: phys.versions,
                    start_instant,
                    subcases: BTreeMap::new(),
                    effective_configs: BTreeMap::new(),
                    recoveries: BTreeMap::new(),
                });
            accum.effective_configs.insert(lc.id, cfg);
            accum.subcases.insert(lc.id, sc_res.clone());
            accum.recoveries.insert(lc.id, Arc::clone(&recovery_arc));
            ctx.state_bag
                .insert(SLOT_SOL101_ACCUMULATOR, Arc::new(accum));
        }

        ctx.state_bag.insert(
            out_slot,
            Arc::new(SubcaseResultArtifact {
                result: sc_res,
                recovery: Some(recovery_arc),
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": lc.id,
            "max_displacement": max_displacement,
            "max_von_mises": max_von_mises,
            "equilibrium_force_error": equilibrium.force_error,
            "equilibrium_moment_error": equilibrium.moment_error,
            "max_constraint_residual": max_constraint_residual,
            "backward_error": rec_disp.backward_error,
            "symbolic_reused": rec_disp.symbolic_reused,
            "factorization_reused": rec_disp.factorization_reused,
        }))
    }
}

// ============================================================================
// 9. `control.commit_attempt`
// ============================================================================

#[derive(Debug, Default)]
pub struct CommitAttemptOperator;

impl WorkflowOperator for CommitAttemptOperator {
    fn op_id(&self) -> &str {
        "control.commit_attempt"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let sol_type = param_str(ctx.params, "sol_type", "sol_101")
            .trim()
            .to_ascii_lowercase();

        let attempt_id = ctx.state_bag.get::<AttemptIdArtifact>(SLOT_NONSTATIC_ATTEMPT_ID)
            .map(|a| a.attempt_id);
        match sol_type.as_str() {
            "sol_101" | "101" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL101_ACCUMULATOR).to_string();
                let out_slot = slot_out(ctx, "result", SLOT_SOL101_RESULT).to_string();
                let accum = ctx
                    .state_bag
                    .get::<Sol101AccumulatorArtifact>(&accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 101 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let aid_from_bag = ctx
                    .state_bag
                    .get::<AttemptIdArtifact>(SLOT_SOL101_ATTEMPT_ID)
                    .map(|a| a.attempt_id);
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(
                        control_error_code::INVALID_WORKFLOW,
                        "Operator 'control.commit_attempt' requires an active ControlSession",
                    )
                })?;
                let attempt_id = if accum.attempt_id > 0 {
                    accum.attempt_id
                } else if let Some(aid) = aid_from_bag {
                    aid
                } else {
                    session.allocate_attempt_id()
                };
                let run_res = Sol101RunResult {
                    attempt_id,
                    effective_configs: accum.effective_configs,
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                };
                let committed = session.commit_sol101_attempt(attempt_id, run_res)?;
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol101ResultArtifact(Arc::clone(&committed))));
                ctx.state_bag.insert(
                    SLOT_SOL101_RESULT,
                    Arc::new(Sol101ResultArtifact(Arc::clone(&committed))),
                );

                Ok(serde_json::json!({
                    "sol_type": "sol_101",
                    "attempt_id": committed.attempt_id,
                    "subcase_count": committed.subcases.len(),
                    "elapsed_ms": committed.elapsed_ms,
                }))
            }
            "sol_103" | "103" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL103_ACCUMULATOR);
                let accum = ctx
                    .state_bag
                    .get::<Sol103AccumulatorArtifact>(accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 103 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let res = Arc::new(Sol103RunResult {
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                });
                let out_slot = slot_out(ctx, "result", SLOT_SOL103_RESULT).to_string();
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol103ResultArtifact(Arc::clone(&res))));
                ctx.state_bag
                    .insert(SLOT_SOL103_RESULT, Arc::new(Sol103ResultArtifact(Arc::clone(&res))));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_103",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                });
                let slot = SLOT_SOL103_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            "sol_105" | "105" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL105_ACCUMULATOR);
                let accum = ctx
                    .state_bag
                    .get::<Sol105AccumulatorArtifact>(accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 105 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let res = Arc::new(Sol105RunResult {
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                });
                let out_slot = slot_out(ctx, "result", SLOT_SOL105_RESULT).to_string();
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol105ResultArtifact(Arc::clone(&res))));
                ctx.state_bag
                    .insert(SLOT_SOL105_RESULT, Arc::new(Sol105ResultArtifact(Arc::clone(&res))));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_105",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                });
                let slot = SLOT_SOL105_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            "sol_106" | "106" => {
                let in_slot = slot_in(ctx, "result", SLOT_SOL106_RESULT);
                let res_art = ctx
                    .state_bag
                    .get::<Sol106ResultArtifact>(in_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 106 result in '{in_slot}'"),
                        )
                    })?
                    .clone();
                let out_slot = slot_out(ctx, "result", SLOT_SOL106_RESULT).to_string();
                ctx.state_bag.insert(out_slot, Arc::new(res_art.clone()));
                ctx.state_bag
                    .insert(SLOT_SOL106_RESULT, Arc::new(res_art.clone()));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_106",
                    "final_load_factor": res_art.0.final_load_factor,
                    "increments": res_art.0.increments.len(),
                    "total_iterations": res_art.0.total_iterations,
                    "total_cutbacks": res_art.0.total_cutbacks,
                    "max_displacement": res_art.0.fields.max_displacement,
                    "max_kappa": res_art.0.fields.max_kappa,
                });
                let slot = SLOT_SOL106_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            "sol_108" | "108" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL108_ACCUMULATOR);
                let accum = ctx
                    .state_bag
                    .get::<Sol108AccumulatorArtifact>(accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 108 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let res = Arc::new(Sol108RunResult {
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                });
                let out_slot = slot_out(ctx, "result", SLOT_SOL108_RESULT).to_string();
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol108ResultArtifact(Arc::clone(&res))));
                ctx.state_bag
                    .insert(SLOT_SOL108_RESULT, Arc::new(Sol108ResultArtifact(Arc::clone(&res))));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_108",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                });
                let slot = SLOT_SOL108_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            "sol_111" | "111" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL111_ACCUMULATOR);
                let accum = ctx
                    .state_bag
                    .get::<Sol111AccumulatorArtifact>(accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 111 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let res = Arc::new(Sol111RunResult {
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                });
                let out_slot = slot_out(ctx, "result", SLOT_SOL111_RESULT).to_string();
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol111ResultArtifact(Arc::clone(&res))));
                ctx.state_bag
                    .insert(SLOT_SOL111_RESULT, Arc::new(Sol111ResultArtifact(Arc::clone(&res))));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_111",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                });
                let slot = SLOT_SOL111_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            "sol_109" | "109" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL109_ACCUMULATOR);
                let accum = ctx
                    .state_bag
                    .get::<Sol109AccumulatorArtifact>(accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 109 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let res = Arc::new(Sol109RunResult {
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                });
                let out_slot = slot_out(ctx, "result", SLOT_SOL109_RESULT).to_string();
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol109ResultArtifact(Arc::clone(&res))));
                ctx.state_bag
                    .insert(SLOT_SOL109_RESULT, Arc::new(Sol109ResultArtifact(Arc::clone(&res))));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_109",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                });
                let slot = SLOT_SOL109_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            "sol_112" | "112" => {
                let accum_slot = slot_in(ctx, "accumulator", SLOT_SOL112_ACCUMULATOR);
                let accum = ctx
                    .state_bag
                    .get::<Sol112AccumulatorArtifact>(accum_slot)
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::UNSOLVED_SNAPSHOT,
                            format!("Operator 'control.commit_attempt' missing SOL 112 accumulator in '{accum_slot}'"),
                        )
                    })?
                    .clone();
                let res = Arc::new(Sol112RunResult {
                    versions: accum.versions,
                    subcases: accum.subcases,
                    elapsed_ms: accum.start_instant.elapsed().as_secs_f64() * 1000.0,
                });
                let out_slot = slot_out(ctx, "result", SLOT_SOL112_RESULT).to_string();
                ctx.state_bag
                    .insert(out_slot, Arc::new(Sol112ResultArtifact(Arc::clone(&res))));
                ctx.state_bag
                    .insert(SLOT_SOL112_RESULT, Arc::new(Sol112ResultArtifact(Arc::clone(&res))));

                let mut metrics = serde_json::json!({
                    "sol_type": "sol_112",
                    "subcase_count": res.subcases.len(),
                    "elapsed_ms": res.elapsed_ms,
                });
                let slot = SLOT_SOL112_RESULT;
                let artifact = ctx.state_bag.get_dyn(slot).expect("installed result").clone();
                let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
                    control_error(control_error_code::INVALID_WORKFLOW, "Result commit requires a session")
                })?;
                session.commit_artifact(attempt_id, slot, artifact, &mut metrics)?;
                Ok(metrics)
            }
            other => Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Unknown sol_type '{other}' in 'control.commit_attempt'"),
            )),
        }
    }
}


// ============================================================================
// 11. `io.smooth_stresses`
// ============================================================================

#[derive(Debug, Default)]
pub struct SmoothStressesOperator;

impl WorkflowOperator for SmoothStressesOperator {
    fn op_id(&self) -> &str {
        "io.smooth_stresses"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'io.smooth_stresses' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let result = ctx
            .state_bag
            .get::<Sol101ResultArtifact>(SLOT_SOL101_RESULT)
            .map(|r| Arc::clone(&r.0))
            .or_else(|| session.last_result().cloned())
            .ok_or_else(|| {
                control_error(
                    control_error_code::UNSOLVED_SNAPSHOT,
                    "Operator 'io.smooth_stresses' requires a solved SOL 101 result",
                )
            })?;

        let method_raw = param_str(ctx.params, "method", "element_property")
            .trim()
            .to_ascii_lowercase();
        let per_property_group = param_bool(ctx.params, "per_property_group", true);
        let filter_sc = param_opt_u32(ctx.params, "subcase_id");

        let accum_recoveries = ctx
            .state_bag
            .get::<Sol101AccumulatorArtifact>(SLOT_SOL101_ACCUMULATOR)
            .map(|a| a.recoveries.clone())
            .unwrap_or_default();

        let mut by_subcase: BTreeMap<u32, BTreeMap<u32, FieldBuffer>> = BTreeMap::new();
        for (&sc_id, sc) in &result.subcases {
            if let Some(target) = filter_sc {
                if sc_id != target {
                    continue;
                }
            }

            let mut prop_map: BTreeMap<u32, FieldBuffer> = BTreeMap::new();
            let use_nodal_gp = matches!(
                method_raw.as_str(),
                "spr" | "superconvergent_patch_recovery" | "average" | "nodal_average"
            );

            if use_nodal_gp {
                let sm_method = if matches!(
                    method_raw.as_str(),
                    "spr" | "superconvergent_patch_recovery"
                ) {
                    SmoothingMethod::SuperconvergentPatchRecovery
                } else {
                    SmoothingMethod::NodalAverage
                };
                let rec_opt = accum_recoveries.get(&sc_id).cloned().or_else(|| {
                    let assembler =
                        build_fem_assembler(case, MatrixStorage::SymmetricLower, true, sc_id)
                            .ok()?;
                    let phys = assembler
                        .assemble_linear_subcase(case, sc_id, VersionChain::new())
                        .ok()?;
                    assembler
                        .compute_internal_forces(case, &phys, &sc.u_full)
                        .ok()
                        .map(Arc::new)
                });
                let all_continuum = rec_opt
                    .as_ref()
                    .map(|rec| {
                        !rec.blocks.is_empty()
                            && rec.blocks.iter().all(|b| b.gauss_points_per_elem > 0)
                    })
                    .unwrap_or(false);
                if let (true, Some(rec)) = (all_continuum, rec_opt) {
                    if let Ok(smoothed) = smooth_nodal_stresses(
                        case,
                        &rec,
                        &SmoothingConfig {
                            method: sm_method,
                            per_property_group,
                        },
                    ) {
                        for grp in smoothed.groups {
                            let key = grp.property_id.map(|p| p.0).unwrap_or(0);
                            let name = match grp.property_id {
                                Some(p) => format!("smoothed_stress_prop_{}", p.0),
                                None => "smoothed_stress_global".to_string(),
                            };
                            let buf = grp.to_field_buffer(name, case.mesh.units_tag.clone())?;
                            prop_map.insert(key, buf);
                        }
                    }
                }
            }

            if prop_map.is_empty() {
                if !sc.smoothed_stress_by_property.is_empty() {
                    for (&PropertyId(pid), buf) in &sc.smoothed_stress_by_property {
                        prop_map.insert(pid, buf.clone());
                    }
                } else {
                    let smoothed =
                        smooth_element_field_per_property(&case.mesh, &sc.stress_elem_field)?;
                    for (PropertyId(pid), sm) in smoothed {
                        prop_map.insert(pid, sm.field);
                    }
                }
            }
            by_subcase.insert(sc_id, prop_map);
        }

        let sc_count = by_subcase.len();
        let out_slot = slot_out(ctx, "smoothed", SLOT_SOL101_SMOOTHED).to_string();
        ctx.state_bag.insert(
            out_slot,
            Arc::new(SmoothedStressArtifact {
                by_subcase: by_subcase.clone(),
            }),
        );
        ctx.state_bag.insert(
            SLOT_SOL101_SMOOTHED,
            Arc::new(SmoothedStressArtifact { by_subcase }),
        );

        Ok(serde_json::json!({
            "method": method_raw,
            "per_property_group": per_property_group,
            "subcases_smoothed": sc_count,
        }))
    }
}

// ============================================================================
// 12. `io.export_vtu`
// ============================================================================

#[derive(Debug, Default)]
pub struct ExportVtuOperator;

impl WorkflowOperator for ExportVtuOperator {
    fn op_id(&self) -> &str {
        "io.export_vtu"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'io.export_vtu' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let result = ctx
            .state_bag
            .get::<Sol101ResultArtifact>(SLOT_SOL101_RESULT)
            .map(|r| Arc::clone(&r.0))
            .or_else(|| session.last_result().cloned())
            .ok_or_else(|| {
                control_error(
                    control_error_code::UNSOLVED_SNAPSHOT,
                    "Operator 'io.export_vtu' requires a solved SOL 101 result",
                )
            })?;

        let raw_dir = ctx
            .params
            .get("output_dir")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    "Operator 'io.export_vtu' requires 'output_dir' param",
                )
            })?;
        let base_dir = ctx
            .state_bag
            .get::<BaseDirArtifact>(SLOT_WORKFLOW_BASE_DIR)
            .map(|b| b.0.as_path());
        let full_dir = match base_dir {
            Some(bd) if !Path::new(raw_dir).is_absolute() => bd.join(raw_dir),
            _ => PathBuf::from(raw_dir),
        };

        let branch_id = param_str(ctx.params, "branch_id", "main");
        let step_id = param_opt_u32(ctx.params, "step_id").unwrap_or(0);
        let include_smoothed = param_bool(ctx.params, "include_smoothed", true);
        let filter_sc = param_opt_u32(ctx.params, "subcase_id");

        let mut cfg = VtuPvdConfig::new(&full_dir);
        cfg.per_property_group_smoothing = include_smoothed;
        let mut sink = VtuPvdSink::new((*case.mesh).clone(), cfg)?;

        for (&sc_id, sc) in &result.subcases {
            if let Some(target) = filter_sc {
                if sc_id != target {
                    continue;
                }
            }
            let node_key = ResultKey {
                branch_id: branch_id.to_string(),
                subcase_id: sc.subcase_id,
                step_id,
                location: LocationKind::Node.to_tag(),
            };
            sink.write_field(&node_key, &sc.displacement_field)?;
            sink.write_field(&node_key, &sc.reaction_field)?;

            let elem_key = ResultKey {
                branch_id: branch_id.to_string(),
                subcase_id: sc.subcase_id,
                step_id,
                location: LocationKind::ElementCenter.to_tag(),
            };
            sink.write_field(&elem_key, &sc.stress_elem_field)?;
            sink.write_field(&elem_key, &sc.von_mises_elem_field)?;

            let gp_key = ResultKey {
                branch_id: branch_id.to_string(),
                subcase_id: sc.subcase_id,
                step_id,
                location: LocationKind::GaussPoint.to_tag(),
            };
            sink.write_field(&gp_key, &sc.stress_gp_field)?;
            sink.write_field(&gp_key, &sc.strain_gp_field)?;

            if include_smoothed {
                for (&PropertyId(pid), buf) in &sc.smoothed_stress_by_property {
                    let sm_key = ResultKey {
                        branch_id: branch_id.to_string(),
                        subcase_id: sc.subcase_id,
                        step_id,
                        location: LocationTag::new(format!("{LOC_NODE_SMOOTHED}:prop_{pid}")),
                    };
                    sink.write_field(&sm_key, buf)?;
                }
            }
        }
        sink.flush()?;

        let entries = sink.written_entries();
        let pvd_path = sink.pvd_path().display().to_string();
        let vtu_files: Vec<String> = entries
            .iter()
            .map(|e| e.full_path.display().to_string())
            .collect();

        Ok(serde_json::json!({
            "output_dir": full_dir.display().to_string(),
            "pvd_path": pvd_path,
            "vtu_files": vtu_files,
            "entry_count": entries.len(),
            "include_smoothed": include_smoothed,
        }))
    }
}

