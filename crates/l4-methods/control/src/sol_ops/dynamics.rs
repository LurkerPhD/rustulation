use super::*;

// ============================================================================
// 13. `fem.assemble_dynamic_load` (SOL 108 / SOL 111 Complex Harmonic Load)
// ============================================================================

#[derive(Debug, Default)]
pub struct AssembleDynamicLoadOperator;

impl WorkflowOperator for AssembleDynamicLoadOperator {
    fn op_id(&self) -> &str {
        "fem.assemble_dynamic_load"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.assemble_dynamic_load' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let phys_slot = slot_in(ctx, "physical", "sol108.physical");
        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'fem.assemble_dynamic_load' missing physical system in slot '{phys_slot}'"
                    ),
                )
            })?
            .clone();

        let lc = &phys.load_case;
        let layout = &phys.physical.dof_layout;
        let n_dofs = layout.num_dofs();

        // 1. Resolve excitation frequencies (Hz) from FREQUENCY = sid (or first table if bulk-only).
        let freq_table = lc
            .frequency_set_id
            .and_then(|fid| case.frequency_tables.get(&fid))
            .or_else(|| case.frequency_tables.values().next())
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Frequency response subcase {} has no FREQUENCY table (FREQ/FREQ1/FREQ2)",
                        lc.id
                    ),
                )
            })?;
        let frequencies_hz = freq_table.evaluate_frequencies();
        if frequencies_hz.is_empty() {
            return Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!(
                    "FrequencyTable {} for subcase {} evaluates to 0 frequencies",
                    freq_table.id, lc.id
                ),
            ));
        }

        // 2. Resolve DLOAD / RLOAD1 / RLOAD2 active terms for this subcase.
        let dload_sid = lc.dload_set_id.or_else(|| {
            case.dload_combos
                .keys()
                .next()
                .copied()
                .or_else(|| case.rload1s.first().map(|r| r.sid))
                .or_else(|| case.rload2s.first().map(|r| r.sid))
        });

        let mut active_rload1s: Vec<(f64, &fem_ir::Rload1)> = Vec::new();
        let mut active_rload2s: Vec<(f64, &fem_ir::Rload2)> = Vec::new();
        if let Some(root_sid) = dload_sid {
            let mut visited = std::collections::BTreeSet::new();
            collect_dload_terms(
                case,
                root_sid,
                1.0,
                &mut visited,
                &mut active_rload1s,
                &mut active_rload2s,
            )?;
        }

        // 3. Assemble real spatial load vector A for each unique excite_id (DAREA, LSEQ, or LoadSet).
        let mut unique_excite_ids = std::collections::BTreeSet::new();
        for (_, r) in &active_rload1s {
            unique_excite_ids.insert(r.excite_id);
        }
        for (_, r) in &active_rload2s {
            unique_excite_ids.insert(r.excite_id);
        }

        let assembler = build_fem_assembler(case, phys.storage, phys.deterministic, lc.id)?;
        let mut spatial_vectors: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for excite_id in unique_excite_ids {
            let mut a_vec = vec![0.0_f64; n_dofs];

            // (a) DAREA spatial point scale factors (defined in each node's local CD frame -> rotate to global).
            let mut darea_by_node: BTreeMap<fem_ir::NodeId, ([f64; 3], [f64; 3])> =
                BTreeMap::new();
            for da in case.darea_loads.iter().filter(|d| d.sid == excite_id) {
                let entry = darea_by_node
                    .entry(da.node_id)
                    .or_insert(([0.0; 3], [0.0; 3]));
                match da.dof {
                    DofKind::Tx => entry.0[0] += da.scale,
                    DofKind::Ty => entry.0[1] += da.scale,
                    DofKind::Tz => entry.0[2] += da.scale,
                    DofKind::Rx => entry.1[0] += da.scale,
                    DofKind::Ry => entry.1[1] += da.scale,
                    DofKind::Rz => entry.1[2] += da.scale,
                    other => {
                        if let Some(idx) = layout.node_dof(da.node_id, other) {
                            a_vec[idx] += da.scale;
                        }
                    }
                }
            }
            for (nid, (f_loc, m_loc)) in darea_by_node {
                let (f_glob, m_glob) = if let Some(fid) = case.mesh.node_frames.get(&nid) {
                    let basis = case.mesh.frames[fid].basis_at(case.mesh.coord(nid));
                    (
                        [
                            basis[0][0] * f_loc[0] + basis[1][0] * f_loc[1] + basis[2][0] * f_loc[2],
                            basis[0][1] * f_loc[0] + basis[1][1] * f_loc[1] + basis[2][1] * f_loc[2],
                            basis[0][2] * f_loc[0] + basis[1][2] * f_loc[1] + basis[2][2] * f_loc[2],
                        ],
                        [
                            basis[0][0] * m_loc[0] + basis[1][0] * m_loc[1] + basis[2][0] * m_loc[2],
                            basis[0][1] * m_loc[0] + basis[1][1] * m_loc[1] + basis[2][1] * m_loc[2],
                            basis[0][2] * m_loc[0] + basis[1][2] * m_loc[1] + basis[2][2] * m_loc[2],
                        ],
                    )
                } else {
                    (f_loc, m_loc)
                };
                for (dk, val) in [
                    (DofKind::Tx, f_glob[0]),
                    (DofKind::Ty, f_glob[1]),
                    (DofKind::Tz, f_glob[2]),
                    (DofKind::Rx, m_glob[0]),
                    (DofKind::Ry, m_glob[1]),
                    (DofKind::Rz, m_glob[2]),
                ] {
                    if val != 0.0 {
                        if let Some(idx) = layout.node_dof(nid, dk) {
                            a_vec[idx] += val;
                        }
                    }
                }
            }

            // (b) LSEQ static-to-dynamic mapping (if Case Control LOADSET = sid is active).
            let mut static_lids: Vec<u32> = Vec::new();
            if let Some(lsid) = lc.loadset_id {
                for lseq in case
                    .lseqs
                    .iter()
                    .filter(|l| l.sid == lsid && l.excite_id == excite_id)
                {
                    if let Some(lid) = lseq.load_set_id {
                        if case.load_sets.contains_key(&lid) && !static_lids.contains(&lid) {
                            static_lids.push(lid);
                        }
                    }
                }
            }
            // (c) Direct static LoadSet matching excite_id (FORCE/MOMENT/PLOAD* referenced directly).
            if case.load_sets.contains_key(&excite_id) && !static_lids.contains(&excite_id) {
                static_lids.push(excite_id);
            }

            for lid in static_lids {
                let ps_load = assembler.assemble_physical_system_with_thermal(
                    case,
                    Some(lid),
                    &ExtraNeumannLoads::default(),
                    lc.constraint_set_id,
                    None,
                    None,
                    phys.versions,
                )?;
                let mapped = remap_dof_vector(&ps_load.f_ext, &ps_load.dof_layout, layout);
                for (dst, &src) in a_vec.iter_mut().zip(mapped.iter()) {
                    *dst += src;
                }
            }

            spatial_vectors.insert(excite_id, a_vec);
        }

        // 4. Evaluate complex force vector F(f_k) = F_re(f_k) + i F_im(f_k) at every frequency.
        let mut forces_re_full = Vec::with_capacity(frequencies_hz.len());
        let mut forces_im_full = Vec::with_capacity(frequencies_hz.len());

        for &f_hz in &frequencies_hz {
            let mut f_re = vec![0.0_f64; n_dofs];
            let mut f_im = vec![0.0_f64; n_dofs];

            for &(scale, r1) in &active_rload1s {
                let c = r1
                    .tc_table_id
                    .and_then(|tid| case.table_d1s.get(&tid))
                    .map(|t| t.evaluate(f_hz))
                    .or(r1.tc_const)
                    .unwrap_or(0.0);
                let d = r1
                    .td_table_id
                    .and_then(|tid| case.table_d1s.get(&tid))
                    .map(|t| t.evaluate(f_hz))
                    .or(r1.td_const)
                    .unwrap_or(0.0);
                let angle = r1.dphase.to_radians() - 2.0 * std::f64::consts::PI * f_hz * r1.delay;
                let (sin_a, cos_a) = angle.sin_cos();
                let h_re = scale * (c * cos_a - d * sin_a);
                let h_im = scale * (c * sin_a + d * cos_a);
                if let Some(a_vec) = spatial_vectors.get(&r1.excite_id) {
                    for i in 0..n_dofs {
                        let a = a_vec[i];
                        if a != 0.0 {
                            f_re[i] += h_re * a;
                            f_im[i] += h_im * a;
                        }
                    }
                }
            }

            for &(scale, r2) in &active_rload2s {
                let b = r2
                    .tb_table_id
                    .and_then(|tid| case.table_d1s.get(&tid))
                    .map(|t| t.evaluate(f_hz))
                    .or(r2.tb_const)
                    .unwrap_or(0.0);
                let phi_deg = r2
                    .tp_table_id
                    .and_then(|tid| case.table_d1s.get(&tid))
                    .map(|t| t.evaluate(f_hz))
                    .or(r2.tp_const)
                    .unwrap_or(0.0);
                let angle = (phi_deg + r2.dphase).to_radians()
                    - 2.0 * std::f64::consts::PI * f_hz * r2.delay;
                let (sin_a, cos_a) = angle.sin_cos();
                let h_re = scale * b * cos_a;
                let h_im = scale * b * sin_a;
                if let Some(a_vec) = spatial_vectors.get(&r2.excite_id) {
                    for i in 0..n_dofs {
                        let a = a_vec[i];
                        if a != 0.0 {
                            f_re[i] += h_re * a;
                            f_im[i] += h_im * a;
                        }
                    }
                }
            }

            forces_re_full.push(f_re);
            forces_im_full.push(f_im);
        }

        let n_freq = frequencies_hz.len();
        let n_spatial = spatial_vectors.len();
        let out_slot = slot_out(ctx, "dynamic_load", "sol108.dynamic_load").to_string();
        ctx.state_bag.insert(
            out_slot,
            Arc::new(DynamicLoadArtifact {
                subcase_id: lc.id,
                frequencies_hz,
                forces_re_full,
                forces_im_full,
                spatial_vectors,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": lc.id,
            "num_frequencies": n_freq,
            "num_spatial_excitations": n_spatial,
        }))
    }
}

fn collect_dload_terms<'a>(
    case: &'a fem_ir::CaseIR,
    sid: u32,
    parent_scale: f64,
    visited: &mut std::collections::BTreeSet<u32>,
    out_r1: &mut Vec<(f64, &'a fem_ir::Rload1)>,
    out_r2: &mut Vec<(f64, &'a fem_ir::Rload2)>,
) -> KernelResult<()> {
    if !visited.insert(sid) {
        return Err(control_error(
            control_error_code::INVALID_WORKFLOW,
            format!("Cyclic DLOAD combination detected at SID {sid}"),
        ));
    }
    for r1 in case.rload1s.iter().filter(|r| r.sid == sid) {
        out_r1.push((parent_scale, r1));
    }
    for r2 in case.rload2s.iter().filter(|r| r.sid == sid) {
        out_r2.push((parent_scale, r2));
    }
    if let Some(combo) = case.dload_combos.get(&sid) {
        for &(s_i, l_i) in &combo.terms {
            collect_dload_terms(
                case,
                l_i,
                parent_scale * combo.scale * s_i,
                visited,
                out_r1,
                out_r2,
            )?;
        }
    }
    visited.remove(&sid);
    Ok(())
}

// ============================================================================
// 14. `solver.freq_direct` (SOL 108 Direct Frequency Response)
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverFreqDirectOperator;

impl WorkflowOperator for SolverFreqDirectOperator {
    fn op_id(&self) -> &str {
        "solver.freq_direct"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.freq_direct' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let eff_threads = session.budget().max_threads.max(1);

        let phys_slot = slot_in(ctx, "physical", "sol108.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol108.algebraic");
        let dyn_slot = slot_in(ctx, "dynamic_load", "sol108.dynamic_load");

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_direct' missing physical system in '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_direct' missing algebraic system in '{alg_slot}'"),
                )
            })?
            .clone();
        let dyn_load = ctx
            .state_bag
            .get::<DynamicLoadArtifact>(dyn_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_direct' missing dynamic load in '{dyn_slot}'"),
                )
            })?
            .clone();

        let reduced_m = alg.companion_matrix.as_ref().ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.freq_direct' requires reduced mass matrix in algebraic companion slot",
            )
        })?;

        let ov = ctx
            .state_bag
            .get::<Sol108ConfigArtifact>(SLOT_SOL108_CONFIG_OVERRIDE);
        let structural_g = ov
            .and_then(|c| c.0.structural_damping_g)
            .or_else(|| param_opt_f64(ctx.params, "structural_damping_g"))
            .unwrap_or(case.param_g);
        let rayleigh_alpha = ov
            .map(|c| c.0.rayleigh_alpha)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_alpha", 0.0));
        let rayleigh_beta = ov
            .map(|c| c.0.rayleigh_beta)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_beta", 0.0));
        let det = ov
            .map(|c| c.0.deterministic)
            .unwrap_or_else(|| param_bool(ctx.params, "deterministic", true))
            || eff_threads <= 1;

        let has_damping =
            structural_g != 0.0 || rayleigh_alpha != 0.0 || rayleigh_beta != 0.0;
        let solver_cfg = ComplexSolverConfig {
            deterministic: det,
            thread_budget: eff_threads,
            ..ComplexSolverConfig::default()
        };

        let mut sweep = solvers().harmonic(SOLVER_COMPLEX_DIRECT_ID)?(
            &alg.reduced.matrix,
            reduced_m,
            None,
            has_damping,
            solver_cfg,
        )?;

        let mut stack = RecoveryStack::new();
        for (p, tok) in &alg.frames {
            stack.push(Arc::clone(p), tok.clone());
        }

        let mut responses = Vec::with_capacity(dyn_load.frequencies_hz.len());
        let mut max_berr = 0.0_f64;
        let mut peak_mag = 0.0_f64;
        let mut peak_freq = dyn_load.frequencies_hz.first().copied().unwrap_or(0.0);

        for (k, &f_hz) in dyn_load.frequencies_hz.iter().enumerate() {
            ctx.cancel.check()?;
            let omega = 2.0 * std::f64::consts::PI * f_hz;
            let f_re_red = alg.reduce_vector_homogeneous(&dyn_load.forces_re_full[k])?;
            let f_im_red = alg.reduce_vector_homogeneous(&dyn_load.forces_im_full[k])?;

            let sol = sweep.solve_at_omega(
                omega,
                structural_g,
                rayleigh_alpha,
                rayleigh_beta,
                &f_re_red,
                &f_im_red,
            )?;

            let rec_re = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: sol.u_re,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let rec_im = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: sol.u_im,
                lambda_support: None,
                lambda_mpc: None,
            })?;

            let (re_field, im_field, mag_field, max_mag, max_node) = build_complex_nodal_fields(
                case,
                &phys.physical.dof_layout,
                &rec_re.u,
                &rec_im.u,
            )?;

            max_berr = max_berr.max(sol.backward_error);
            if max_mag > peak_mag {
                peak_mag = max_mag;
                peak_freq = f_hz;
            }

            responses.push(FreqResponsePoint {
                frequency_hz: f_hz,
                omega_rad_s: omega,
                u_re_full: Arc::from(rec_re.u),
                u_im_full: Arc::from(rec_im.u),
                displacement_re_field: re_field,
                displacement_im_field: im_field,
                displacement_mag_field: mag_field,
                max_displacement_mag: max_mag,
                max_displacement_ext_node: max_node,
                backward_error: sol.backward_error,
            });
        }

        let n_freq = responses.len();
        let sc_res = FreqResponseSubcaseResult {
            subcase_id: phys.subcase_id,
            method: "direct".to_string(),
            dof_layout: phys.physical.dof_layout.clone(),
            external_ids: case.mesh.external_ids.clone(),
            coupled_mass: alg.companion_coupled_mass,
            num_modes_used: None,
            modal_frequencies_hz: Vec::new(),
            responses,
            max_backward_error: max_berr,
            peak_displacement_mag: peak_mag,
            peak_frequency_hz: peak_freq,
        };

        let mut accum = ctx
            .state_bag
            .get::<Sol108AccumulatorArtifact>(SLOT_SOL108_ACCUMULATOR)
            .cloned()
            .unwrap_or_else(|| Sol108AccumulatorArtifact {
                versions: phys.versions,
                start_instant: phys.start_instant,
                subcases: BTreeMap::new(),
            });
        accum.subcases.insert(phys.subcase_id, sc_res);
        ctx.state_bag
            .insert(SLOT_SOL108_ACCUMULATOR, Arc::new(accum));

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "method": "direct",
            "num_frequencies": n_freq,
            "max_backward_error": max_berr,
            "peak_displacement_mag": peak_mag,
            "peak_frequency_hz": peak_freq,
        }))
    }
}

// ============================================================================
// 15. `solver.freq_modal` (SOL 111 Modal Frequency Response)
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverFreqModalOperator;

impl WorkflowOperator for SolverFreqModalOperator {
    fn op_id(&self) -> &str {
        "solver.freq_modal"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.freq_modal' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;

        let phys_slot = slot_in(ctx, "physical", "sol111.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol111.algebraic");
        let eig_slot = slot_in(ctx, "eigen_solution", "sol111.eigen_solution");
        let dyn_slot = slot_in(ctx, "dynamic_load", "sol111.dynamic_load");

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_modal' missing physical system in '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_modal' missing algebraic system in '{alg_slot}'"),
                )
            })?
            .clone();
        let eig = ctx
            .state_bag
            .get::<EigenSolutionArtifact>(eig_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_modal' missing eigen solution in '{eig_slot}'"),
                )
            })?
            .clone();
        let dyn_load = ctx
            .state_bag
            .get::<DynamicLoadArtifact>(dyn_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.freq_modal' missing dynamic load in '{dyn_slot}'"),
                )
            })?
            .clone();

        let ov = ctx
            .state_bag
            .get::<Sol111ConfigArtifact>(SLOT_SOL111_CONFIG_OVERRIDE);
        let g_global = ov
            .and_then(|c| c.0.structural_damping_g)
            .or_else(|| param_opt_f64(ctx.params, "structural_damping_g"))
            .unwrap_or(case.param_g);
        let rayleigh_alpha = ov
            .map(|c| c.0.rayleigh_alpha)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_alpha", 0.0));
        let rayleigh_beta = ov
            .map(|c| c.0.rayleigh_beta)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_beta", 0.0));

        let tabdmp = phys
            .load_case
            .sdamping_set_id
            .and_then(|sid| case.tabdmp1s.get(&sid));

        let n_red = alg.reduced.active_dof_count;
        let modes = &eig.solution.modes;
        let modal_frequencies_hz: Vec<f64> = modes.iter().map(|m| m.frequency_hz).collect();

        // Precompute per-mode (omega_j^2, omega_j, m_j, g_j, zeta_j) for exact modal projection.
        struct ModalTerm<'a> {
            phi: &'a [f64],
            omega_j: f64,
            omega_j2: f64,
            m_j: f64,
            g_j: f64,
            zeta_j: f64,
        }
        let mut modal_terms = Vec::with_capacity(modes.len());
        for m in modes {
            let omega_j2 = m.eigenvalue.max(0.0);
            let omega_j = omega_j2.sqrt();
            let f_j = omega_j / (2.0 * std::f64::consts::PI);
            let m_j = if m.generalized_norm > 0.0 {
                m.generalized_norm
            } else {
                1.0
            };
            let (g_tab, zeta_tab) = tabdmp
                .map(|t| t.evaluate_g_and_zeta(f_j))
                .unwrap_or((0.0, 0.0));
            modal_terms.push(ModalTerm {
                phi: &m.eigenvector,
                omega_j,
                omega_j2,
                m_j,
                g_j: g_global + g_tab,
                zeta_j: zeta_tab,
            });
        }

        let mut stack = RecoveryStack::new();
        for (p, tok) in &alg.frames {
            stack.push(Arc::clone(p), tok.clone());
        }

        let mut responses = Vec::with_capacity(dyn_load.frequencies_hz.len());
        let mut peak_mag = 0.0_f64;
        let mut peak_freq = dyn_load.frequencies_hz.first().copied().unwrap_or(0.0);

        for (k, &f_hz) in dyn_load.frequencies_hz.iter().enumerate() {
            ctx.cancel.check()?;
            let omega = 2.0 * std::f64::consts::PI * f_hz;
            let omega2 = omega * omega;
            let f_re_red = alg.reduce_vector_homogeneous(&dyn_load.forces_re_full[k])?;
            let f_im_red = alg.reduce_vector_homogeneous(&dyn_load.forces_im_full[k])?;

            let mut u_re_red = vec![0.0_f64; n_red];
            let mut u_im_red = vec![0.0_f64; n_red];

            for mt in &modal_terms {
                let mut p_re = 0.0_f64;
                let mut p_im = 0.0_f64;
                for i in 0..n_red {
                    let phi_i = mt.phi[i];
                    p_re += phi_i * f_re_red[i];
                    p_im += phi_i * f_im_red[i];
                }

                // Denominator: m_j * [ ω_j^2 (1 + i g_j) - ω^2 + i ω (2 ζ_j ω_j + α + β ω_j^2) ]
                let d_re = mt.m_j * (mt.omega_j2 - omega2);
                let d_im = mt.m_j
                    * (mt.g_j * mt.omega_j2
                        + omega
                            * (2.0 * mt.zeta_j * mt.omega_j
                                + rayleigh_alpha
                                + rayleigh_beta * mt.omega_j2));
                let denom_sq = d_re * d_re + d_im * d_im;
                if denom_sq == 0.0 || !denom_sq.is_finite() {
                    return Err(DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::NUMERICAL_FAILURE,
                        format!(
                            "SOL 111 undamped resonance singularity at f={f_hz:.6} Hz (mode f_j={:.6} Hz)",
                            mt.omega_j / (2.0 * std::f64::consts::PI)
                        ),
                    ));
                }
                let q_re = (p_re * d_re + p_im * d_im) / denom_sq;
                let q_im = (p_im * d_re - p_re * d_im) / denom_sq;

                for i in 0..n_red {
                    let phi_i = mt.phi[i];
                    u_re_red[i] += q_re * phi_i;
                    u_im_red[i] += q_im * phi_i;
                }
            }

            let rec_re = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: u_re_red,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let rec_im = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: u_im_red,
                lambda_support: None,
                lambda_mpc: None,
            })?;

            let (re_field, im_field, mag_field, max_mag, max_node) = build_complex_nodal_fields(
                case,
                &phys.physical.dof_layout,
                &rec_re.u,
                &rec_im.u,
            )?;

            if max_mag > peak_mag {
                peak_mag = max_mag;
                peak_freq = f_hz;
            }

            responses.push(FreqResponsePoint {
                frequency_hz: f_hz,
                omega_rad_s: omega,
                u_re_full: Arc::from(rec_re.u),
                u_im_full: Arc::from(rec_im.u),
                displacement_re_field: re_field,
                displacement_im_field: im_field,
                displacement_mag_field: mag_field,
                max_displacement_mag: max_mag,
                max_displacement_ext_node: max_node,
                backward_error: eig.solution.stats.max_residual,
            });
        }

        let n_freq = responses.len();
        let n_modes = modes.len();
        let sc_res = FreqResponseSubcaseResult {
            subcase_id: phys.subcase_id,
            method: "modal".to_string(),
            dof_layout: phys.physical.dof_layout.clone(),
            external_ids: case.mesh.external_ids.clone(),
            coupled_mass: eig.coupled_mass,
            num_modes_used: Some(n_modes),
            modal_frequencies_hz,
            responses,
            max_backward_error: eig.solution.stats.max_residual,
            peak_displacement_mag: peak_mag,
            peak_frequency_hz: peak_freq,
        };

        let mut accum = ctx
            .state_bag
            .get::<Sol111AccumulatorArtifact>(SLOT_SOL111_ACCUMULATOR)
            .cloned()
            .unwrap_or_else(|| Sol111AccumulatorArtifact {
                versions: phys.versions,
                start_instant: phys.start_instant,
                subcases: BTreeMap::new(),
            });
        accum.subcases.insert(phys.subcase_id, sc_res);
        ctx.state_bag
            .insert(SLOT_SOL111_ACCUMULATOR, Arc::new(accum));

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "method": "modal",
            "num_modes_used": n_modes,
            "num_frequencies": n_freq,
            "max_eigen_residual": eig.solution.stats.max_residual,
            "peak_displacement_mag": peak_mag,
            "peak_frequency_hz": peak_freq,
        }))
    }
}

// ============================================================================
// 16. `fem.assemble_transient_load` (SOL 109 / SOL 112 Time-Dependent Load)
// ============================================================================

#[derive(Debug, Default)]
pub struct AssembleTransientLoadOperator;

impl WorkflowOperator for AssembleTransientLoadOperator {
    fn op_id(&self) -> &str {
        "fem.assemble_transient_load"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'fem.assemble_transient_load' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let phys_slot = slot_in(ctx, "physical", "sol109.physical");
        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'fem.assemble_transient_load' missing physical system in slot '{phys_slot}'"
                    ),
                )
            })?
            .clone();

        let lc = &phys.load_case;
        let layout = &phys.physical.dof_layout;
        let n_dofs = layout.num_dofs();

        // 1. Resolve TSTEP integration schedule.
        let tstep = lc
            .tstep_set_id
            .and_then(|sid| case.tsteps.get(&sid))
            .or_else(|| case.tsteps.values().next())
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Transient subcase {} has no TSTEP time-step integration schedule",
                        lc.id
                    ),
                )
            })?;
        if tstep.segments.is_empty() {
            return Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("TSTEP {} for subcase {} contains 0 segments", tstep.sid, lc.id),
            ));
        }

        // 2. Resolve DLOAD / TLOAD1 / TLOAD2 terms.
        let dload_sid = lc.dload_set_id.or_else(|| {
            case.dload_combos
                .keys()
                .next()
                .copied()
                .or_else(|| case.tload1s.first().map(|t| t.sid))
                .or_else(|| case.tload2s.first().map(|t| t.sid))
        });

        let mut active_t1: Vec<(f64, Tload1)> = Vec::new();
        let mut active_t2: Vec<(f64, Tload2)> = Vec::new();
        if let Some(root_sid) = dload_sid {
            let mut visited = std::collections::BTreeSet::new();
            collect_tload_terms(case, root_sid, 1.0, &mut visited, &mut active_t1, &mut active_t2)?;
        }

        // 3. Assemble real spatial load vector A for each unique excite_id (DAREA, LSEQ, LoadSet).
        let mut unique_excite_ids = std::collections::BTreeSet::new();
        for (_, t1) in &active_t1 {
            unique_excite_ids.insert(t1.excite_id);
        }
        for (_, t2) in &active_t2 {
            unique_excite_ids.insert(t2.excite_id);
        }

        let assembler = build_fem_assembler(case, phys.storage, phys.deterministic, lc.id)?;
        let mut spatial_vectors: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for excite_id in unique_excite_ids {
            let mut a_vec = vec![0.0_f64; n_dofs];

            let mut darea_by_node: BTreeMap<fem_ir::NodeId, ([f64; 3], [f64; 3])> =
                BTreeMap::new();
            for da in case.darea_loads.iter().filter(|d| d.sid == excite_id) {
                let entry = darea_by_node
                    .entry(da.node_id)
                    .or_insert(([0.0; 3], [0.0; 3]));
                match da.dof {
                    DofKind::Tx => entry.0[0] += da.scale,
                    DofKind::Ty => entry.0[1] += da.scale,
                    DofKind::Tz => entry.0[2] += da.scale,
                    DofKind::Rx => entry.1[0] += da.scale,
                    DofKind::Ry => entry.1[1] += da.scale,
                    DofKind::Rz => entry.1[2] += da.scale,
                    other => {
                        if let Some(idx) = layout.node_dof(da.node_id, other) {
                            a_vec[idx] += da.scale;
                        }
                    }
                }
            }
            for (nid, (f_loc, m_loc)) in darea_by_node {
                let (f_glob, m_glob) = if let Some(fid) = case.mesh.node_frames.get(&nid) {
                    let frame = &case.mesh.frames[fid];
                    let pt = case.mesh.coord(nid);
                    (
                        frame.local_to_global_vec(pt, f_loc),
                        frame.local_to_global_vec(pt, m_loc),
                    )
                } else {
                    (f_loc, m_loc)
                };
                for (dk, val) in [
                    (DofKind::Tx, f_glob[0]),
                    (DofKind::Ty, f_glob[1]),
                    (DofKind::Tz, f_glob[2]),
                    (DofKind::Rx, m_glob[0]),
                    (DofKind::Ry, m_glob[1]),
                    (DofKind::Rz, m_glob[2]),
                ] {
                    if val != 0.0 {
                        if let Some(idx) = layout.node_dof(nid, dk) {
                            a_vec[idx] += val;
                        }
                    }
                }
            }

            let mut static_lids: Vec<u32> = Vec::new();
            if let Some(lsid) = lc.loadset_id {
                for lseq in case
                    .lseqs
                    .iter()
                    .filter(|l| l.sid == lsid && l.excite_id == excite_id)
                {
                    if let Some(lid) = lseq.load_set_id {
                        if case.load_sets.contains_key(&lid) && !static_lids.contains(&lid) {
                            static_lids.push(lid);
                        }
                    }
                }
            }
            if case.load_sets.contains_key(&excite_id) && !static_lids.contains(&excite_id) {
                static_lids.push(excite_id);
            }
            for lid in static_lids {
                let ps_load = assembler.assemble_physical_system_with_thermal(
                    case,
                    Some(lid),
                    &ExtraNeumannLoads::default(),
                    lc.constraint_set_id,
                    None,
                    None,
                    phys.versions,
                )?;
                let mapped = remap_dof_vector(&ps_load.f_ext, &ps_load.dof_layout, layout);
                for (dst, &src) in a_vec.iter_mut().zip(mapped.iter()) {
                    *dst += src;
                }
            }
            spatial_vectors.insert(excite_id, a_vec);
        }

        let total_steps = tstep.total_steps();
        let n_spatial = spatial_vectors.len();
        let out_slot = slot_out(ctx, "transient_load", "sol109.transient_load").to_string();
        ctx.state_bag.insert(
            out_slot,
            Arc::new(TransientLoadArtifact {
                subcase_id: lc.id,
                segments: tstep.segments.clone(),
                spatial_vectors,
                active_tload1s: active_t1,
                active_tload2s: active_t2,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": lc.id,
            "total_steps": total_steps,
            "num_spatial_excitations": n_spatial,
        }))
    }
}

fn collect_tload_terms(
    case: &fem_ir::CaseIR,
    sid: u32,
    parent_scale: f64,
    visited: &mut std::collections::BTreeSet<u32>,
    out_t1: &mut Vec<(f64, Tload1)>,
    out_t2: &mut Vec<(f64, Tload2)>,
) -> KernelResult<()> {
    if !visited.insert(sid) {
        return Err(control_error(
            control_error_code::INVALID_WORKFLOW,
            format!("Cyclic DLOAD combination detected at SID {sid}"),
        ));
    }
    for t1 in case.tload1s.iter().filter(|t| t.sid == sid) {
        out_t1.push((parent_scale, t1.clone()));
    }
    for t2 in case.tload2s.iter().filter(|t| t.sid == sid) {
        out_t2.push((parent_scale, t2.clone()));
    }
    if let Some(combo) = case.dload_combos.get(&sid) {
        for &(s_i, l_i) in &combo.terms {
            collect_tload_terms(
                case,
                l_i,
                parent_scale * combo.scale * s_i,
                visited,
                out_t1,
                out_t2,
            )?;
        }
    }
    visited.remove(&sid);
    Ok(())
}

/// Evaluates reduced-space force vector `F_red(t)` from pre-reduced spatial vectors.
fn eval_reduced_transient_force(
    t: f64,
    n_red: usize,
    spatial_red: &BTreeMap<u32, Vec<f64>>,
    tload1s: &[(f64, Tload1)],
    tload2s: &[(f64, Tload2)],
    table_d1s: &BTreeMap<u32, fem_ir::TableD1>,
    out: &mut [f64],
) {
    out.fill(0.0);
    for (scale, t1) in tload1s {
        let tau = t - t1.delay;
        if tau < -1e-14 {
            continue;
        }
        let val = table_d1s
            .get(&t1.tid)
            .map(|tbl| tbl.evaluate(tau.max(0.0)))
            .unwrap_or(0.0);
        let fac = *scale * val;
        if fac != 0.0 {
            if let Some(a_vec) = spatial_red.get(&t1.excite_id) {
                for i in 0..n_red {
                    out[i] += fac * a_vec[i];
                }
            }
        }
    }
    for (scale, t2) in tload2s {
        let fac = *scale * t2.evaluate_scalar(t);
        if fac != 0.0 {
            if let Some(a_vec) = spatial_red.get(&t2.excite_id) {
                for i in 0..n_red {
                    out[i] += fac * a_vec[i];
                }
            }
        }
    }
}

/// Builds `ca * A + cb * B` as a `CscMatrix` in the requested storage format.
pub(crate) fn combine_sparse_matrices(
    a: &CscMatrix,
    ca: f64,
    b: &CscMatrix,
    cb: f64,
    out_storage: MatrixStorage,
) -> KernelResult<CscMatrix> {
    let n = a.nrows();
    let mut triplets = Vec::with_capacity(a.nnz() + b.nnz());

    let push_mat = |m: &CscMatrix, coeff: f64, out: &mut Vec<(usize, usize, f64)>| {
        if coeff == 0.0 {
            return;
        }
        let st = m.storage();
        for col in 0..m.ncols() {
            for pos in m.col_ptrs()[col]..m.col_ptrs()[col + 1] {
                let row = m.row_indices()[pos];
                let v = coeff * m.values()[pos];
                match out_storage {
                    MatrixStorage::General => {
                        out.push((row, col, v));
                        if st != MatrixStorage::General && row != col {
                            out.push((col, row, v));
                        }
                    }
                    MatrixStorage::SymmetricLower => {
                        if row >= col {
                            out.push((row, col, v));
                        } else if st == MatrixStorage::SymmetricUpper {
                            out.push((col, row, v));
                        }
                    }
                    MatrixStorage::SymmetricUpper => {
                        if row <= col {
                            out.push((row, col, v));
                        } else if st == MatrixStorage::SymmetricLower {
                            out.push((col, row, v));
                        }
                    }
                }
            }
        }
    };

    push_mat(a, ca, &mut triplets);
    push_mat(b, cb, &mut triplets);
    CscMatrix::from_triplets(n, n, out_storage, &triplets)
}

/// Factorizes `K_eff = c_k * K + c_m * M` once via `FaerLltSolver` (falling back to `FaerLuSolver`).
fn factorize_effective_stiffness(
    k_red: &CscMatrix,
    c_k: f64,
    m_red: &CscMatrix,
    c_m: f64,
    versions: VersionChain,
    det: bool,
    threads: usize,
) -> KernelResult<Box<dyn NumericFactor>> {
    let k_eff_sym = combine_sparse_matrices(k_red, c_k, m_red, c_m, MatrixStorage::SymmetricLower)?;
    let llt = solvers().direct(SOLVER_FAER_LLT_ID, SolverOptions::new(det, threads))?;
    if let Ok(sym) = llt.analyze(&k_eff_sym.pattern(), versions.pattern) {
        if let Ok(num) = llt.factorize(sym.as_ref(), &k_eff_sym, versions.numeric) {
            return Ok(num);
        }
    }
    let k_eff_gen = combine_sparse_matrices(k_red, c_k, m_red, c_m, MatrixStorage::General)?;
    let lu = solvers().direct(SOLVER_FAER_LU_ID, SolverOptions::new(det, threads))?;
    let sym = lu.analyze(&k_eff_gen.pattern(), versions.pattern)?;
    lu.factorize(sym.as_ref(), &k_eff_gen, versions.numeric)
}

/// Computes initial acceleration `a0` solving `M a0 = f0` cleanly (handling singular/lumped M).
fn compute_initial_acceleration(
    m_red: &CscMatrix,
    f0: &[f64],
    versions: VersionChain,
    det: bool,
    threads: usize,
) -> Vec<f64> {
    let n = f0.len();
    if n == 0 || f0.iter().all(|&v| v == 0.0) {
        return vec![0.0; n];
    }
    // Try SPD Cholesky on M first (exact for consistent/positive-definite mass).
    if let Ok(llt) = solvers().direct(SOLVER_FAER_LLT_ID, SolverOptions::new(det, threads)) {
        if let Ok(m_sym) = combine_sparse_matrices(m_red, 1.0, m_red, 0.0, MatrixStorage::SymmetricLower) {
            if let Ok(sym) = llt.analyze(&m_sym.pattern(), versions.pattern) {
                if let Ok(num) = llt.factorize(sym.as_ref(), &m_sym, versions.numeric) {
                    let mut a0 = vec![0.0; n];
                    if num.solve(f0, &mut a0).is_ok() && a0.iter().all(|v| v.is_finite()) {
                        return a0;
                    }
                }
            }
        }
    }
    // Fallback for singular/massless DOFs: solve on diagonal entries where M_ii > 0.
    let mut diag = vec![0.0; n];
    for col in 0..m_red.ncols() {
        for pos in m_red.col_ptrs()[col]..m_red.col_ptrs()[col + 1] {
            if m_red.row_indices()[pos] == col {
                diag[col] += m_red.values()[pos];
            }
        }
    }
    let mut a0 = vec![0.0; n];
    for i in 0..n {
        if diag[i] > 1e-30 {
            a0[i] = f0[i] / diag[i];
        }
    }
    a0
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Direct Newmark-β (`β=0.25, γ=0.5`) integrator implementing `kits::time::TimeStepper`
/// for zero-overhead chunked execution via `kits::time::run_step_chunk` (§8.1 #5).
struct DirectNewmarkStepper<'a> {
    k_red: &'a CscMatrix,
    m_red: &'a CscMatrix,
    rayleigh_alpha: f64,
    eff_beta_k: f64,
    beta: f64,
    gamma: f64,
    factor: Box<dyn NumericFactor>,
    factor_dt: f64,
    spatial_red: &'a BTreeMap<u32, Vec<f64>>,
    tload1s: &'a [(f64, Tload1)],
    tload2s: &'a [(f64, Tload2)],
    table_d1s: &'a BTreeMap<u32, fem_ir::TableD1>,
    u: Vec<f64>,
    v: Vec<f64>,
    a: Vec<f64>,
    f_buf: Vec<f64>,
    tmp1: Vec<f64>,
    tmp2: Vec<f64>,
    rhs_buf: Vec<f64>,
    u_next: Vec<f64>,
    time: f64,
    step: usize,
    no_skip: usize,
    recorded_states: Vec<(usize, f64, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64)>,
}

impl<'a> TimeStepper for DirectNewmarkStepper<'a> {
    fn current_time(&self) -> f64 {
        self.time
    }

    fn step_count(&self) -> usize {
        self.step
    }

    fn advance_one(&mut self, dt: f64) -> KernelResult<StepMetrics> {
        let n = self.u.len();
        let a0 = 1.0 / (self.beta * dt * dt);
        let a1 = self.gamma / (self.beta * dt);
        let a2 = 1.0 / (self.beta * dt);
        let a3 = 1.0 / (2.0 * self.beta) - 1.0;
        let a4 = self.gamma / self.beta - 1.0;
        let a5 = 0.5 * dt * (self.gamma / self.beta - 2.0);
        let a6 = dt * (1.0 - self.gamma);
        let a7 = self.gamma * dt;

        let t_next = self.time + dt;
        eval_reduced_transient_force(
            t_next,
            n,
            self.spatial_red,
            self.tload1s,
            self.tload2s,
            self.table_d1s,
            &mut self.f_buf,
        );

        // rhs = F(t_next) + M * (a0 u + a2 v + a3 a + alpha*(a1 u + a4 v + a5 a))
        //                 + beta_k * K * (a1 u + a4 v + a5 a)
        for i in 0..n {
            let vc = a1 * self.u[i] + a4 * self.v[i] + a5 * self.a[i];
            self.tmp1[i] =
                a0 * self.u[i] + a2 * self.v[i] + a3 * self.a[i] + self.rayleigh_alpha * vc;
            self.tmp2[i] = vc;
        }
        self.rhs_buf.fill(0.0);
        self.m_red.spmv(&self.tmp1, &mut self.rhs_buf)?;
        for i in 0..n {
            self.rhs_buf[i] += self.f_buf[i];
        }
        if self.eff_beta_k != 0.0 {
            let mut k_vc = vec![0.0; n];
            self.k_red.spmv(&self.tmp2, &mut k_vc)?;
            for i in 0..n {
                self.rhs_buf[i] += self.eff_beta_k * k_vc[i];
            }
        }

        // Reuse the constant-dt segment numeric factorization (zero re-factorization per step!).
        debug_assert!((dt - self.factor_dt).abs() <= 1e-12 * self.factor_dt.max(1.0));
        self.factor.solve(&self.rhs_buf, &mut self.u_next)?;

        let mut max_u = 0.0_f64;
        for i in 0..n {
            let un = self.u_next[i];
            let an = a0 * (un - self.u[i]) - a2 * self.v[i] - a3 * self.a[i];
            let vn = self.v[i] + a6 * self.a[i] + a7 * an;
            self.u[i] = un;
            self.v[i] = vn;
            self.a[i] = an;
            max_u = max_u.max(un.abs());
        }

        self.time = t_next;
        self.step += 1;

        self.tmp1.fill(0.0);
        self.m_red.spmv(&self.v, &mut self.tmp1)?;
        let ke = 0.5 * dot_slice(&self.v, &self.tmp1);
        self.tmp2.fill(0.0);
        self.k_red.spmv(&self.u, &mut self.tmp2)?;
        let pe = 0.5 * dot_slice(&self.u, &self.tmp2);

        if self.step % self.no_skip == 0 {
            self.recorded_states.push((
                self.step,
                self.time,
                self.u.clone(),
                self.v.clone(),
                self.a.clone(),
                ke,
                pe,
            ));
        }

        Ok(StepMetrics {
            step: self.step,
            time: self.time,
            dt,
            kinetic_energy: Some(ke),
            potential_energy: Some(pe),
            total_energy: Some(ke + pe),
            max_value: Some(max_u),
            residual_norm: None,
        })
    }

    fn check_guard(&self, cond: &StopCondition) -> Option<f64> {
        match cond {
            StopCondition::MaxValueExceeds { threshold, .. } => {
                let m = self.u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if m > *threshold { Some(m) } else { None }
            }
            _ => None,
        }
    }
}

// ============================================================================
// 17. `solver.transient_direct` (SOL 109 Direct Newmark-β Transient Dynamics)
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverTransientDirectOperator;

impl WorkflowOperator for SolverTransientDirectOperator {
    fn op_id(&self) -> &str {
        "solver.transient_direct"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.transient_direct' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let eff_threads = session.budget().max_threads.max(1);

        let phys_slot = slot_in(ctx, "physical", "sol109.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol109.algebraic");
        let load_slot = slot_in(ctx, "transient_load", "sol109.transient_load");

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_direct' missing physical system in '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_direct' missing algebraic system in '{alg_slot}'"),
                )
            })?
            .clone();
        let tr_load = ctx
            .state_bag
            .get::<TransientLoadArtifact>(load_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_direct' missing transient load in '{load_slot}'"),
                )
            })?
            .clone();

        let m_red = alg.companion_matrix.as_ref().ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.transient_direct' requires reduced mass matrix in algebraic companion slot",
            )
        })?;
        let k_red = &alg.reduced.matrix;
        let n_red = alg.reduced.active_dof_count;

        let ov = ctx
            .state_bag
            .get::<Sol109ConfigArtifact>(SLOT_SOL109_CONFIG_OVERRIDE);
        let structural_g = ov
            .and_then(|c| c.0.structural_damping_g)
            .or_else(|| param_opt_f64(ctx.params, "structural_damping_g"))
            .unwrap_or(case.param_g);
        let rayleigh_alpha = ov
            .map(|c| c.0.rayleigh_alpha)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_alpha", 0.0));
        let rayleigh_beta = ov
            .map(|c| c.0.rayleigh_beta)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_beta", 0.0));
        let newmark_beta = ov
            .map(|c| c.0.newmark_beta)
            .unwrap_or_else(|| param_f64(ctx.params, "newmark_beta", 0.25));
        let newmark_gamma = ov
            .map(|c| c.0.newmark_gamma)
            .unwrap_or_else(|| param_f64(ctx.params, "newmark_gamma", 0.5));
        let det = ov
            .map(|c| c.0.deterministic)
            .unwrap_or_else(|| param_bool(ctx.params, "deterministic", true))
            || eff_threads <= 1;

        // NASTRAN PARAM,G + PARAM,W4 (or W3): C = alpha*M + (beta_K + g/w_ref)*K.
        let w_ref = if case.param_w4 > 0.0 {
            case.param_w4
        } else if case.param_w3 > 0.0 {
            case.param_w3
        } else {
            0.0
        };
        let eff_beta_k = rayleigh_beta + if w_ref > 0.0 { structural_g / w_ref } else { 0.0 };

        // Pre-reduce spatial excitation vectors once.
        let mut spatial_red: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for (&eid, f_full) in &tr_load.spatial_vectors {
            spatial_red.insert(eid, alg.reduce_vector_homogeneous(f_full)?);
        }

        // Initial state at t = 0: u0 = 0, v0 = 0, M a0 = F_red(0).
        let mut f0 = vec![0.0; n_red];
        eval_reduced_transient_force(
            0.0,
            n_red,
            &spatial_red,
            &tr_load.active_tload1s,
            &tr_load.active_tload2s,
            &case.table_d1s,
            &mut f0,
        );
        let a0_init = compute_initial_acceleration(m_red, &f0, alg.reduced.versions, det, eff_threads);

        let mut u_cur = vec![0.0; n_red];
        let mut v_cur = vec![0.0; n_red];
        let mut a_cur = a0_init;
        let mut cur_time = 0.0_f64;
        let mut cur_step = 0usize;
        let mut total_factorizations = 0usize;
        let mut recorded_raw: Vec<(usize, f64, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64)> = Vec::new();
        recorded_raw.push((0, 0.0, u_cur.clone(), v_cur.clone(), a_cur.clone(), 0.0, 0.0));

        for &(n_steps, dt, no_skip) in &tr_load.segments {
            ctx.cancel.check()?;
            let a0_c = 1.0 / (newmark_beta * dt * dt);
            let a1_c = newmark_gamma / (newmark_beta * dt);
            let c_k = 1.0 + a1_c * eff_beta_k;
            let c_m = a0_c + a1_c * rayleigh_alpha;

            // Factorize K_eff ONCE per constant-dt segment!
            let factor = factorize_effective_stiffness(
                k_red,
                c_k,
                m_red,
                c_m,
                alg.reduced.versions,
                det,
                eff_threads,
            )?;
            total_factorizations += 1;

            let mut stepper = DirectNewmarkStepper {
                k_red,
                m_red,
                rayleigh_alpha,
                eff_beta_k,
                beta: newmark_beta,
                gamma: newmark_gamma,
                factor,
                factor_dt: dt,
                spatial_red: &spatial_red,
                tload1s: &tr_load.active_tload1s,
                tload2s: &tr_load.active_tload2s,
                table_d1s: &case.table_d1s,
                u: u_cur,
                v: v_cur,
                a: a_cur,
                f_buf: vec![0.0; n_red],
                tmp1: vec![0.0; n_red],
                tmp2: vec![0.0; n_red],
                rhs_buf: vec![0.0; n_red],
                u_next: vec![0.0; n_red],
                time: cur_time,
                step: cur_step,
                no_skip: no_skip.max(1),
                recorded_states: Vec::new(),
            };

            let chunk_cfg = ChunkConfig {
                max_steps: n_steps,
                until_time: None,
                dt,
                max_wall_ms: None,
            };
            let _outcome = run_step_chunk(&mut stepper, &chunk_cfg, &[], Some(ctx.cancel))?;

            recorded_raw.extend(stepper.recorded_states);
            u_cur = stepper.u;
            v_cur = stepper.v;
            a_cur = stepper.a;
            cur_time = stepper.time;
            cur_step = stepper.step;
        }

        // Ensure final step is always included even if no_skip didn't divide total_steps.
        if recorded_raw.last().map(|r| r.0) != Some(cur_step) {
            let mut mv = vec![0.0; n_red];
            m_red.spmv(&v_cur, &mut mv)?;
            let ke = 0.5 * dot_slice(&v_cur, &mv);
            let mut ku = vec![0.0; n_red];
            k_red.spmv(&u_cur, &mut ku)?;
            let pe = 0.5 * dot_slice(&u_cur, &ku);
            recorded_raw.push((cur_step, cur_time, u_cur, v_cur, a_cur, ke, pe));
        }

        // Recover full-space fields via RecoveryStack!
        let mut stack = RecoveryStack::new();
        for (p, tok) in &alg.frames {
            stack.push(Arc::clone(p), tok.clone());
        }

        let mut steps_out = Vec::with_capacity(recorded_raw.len());
        let mut peak_disp = 0.0_f64;
        let mut peak_time = 0.0_f64;
        let mut peak_node: Option<i64> = None;

        for (step_idx, t, u_r, v_r, a_r, ke, pe) in recorded_raw {
            let rec_u = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: u_r,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let rec_v = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: v_r,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let rec_a = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: a_r,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let (disp_field, max_u, max_node) = build_nodal_vector_field(
                "displacement",
                case,
                &phys.physical.dof_layout,
                &rec_u.u,
                &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
            )?;
            let max_u_eff = if max_u > 0.0 {
                max_u
            } else {
                rec_u.u.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
            };
            if max_u_eff >= peak_disp {
                peak_disp = max_u_eff;
                peak_time = t;
                peak_node = max_node;
            }
            steps_out.push(TransientStepPoint {
                step: step_idx,
                time: t,
                u_full: Arc::from(rec_u.u),
                v_full: Arc::from(rec_v.u),
                a_full: Arc::from(rec_a.u),
                displacement_field: disp_field,
                max_displacement: max_u_eff,
                max_displacement_ext_node: max_node,
                kinetic_energy: ke,
                potential_energy: pe,
            });
        }

        let num_rec = steps_out.len();
        let sc_res = TransientSubcaseResult {
            subcase_id: phys.subcase_id,
            method: "direct".to_string(),
            dof_layout: phys.physical.dof_layout.clone(),
            external_ids: case.mesh.external_ids.clone(),
            coupled_mass: alg.companion_coupled_mass,
            num_modes_used: None,
            modal_frequencies_hz: Vec::new(),
            steps: steps_out,
            peak_displacement: peak_disp,
            peak_time,
            peak_displacement_ext_node: peak_node,
            total_steps_executed: cur_step,
            factorizations: total_factorizations,
        };

        let mut accum = ctx
            .state_bag
            .get::<Sol109AccumulatorArtifact>(SLOT_SOL109_ACCUMULATOR)
            .cloned()
            .unwrap_or_else(|| Sol109AccumulatorArtifact {
                versions: phys.versions,
                start_instant: phys.start_instant,
                subcases: BTreeMap::new(),
            });
        accum.subcases.insert(phys.subcase_id, sc_res);
        ctx.state_bag
            .insert(SLOT_SOL109_ACCUMULATOR, Arc::new(accum));

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "method": "direct",
            "total_steps_executed": cur_step,
            "num_recorded_steps": num_rec,
            "factorizations": total_factorizations,
            "peak_displacement": peak_disp,
            "peak_time": peak_time,
        }))
    }
}

/// Modal Newmark-β (`β=0.25, γ=0.5`) uncoupled oscillator bank implementing `kits::time::TimeStepper`
/// for chunked execution via `kits::time::run_step_chunk` (§8.1 #5).
struct ModalNewmarkStepper<'a> {
    m_j: &'a [f64],
    c_j: &'a [f64],
    k_j: &'a [f64],
    beta: f64,
    gamma: f64,
    /// Pre-projected modal spatial force vectors: `excite_id -> [phi_j^T A_red]`.
    modal_spatial: &'a BTreeMap<u32, Vec<f64>>,
    tload1s: &'a [(f64, Tload1)],
    tload2s: &'a [(f64, Tload2)],
    table_d1s: &'a BTreeMap<u32, fem_ir::TableD1>,
    q: Vec<f64>,
    qd: Vec<f64>,
    qdd: Vec<f64>,
    p_buf: Vec<f64>,
    time: f64,
    step: usize,
    no_skip: usize,
    recorded_modal: Vec<(usize, f64, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64)>,
}

impl<'a> ModalNewmarkStepper<'a> {
    fn eval_modal_force(&mut self, t: f64) {
        let nm = self.q.len();
        self.p_buf.fill(0.0);
        for (scale, t1) in self.tload1s {
            let tau = t - t1.delay;
            if tau < -1e-14 {
                continue;
            }
            let val = self
                .table_d1s
                .get(&t1.tid)
                .map(|tbl| tbl.evaluate(tau.max(0.0)))
                .unwrap_or(0.0);
            let fac = *scale * val;
            if fac != 0.0 {
                if let Some(proj) = self.modal_spatial.get(&t1.excite_id) {
                    for j in 0..nm {
                        self.p_buf[j] += fac * proj[j];
                    }
                }
            }
        }
        for (scale, t2) in self.tload2s {
            let fac = *scale * t2.evaluate_scalar(t);
            if fac != 0.0 {
                if let Some(proj) = self.modal_spatial.get(&t2.excite_id) {
                    for j in 0..nm {
                        self.p_buf[j] += fac * proj[j];
                    }
                }
            }
        }
    }
}

impl<'a> TimeStepper for ModalNewmarkStepper<'a> {
    fn current_time(&self) -> f64 {
        self.time
    }

    fn step_count(&self) -> usize {
        self.step
    }

    fn advance_one(&mut self, dt: f64) -> KernelResult<StepMetrics> {
        let nm = self.q.len();
        let a0 = 1.0 / (self.beta * dt * dt);
        let a1 = self.gamma / (self.beta * dt);
        let a2 = 1.0 / (self.beta * dt);
        let a3 = 1.0 / (2.0 * self.beta) - 1.0;
        let a4 = self.gamma / self.beta - 1.0;
        let a5 = 0.5 * dt * (self.gamma / self.beta - 2.0);
        let a6 = dt * (1.0 - self.gamma);
        let a7 = self.gamma * dt;

        let t_next = self.time + dt;
        self.eval_modal_force(t_next);

        let mut ke = 0.0_f64;
        let mut pe = 0.0_f64;
        let mut max_q = 0.0_f64;

        for j in 0..nm {
            let mj = self.m_j[j];
            let cj = self.c_j[j];
            let kj = self.k_j[j];
            let k_eff = kj + a0 * mj + a1 * cj;
            let f_eff = self.p_buf[j]
                + mj * (a0 * self.q[j] + a2 * self.qd[j] + a3 * self.qdd[j])
                + cj * (a1 * self.q[j] + a4 * self.qd[j] + a5 * self.qdd[j]);
            let q_next = f_eff / k_eff;
            let qdd_next = a0 * (q_next - self.q[j]) - a2 * self.qd[j] - a3 * self.qdd[j];
            let qd_next = self.qd[j] + a6 * self.qdd[j] + a7 * qdd_next;
            self.q[j] = q_next;
            self.qd[j] = qd_next;
            self.qdd[j] = qdd_next;
            ke += 0.5 * mj * qd_next * qd_next;
            pe += 0.5 * kj * q_next * q_next;
            max_q = max_q.max(q_next.abs());
        }

        self.time = t_next;
        self.step += 1;

        if self.step % self.no_skip == 0 {
            self.recorded_modal.push((
                self.step,
                self.time,
                self.q.clone(),
                self.qd.clone(),
                self.qdd.clone(),
                ke,
                pe,
            ));
        }

        Ok(StepMetrics {
            step: self.step,
            time: self.time,
            dt,
            kinetic_energy: Some(ke),
            potential_energy: Some(pe),
            total_energy: Some(ke + pe),
            max_value: Some(max_q),
            residual_norm: None,
        })
    }

    fn check_guard(&self, cond: &StopCondition) -> Option<f64> {
        match cond {
            StopCondition::MaxValueExceeds { threshold, .. } => {
                let m = self.q.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if m > *threshold { Some(m) } else { None }
            }
            _ => None,
        }
    }
}

// ============================================================================
// 18. `solver.transient_modal` (SOL 112 Modal Transient Dynamics via SOL 103)
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverTransientModalOperator;

impl WorkflowOperator for SolverTransientModalOperator {
    fn op_id(&self) -> &str {
        "solver.transient_modal"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.transient_modal' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;

        let phys_slot = slot_in(ctx, "physical", "sol112.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol112.algebraic");
        let eig_slot = slot_in(ctx, "eigen_solution", "sol112.eigen_solution");
        let load_slot = slot_in(ctx, "transient_load", "sol112.transient_load");

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_modal' missing physical system in '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_modal' missing algebraic system in '{alg_slot}'"),
                )
            })?
            .clone();
        let eig = ctx
            .state_bag
            .get::<EigenSolutionArtifact>(eig_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_modal' missing eigen solution in '{eig_slot}'"),
                )
            })?
            .clone();
        let tr_load = ctx
            .state_bag
            .get::<TransientLoadArtifact>(load_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.transient_modal' missing transient load in '{load_slot}'"),
                )
            })?
            .clone();

        let ov = ctx
            .state_bag
            .get::<Sol112ConfigArtifact>(SLOT_SOL112_CONFIG_OVERRIDE);
        let g_global = ov
            .and_then(|c| c.0.structural_damping_g)
            .or_else(|| param_opt_f64(ctx.params, "structural_damping_g"))
            .unwrap_or(case.param_g);
        let rayleigh_alpha = ov
            .map(|c| c.0.rayleigh_alpha)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_alpha", 0.0));
        let rayleigh_beta = ov
            .map(|c| c.0.rayleigh_beta)
            .unwrap_or_else(|| param_f64(ctx.params, "rayleigh_beta", 0.0));
        let newmark_beta = ov
            .map(|c| c.0.newmark_beta)
            .unwrap_or_else(|| param_f64(ctx.params, "newmark_beta", 0.25));
        let newmark_gamma = ov
            .map(|c| c.0.newmark_gamma)
            .unwrap_or_else(|| param_f64(ctx.params, "newmark_gamma", 0.5));

        let tabdmp = phys
            .load_case
            .sdamping_set_id
            .and_then(|sid| case.tabdmp1s.get(&sid));

        let n_red = alg.reduced.active_dof_count;
        let modes = &eig.solution.modes;
        let nm = modes.len();
        let modal_frequencies_hz: Vec<f64> = modes.iter().map(|m| m.frequency_hz).collect();

        let mut m_j = Vec::with_capacity(nm);
        let mut c_j = Vec::with_capacity(nm);
        let mut k_j = Vec::with_capacity(nm);

        for m in modes {
            let omega_j2 = m.eigenvalue.max(0.0);
            let omega_j = omega_j2.sqrt();
            let f_j = omega_j / (2.0 * std::f64::consts::PI);
            let mj = if m.generalized_norm > 0.0 {
                m.generalized_norm
            } else {
                1.0
            };
            let (g_tab, zeta_tab) = tabdmp
                .map(|t| t.evaluate_g_and_zeta(f_j))
                .unwrap_or((0.0, 0.0));
            // NASTRAN SOL 112 modal damping: ζ_eff = ζ_tab + 0.5*(g_global + g_tab)
            // plus Rayleigh α + β ω_j^2 (and PARAM,W4/W3 equivalent viscous if set).
            let zeta_eff = zeta_tab + 0.5 * (g_global + g_tab);
            let cj = mj * (2.0 * zeta_eff * omega_j + rayleigh_alpha + rayleigh_beta * omega_j2);
            m_j.push(mj);
            c_j.push(cj);
            k_j.push(mj * omega_j2);
        }

        // Pre-project spatial excitation vectors onto modal basis: p_j = phi_j^T A_red.
        let mut modal_spatial: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for (&eid, f_full) in &tr_load.spatial_vectors {
            let a_red = alg.reduce_vector_homogeneous(f_full)?;
            let mut proj = vec![0.0_f64; nm];
            for (j, m) in modes.iter().enumerate() {
                proj[j] = dot_slice(&m.eigenvector, &a_red);
            }
            modal_spatial.insert(eid, proj);
        }

        // Initial modal acceleration qdd(0) = p(0) / m_j.
        let mut q_cur = vec![0.0_f64; nm];
        let mut qd_cur = vec![0.0_f64; nm];
        let mut qdd_cur = vec![0.0_f64; nm];
        let mut init_stepper = ModalNewmarkStepper {
            m_j: &m_j,
            c_j: &c_j,
            k_j: &k_j,
            beta: newmark_beta,
            gamma: newmark_gamma,
            modal_spatial: &modal_spatial,
            tload1s: &tr_load.active_tload1s,
            tload2s: &tr_load.active_tload2s,
            table_d1s: &case.table_d1s,
            q: vec![0.0; nm],
            qd: vec![0.0; nm],
            qdd: vec![0.0; nm],
            p_buf: vec![0.0; nm],
            time: 0.0,
            step: 0,
            no_skip: 1,
            recorded_modal: Vec::new(),
        };
        init_stepper.eval_modal_force(0.0);
        for j in 0..nm {
            if m_j[j] > 1e-30 {
                qdd_cur[j] = init_stepper.p_buf[j] / m_j[j];
            }
        }

        let mut cur_time = 0.0_f64;
        let mut cur_step = 0usize;
        let mut recorded_modal: Vec<(usize, f64, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64)> =
            Vec::new();
        recorded_modal.push((0, 0.0, q_cur.clone(), qd_cur.clone(), qdd_cur.clone(), 0.0, 0.0));

        for &(n_steps, dt, no_skip) in &tr_load.segments {
            ctx.cancel.check()?;
            let mut stepper = ModalNewmarkStepper {
                m_j: &m_j,
                c_j: &c_j,
                k_j: &k_j,
                beta: newmark_beta,
                gamma: newmark_gamma,
                modal_spatial: &modal_spatial,
                tload1s: &tr_load.active_tload1s,
                tload2s: &tr_load.active_tload2s,
                table_d1s: &case.table_d1s,
                q: q_cur,
                qd: qd_cur,
                qdd: qdd_cur,
                p_buf: vec![0.0; nm],
                time: cur_time,
                step: cur_step,
                no_skip: no_skip.max(1),
                recorded_modal: Vec::new(),
            };
            let chunk_cfg = ChunkConfig {
                max_steps: n_steps,
                until_time: None,
                dt,
                max_wall_ms: None,
            };
            let _outcome = run_step_chunk(&mut stepper, &chunk_cfg, &[], Some(ctx.cancel))?;

            recorded_modal.extend(stepper.recorded_modal);
            q_cur = stepper.q;
            qd_cur = stepper.qd;
            qdd_cur = stepper.qdd;
            cur_time = stepper.time;
            cur_step = stepper.step;
        }

        if recorded_modal.last().map(|r| r.0) != Some(cur_step) {
            let ke: f64 = (0..nm).map(|j| 0.5 * m_j[j] * qd_cur[j] * qd_cur[j]).sum();
            let pe: f64 = (0..nm).map(|j| 0.5 * k_j[j] * q_cur[j] * q_cur[j]).sum();
            recorded_modal.push((cur_step, cur_time, q_cur, qd_cur, qdd_cur, ke, pe));
        }

        // Modal superposition u_red(t) = Σ_j φ_j q_j(t) + full-space recovery via RecoveryStack!
        let mut stack = RecoveryStack::new();
        for (p, tok) in &alg.frames {
            stack.push(Arc::clone(p), tok.clone());
        }

        let mut steps_out = Vec::with_capacity(recorded_modal.len());
        let mut peak_disp = 0.0_f64;
        let mut peak_time = 0.0_f64;
        let mut peak_node: Option<i64> = None;

        for (step_idx, t, q_v, qd_v, qdd_v, ke, pe) in recorded_modal {
            let mut u_red = vec![0.0_f64; n_red];
            let mut v_red = vec![0.0_f64; n_red];
            let mut a_red = vec![0.0_f64; n_red];
            for (j, m) in modes.iter().enumerate() {
                let qj = q_v[j];
                let qdj = qd_v[j];
                let qddj = qdd_v[j];
                for i in 0..n_red {
                    let phi_ij = m.eigenvector[i];
                    u_red[i] += phi_ij * qj;
                    v_red[i] += phi_ij * qdj;
                    a_red[i] += phi_ij * qddj;
                }
            }
            let rec_u = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: u_red,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let rec_v = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: v_red,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let rec_a = stack.recover(SystemSolution {
                versions: alg.reduced.versions,
                subcase_id: alg.reduced.subcase_id,
                u: a_red,
                lambda_support: None,
                lambda_mpc: None,
            })?;
            let (disp_field, max_u, max_node) = build_nodal_vector_field(
                "displacement",
                case,
                &phys.physical.dof_layout,
                &rec_u.u,
                &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
            )?;
            let max_u_eff = if max_u > 0.0 {
                max_u
            } else {
                rec_u.u.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
            };
            if max_u_eff >= peak_disp {
                peak_disp = max_u_eff;
                peak_time = t;
                peak_node = max_node;
            }
            steps_out.push(TransientStepPoint {
                step: step_idx,
                time: t,
                u_full: Arc::from(rec_u.u),
                v_full: Arc::from(rec_v.u),
                a_full: Arc::from(rec_a.u),
                displacement_field: disp_field,
                max_displacement: max_u_eff,
                max_displacement_ext_node: max_node,
                kinetic_energy: ke,
                potential_energy: pe,
            });
        }

        let num_rec = steps_out.len();
        let sc_res = TransientSubcaseResult {
            subcase_id: phys.subcase_id,
            method: "modal".to_string(),
            dof_layout: phys.physical.dof_layout.clone(),
            external_ids: case.mesh.external_ids.clone(),
            coupled_mass: eig.coupled_mass,
            num_modes_used: Some(nm),
            modal_frequencies_hz,
            steps: steps_out,
            peak_displacement: peak_disp,
            peak_time,
            peak_displacement_ext_node: peak_node,
            total_steps_executed: cur_step,
            factorizations: 0,
        };

        let mut accum = ctx
            .state_bag
            .get::<Sol112AccumulatorArtifact>(SLOT_SOL112_ACCUMULATOR)
            .cloned()
            .unwrap_or_else(|| Sol112AccumulatorArtifact {
                versions: phys.versions,
                start_instant: phys.start_instant,
                subcases: BTreeMap::new(),
            });
        accum.subcases.insert(phys.subcase_id, sc_res);
        ctx.state_bag
            .insert(SLOT_SOL112_ACCUMULATOR, Arc::new(accum));

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "method": "modal",
            "num_modes_used": nm,
            "total_steps_executed": cur_step,
            "num_recorded_steps": num_rec,
            "peak_displacement": peak_disp,
            "peak_time": peak_time,
        }))
    }
}
