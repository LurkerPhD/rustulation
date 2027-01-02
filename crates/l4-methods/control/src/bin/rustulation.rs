//! Zero-dependency `rustulation` CLI binary supporting:
//! - `rustulation run <workflow.json|model.bdf|model.inp>`
//! - `rustulation catalog <model.bdf|model.inp|model.json>`
//! - `rustulation validate <workflow.json>`
//! - `rustulation history <db_path> [--session <id>] [--search <query>] [--json]`

use std::path::PathBuf;
use std::process::ExitCode;

use control::{
    builtin_sol_workflow_with_subcases, crate_version, ControlSession, EntityRegistry,
    ExecutionTier, ModelCatalog, PortableExecutor, WorkflowSpec, WorkflowValidator,
};
use deck::{import_deck_path, DeckFormat, ImportOptions, LossyDowngradeConfirmation};
use kernel::session::Budget;
use fem_ir::SolutionType;
use plugin_io::SqliteSessionStore;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run_cli(&args) {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(1)
        }
    }
}

fn run_cli(args: &[String]) -> Result<ExitCode, String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(ExitCode::SUCCESS);
    }
    if matches!(args[0].as_str(), "-V" | "--version" | "version") {
        println!("rustulation {}", crate_version());
        return Ok(ExitCode::SUCCESS);
    }

    match args[0].as_str() {
        "run" => cmd_run(&args[1..]),
        "catalog" => cmd_catalog(&args[1..]),
        "validate" => cmd_validate(&args[1..]),
        "history" => cmd_history(&args[1..]),
        other => Err(format!(
            "unknown subcommand `{other}` (expected `run`, `catalog`, `validate`, or `history`; run `rustulation --help`)"
        )),
    }
}

fn cmd_run(args: &[String]) -> Result<ExitCode, String> {
    let mut input: Option<PathBuf> = None;
    let mut workflow_override: Option<PathBuf> = None;
    let mut format_override: Option<DeckFormat> = None;
    let mut threads: usize = 1;
    let mut json_out = false;
    let mut subcase_filter: Option<Vec<u32>> = None;
    let mut import_opts = ImportOptions::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: rustulation run <workflow.json|model.bdf|model.inp> [--workflow <custom.workflow.json>] [--format <auto|bdf|inp|json>] [--threads <N>] [--subcase <id>] [--allow-downgrade <CARD[:RATIONALE]>] [--json]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--workflow" | "-w" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--workflow requires a path to a frozen .workflow.json file")?;
                workflow_override = Some(PathBuf::from(v));
            }
            "--format" | "-f" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--format requires auto|bdf|inp|json")?;
                format_override = parse_format_arg(v)?;
            }
            "--threads" | "-j" => {
                i += 1;
                let v = args.get(i).ok_or("--threads requires an integer >= 1")?;
                threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --threads value `{v}`"))?;
                if threads == 0 {
                    return Err("--threads must be >= 1".to_string());
                }
            }
            "--subcase" => {
                i += 1;
                let v = args.get(i).ok_or("--subcase requires an integer ID")?;
                let id = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --subcase value `{v}`"))?;
                subcase_filter.get_or_insert_with(Vec::new).push(id);
            }
            "--allow-downgrade" => {
                i += 1;
                let spec = args
                    .get(i)
                    .ok_or("--allow-downgrade requires `<CARD>` or `<CARD>:<RATIONALE>`")?;
                import_opts
                    .downgrade_confirmations
                    .push(parse_downgrade_arg(spec)?);
            }
            "--json" => {
                json_out = true;
            }
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option `{arg}` for `rustulation run`"));
            }
            path => {
                if input.is_some() {
                    return Err(format!("unexpected extra argument `{path}`"));
                }
                input = Some(PathBuf::from(path));
            }
        }
        i += 1;
    }

    let path = input.ok_or("missing <workflow.json|model.bdf|model.inp> argument")?;
    let is_json = match format_override {
        Some(DeckFormat::CaseIrJson) => true,
        Some(_) => false,
        None => path
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("json"))
            .unwrap_or(false),
    };

    if is_json && workflow_override.is_none() {
        // Attempt WorkflowSpec replay first; if not a WorkflowSpec, fall back to CaseIR JSON.
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
        if let Ok(mut spec) = WorkflowSpec::from_json(&raw) {
            if threads > 1 {
                spec.budget.max_threads = threads;
            }
            let executor = PortableExecutor::new();
            let report = executor
                .execute(&spec, path.parent(), None)
                .map_err(|e| e.to_string())?;
            return print_workflow_report(&report, json_out);
        }
    }

    // Deck execution path (.bdf / .inp / CaseIR .json):
    // Always routes through `PortableExecutor::execute_on_session` using either:
    // - `--workflow <custom.workflow.json>` (user-frozen Python SOL workflow), or
    // - the embedded canonical `sol_{101,103,105,106}.workflow.json` (§8.5)!
    let (case, _import_report) =
        import_deck_path(&path, format_override, &import_opts).map_err(|e| e.to_string())?;
    let sol_type = case.sol_type;
    let mut session = ControlSession::new(case)
        .map_err(|e| e.to_string())?
        .with_budget(Budget {
            max_threads: threads,
            ..Default::default()
        });

    let executor = PortableExecutor::new();

    if let Some(wf_path) = workflow_override {
        let mut spec = WorkflowSpec::load_path(&wf_path).map_err(|e| e.to_string())?;
        if threads > 1 {
            spec.budget.max_threads = threads;
        }
        let report = executor
            .execute_on_session(&mut session, &spec, wf_path.parent().or_else(|| path.parent()), None)
            .map_err(|e| e.to_string())?;
        return print_workflow_report(&report, json_out);
    }

    let mut spec = builtin_sol_workflow_with_subcases(sol_type, subcase_filter);
    spec.budget.max_threads = threads;
    let report = executor
        .execute_on_session(&mut session, &spec, path.parent(), None)
        .map_err(|e| e.to_string())?;

    match sol_type {
        SolutionType::Static101 => {
            let result = report
                .last_solve
                .ok_or_else(|| "SOL 101 workflow produced no Sol101RunResult".to_string())?;

            if json_out {
                let sc_summaries: Vec<_> = result
                    .subcases
                    .values()
                    .map(|sc| {
                        serde_json::json!({
                            "subcase_id": sc.subcase_id,
                            "max_displacement": sc.max_displacement,
                            "max_displacement_ext_node": sc.max_displacement_ext_node,
                            "max_von_mises": sc.max_von_mises,
                            "max_von_mises_ext_elem": sc.max_von_mises_ext_elem,
                            "equilibrium_force_error": sc.equilibrium.force_error,
                            "equilibrium_moment_error": sc.equilibrium.moment_error,
                            "backward_error": sc.backward_error,
                            "symbolic_reused": sc.symbolic_reused,
                            "factorization_reused": sc.factorization_reused,
                        })
                    })
                    .collect();
                let payload = serde_json::json!({
                    "model": path.display().to_string(),
                    "sol_type": "SOL 101",
                    "elapsed_ms": result.elapsed_ms,
                    "subcases": sc_summaries,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "Solved '{}' in {:.2} ms ({} subcase(s))",
                    path.display(),
                    result.elapsed_ms,
                    result.subcases.len()
                );
                for sc in result.subcases.values() {
                    println!(
                        "  Subcase {}: max|u|={:.6e} (node {:?}), max_vm={:.6e} (elem {:?}), eq_F={:.3e}, berr={:.3e}",
                        sc.subcase_id,
                        sc.max_displacement,
                        sc.max_displacement_ext_node,
                        sc.max_von_mises,
                        sc.max_von_mises_ext_elem,
                        sc.equilibrium.force_error,
                        sc.backward_error
                    );
                }
            }
        }
        SolutionType::NormalModes103 => {
            let result = report
                .last_sol103
                .ok_or_else(|| "SOL 103 workflow produced no Sol103RunResult".to_string())?;

            if json_out {
                let sc_summaries: Vec<_> = result
                    .subcases
                    .values()
                    .map(|sc| {
                        serde_json::json!({
                            "subcase_id": sc.subcase_id,
                            "coupled_mass": sc.coupled_mass,
                            "num_modes": sc.modes.len(),
                            "frequencies_hz": sc.frequencies_hz(),
                            "eigenvalues": sc.eigenvalues(),
                            "max_eigen_residual": sc.max_eigen_residual,
                            "max_orthogonality_error": sc.eigen_stats.max_orthogonality_error,
                        })
                    })
                    .collect();
                let payload = serde_json::json!({
                    "model": path.display().to_string(),
                    "sol_type": "SOL 103",
                    "elapsed_ms": result.elapsed_ms,
                    "subcases": sc_summaries,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "Solved SOL 103 '{}' in {:.2} ms ({} subcase(s))",
                    path.display(),
                    result.elapsed_ms,
                    result.subcases.len()
                );
                for sc in result.subcases.values() {
                    let freqs: Vec<String> = sc
                        .modes
                        .iter()
                        .take(10)
                        .map(|m| format!("{:.6e}", m.frequency_hz))
                        .collect();
                    println!(
                        "  Subcase {}: {} mode(s), max_res={:.3e}, orth_err={:.3e}, f_hz=[{}]",
                        sc.subcase_id,
                        sc.modes.len(),
                        sc.max_eigen_residual,
                        sc.eigen_stats.max_orthogonality_error,
                        freqs.join(", ")
                    );
                }
            }
        }
        SolutionType::LinearBuckling105 => {
            let result = report
                .last_sol105
                .ok_or_else(|| "SOL 105 workflow produced no Sol105RunResult".to_string())?;

            if json_out {
                let sc_summaries: Vec<_> = result
                    .subcases
                    .values()
                    .map(|sc| {
                        serde_json::json!({
                            "subcase_id": sc.subcase_id,
                            "preload_subcase_id": sc.preload_subcase_id,
                            "num_modes": sc.modes.len(),
                            "buckling_factors": sc.buckling_factors(),
                            "max_eigen_residual": sc.max_eigen_residual,
                            "max_orthogonality_error": sc.eigen_stats.max_orthogonality_error,
                        })
                    })
                    .collect();
                let payload = serde_json::json!({
                    "model": path.display().to_string(),
                    "sol_type": "SOL 105",
                    "elapsed_ms": result.elapsed_ms,
                    "subcases": sc_summaries,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "Solved SOL 105 '{}' in {:.2} ms ({} subcase(s))",
                    path.display(),
                    result.elapsed_ms,
                    result.subcases.len()
                );
                for sc in result.subcases.values() {
                    let lams: Vec<String> = sc
                        .modes
                        .iter()
                        .take(10)
                        .map(|m| format!("{:.6e}", m.eigenvalue))
                        .collect();
                    println!(
                        "  Subcase {} (preload {}): {} mode(s), max_res={:.3e}, orth_err={:.3e}, lambda=[{}]",
                        sc.subcase_id,
                        sc.preload_subcase_id,
                        sc.modes.len(),
                        sc.max_eigen_residual,
                        sc.eigen_stats.max_orthogonality_error,
                        lams.join(", ")
                    );
                }
            }
        }
        SolutionType::NonlinearStatic106 => {
            let result = report
                .last_sol106
                .ok_or_else(|| "SOL 106 workflow produced no Sol106RunResult".to_string())?;
            if json_out {
                let payload = serde_json::json!({
                    "model": path.display().to_string(),
                    "sol_type": "SOL 106",
                    "elapsed_ms": result.total_duration_ms,
                    "executed_steps": result.executed_steps,
                    "final_load_factor": result.final_load_factor,
                    "increments": result.increments.len(),
                    "total_iterations": result.total_iterations,
                    "total_cutbacks": result.total_cutbacks,
                    "max_displacement": result.fields.max_displacement,
                    "max_kappa": result.fields.max_kappa,
                    "equilibrium_force_error": result.fields.equilibrium.force_error,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "Solved SOL 106 '{}' in {:.2} ms (lambda={:.4}, {} increment(s), {} iter(s), {} cutback(s), max|u|={:.6e}, max_kappa={:.6e})",
                    path.display(),
                    result.total_duration_ms,
                    result.final_load_factor,
                    result.increments.len(),
                    result.total_iterations,
                    result.total_cutbacks,
                    result.fields.max_displacement,
                    result.fields.max_kappa
                );
            }
        }
        SolutionType::DirectFreqResponse108 => {
            let result = report
                .last_sol108
                .ok_or_else(|| "SOL 108 workflow produced no Sol108RunResult".to_string())?;
            if json_out {
                let sc_summaries: Vec<_> = result
                    .subcases
                    .values()
                    .map(|sc| {
                        serde_json::json!({
                            "subcase_id": sc.subcase_id,
                            "method": sc.method,
                            "num_frequencies": sc.responses.len(),
                            "frequencies_hz": sc.frequencies_hz(),
                            "peak_displacement_mag": sc.peak_displacement_mag,
                            "peak_frequency_hz": sc.peak_frequency_hz,
                            "max_backward_error": sc.max_backward_error,
                        })
                    })
                    .collect();
                let payload = serde_json::json!({
                    "model": path.display().to_string(),
                    "sol_type": "SOL 108",
                    "elapsed_ms": result.elapsed_ms,
                    "subcases": sc_summaries,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "Solved SOL 108 '{}' in {:.2} ms ({} subcase(s))",
                    path.display(),
                    result.elapsed_ms,
                    result.subcases.len()
                );
                for sc in result.subcases.values() {
                    println!(
                        "  Subcase {}: {} freq(s), peak|u|={:.6e} @ {:.4} Hz, max_berr={:.3e}",
                        sc.subcase_id,
                        sc.responses.len(),
                        sc.peak_displacement_mag,
                        sc.peak_frequency_hz,
                        sc.max_backward_error
                    );
                }
            }
        }
        SolutionType::ModalFreqResponse111 => {
            let result = report
                .last_sol111
                .ok_or_else(|| "SOL 111 workflow produced no Sol111RunResult".to_string())?;
            if json_out {
                let sc_summaries: Vec<_> = result
                    .subcases
                    .values()
                    .map(|sc| {
                        serde_json::json!({
                            "subcase_id": sc.subcase_id,
                            "method": sc.method,
                            "num_modes_used": sc.num_modes_used,
                            "modal_frequencies_hz": sc.modal_frequencies_hz,
                            "num_frequencies": sc.responses.len(),
                            "frequencies_hz": sc.frequencies_hz(),
                            "peak_displacement_mag": sc.peak_displacement_mag,
                            "peak_frequency_hz": sc.peak_frequency_hz,
                            "max_backward_error": sc.max_backward_error,
                        })
                    })
                    .collect();
                let payload = serde_json::json!({
                    "model": path.display().to_string(),
                    "sol_type": "SOL 111",
                    "elapsed_ms": result.elapsed_ms,
                    "subcases": sc_summaries,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "Solved SOL 111 '{}' in {:.2} ms ({} subcase(s))",
                    path.display(),
                    result.elapsed_ms,
                    result.subcases.len()
                );
                for sc in result.subcases.values() {
                    println!(
                        "  Subcase {}: {} mode(s), {} freq(s), peak|u|={:.6e} @ {:.4} Hz, max_res={:.3e}",
                        sc.subcase_id,
                        sc.num_modes_used.unwrap_or(0),
                        sc.responses.len(),
                        sc.peak_displacement_mag,
                        sc.peak_frequency_hz,
                        sc.max_backward_error
                    );
                }
            }
        }
        SolutionType::DirectTransient109 => {
            let result = report
                .last_sol109
                .ok_or_else(|| "SOL 109 workflow produced no Sol109RunResult".to_string())?;
            if json_out {
                let sc_summaries: Vec<_> = result
                    .subcases
                    .values()
                    .map(|sc| {
                        serde_json::json!({
                            "subcase_id": sc.subcase_id,
                            "method": sc.method,
                            "total_steps_executed": sc.total_steps_executed,
                            "num_recorded_steps": sc.steps.len(),
                            "factorizations": sc.factorizations,
                            "peak_displacement": sc.peak_displacement,
                            "peak_time": sc.peak_time,
                            "peak_displacement_ext_node": sc.peak_displacement_ext_node,
                        })
                    })
                    .collect();
                let payload = serde_json::json!({
                    "model": path.display().to_string(),
                    "sol_type": "SOL 109",
                    "elapsed_ms": result.elapsed_ms,
                    "subcases": sc_summaries,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "Solved SOL 109 '{}' in {:.2} ms ({} subcase(s))",
                    path.display(),
                    result.elapsed_ms,
                    result.subcases.len()
                );
                for sc in result.subcases.values() {
                    println!(
                        "  Subcase {}: {} step(s) ({} fact), peak|u|={:.6e} @ t={:.6e} s (node {:?})",
                        sc.subcase_id,
                        sc.total_steps_executed,
                        sc.factorizations,
                        sc.peak_displacement,
                        sc.peak_time,
                        sc.peak_displacement_ext_node
                    );
                }
            }
        }
        SolutionType::ModalTransient112 => {
            let result = report
                .last_sol112
                .ok_or_else(|| "SOL 112 workflow produced no Sol112RunResult".to_string())?;
            if json_out {
                let sc_summaries: Vec<_> = result
                    .subcases
                    .values()
                    .map(|sc| {
                        serde_json::json!({
                            "subcase_id": sc.subcase_id,
                            "method": sc.method,
                            "num_modes_used": sc.num_modes_used,
                            "modal_frequencies_hz": sc.modal_frequencies_hz,
                            "total_steps_executed": sc.total_steps_executed,
                            "num_recorded_steps": sc.steps.len(),
                            "peak_displacement": sc.peak_displacement,
                            "peak_time": sc.peak_time,
                            "peak_displacement_ext_node": sc.peak_displacement_ext_node,
                        })
                    })
                    .collect();
                let payload = serde_json::json!({
                    "model": path.display().to_string(),
                    "sol_type": "SOL 112",
                    "elapsed_ms": result.elapsed_ms,
                    "subcases": sc_summaries,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "Solved SOL 112 '{}' in {:.2} ms ({} subcase(s))",
                    path.display(),
                    result.elapsed_ms,
                    result.subcases.len()
                );
                for sc in result.subcases.values() {
                    println!(
                        "  Subcase {}: {} mode(s), {} step(s), peak|u|={:.6e} @ t={:.6e} s (node {:?})",
                        sc.subcase_id,
                        sc.num_modes_used.unwrap_or(0),
                        sc.total_steps_executed,
                        sc.peak_displacement,
                        sc.peak_time,
                        sc.peak_displacement_ext_node
                    );
                }
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn print_workflow_report(
    report: &control::WorkflowRunReport,
    json_out: bool,
) -> Result<ExitCode, String> {
    if json_out {
        let mut sc_summaries = Vec::new();
        if let Some(solve) = &report.last_solve {
            for sc in solve.subcases.values() {
                sc_summaries.push(serde_json::json!({
                    "subcase_id": sc.subcase_id,
                    "max_displacement": sc.max_displacement,
                    "max_displacement_ext_node": sc.max_displacement_ext_node,
                    "max_von_mises": sc.max_von_mises,
                    "max_von_mises_ext_elem": sc.max_von_mises_ext_elem,
                    "equilibrium_force_error": sc.equilibrium.force_error,
                    "equilibrium_moment_error": sc.equilibrium.moment_error,
                    "backward_error": sc.backward_error,
                    "symbolic_reused": sc.symbolic_reused,
                    "factorization_reused": sc.factorization_reused,
                }));
            }
        }
        let sol103_summaries: Vec<_> = report
            .last_sol103
            .as_ref()
            .map(|r| {
                r.subcases
                    .values()
                    .map(|sc| {
                        serde_json::json!({
                            "subcase_id": sc.subcase_id,
                            "num_modes": sc.modes.len(),
                            "frequencies_hz": sc.frequencies_hz(),
                            "max_eigen_residual": sc.max_eigen_residual,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let sol105_summaries: Vec<_> = report
            .last_sol105
            .as_ref()
            .map(|r| {
                r.subcases
                    .values()
                    .map(|sc| {
                        serde_json::json!({
                            "subcase_id": sc.subcase_id,
                            "preload_subcase_id": sc.preload_subcase_id,
                            "num_modes": sc.modes.len(),
                            "buckling_factors": sc.buckling_factors(),
                            "max_eigen_residual": sc.max_eigen_residual,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let sol106_summary = report.last_sol106.as_ref().map(|r| {
            serde_json::json!({
                "final_load_factor": r.final_load_factor,
                "increments": r.increments.len(),
                "total_iterations": r.total_iterations,
                "total_cutbacks": r.total_cutbacks,
                "max_displacement": r.fields.max_displacement,
                "max_kappa": r.fields.max_kappa,
            })
        });
        let sol108_summaries: Vec<_> = report
            .last_sol108
            .as_ref()
            .map(|r| {
                r.subcases
                    .values()
                    .map(|sc| {
                        serde_json::json!({
                            "subcase_id": sc.subcase_id,
                            "num_frequencies": sc.responses.len(),
                            "peak_displacement_mag": sc.peak_displacement_mag,
                            "peak_frequency_hz": sc.peak_frequency_hz,
                            "max_backward_error": sc.max_backward_error,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let sol109_summaries: Vec<_> = report
            .last_sol109
            .as_ref()
            .map(|r| {
                r.subcases
                    .values()
                    .map(|sc| {
                        serde_json::json!({
                            "subcase_id": sc.subcase_id,
                            "method": sc.method,
                            "total_steps_executed": sc.total_steps_executed,
                            "num_recorded_steps": sc.steps.len(),
                            "factorizations": sc.factorizations,
                            "peak_displacement": sc.peak_displacement,
                            "peak_time": sc.peak_time,
                            "peak_displacement_ext_node": sc.peak_displacement_ext_node,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let sol111_summaries: Vec<_> = report
            .last_sol111
            .as_ref()
            .map(|r| {
                r.subcases
                    .values()
                    .map(|sc| {
                        serde_json::json!({
                            "subcase_id": sc.subcase_id,
                            "num_modes_used": sc.num_modes_used,
                            "num_frequencies": sc.responses.len(),
                            "peak_displacement_mag": sc.peak_displacement_mag,
                            "peak_frequency_hz": sc.peak_frequency_hz,
                            "max_backward_error": sc.max_backward_error,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let sol112_summaries: Vec<_> = report
            .last_sol112
            .as_ref()
            .map(|r| {
                r.subcases
                    .values()
                    .map(|sc| {
                        serde_json::json!({
                            "subcase_id": sc.subcase_id,
                            "method": sc.method,
                            "num_modes_used": sc.num_modes_used,
                            "modal_frequencies_hz": sc.modal_frequencies_hz,
                            "total_steps_executed": sc.total_steps_executed,
                            "num_recorded_steps": sc.steps.len(),
                            "peak_displacement": sc.peak_displacement,
                            "peak_time": sc.peak_time,
                            "peak_displacement_ext_node": sc.peak_displacement_ext_node,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let payload = serde_json::json!({
            "workflow": report.workflow_name,
            "executed_nodes": report.executed_nodes,
            "final_snapshot": report.final_snapshot.0,
            "subcases": sc_summaries,
            "sol103": sol103_summaries,
            "sol105": sol105_summaries,
            "sol106": sol106_summary,
            "sol108": sol108_summaries,
            "sol109": sol109_summaries,
            "sol111": sol111_summaries,
            "sol112": sol112_summaries,
            "target_evaluations": report.target_evaluations,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Workflow '{}' replayed ({} nodes, final snapshot #{})",
            report.workflow_name,
            report.executed_nodes.len(),
            report.final_snapshot.0
        );
        if let Some(solve) = &report.last_solve {
            for sc in solve.subcases.values() {
                println!(
                    "  Subcase {}: max|u|={:.6e} (node {:?}), max_vm={:.6e} (elem {:?}), eq_F={:.3e}, berr={:.3e}",
                    sc.subcase_id,
                    sc.max_displacement,
                    sc.max_displacement_ext_node,
                    sc.max_von_mises,
                    sc.max_von_mises_ext_elem,
                    sc.equilibrium.force_error,
                    sc.backward_error
                );
            }
        }
        if let Some(sol103) = &report.last_sol103 {
            for sc in sol103.subcases.values() {
                println!(
                    "  SOL 103 Subcase {}: {} mode(s), max_res={:.3e}",
                    sc.subcase_id,
                    sc.modes.len(),
                    sc.max_eigen_residual
                );
            }
        }
        if let Some(sol105) = &report.last_sol105 {
            for sc in sol105.subcases.values() {
                println!(
                    "  SOL 105 Subcase {} (preload {}): {} mode(s), max_res={:.3e}",
                    sc.subcase_id,
                    sc.preload_subcase_id,
                    sc.modes.len(),
                    sc.max_eigen_residual
                );
            }
        }
        if let Some(sol106) = &report.last_sol106 {
            println!(
                "  SOL 106: lambda={:.4}, {} increment(s), max|u|={:.6e}, max_kappa={:.6e}",
                sol106.final_load_factor,
                sol106.increments.len(),
                sol106.fields.max_displacement,
                sol106.fields.max_kappa
            );
        }
        if let Some(sol108) = &report.last_sol108 {
            for sc in sol108.subcases.values() {
                println!(
                    "  SOL 108 Subcase {}: {} freq(s), peak|u|={:.6e} @ {:.4} Hz, max_berr={:.3e}",
                    sc.subcase_id,
                    sc.responses.len(),
                    sc.peak_displacement_mag,
                    sc.peak_frequency_hz,
                    sc.max_backward_error
                );
            }
        }
        if let Some(sol109) = &report.last_sol109 {
            for sc in sol109.subcases.values() {
                println!(
                    "  SOL 109 Subcase {}: {} step(s) ({} fact), peak|u|={:.6e} @ t={:.6e} s (node {:?})",
                    sc.subcase_id,
                    sc.total_steps_executed,
                    sc.factorizations,
                    sc.peak_displacement,
                    sc.peak_time,
                    sc.peak_displacement_ext_node
                );
            }
        }
        if let Some(sol111) = &report.last_sol111 {
            for sc in sol111.subcases.values() {
                println!(
                    "  SOL 111 Subcase {}: {} mode(s), {} freq(s), peak|u|={:.6e} @ {:.4} Hz",
                    sc.subcase_id,
                    sc.num_modes_used.unwrap_or(0),
                    sc.responses.len(),
                    sc.peak_displacement_mag,
                    sc.peak_frequency_hz
                );
            }
        }
        if let Some(sol112) = &report.last_sol112 {
            for sc in sol112.subcases.values() {
                println!(
                    "  SOL 112 Subcase {}: {} mode(s), {} step(s), peak|u|={:.6e} @ t={:.6e} s (node {:?})",
                    sc.subcase_id,
                    sc.num_modes_used.unwrap_or(0),
                    sc.total_steps_executed,
                    sc.peak_displacement,
                    sc.peak_time,
                    sc.peak_displacement_ext_node
                );
            }
        }
        for eval in &report.target_evaluations {
            println!(
                "  Target '{}': {}",
                eval.target_name,
                if eval.passed { "PASS" } else { "FAIL" }
            );
        }
    }
    let all_targets_passed = report.target_evaluations.iter().all(|t| t.passed);
    Ok(if all_targets_passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(2)
    })
}

fn cmd_catalog(args: &[String]) -> Result<ExitCode, String> {
    let mut input: Option<PathBuf> = None;
    let mut format_override: Option<DeckFormat> = None;
    let mut compact = false;
    let mut import_opts = ImportOptions::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: rustulation catalog <model.bdf|model.inp|model.json> [--format <auto|bdf|inp|json>] [--allow-downgrade <CARD[:RATIONALE]>] [--compact]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--format" | "-f" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--format requires auto|bdf|inp|json")?;
                format_override = parse_format_arg(v)?;
            }
            "--allow-downgrade" => {
                i += 1;
                let spec = args
                    .get(i)
                    .ok_or("--allow-downgrade requires `<CARD>` or `<CARD>:<RATIONALE>`")?;
                import_opts
                    .downgrade_confirmations
                    .push(parse_downgrade_arg(spec)?);
            }
            "--compact" => {
                compact = true;
            }
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option `{arg}` for `rustulation catalog`"));
            }
            path => {
                if input.is_some() {
                    return Err(format!("unexpected extra argument `{path}`"));
                }
                input = Some(PathBuf::from(path));
            }
        }
        i += 1;
    }

    let path = input.ok_or("missing <model.bdf|model.inp|model.json> argument")?;
    let (case, _report) = import_deck_path(&path, format_override, &import_opts)
        .map_err(|e| e.to_string())?;
    let registry = EntityRegistry::from_case(&case);
    let catalog = ModelCatalog::from_case(&case, &registry);
    let out = if compact {
        catalog.to_compact_json()
    } else {
        catalog.to_pretty_json()
    }
    .map_err(|e| e.to_string())?;
    println!("{out}");
    Ok(ExitCode::SUCCESS)
}

fn cmd_validate(args: &[String]) -> Result<ExitCode, String> {
    let mut input: Option<PathBuf> = None;
    let mut require_portable = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("Usage: rustulation validate <workflow.json> [--portable]");
                return Ok(ExitCode::SUCCESS);
            }
            "--portable" => {
                require_portable = true;
            }
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option `{arg}` for `rustulation validate`"));
            }
            path => {
                if input.is_some() {
                    return Err(format!("unexpected extra argument `{path}`"));
                }
                input = Some(PathBuf::from(path));
            }
        }
        i += 1;
    }

    let path = input.ok_or("missing <workflow.json> argument")?;
    let spec = WorkflowSpec::load_path(&path).map_err(|e| e.to_string())?;
    let validator = WorkflowValidator::new();
    let target_tier = if require_portable {
        ExecutionTier::Portable
    } else {
        spec.tier
    };

    match validator.validate_for_tier(&spec, target_tier) {
        Ok(report) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
            );
            Ok(ExitCode::SUCCESS)
        }
        Err(diag) => {
            eprintln!(
                "{}",
                serde_json::to_string_pretty(&diag).unwrap_or_else(|_| diag.to_string())
            );
            Ok(ExitCode::from(2))
        }
    }
}

fn cmd_history(args: &[String]) -> Result<ExitCode, String> {
    let mut db_path: Option<PathBuf> = None;
    let mut session_filter: Option<String> = None;
    let mut search_query: Option<String> = None;
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: rustulation history <db_path> [--session <id>] [--search <query>] [--json]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--session" | "-s" => {
                i += 1;
                let v = args.get(i).ok_or("--session requires a session ID")?;
                session_filter = Some(v.clone());
            }
            "--search" | "-q" => {
                i += 1;
                let v = args.get(i).ok_or("--search requires a query string")?;
                search_query = Some(v.clone());
            }
            "--json" => {
                json_out = true;
            }
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option `{arg}` for `rustulation history`"));
            }
            path => {
                if db_path.is_some() {
                    return Err(format!("unexpected extra argument `{path}`"));
                }
                db_path = Some(PathBuf::from(path));
            }
        }
        i += 1;
    }

    let path = db_path.ok_or("missing <db_path> argument")?;
    if !path.exists() {
        return Err(format!("SQLite database `{}` does not exist", path.display()));
    }
    let store = SqliteSessionStore::open(&path).map_err(|e| e.to_string())?;

    if let Some(query) = search_query {
        let hits = match &session_filter {
            Some(sid) => store.search_interactions_for_session(sid, &query),
            None => store.search_interactions(&query),
        }
        .map_err(|e| e.to_string())?;

        if json_out {
            let payload = serde_json::json!({
                "db_path": path.display().to_string(),
                "session": session_filter,
                "query": query,
                "hits": hits,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
            );
        } else {
            println!(
                "Search {:?} in '{}' ({} hit(s)):",
                query,
                path.display(),
                hits.len()
            );
            for h in &hits {
                println!(
                    "  [{}] #{} {} [{} / {}]: {}",
                    h.session_id, h.seq, h.timestamp, h.actor, h.kind, h.summary
                );
            }
        }
        return Ok(ExitCode::SUCCESS);
    }

    if let Some(sid) = session_filter {
        let interactions = store
            .query_interactions(&sid, None)
            .map_err(|e| e.to_string())?;
        let snapshots = store.query_snapshots(&sid).map_err(|e| e.to_string())?;
        let mutations = store.query_mutations(&sid).map_err(|e| e.to_string())?;
        let evaluations = store.query_evaluations(&sid).map_err(|e| e.to_string())?;
        let events = store.query_events(&sid, None).map_err(|e| e.to_string())?;

        if json_out {
            let payload = serde_json::json!({
                "db_path": path.display().to_string(),
                "session_id": sid,
                "interactions": interactions,
                "snapshots": snapshots,
                "mutations": mutations,
                "evaluations": evaluations,
                "events": events,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
            );
        } else {
            println!(
                "Session '{}' ({} interaction(s), {} snapshot(s), {} mutation(s), {} evaluation(s), {} event(s)):",
                sid,
                interactions.len(),
                snapshots.len(),
                mutations.len(),
                evaluations.len(),
                events.len()
            );
            for item in &interactions {
                println!(
                    "  #{} {} [{} / {}]: {}",
                    item.seq, item.timestamp, item.actor, item.kind, item.summary
                );
            }
        }
        return Ok(ExitCode::SUCCESS);
    }

    let sessions = store.list_sessions().map_err(|e| e.to_string())?;
    if json_out {
        let mut items = Vec::with_capacity(sessions.len());
        for s in &sessions {
            let interactions = store
                .query_interactions(&s.session_id, None)
                .map_err(|e| e.to_string())?;
            let snapshots = store
                .query_snapshots(&s.session_id)
                .map_err(|e| e.to_string())?;
            let mutations = store
                .query_mutations(&s.session_id)
                .map_err(|e| e.to_string())?;
            let evaluations = store
                .query_evaluations(&s.session_id)
                .map_err(|e| e.to_string())?;
            let events = store
                .query_events(&s.session_id, None)
                .map_err(|e| e.to_string())?;
            items.push(serde_json::json!({
                "session_id": s.session_id,
                "created_at": s.created_at,
                "model_name": s.model_name,
                "metadata_json": s.metadata_json,
                "counts": {
                    "interactions": interactions.len(),
                    "snapshots": snapshots.len(),
                    "mutations": mutations.len(),
                    "evaluations": evaluations.len(),
                    "events": events.len(),
                },
            }));
        }
        let payload = serde_json::json!({
            "db_path": path.display().to_string(),
            "sessions": items,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "History in '{}' ({} session(s)):",
            path.display(),
            sessions.len()
        );
        for s in &sessions {
            let n_int = store
                .query_interactions(&s.session_id, None)
                .map_err(|e| e.to_string())?
                .len();
            let n_snap = store
                .query_snapshots(&s.session_id)
                .map_err(|e| e.to_string())?
                .len();
            let n_mut = store
                .query_mutations(&s.session_id)
                .map_err(|e| e.to_string())?
                .len();
            let n_eval = store
                .query_evaluations(&s.session_id)
                .map_err(|e| e.to_string())?
                .len();
            let n_evt = store
                .query_events(&s.session_id, None)
                .map_err(|e| e.to_string())?
                .len();
            println!(
                "  {} | {} | model='{}' | interactions={} snapshots={} mutations={} evaluations={} events={}",
                s.session_id, s.created_at, s.model_name, n_int, n_snap, n_mut, n_eval, n_evt
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn parse_format_arg(v: &str) -> Result<Option<DeckFormat>, String> {
    if v.trim().eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    DeckFormat::from_str_name(v)
        .map(Some)
        .ok_or_else(|| format!("unknown deck format `{v}` (expected auto|bdf|inp|json)"))
}

fn parse_downgrade_arg(spec: &str) -> Result<LossyDowngradeConfirmation, String> {
    let (card, rationale) = match spec.split_once(':') {
        Some((c, r)) => {
            if r.trim().is_empty() {
                return Err(format!(
                    "invalid --allow-downgrade `{spec}`; rationale after `:` must be non-empty"
                ));
            }
            (c.trim(), r.trim())
        }
        None => (spec.trim(), "CLI --allow-downgrade override"),
    };
    if card.is_empty() {
        return Err(format!(
            "invalid --allow-downgrade `{spec}`; card name must be non-empty"
        ));
    }
    Ok(LossyDowngradeConfirmation::new(card, rationale))
}

fn print_usage() {
    println!("rustulation {} — Rustulation control-plane & portable replay CLI", crate_version());
    println!();
    println!("USAGE:");
    println!("  rustulation run <workflow.json|model.bdf|model.inp> [--workflow <custom.workflow.json>] [--format <auto|bdf|inp|json>] [--threads <N>] [--subcase <id>] [--allow-downgrade <CARD[:RATIONALE]>] [--json]");
    println!("  rustulation catalog <model.bdf|model.inp|model.json> [--format <auto|bdf|inp|json>] [--allow-downgrade <CARD[:RATIONALE]>] [--compact]");
    println!("  rustulation validate <workflow.json> [--portable]");
    println!("  rustulation history <db_path> [--session <id>] [--search <query>] [--json]");
}
