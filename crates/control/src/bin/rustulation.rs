//! Zero-dependency `rustulation` CLI binary supporting:
//! - `rustulation run <workflow.json|model.bdf|model.inp>`
//! - `rustulation catalog <model.bdf|model.inp|model.json>`
//! - `rustulation validate <workflow.json>`

use std::path::PathBuf;
use std::process::ExitCode;

use control::{
    crate_version, ControlSession, EntityRegistry, ExecutionTier, ModelCatalog, PortableExecutor,
    WorkflowSpec, WorkflowValidator,
};
use deck::{import_deck_path, DeckFormat, ImportOptions};
use kernel::session::Budget;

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
        other => Err(format!(
            "unknown subcommand `{other}` (expected `run`, `catalog`, or `validate`; run `rustulation --help`)"
        )),
    }
}

fn cmd_run(args: &[String]) -> Result<ExitCode, String> {
    let mut input: Option<PathBuf> = None;
    let mut threads: usize = 1;
    let mut json_out = false;
    let mut subcase_filter: Option<Vec<u32>> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: rustulation run <workflow.json|model.bdf|model.inp> [--threads <N>] [--subcase <id>] [--json]"
                );
                return Ok(ExitCode::SUCCESS);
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
    let is_json = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|e| e.eq_ignore_ascii_case("json"))
        .unwrap_or(false);

    if is_json {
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
                        }));
                    }
                }
                let payload = serde_json::json!({
                    "workflow": report.workflow_name,
                    "executed_nodes": report.executed_nodes,
                    "final_snapshot": report.final_snapshot.0,
                    "subcases": sc_summaries,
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
                for eval in &report.target_evaluations {
                    println!(
                        "  Target '{}': {}",
                        eval.target_name,
                        if eval.passed { "PASS" } else { "FAIL" }
                    );
                }
            }
            let all_targets_passed = report.target_evaluations.iter().all(|t| t.passed);
            return Ok(if all_targets_passed {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(2)
            });
        }
    }

    // Deck execution path (.bdf / .inp / CaseIR .json)
    let (case, _import_report) =
        import_deck_path(&path, None, &ImportOptions::default()).map_err(|e| e.to_string())?;
    let mut session = ControlSession::new(case)
        .map_err(|e| e.to_string())?
        .with_budget(Budget {
            max_threads: threads,
            ..Default::default()
        });
    let result = session
        .solve_sol101(subcase_filter.as_deref(), None)
        .map_err(|e| e.to_string())?;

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
    Ok(ExitCode::SUCCESS)
}

fn cmd_catalog(args: &[String]) -> Result<ExitCode, String> {
    let mut input: Option<PathBuf> = None;
    let mut format_override: Option<DeckFormat> = None;
    let mut compact = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: rustulation catalog <model.bdf|model.inp|model.json> [--format <bdf|inp|json>] [--compact]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--format" | "-f" => {
                i += 1;
                let v = args.get(i).ok_or("--format requires bdf|inp|json")?;
                format_override = Some(
                    DeckFormat::from_str_name(v)
                        .ok_or_else(|| format!("unknown deck format `{v}`"))?,
                );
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
    let (case, _report) = import_deck_path(&path, format_override, &ImportOptions::default())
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

fn print_usage() {
    println!("rustulation {} — Rustulation control-plane & portable replay CLI", crate_version());
    println!();
    println!("USAGE:");
    println!("  rustulation run <workflow.json|model.bdf|model.inp> [--threads <N>] [--subcase <id>] [--json]");
    println!("  rustulation catalog <model.bdf|model.inp|model.json> [--format <bdf|inp|json>] [--compact]");
    println!("  rustulation validate <workflow.json> [--portable]");
}
