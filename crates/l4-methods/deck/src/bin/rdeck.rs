//! Standalone `rdeck` CLI for bidirectional CAE deck inspection and conversion
//! (`.bdf` <-> `.inp` <-> `.json` CaseIR) with zero external CLI crate dependencies.

use std::path::PathBuf;
use std::process::ExitCode;

use deck::{
    convert_deck_file, crate_version, import_deck_path, DeckFormat, ExportOptions, ImportOptions,
    LossyDowngradeConfirmation, NastranFieldFormat,
};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(1)
        }
    }
}

fn run(args: &[String]) -> Result<ExitCode, String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(ExitCode::SUCCESS);
    }
    if matches!(args[0].as_str(), "-V" | "--version" | "version") {
        println!("rdeck {}", crate_version());
        return Ok(ExitCode::SUCCESS);
    }

    match args[0].as_str() {
        "inspect" => cmd_inspect(&args[1..]),
        "convert" => cmd_convert(&args[1..]),
        other => Err(format!(
            "unknown subcommand `{other}` (expected `inspect` or `convert`; run `rdeck --help`)"
        )),
    }
}

fn cmd_inspect(args: &[String]) -> Result<ExitCode, String> {
    let mut input: Option<PathBuf> = None;
    let mut format_override: Option<DeckFormat> = None;
    let mut json_output = false;
    let mut import_opts = ImportOptions::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_inspect_usage();
                return Ok(ExitCode::SUCCESS);
            }
            "--format" | "-f" => {
                i += 1;
                let val = args.get(i).ok_or("--format requires a value (bdf|inp|json)")?;
                format_override = Some(
                    DeckFormat::from_str_name(val)
                        .ok_or_else(|| format!("unknown format `{val}`"))?,
                );
            }
            "--json" => {
                json_output = true;
            }
            "--allow-downgrade" => {
                i += 1;
                let spec = args
                    .get(i)
                    .ok_or("--allow-downgrade requires `<CARD>:<RATIONALE>`")?;
                import_opts
                    .downgrade_confirmations
                    .push(parse_downgrade_arg(spec)?);
            }
            "--no-quality" => {
                import_opts.check_mesh_quality = false;
            }
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option `{arg}` for `rdeck inspect`"));
            }
            path => {
                if input.is_some() {
                    return Err(format!("unexpected extra positional argument `{path}`"));
                }
                input = Some(PathBuf::from(path));
            }
        }
        i += 1;
    }

    let input_path = input.ok_or("missing <input> path for `rdeck inspect`")?;
    let (case, report) =
        import_deck_path(&input_path, format_override, &import_opts).map_err(|e| e.to_string())?;

    if json_output {
        let payload = serde_json::json!({
            "model_name": case.name,
            "import_report": report,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
        );
    } else {
        println!("Model: {}", case.name);
        print!("{report}");
        print_mesh_quality_details(&report.mesh_quality);
        if !report.warnings.is_empty() {
            println!("Warnings ({}):", report.warnings.len());
            for w in &report.warnings {
                println!("  - {w}");
            }
        }
    }

    if !report.can_solve() || !report.mesh_quality.valid {
        Ok(ExitCode::from(2))
    } else {
        Ok(ExitCode::SUCCESS)
    }
}

fn cmd_convert(args: &[String]) -> Result<ExitCode, String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut from_fmt: Option<DeckFormat> = None;
    let mut to_fmt: Option<DeckFormat> = None;
    let mut json_report = false;
    let mut import_opts = ImportOptions::default();
    let mut export_opts = ExportOptions::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_convert_usage();
                return Ok(ExitCode::SUCCESS);
            }
            "-o" | "--output" => {
                i += 1;
                let val = args.get(i).ok_or("-o/--output requires a file path")?;
                output = Some(PathBuf::from(val));
            }
            "--from" => {
                i += 1;
                let val = args.get(i).ok_or("--from requires a format (bdf|inp|json)")?;
                from_fmt = Some(
                    DeckFormat::from_str_name(val)
                        .ok_or_else(|| format!("unknown --from format `{val}`"))?,
                );
            }
            "--to" => {
                i += 1;
                let val = args.get(i).ok_or("--to requires a format (bdf|inp|json)")?;
                to_fmt = Some(
                    DeckFormat::from_str_name(val)
                        .ok_or_else(|| format!("unknown --to format `{val}`"))?,
                );
            }
            "--bdf-format" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or("--bdf-format requires `small`, `large`, or `free`")?;
                export_opts.nastran_field_format = match val.to_ascii_lowercase().as_str() {
                    "small" => NastranFieldFormat::Small,
                    "large" => NastranFieldFormat::Large,
                    "free" => NastranFieldFormat::Free,
                    other => {
                        return Err(format!(
                            "unknown --bdf-format `{other}` (expected small|large|free)"
                        ));
                    }
                };
            }
            "--json-report" | "--json" => {
                json_report = true;
            }
            "--allow-downgrade" => {
                i += 1;
                let spec = args
                    .get(i)
                    .ok_or("--allow-downgrade requires `<CARD>:<RATIONALE>`")?;
                import_opts
                    .downgrade_confirmations
                    .push(parse_downgrade_arg(spec)?);
            }
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option `{arg}` for `rdeck convert`"));
            }
            path => {
                if input.is_some() {
                    return Err(format!("unexpected extra positional argument `{path}`"));
                }
                input = Some(PathBuf::from(path));
            }
        }
        i += 1;
    }

    let input_path = input.ok_or("missing <input> path for `rdeck convert`")?;
    let output_path = output.ok_or("missing `-o <output>` path for `rdeck convert`")?;

    let (import_report, export_report) = convert_deck_file(
        &input_path,
        &output_path,
        from_fmt,
        to_fmt,
        &import_opts,
        &export_opts,
    )
    .map_err(|e| e.to_string())?;

    if json_report {
        let payload = serde_json::json!({
            "input": input_path.display().to_string(),
            "output": output_path.display().to_string(),
            "import_report": import_report,
            "export_report": export_report,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Converted {} -> {}",
            input_path.display(),
            output_path.display()
        );
        print!("{import_report}");
        print_mesh_quality_details(&import_report.mesh_quality);
        print!("{export_report}");
    }

    Ok(ExitCode::SUCCESS)
}

fn parse_downgrade_arg(spec: &str) -> Result<LossyDowngradeConfirmation, String> {
    let (card, rationale) = spec.split_once(':').ok_or_else(|| {
        format!("invalid --allow-downgrade `{spec}`; expected `<CARD>:<RATIONALE>`")
    })?;
    if card.trim().is_empty() || rationale.trim().is_empty() {
        return Err("both card name and non-empty rationale are required for --allow-downgrade".to_string());
    }
    Ok(LossyDowngradeConfirmation::new(card.trim(), rationale.trim()))
}

fn print_mesh_quality_details(mq: &deck::MeshQualitySummary) {
    if !mq.elements_by_type.is_empty() {
        let breakdown: Vec<String> = mq
            .elements_by_type
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!("  Elements by type: {}", breakdown.join(", "));
    }
    if let (Some(bmin), Some(bmax)) = (mq.bbox_min, mq.bbox_max) {
        println!(
            "  Bounding box: [{:.4}, {:.4}, {:.4}] .. [{:.4}, {:.4}, {:.4}]",
            bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]
        );
    }
    if !mq.negative_jacobian_elements.is_empty() {
        println!(
            "  NEGATIVE JACOBIAN element IDs: {:?}",
            mq.negative_jacobian_elements
        );
    }
    if !mq.zero_or_degenerate_elements.is_empty() {
        println!(
            "  DEGENERATE JACOBIAN element IDs: {:?}",
            mq.zero_or_degenerate_elements
        );
    }
}

fn print_usage() {
    println!(
        "rdeck {} — Standalone bidirectional CAE deck converter & mesh inspector\n\
         \n\
         USAGE:\n\
           rdeck inspect <input> [OPTIONS]\n\
           rdeck convert <input> -o <output> [OPTIONS]\n\
         \n\
         FORMATS:\n\
           .bdf / .dat  NASTRAN Bulk Data\n\
           .inp         Abaqus Input\n\
           .json        Canonical CaseIR JSON\n\
         \n\
         Run `rdeck <subcommand> --help` for subcommand options.",
        crate_version()
    );
}

fn print_inspect_usage() {
    println!(
        "USAGE:\n\
           rdeck inspect <input> [--format bdf|inp|json] [--json] [--allow-downgrade <CARD>:<RATIONALE>]"
    );
}

fn print_convert_usage() {
    println!(
        "USAGE:\n\
           rdeck convert <input> -o <output> [--from bdf|inp|json] [--to bdf|inp|json] \
           [--bdf-format small|large|free] [--json-report] [--allow-downgrade <CARD>:<RATIONALE>]"
    );
}
