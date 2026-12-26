//! Wave 11 (Track A1: `SOL 108` Direct Frequency Response & `SOL 111` Modal Frequency Response
//! under §8.5 Unified SOL Architecture + `SOL 103` unused-`LOAD` parser fix) acceptance suite:
//!
//! 1. Single-DOF harmonic oscillator (`k, m, g / zeta`): exact analytical complex amplitude
//!    `|u(ω)| = F0 / sqrt((k - m ω^2)^2 + (g k + 2 ζ sqrt(k m) ω)^2)` and phase angle `< 1e-12`
//!    for BOTH `SOL 108` (Direct) and `SOL 111` (Modal) across structural `PARAM,G`, `TABDMP1`
//!    (`CRIT` / `G` / `Q`), `RLOAD1`, `RLOAD2`, `DLOAD`, `DAREA`, `TABLED1`, `FREQ/FREQ1/FREQ2`.
//! 2. Multi-DOF spring-mass chain AND cantilever `CBAR` beam: `SOL 108` Direct matches `SOL 111`
//!    Modal (all modes retained) to `< 1e-11` across resonance and off-resonance frequencies.
//! 3. Embedded `sol_108.workflow.json` & `sol_111.workflow.json` validate and execute cleanly
//!    through `PortableExecutor` and the `rustulation run` CLI binary.
//! 4. `SOL 103` unused-`LOAD` BDF fix: ignores undefined Case Control `LOAD = N` in `SOL 103`
//!    with a diagnostic warning while preserving strict rejection in `SOL 101`.

use std::f64::consts::PI;
use std::path::PathBuf;
use std::process::Command;

use control::{
    builtin_sol_workflow, ControlSession, ExecutionTier, PortableExecutor, Sol108Config,
    Sol111Config, WorkflowSpec, WorkflowValidator, SOL_108_WORKFLOW_JSON, SOL_111_WORKFLOW_JSON,
};
use deck::{import_deck_str, DeckFormat, ImportOptions};
use kits::variational::{DofKind, NodeId, SolutionType};

// ============================================================================
// 1. SDOF Analytical Complex Amplitude & Phase Verification (< 1e-12)
// ============================================================================

#[test]
fn w11_sdof_harmonic_oscillator_exact_amplitude_and_phase_sol108_and_sol111() {
    // SDOF parameters: k = 4000 N/m, m = 1.0 kg => f_n = sqrt(4000)/(2π) ≈ 10.0658424 Hz.
    // Test combined structural damping g = 0.04 AND critical viscous damping ζ = 0.03!
    // For SDOF: c = 2 ζ sqrt(k m) = (2 ζ ω_n) * m => Rayleigh α = 2 ζ ω_n, β = 0.
    // Exact impedance: Z(ω) = (k - m ω^2) + i (g k + 2 ζ sqrt(k m) ω).
    let k = 4000.0_f64;
    let m = 1.0_f64;
    let g = 0.04_f64;
    let zeta = 0.03_f64;
    let f0 = 25.0_f64;
    let omega_n = (k / m).sqrt();
    let f_n = omega_n / (2.0 * PI);
    let alpha_visc = 2.0 * zeta * omega_n;

    // Excitation with RLOAD2 phase = 30 deg, delay = 0.002 s, frequency sweep including 0 Hz,
    // sub-resonance, exact resonance f_n, and super-resonance.
    let phase_deg = 30.0_f64;
    let delay_s = 0.002_f64;
    let freqs = [0.0_f64, 5.0, 0.9 * f_n, f_n, 1.1 * f_n, 25.0];
    let freq_str = freqs
        .iter()
        .map(|f| format!("{f:.12}"))
        .collect::<Vec<_>>()
        .join(", ");

    let bdf_108 = format!(
        "\
SOL 108
CEND
SPC = 1
FREQUENCY = 10
DLOAD = 50
BEGIN BULK
PARAM,G,{g}
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
SPC1, 1, 123456, 1
SPC1, 1, 23456, 2
CELAS2, 1, {k}, 1, 1, 2, 1
CONM2, 2, 2, 0, {m}
DAREA, 30, 2, 1, {f0}
TABLED1, 40
, 0.0, 1.0, 100.0, 1.0, ENDT
TABLED1, 41
, 0.0, {phase_deg}, 100.0, {phase_deg}, ENDT
RLOAD2, 20, 30, {delay_s}, 0.0, 40, 41
DLOAD, 50, 1.0, 1.0, 20
FREQ, 10, {freq_str}
ENDDATA
"
    );

    let bdf_111 = format!(
        "\
SOL 111
CEND
SPC = 1
METHOD = 1
SDAMPING = 77
FREQUENCY = 10
DLOAD = 50
BEGIN BULK
PARAM,G,{g}
EIGRL, 1, , , 1
TABDMP1, 77, CRIT
, 0.0, {zeta}, 100.0, {zeta}, ENDT
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
SPC1, 1, 123456, 1
SPC1, 1, 23456, 2
CELAS2, 1, {k}, 1, 1, 2, 1
CONM2, 2, 2, 0, {m}
DAREA, 30, 2, 1, {f0}
TABLED1, 40
, 0.0, 1.0, 100.0, 1.0, ENDT
TABLED1, 41
, 0.0, {phase_deg}, 100.0, {phase_deg}, ENDT
RLOAD2, 20, 30, {delay_s}, 0.0, 40, 41
DLOAD, 50, 1.0, 1.0, 20
FREQ, 10, {freq_str}
ENDDATA
"
    );

    let (case_108, _) =
        import_deck_str(DeckFormat::NastranBdf, &bdf_108, &ImportOptions::default())
            .expect("import SDOF SOL 108");
    assert_eq!(case_108.sol_type, SolutionType::DirectFreqResponse108);
    let mut sess_108 = ControlSession::new(case_108).expect("session 108");
    let cfg_108 = Sol108Config {
        rayleigh_alpha: alpha_visc,
        ..Sol108Config::default()
    };
    let res_108 = sess_108
        .solve_sol108(None, Some(&cfg_108), None)
        .expect("solve SOL 108");
    let sc_108 = res_108.first_subcase().expect("subcase 108");
    assert_eq!(sc_108.responses.len(), freqs.len());
    assert!(
        sc_108.max_backward_error < 1e-12,
        "SOL 108 backward error = {:.3e}",
        sc_108.max_backward_error
    );

    let (case_111, _) =
        import_deck_str(DeckFormat::NastranBdf, &bdf_111, &ImportOptions::default())
            .expect("import SDOF SOL 111");
    assert_eq!(case_111.sol_type, SolutionType::ModalFreqResponse111);
    let mut sess_111 = ControlSession::new(case_111).expect("session 111");
    let cfg_111 = Sol111Config {
        eigen_tol: 1e-12,
        ..Sol111Config::default()
    };
    let res_111 = sess_111
        .solve_sol111(None, Some(&cfg_111), None)
        .expect("solve SOL 111");
    let sc_111 = res_111.first_subcase().expect("subcase 111");
    assert_eq!(sc_111.num_modes_used, Some(1));
    assert_eq!(sc_111.responses.len(), freqs.len());

    let node2 = NodeId(1);
    for (idx, &f_hz) in freqs.iter().enumerate() {
        let omega = 2.0 * PI * f_hz;
        // Exact analytical complex force F(ω) = F0 * exp(i * (phase_rad - ω * delay))
        let f_angle = phase_deg.to_radians() - omega * delay_s;
        let f_re = f0 * f_angle.cos();
        let f_im = f0 * f_angle.sin();

        // Exact analytical impedance Z(ω) = (k - m ω^2) + i (g k + 2 ζ sqrt(k m) ω)
        let z_re = k - m * omega * omega;
        let z_im = g * k + 2.0 * zeta * (k * m).sqrt() * omega;
        let z_mag_sq = z_re * z_re + z_im * z_im;

        let u_re_exact = (f_re * z_re + f_im * z_im) / z_mag_sq;
        let u_im_exact = (f_im * z_re - f_re * z_im) / z_mag_sq;
        let u_amp_exact = f0 / z_mag_sq.sqrt();
        let u_phase_exact = u_im_exact.atan2(u_re_exact);

        for (label, sc) in [("SOL 108", sc_108), ("SOL 111", sc_111)] {
            let pt = &sc.responses[idx];
            let (ur, ui) = pt
                .dof_complex(&sc.dof_layout, node2, DofKind::Tx)
                .expect("node 2 Tx");
            let amp = ur.hypot(ui);
            let phase = ui.atan2(ur);

            let rel_amp_err = (amp - u_amp_exact).abs() / u_amp_exact;
            let mut phase_err = (phase - u_phase_exact).abs();
            if phase_err > PI {
                phase_err = (2.0 * PI - phase_err).abs();
            }
            assert!(
                rel_amp_err < 1e-12,
                "{label} @ f={f_hz:.4} Hz: amp={amp:.15e}, exact={u_amp_exact:.15e}, rel_err={rel_amp_err:.3e}"
            );
            assert!(
                phase_err < 1e-12,
                "{label} @ f={f_hz:.4} Hz: phase={phase:.15e}, exact={u_phase_exact:.15e}, err={phase_err:.3e}"
            );
        }
    }

    // Verify TABDMP1 TYPE=Q matches CRIT with Q = 1 / (2 ζ) to < 1e-12!
    let q_val = 1.0 / (2.0 * zeta);
    let bdf_111_q = bdf_111
        .replace("TABDMP1, 77, CRIT", "TABDMP1, 77, Q")
        .replace(&format!(", 0.0, {zeta}, 100.0, {zeta}, ENDT"), &format!(", 0.0, {q_val:.15}, 100.0, {q_val:.15}, ENDT"));
    let (case_q, _) =
        import_deck_str(DeckFormat::NastranBdf, &bdf_111_q, &ImportOptions::default())
            .expect("import SOL 111 TABDMP1 Q");
    let mut sess_q = ControlSession::new(case_q).expect("session Q");
    let res_q = sess_q.solve_sol111(None, Some(&cfg_111), None).expect("solve Q");
    let sc_q = res_q.first_subcase().unwrap();
    for idx in 0..freqs.len() {
        let (r1, i1) = sc_111.responses[idx]
            .dof_complex(&sc_111.dof_layout, node2, DofKind::Tx)
            .unwrap();
        let (r2, i2) = sc_q.responses[idx]
            .dof_complex(&sc_q.dof_layout, node2, DofKind::Tx)
            .unwrap();
        assert!((r1 - r2).hypot(i1 - i2) / r1.hypot(i1) < 1e-12);
    }
}

// ============================================================================
// 2. Multi-DOF Chain & Cantilever Beam: SOL 108 Direct == SOL 111 Modal (< 1e-11)
// ============================================================================

#[test]
fn w11_multi_dof_chain_and_cantilever_beam_sol108_matches_sol111_to_1e11() {
    // (a) 4-DOF spring-mass chain with FREQ1 + FREQ2 + RLOAD1 (C + i D) + PARAM,G + Rayleigh damping.
    let chain_body = "\
PARAM,G,0.03
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
GRID, 3, , 2.0, 0.0, 0.0
GRID, 4, , 3.0, 0.0, 0.0
GRID, 5, , 4.0, 0.0, 0.0
SPC1, 1, 123456, 1
SPC1, 1, 23456, 2, THRU, 5
CELAS2, 1, 2000.0, 1, 1, 2, 1
CELAS2, 2, 1500.0, 2, 1, 3, 1
CELAS2, 3, 1200.0, 3, 1, 4, 1
CELAS2, 4, 1000.0, 4, 1, 5, 1
CONM2, 10, 2, 0, 1.2
CONM2, 11, 3, 0, 0.8
CONM2, 12, 4, 0, 1.5
CONM2, 13, 5, 0, 0.9
DAREA, 30, 5, 1, 10.0
DAREA, 30, 3, 1, -4.0
TABLED1, 40
, 0.0, 1.0, 50.0, 2.0, ENDT
TABLED1, 41
, 0.0, 0.25, 50.0, -0.5, ENDT
RLOAD1, 20, 30, , 15.0, 40, 41
FREQ1, 10, 1.0, 2.0, 10
FREQ2, 10, 1.0, 25.0, 8
";
    let bdf_chain_108 = format!(
        "SOL 108\nCEND\nSPC = 1\nFREQUENCY = 10\nDLOAD = 20\nBEGIN BULK\n{chain_body}ENDDATA\n"
    );
    let bdf_chain_111 = format!(
        "SOL 111\nCEND\nSPC = 1\nMETHOD = 1\nFREQUENCY = 10\nDLOAD = 20\nBEGIN BULK\nEIGRL, 1, , , 4\n{chain_body}ENDDATA\n"
    );

    let (c108, _) = import_deck_str(DeckFormat::NastranBdf, &bdf_chain_108, &ImportOptions::default())
        .expect("import chain 108");
    let (c111, _) = import_deck_str(DeckFormat::NastranBdf, &bdf_chain_111, &ImportOptions::default())
        .expect("import chain 111");

    let mut s108 = ControlSession::new(c108).unwrap();
    let mut s111 = ControlSession::new(c111).unwrap();

    let r108 = s108
        .solve_sol108(
            None,
            Some(&Sol108Config {
                rayleigh_alpha: 0.4,
                rayleigh_beta: 1e-4,
                ..Sol108Config::default()
            }),
            None,
        )
        .expect("solve chain 108");
    let r111 = s111
        .solve_sol111(
            None,
            Some(&Sol111Config {
                num_modes: Some(4),
                eigen_tol: 1e-12,
                rayleigh_alpha: 0.4,
                rayleigh_beta: 1e-4,
                ..Sol111Config::default()
            }),
            None,
        )
        .expect("solve chain 111");

    let sc108 = r108.first_subcase().unwrap();
    let sc111 = r111.first_subcase().unwrap();
    assert_eq!(sc108.responses.len(), sc111.responses.len());
    assert_eq!(sc111.num_modes_used, Some(4));
    assert!(sc108.max_backward_error < 1e-12);

    for k in 0..sc108.responses.len() {
        let p108 = &sc108.responses[k];
        let p111 = &sc111.responses[k];
        assert!((p108.frequency_hz - p111.frequency_hz).abs() < 1e-14);
        let mut max_diff = 0.0_f64;
        let mut max_ref = 0.0_f64;
        for i in 0..p108.u_re_full.len() {
            let dr = p108.u_re_full[i] - p111.u_re_full[i];
            let di = p108.u_im_full[i] - p111.u_im_full[i];
            max_diff = max_diff.max(dr.hypot(di));
            max_ref = max_ref.max(p108.u_re_full[i].hypot(p108.u_im_full[i]));
        }
        let rel = max_diff / max_ref.max(1e-15);
        assert!(
            rel < 1e-11,
            "4-DOF chain mismatch @ f={:.4} Hz: rel={rel:.3e}",
            p108.frequency_hz
        );
    }

    // (b) 3-element cantilever CBAR beam (18 free DOFs, all 18 modes retained in SOL 111),
    // excited by tip FORCE via RLOAD1 with structural damping PARAM,G = 0.02 across resonance!
    let n_elem = 3usize;
    let l = 1.5_f64;
    let dx = l / (n_elem as f64);
    let mut beam_bulk = vec![
        "PARAM,COUPMASS,1".to_string(),
        "PARAM,G,0.02".to_string(),
        "MAT1, 1, 2.1E11, , 0.3, 7850.0".to_string(),
        "PBAR, 1, 1, 2.5E-3, 5.20833333E-7, 5.20833333E-7, 8.0E-7".to_string(),
        "SPC1, 1, 123456, 1".to_string(),
        format!("FORCE, 100, {}, 0, 100.0, 0.0, 1.0, 0.0", n_elem + 1),
        "TABLED1, 50".to_string(),
        ", 0.0, 1.0, 5000.0, 1.0, ENDT".to_string(),
        "RLOAD1, 200, 100, , , 50".to_string(),
        "FREQ, 10, 5.0, 18.0, 22.0, 60.0, 150.0".to_string(),
    ];
    for idx in 0..=n_elem {
        let gid = idx + 1;
        beam_bulk.push(format!("GRID, {gid}, , {:.8}, 0.0, 0.0", (idx as f64) * dx));
        if idx > 0 {
            beam_bulk.push(format!("CBAR, {idx}, 1, {idx}, {gid}, 0.0, 1.0, 0.0"));
        }
    }
    let beam_str = beam_bulk.join("\n");
    let bdf_beam_108 = format!(
        "SOL 108\nCEND\nSPC = 1\nFREQUENCY = 10\nDLOAD = 200\nBEGIN BULK\n{beam_str}\nENDDATA\n"
    );
    let bdf_beam_111 = format!(
        "SOL 111\nCEND\nSPC = 1\nMETHOD = 1\nFREQUENCY = 10\nDLOAD = 200\nBEGIN BULK\nEIGRL, 1, , , 18\n{beam_str}\nENDDATA\n"
    );

    let (bc108, _) =
        import_deck_str(DeckFormat::NastranBdf, &bdf_beam_108, &ImportOptions::default())
            .expect("import beam 108");
    let (bc111, _) =
        import_deck_str(DeckFormat::NastranBdf, &bdf_beam_111, &ImportOptions::default())
            .expect("import beam 111");

    let mut bs108 = ControlSession::new(bc108).unwrap();
    let mut bs111 = ControlSession::new(bc111).unwrap();
    let br108 = bs108.solve_sol108(None, None, None).expect("solve beam 108");
    let br111 = bs111
        .solve_sol111(
            None,
            Some(&Sol111Config {
                num_modes: Some(18),
                eigen_tol: 1e-9,
                ..Sol111Config::default()
            }),
            None,
        )
        .expect("solve beam 111");

    let bsc108 = br108.first_subcase().unwrap();
    let bsc111 = br111.first_subcase().unwrap();
    assert_eq!(bsc111.num_modes_used, Some(18));
    assert!(bsc108.max_backward_error < 1e-12);

    for k in 0..bsc108.responses.len() {
        let p108 = &bsc108.responses[k];
        let p111 = &bsc111.responses[k];
        let mut max_diff = 0.0_f64;
        let mut max_ref = 0.0_f64;
        for i in 0..p108.u_re_full.len() {
            let dr = p108.u_re_full[i] - p111.u_re_full[i];
            let di = p108.u_im_full[i] - p111.u_im_full[i];
            max_diff = max_diff.max(dr.hypot(di));
            max_ref = max_ref.max(p108.u_re_full[i].hypot(p108.u_im_full[i]));
        }
        let rel = max_diff / max_ref.max(1e-15);
        assert!(
            rel < 1e-11,
            "Cantilever CBAR beam mismatch @ f={:.4} Hz: rel={rel:.3e}",
            p108.frequency_hz
        );
    }
}

// ============================================================================
// 3. Embedded Workflows Execute via PortableExecutor & `rustulation run` CLI
// ============================================================================

#[test]
fn w11_embedded_sol108_and_sol111_workflows_validate_execute_and_run_cli() {
    let validator = WorkflowValidator::new();
    let executor = PortableExecutor::new();

    for (name, raw, sol) in [
        ("sol_108", SOL_108_WORKFLOW_JSON, SolutionType::DirectFreqResponse108),
        ("sol_111", SOL_111_WORKFLOW_JSON, SolutionType::ModalFreqResponse111),
    ] {
        let parsed = WorkflowSpec::from_json(raw).expect("parse embedded freq workflow JSON");
        assert_eq!(parsed.name, name);
        assert_eq!(parsed.tier, ExecutionTier::Portable);
        let rep = validator
            .validate_for_tier(&parsed, ExecutionTier::Portable)
            .unwrap_or_else(|e| panic!("embedded {name} failed Portable validation: {e}"));
        assert!(rep.portable_ready);
        assert_eq!(parsed, builtin_sol_workflow(sol));
    }

    let pid = std::process::id();
    let bdf_108_path: PathBuf = std::env::temp_dir().join(format!("rustulation_w11_cli_108_{pid}.bdf"));
    let bdf_111_path: PathBuf = std::env::temp_dir().join(format!("rustulation_w11_cli_111_{pid}.bdf"));

    let common = "\
CEND
SPC = 1
FREQUENCY = 10
DLOAD = 20
BEGIN BULK
PARAM,G,0.05
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
SPC1, 1, 123456, 1
SPC1, 1, 23456, 2
CELAS2, 1, 1000.0, 1, 1, 2, 1
CONM2, 2, 2, 0, 1.0
DAREA, 30, 2, 1, 5.0
RLOAD2, 20, 30, , , 1.0
FREQ1, 10, 1.0, 2.0, 4
";
    let bdf_108 = format!("SOL 108\n{common}ENDDATA\n");
    let bdf_111 = format!(
        "SOL 111\nCEND\nSPC = 1\nMETHOD = 1\nFREQUENCY = 10\nDLOAD = 20\nBEGIN BULK\nEIGRL, 1, , , 1\nPARAM,G,0.05\nGRID, 1, , 0.0, 0.0, 0.0\nGRID, 2, , 1.0, 0.0, 0.0\nSPC1, 1, 123456, 1\nSPC1, 1, 23456, 2\nCELAS2, 1, 1000.0, 1, 1, 2, 1\nCONM2, 2, 2, 0, 1.0\nDAREA, 30, 2, 1, 5.0\nRLOAD2, 20, 30, , , 1.0\nFREQ1, 10, 1.0, 2.0, 4\nENDDATA\n"
    );
    std::fs::write(&bdf_108_path, &bdf_108).unwrap();
    std::fs::write(&bdf_111_path, &bdf_111).unwrap();

    // Execute directly via PortableExecutor
    let (c108, _) = import_deck_str(DeckFormat::NastranBdf, &bdf_108, &ImportOptions::default()).unwrap();
    let mut s108 = ControlSession::new(c108).unwrap();
    let rep108 = executor
        .execute_on_session(&mut s108, &builtin_sol_workflow(SolutionType::DirectFreqResponse108), None, None)
        .expect("PortableExecutor sol_108");
    let peak108 = rep108.last_sol108.unwrap().first_subcase().unwrap().peak_displacement_mag;

    let (c111, _) = import_deck_str(DeckFormat::NastranBdf, &bdf_111, &ImportOptions::default()).unwrap();
    let mut s111 = ControlSession::new(c111).unwrap();
    let rep111 = executor
        .execute_on_session(&mut s111, &builtin_sol_workflow(SolutionType::ModalFreqResponse111), None, None)
        .expect("PortableExecutor sol_111");
    let peak111 = rep111.last_sol111.unwrap().first_subcase().unwrap().peak_displacement_mag;
    assert!((peak108 - peak111).abs() / peak108 < 1e-12);

    // Execute via `rustulation run <bdf> --json` CLI binary!
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    for (bdf_path, expected_sol) in [(&bdf_108_path, "SOL 108"), (&bdf_111_path, "SOL 111")] {
        let out = Command::new("cargo")
            .args([
                "run",
                "--quiet",
                "--bin",
                "rustulation",
                "--",
                "run",
                bdf_path.to_str().unwrap(),
                "--json",
                "--threads",
                "1",
            ])
            .current_dir(&repo_root)
            .output()
            .expect("spawn rustulation run");
        assert!(
            out.status.success(),
            "rustulation run {expected_sol} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed: serde_json::Value =
            serde_json::from_slice(&out.stdout).expect("parse CLI JSON output");
        assert_eq!(parsed["sol_type"].as_str(), Some(expected_sol));
        let scs = parsed["subcases"].as_array().expect("subcases array");
        assert_eq!(scs.len(), 1);
        assert_eq!(scs[0]["num_frequencies"].as_u64(), Some(5));
        let cli_peak = scs[0]["peak_displacement_mag"].as_f64().unwrap();
        assert!((cli_peak - peak108).abs() / peak108 < 1e-12);
    }
    let _ = std::fs::remove_file(&bdf_108_path);
    let _ = std::fs::remove_file(&bdf_111_path);
}

// ============================================================================
// 4. Quick SOL 103 Unused-LOAD Fix Verification
// ============================================================================

#[test]
fn w11_sol103_ignores_undefined_load_with_warning_while_sol101_rejects() {
    let body = "\
CEND
SPC = 1
LOAD = 999
METHOD = 1
BEGIN BULK
EIGRL, 1, , , 1
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
SPC1, 1, 123456, 1
SPC1, 1, 23456, 2
CELAS2, 1, 1000.0, 1, 1, 2, 1
CONM2, 2, 2, 0, 1.0
ENDDATA
";

    let bdf_103 = format!("SOL 103\n{body}");
    let (case_103, report_103) =
        import_deck_str(DeckFormat::NastranBdf, &bdf_103, &ImportOptions::default())
            .expect("SOL 103 must ignore undefined unused LOAD=999 with a warning");
    assert_eq!(case_103.sol_type, SolutionType::NormalModes103);
    let has_warn = report_103.items.iter().any(|it| {
        it.card_name == "LOAD="
            && it.fidelity.is_ignored_non_physical()
            && it.message.contains("unused in SOL 103")
    });
    assert!(has_warn, "expected diagnostic warning for unused LOAD=999 in SOL 103");
    let mut sess = ControlSession::new(case_103).unwrap();
    let res = sess.solve_sol103(None, None, None).expect("solve SOL 103");
    assert_eq!(res.first_subcase().unwrap().modes.len(), 1);

    let bdf_101 = format!("SOL 101\n{body}");
    let err_101 = import_deck_str(DeckFormat::NastranBdf, &bdf_101, &ImportOptions::default())
        .expect_err("SOL 101 must still reject undefined LOAD=999");
    assert!(
        err_101.to_string().contains("undefined LOAD set 999"),
        "unexpected error: {err_101}"
    );
}
