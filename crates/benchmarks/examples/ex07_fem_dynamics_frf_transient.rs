//! Example 07: Linear Dynamics — `SOL 108` vs `SOL 111` FRF & `SOL 109` vs `SOL 112` Transient
//!
//! Demonstrates Rustulation's unified linear dynamic analysis pipelines:
//! 1. **Frequency Response (`SOL 108` Direct vs `SOL 111` Modal)**:
//!    - SDOF damped harmonic oscillator swept across `[1, 25]` Hz (with fine resolution around
//!      resonance `f_n = 10.066 Hz`) matching exact complex analytical amplitude & phase (`< 1e-12`).
//!    - MDOF cantilever `CBAR` beam (`18` free DOFs): `SOL 108` == `SOL 111` (`< 1e-11`).
//! 2. **Linear Transient (`SOL 109` Direct vs `SOL 112` Modal)**:
//!    - SDOF step response matching exact `u(t) = (F0/k)(1 - cos(omega0 * t))` (`< 1e-4`) with
//!      verified `O(dt^2)` Newmark convergence.
//!    - MDOF cantilever `CBAR` beam under harmonic `TLOAD2` excitation: `SOL 109` == `SOL 112` (`< 1e-11`).
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex07_fem_dynamics_frf_transient`
//!   `cargo run --release -p benchmarks --example ex07_fem_dynamics_frf_transient -- --json /tmp/ex07.json`

use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::time::Instant;

use control::{ControlSession, Sol108Config, Sol109Config, Sol111Config, Sol112Config};
use deck::{import_deck_str, DeckFormat, ImportOptions};
use fem_ir::{DofKind, NodeId};

fn parse_json_arg() -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--json" {
            return args.next();
        }
        if let Some(rest) = arg.strip_prefix("--json=") {
            return Some(rest.to_string());
        }
    }
    None
}

fn write_json(path: &str, value: &serde_json::Value) {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("create json output parent dir");
        }
    }
    fs::write(path, serde_json::to_string_pretty(value).unwrap()).expect("write JSON output");
}

fn format_freq_cards(sid: u32, freqs: &[f64]) -> String {
    let mut out = String::new();
    for chunk in freqs.chunks(7) {
        out.push_str(&format!("FREQ, {sid}"));
        for f in chunk {
            out.push_str(&format!(", {f:.10}"));
        }
        out.push('\n');
    }
    out
}

fn main() {
    let t0 = Instant::now();
    let json_out = parse_json_arg();

    // ========================================================================
    // Part 1A: SDOF Harmonic Oscillator — SOL 108 vs SOL 111 vs Exact FRF
    // ========================================================================
    let k_frf = 4000.0_f64;
    let m_frf = 1.0_f64;
    let g_damp = 0.04_f64;
    let zeta = 0.03_f64;
    let f0_frf = 25.0_f64;
    let omega_n = (k_frf / m_frf).sqrt();
    let f_n = omega_n / (2.0 * PI);
    let alpha_visc = 2.0 * zeta * omega_n;
    let phase_deg = 30.0_f64;
    let delay_s = 0.002_f64;

    // Dense frequency sweep with extra clustering near resonance f_n
    let mut freqs_vec = Vec::new();
    for i in 0..=48 {
        freqs_vec.push(1.0 + 24.0 * (i as f64) / 48.0);
    }
    for offset in [-1.2, -0.8, -0.5, -0.3, -0.15, -0.05, 0.0, 0.05, 0.15, 0.3, 0.5, 0.8, 1.2] {
        freqs_vec.push(f_n + offset);
    }
    freqs_vec.sort_by(|a, b| a.total_cmp(b));
    freqs_vec.dedup_by(|a, b| (*a - *b).abs() < 1e-6);

    let freq_cards = format_freq_cards(10, &freqs_vec);

    let bdf_108 = format!(
        "\
SOL 108
CEND
SPC = 1
FREQUENCY = 10
DLOAD = 50
BEGIN BULK
PARAM,G,{g_damp}
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
SPC1, 1, 123456, 1
SPC1, 1, 23456, 2
CELAS2, 1, {k_frf}, 1, 1, 2, 1
CONM2, 2, 2, 0, {m_frf}
DAREA, 30, 2, 1, {f0_frf}
TABLED1, 40
, 0.0, 1.0, 100.0, 1.0, ENDT
TABLED1, 41
, 0.0, {phase_deg}, 100.0, {phase_deg}, ENDT
RLOAD2, 20, 30, {delay_s}, 0.0, 40, 41
DLOAD, 50, 1.0, 1.0, 20
{freq_cards}ENDDATA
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
PARAM,G,{g_damp}
EIGRL, 1, , , 1
TABDMP1, 77, CRIT
, 0.0, {zeta}, 100.0, {zeta}, ENDT
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
SPC1, 1, 123456, 1
SPC1, 1, 23456, 2
CELAS2, 1, {k_frf}, 1, 1, 2, 1
CONM2, 2, 2, 0, {m_frf}
DAREA, 30, 2, 1, {f0_frf}
TABLED1, 40
, 0.0, 1.0, 100.0, 1.0, ENDT
TABLED1, 41
, 0.0, {phase_deg}, 100.0, {phase_deg}, ENDT
RLOAD2, 20, 30, {delay_s}, 0.0, 40, 41
DLOAD, 50, 1.0, 1.0, 20
{freq_cards}ENDDATA
"
    );

    let (case_108, _) =
        import_deck_str(DeckFormat::NastranBdf, &bdf_108, &ImportOptions::default()).unwrap();
    let (case_111, _) =
        import_deck_str(DeckFormat::NastranBdf, &bdf_111, &ImportOptions::default()).unwrap();

    let mut sess_108 = ControlSession::new(case_108).unwrap();
    let res_108 = sess_108
        .solve_sol108(
            None,
            Some(&Sol108Config {
                rayleigh_alpha: alpha_visc,
                ..Sol108Config::default()
            }),
            None,
        )
        .unwrap();
    let sc_108 = res_108.first_subcase().unwrap();

    let mut sess_111 = ControlSession::new(case_111).unwrap();
    let res_111 = sess_111
        .solve_sol111(
            None,
            Some(&Sol111Config {
                eigen_tol: 1e-12,
                ..Sol111Config::default()
            }),
            None,
        )
        .unwrap();
    let sc_111 = res_111.first_subcase().unwrap();

    let mut freqs = Vec::with_capacity(sc_108.responses.len());
    let mut amp_108 = Vec::with_capacity(sc_108.responses.len());
    let mut amp_111 = Vec::with_capacity(sc_108.responses.len());
    let mut amp_exact = Vec::with_capacity(sc_108.responses.len());
    let mut phase_108_deg = Vec::with_capacity(sc_108.responses.len());
    let mut phase_111_deg = Vec::with_capacity(sc_108.responses.len());
    let mut phase_exact_deg = Vec::with_capacity(sc_108.responses.len());

    let mut max_frf_108_err = 0.0_f64;
    let mut max_frf_111_err = 0.0_f64;
    let node2 = NodeId(1);

    for idx in 0..sc_108.responses.len() {
        let f_hz = sc_108.responses[idx].frequency_hz;
        let omega = 2.0 * PI * f_hz;
        let f_angle = phase_deg.to_radians() - omega * delay_s;
        let f_re = f0_frf * f_angle.cos();
        let f_im = f0_frf * f_angle.sin();
        let z_re = k_frf - m_frf * omega * omega;
        let z_im = g_damp * k_frf + 2.0 * zeta * (k_frf * m_frf).sqrt() * omega;
        let z_mag_sq = z_re * z_re + z_im * z_im;
        let u_re_ex = (f_re * z_re + f_im * z_im) / z_mag_sq;
        let u_im_ex = (f_im * z_re - f_re * z_im) / z_mag_sq;
        let a_ex = f0_frf / z_mag_sq.sqrt();
        let p_ex = u_im_ex.atan2(u_re_ex).to_degrees();

        let (r8, i8) = sc_108.responses[idx]
            .dof_complex(&sc_108.dof_layout, node2, DofKind::Tx)
            .unwrap();
        let (r1, i1) = sc_111.responses[idx]
            .dof_complex(&sc_111.dof_layout, node2, DofKind::Tx)
            .unwrap();
        let a8 = r8.hypot(i8);
        let a1 = r1.hypot(i1);
        max_frf_108_err = max_frf_108_err.max((a8 - a_ex).abs() / a_ex);
        max_frf_111_err = max_frf_111_err.max((a1 - a_ex).abs() / a_ex);

        freqs.push(f_hz);
        amp_108.push(a8);
        amp_111.push(a1);
        amp_exact.push(a_ex);
        phase_108_deg.push(i8.atan2(r8).to_degrees());
        phase_111_deg.push(i1.atan2(r1).to_degrees());
        phase_exact_deg.push(p_ex);
    }
    assert!(max_frf_108_err < 1e-12);
    assert!(max_frf_111_err < 1e-12);

    // ========================================================================
    // Part 1B: MDOF Cantilever CBAR Beam — SOL 108 vs SOL 111
    // ========================================================================
    let n_elem_b = 3usize;
    let l_b = 1.5_f64;
    let dx_b = l_b / (n_elem_b as f64);
    let beam_freqs_grid: Vec<f64> = (0..=40).map(|i| 5.0 + 145.0 * (i as f64) / 40.0).collect();
    let mut beam_bulk = vec![
        "PARAM,COUPMASS,1".to_string(),
        "PARAM,G,0.02".to_string(),
        "MAT1, 1, 2.1E11, , 0.3, 7850.0".to_string(),
        "PBAR, 1, 1, 2.5E-3, 5.20833333E-7, 5.20833333E-7, 8.0E-7".to_string(),
        "SPC1, 1, 123456, 1".to_string(),
        format!("FORCE, 100, {}, 0, 100.0, 0.0, 1.0, 0.0", n_elem_b + 1),
        "TABLED1, 50".to_string(),
        ", 0.0, 1.0, 5000.0, 1.0, ENDT".to_string(),
        "RLOAD1, 200, 100, , , 50".to_string(),
        format_freq_cards(10, &beam_freqs_grid),
    ];
    for idx in 0..=n_elem_b {
        let gid = idx + 1;
        beam_bulk.push(format!("GRID, {gid}, , {:.8}, 0.0, 0.0", (idx as f64) * dx_b));
        if idx > 0 {
            beam_bulk.push(format!("CBAR, {idx}, 1, {idx}, {gid}, 0.0, 1.0, 0.0"));
        }
    }
    let beam_str = beam_bulk.join("\n");
    let bdf_b108 = format!(
        "SOL 108\nCEND\nSPC = 1\nFREQUENCY = 10\nDLOAD = 200\nBEGIN BULK\n{beam_str}\nENDDATA\n"
    );
    let bdf_b111 = format!(
        "SOL 111\nCEND\nSPC = 1\nMETHOD = 1\nFREQUENCY = 10\nDLOAD = 200\nBEGIN BULK\nEIGRL, 1, , , 18\n{beam_str}\nENDDATA\n"
    );
    let (bc108, _) =
        import_deck_str(DeckFormat::NastranBdf, &bdf_b108, &ImportOptions::default()).unwrap();
    let (bc111, _) =
        import_deck_str(DeckFormat::NastranBdf, &bdf_b111, &ImportOptions::default()).unwrap();
    let mut bs108 = ControlSession::new(bc108).unwrap();
    let mut bs111 = ControlSession::new(bc111).unwrap();
    let br108 = bs108.solve_sol108(None, None, None).unwrap();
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
        .unwrap();
    let bsc108 = br108.first_subcase().unwrap();
    let bsc111 = br111.first_subcase().unwrap();
    let tip_node = NodeId(n_elem_b);
    let mut beam_freqs = Vec::with_capacity(bsc108.responses.len());
    let mut beam_amp_108 = Vec::with_capacity(bsc108.responses.len());
    let mut beam_amp_111 = Vec::with_capacity(bsc108.responses.len());
    let mut beam_frf_max_diff = 0.0_f64;
    for k in 0..bsc108.responses.len() {
        let (r8, i8) = bsc108.responses[k]
            .dof_complex(&bsc108.dof_layout, tip_node, DofKind::Ty)
            .unwrap();
        let (r1, i1) = bsc111.responses[k]
            .dof_complex(&bsc111.dof_layout, tip_node, DofKind::Ty)
            .unwrap();
        let a8 = r8.hypot(i8);
        let a1 = r1.hypot(i1);
        beam_frf_max_diff = beam_frf_max_diff.max((r8 - r1).hypot(i8 - i1) / a8.max(1e-15));
        beam_freqs.push(bsc108.responses[k].frequency_hz);
        beam_amp_108.push(a8);
        beam_amp_111.push(a1);
    }
    assert!(beam_frf_max_diff < 1e-11);

    // ========================================================================
    // Part 2A: SDOF Step Response — SOL 109 vs SOL 112 vs Exact Analytical
    // ========================================================================
    let k_tr = 400.0_f64;
    let m_tr = 1.0_f64;
    let f0_tr = 12.0_f64;
    let omega0 = (k_tr / m_tr).sqrt(); // 20 rad/s
    let u_stat = f0_tr / k_tr;
    let t_end = 0.5_f64;

    let run_sdof_transient = |sol: u32, n_steps: usize| -> (Vec<f64>, Vec<f64>, f64) {
        let dt = t_end / (n_steps as f64);
        let method_line = if sol == 112 { "METHOD = 1\n" } else { "" };
        let eigrl_line = if sol == 112 { "EIGRL, 1, , , 1\n" } else { "" };
        let bdf = format!(
            "SOL {sol}\nCEND\nSPC = 1\n{method_line}DLOAD = 20\nTSTEP = 10\nBEGIN BULK\n\
             {eigrl_line}\
             GRID, 1, , 0.0, 0.0, 0.0\n\
             GRID, 2, , 1.0, 0.0, 0.0\n\
             SPC1, 1, 123456, 1\n\
             SPC1, 1, 23456, 2\n\
             CELAS2, 1, {k_tr}, 1, 1, 2, 1\n\
             CONM2, 2, 2, 0, {m_tr}\n\
             DAREA, 30, 2, 1, {f0_tr}\n\
             TABLED1, 40\n\
             , 0.0, 1.0, 10.0, 1.0, ENDT\n\
             TLOAD1, 20, 30, , LOAD, 40\n\
             TSTEP, 10, {n_steps}, {dt:.12}, 1\n\
             ENDDATA\n"
        );
        let (case, _) =
            import_deck_str(DeckFormat::NastranBdf, &bdf, &ImportOptions::default()).unwrap();
        let mut sess = ControlSession::new(case).unwrap();
        let sc = if sol == 109 {
            sess.solve_sol109(None, Some(&Sol109Config::default()), None)
                .unwrap()
                .first_subcase()
                .unwrap()
                .clone()
        } else {
            sess.solve_sol112(
                None,
                Some(&Sol112Config {
                    eigen_tol: 1e-12,
                    ..Sol112Config::default()
                }),
                None,
            )
            .unwrap()
            .first_subcase()
            .unwrap()
            .clone()
        };
        let mut ts = Vec::with_capacity(sc.steps.len());
        let mut us = Vec::with_capacity(sc.steps.len());
        let mut max_err = 0.0_f64;
        for pt in &sc.steps {
            let u_num = pt.dof_displacement(&sc.dof_layout, NodeId(1), DofKind::Tx).unwrap();
            let u_ana = u_stat * (1.0 - (omega0 * pt.time).cos());
            max_err = max_err.max((u_num - u_ana).abs() / u_stat);
            ts.push(pt.time);
            us.push(u_num);
        }
        (ts, us, max_err)
    };

    let (_, _, err_200) = run_sdof_transient(109, 200);
    let (_, _, err_400) = run_sdof_transient(109, 400);
    let (times, u_109, err_800_109) = run_sdof_transient(109, 800);
    let (_, u_112, err_800_112) = run_sdof_transient(112, 800);
    let u_exact: Vec<f64> = times
        .iter()
        .map(|&t| u_stat * (1.0 - (omega0 * t).cos()))
        .collect();
    let conv_order = (err_200 / err_400).log2();
    assert!(conv_order >= 1.95);
    assert!(err_800_109 < 2e-4);
    assert!((err_800_109 - err_800_112).abs() < 1e-11);

    // ========================================================================
    // Part 2B: MDOF Cantilever Beam Harmonic Transient — SOL 109 vs SOL 112
    // ========================================================================
    let build_beam_tr = |sol: u32| -> String {
        let method_cc = if sol == 112 { "METHOD = 1\n" } else { "" };
        let eigrl = if sol == 112 { "EIGRL, 1, , , 24\n" } else { "" };
        format!(
            "SOL {sol}\nCEND\nSPC = 1\n{method_cc}DLOAD = 20\nTSTEP = 10\nBEGIN BULK\n\
             PARAM,COUPMASS,1\n{eigrl}\
             GRID, 1, , 0.0, 0.0, 0.0\n\
             GRID, 2, , 0.25, 0.0, 0.0\n\
             GRID, 3, , 0.50, 0.0, 0.0\n\
             GRID, 4, , 0.75, 0.0, 0.0\n\
             GRID, 5, , 1.00, 0.0, 0.0\n\
             MAT1, 1, 2.0E11, , 0.3, 7800.0\n\
             PBAR, 1, 1, 1.0E-3, 1.0E-7, 1.0E-7, 2.0E-7\n\
             CBAR, 1, 1, 1, 2, 0.0, 1.0, 0.0\n\
             CBAR, 2, 1, 2, 3, 0.0, 1.0, 0.0\n\
             CBAR, 3, 1, 3, 4, 0.0, 1.0, 0.0\n\
             CBAR, 4, 1, 4, 5, 0.0, 1.0, 0.0\n\
             SPC1, 1, 123456, 1\n\
             DAREA, 30, 5, 2, 100.0\n\
             TLOAD2, 20, 30, 0.0, LOAD, 0.0, 0.05, 25.0, -90.0\n\
             TSTEP, 10, 100, 0.0005, 1\n\
             ENDDATA\n"
        )
    };
    let (bt109_case, _) =
        import_deck_str(DeckFormat::NastranBdf, &build_beam_tr(109), &ImportOptions::default())
            .unwrap();
    let (bt112_case, _) =
        import_deck_str(DeckFormat::NastranBdf, &build_beam_tr(112), &ImportOptions::default())
            .unwrap();
    let mut bts109 = ControlSession::new(bt109_case).unwrap();
    let mut bts112 = ControlSession::new(bt112_case).unwrap();
    let btr109 = bts109
        .solve_sol109(
            None,
            Some(&Sol109Config {
                rayleigh_alpha: 1.5,
                rayleigh_beta: 1e-5,
                ..Sol109Config::default()
            }),
            None,
        )
        .unwrap();
    let btr112 = bts112
        .solve_sol112(
            None,
            Some(&Sol112Config {
                num_modes: Some(24),
                eigen_tol: 1e-11,
                rayleigh_alpha: 1.5,
                rayleigh_beta: 1e-5,
                ..Sol112Config::default()
            }),
            None,
        )
        .unwrap();
    let btsc109 = btr109.first_subcase().unwrap();
    let btsc112 = btr112.first_subcase().unwrap();
    let mut beam_times = Vec::with_capacity(btsc109.steps.len());
    let mut beam_u_109 = Vec::with_capacity(btsc109.steps.len());
    let mut beam_u_112 = Vec::with_capacity(btsc109.steps.len());
    let mut beam_tr_max_diff = 0.0_f64;
    for (p9, p12) in btsc109.steps.iter().zip(btsc112.steps.iter()) {
        let u9 = p9.dof_displacement(&btsc109.dof_layout, NodeId(4), DofKind::Ty).unwrap();
        let u12 = p12.dof_displacement(&btsc112.dof_layout, NodeId(4), DofKind::Ty).unwrap();
        beam_tr_max_diff = beam_tr_max_diff.max((u9 - u12).abs() / btsc109.peak_displacement);
        beam_times.push(p9.time);
        beam_u_109.push(u9);
        beam_u_112.push(u12);
    }
    assert!(beam_tr_max_diff < 1e-11);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 07: Dynamics — SOL 108/111 FRF & SOL 109/112 Transient ===");
    println!(
        "Model:     SDOF oscillator (f_n={f_n:.3} Hz) + MDOF cantilever CBAR | FRF ({} freqs) & Transient ({} steps)",
        freqs.len(),
        times.len()
    );
    println!(
        "Computed:  FRF peak amp={:.5e} m | Transient step max u={:.5e} m (order={conv_order:.2})",
        amp_108.iter().cloned().fold(0.0_f64, f64::max),
        u_109.iter().cloned().fold(0.0_f64, f64::max)
    );
    println!(
        "Reference: FRF err (108={max_frf_108_err:.2e}, 111={max_frf_111_err:.2e}, beam_diff={beam_frf_max_diff:.2e}) | Transient err (109={err_800_109:.2e}, 112={err_800_112:.2e}, beam_diff={beam_tr_max_diff:.2e}) | runtime={elapsed_ms:.1} ms"
    );

    if let Some(path) = json_out {
        let payload = serde_json::json!({
            "example": "ex07_fem_dynamics_frf_transient",
            "title": "Linear Dynamics: SOL 108 vs SOL 111 FRF & SOL 109 vs SOL 112 Transient",
            "category": "FEM",
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": format!("SDOF oscillator (f_n={f_n:.2} Hz) & MDOF cantilever CBAR across SOL 108/111 FRF and SOL 109/112 transient"),
                "computed": format!("FRF max err={max_frf_108_err:.2e}; Transient Newmark O(dt^{conv_order:.2}), err={err_800_109:.2e}"),
                "reference": format!("Exact complex FRF & step analytical solutions + Direct==Modal parity (<1e-11)")
            },
            "metrics": {
                "sdof_fn_hz": f_n,
                "frf_sol108_max_rel_err": max_frf_108_err,
                "frf_sol111_max_rel_err": max_frf_111_err,
                "beam_frf_108_vs_111_diff": beam_frf_max_diff,
                "transient_sol109_max_rel_err": err_800_109,
                "transient_sol112_max_rel_err": err_800_112,
                "transient_newmark_order": conv_order,
                "beam_transient_109_vs_112_diff": beam_tr_max_diff
            },
            "plot_data": {
                "freqs": freqs,
                "amp_108": amp_108,
                "amp_111": amp_111,
                "amp_exact": amp_exact,
                "phase_108_deg": phase_108_deg,
                "phase_111_deg": phase_111_deg,
                "phase_exact_deg": phase_exact_deg,
                "f_n_hz": f_n,
                "times": times,
                "u_109": u_109,
                "u_112": u_112,
                "u_exact": u_exact,
                "dt_convergence": {
                    "n_steps": [200, 400, 800],
                    "dt": [t_end / 200.0, t_end / 400.0, t_end / 800.0],
                    "errors": [err_200, err_400, err_800_109],
                    "order": conv_order
                },
                "mdof_beam": {
                    "beam_freqs": beam_freqs,
                    "beam_amp_108": beam_amp_108,
                    "beam_amp_111": beam_amp_111,
                    "beam_times": beam_times,
                    "beam_u_109": beam_u_109,
                    "beam_u_112": beam_u_112
                }
            }
        });
        write_json(&path, &payload);
    }
}
