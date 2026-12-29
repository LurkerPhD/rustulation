//! Track C2 (Dynamic `.so` C-ABI Plugin Hot-Loader) + Track B3 (`io.xdmf_binary`
//! Pure-Rust Binary Heavy-Data + XDMF 3.0 Temporal Collection Sink) end-to-end
//! integration and acceptance verification suite.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use control::{build_builtin_case, BuiltinModelSpec};
use kernel::abi::{
    ConstitutiveBatchAbiArgs, PluginAbiHeader, ABI_FLAG_DETERMINISTIC, ABI_FLAG_SYMMETRIC_TANGENT,
    ABI_FLAG_THREAD_SAFE, RUSTULATION_C_ABI_VERSION,
};
use kernel::data_plane::{FieldBuffer, LocationTag, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::PluginRegistry;
use kernel::telemetry::{ErrorCode, ErrorDomain};
use kits::continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, Stress,
};
use kits::diagnostics::{DomainErrorCode, LOC_ELEMENT_CENTER, LOC_GLOBAL, LOC_NODE};
use fem_ir::builtin::generate_hex8_grid;
use fem_ir::solver::{LinearSolver, ResultKey, ResultSink};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId, ElementBlock,
    ExternalIdMap, IndependentLoadCase, LoadSet, MaterialId, MaterialSpec, MeshIR, NodalLoad,
    NodeId, PropertyId, PropertySpec, RecoveryStack, SectionSpec, SolutionType, SystemPass,
    SystemSolution,
};
use plugin_fem::{FemAssembler, FemAssemblyConfig};
use plugin_io::{
    read_xdmf_heavy_f64, read_xdmf_heavy_i32, read_xdmf_heavy_i64, xdmf_topology_spec, XdmfConfig,
    XdmfExportReport, XdmfSink, IO_XDMF_PLUGIN_ID,
};
use plugin_materials::{DynamicCAbiConstitutive, Elastic, ELASTIC_PLUGIN_ID};
use plugin_solvers::{FaerLltConfig, FaerLltSolver, SpcEliminationPass};
use quick_xml::events::Event as XmlEvent;
use quick_xml::{Reader, XmlVersion};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rustulation_track_bc_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Compiles a C source string into a shared library `.so` via `cc -shared -fPIC`.
#[cfg(unix)]
fn compile_c_so(dir: &Path, name: &str, c_source: &str) -> PathBuf {
    let src_path = dir.join(format!("{name}.c"));
    let so_path = dir.join(format!("lib{name}.so"));
    fs::write(&src_path, c_source).expect("write C plugin source");

    let output = Command::new("cc")
        .arg("-shared")
        .arg("-fPIC")
        .arg("-O2")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg(&src_path)
        .arg("-o")
        .arg(&so_path)
        .output()
        .expect("invoke system C compiler `cc`");
    assert!(
        output.status.success(),
        "cc failed compiling {name}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    so_path
}

const VALID_ELASTIC_E: f64 = 210_000.0;
const VALID_ELASTIC_NU: f64 = 0.3;

/// Generates a real C shared-library source implementing the exact `PluginAbiHeader` and
/// `ConstitutiveBatchAbiArgs` ABI for isotropic linear elasticity across PlaneStress,
/// PlaneStrain, and Solid3D.
#[cfg(unix)]
fn valid_elastic_c_source(e: f64, nu: f64) -> String {
    let flags = ABI_FLAG_DETERMINISTIC | ABI_FLAG_THREAD_SAFE | ABI_FLAG_SYMMETRIC_TANGENT;
    let abi_ver = RUSTULATION_C_ABI_VERSION;
    let hdr_size = std::mem::size_of::<PluginAbiHeader>();
    let args_size = std::mem::size_of::<ConstitutiveBatchAbiArgs>();
    format!(
        r#"
#include <stddef.h>
#include <stdint.h>

typedef struct PluginAbiHeader {{
    uint32_t abi_version;
    uint32_t struct_size;
    const uint8_t* slot_id_ptr;
    size_t slot_id_len;
    const uint8_t* plugin_id_ptr;
    size_t plugin_id_len;
    uint32_t flags;
}} PluginAbiHeader;

typedef struct ConstitutiveBatchAbiArgs {{
    size_t num_points;
    uint32_t analysis_mode;
    double thickness;
    const double* strains_ptr;
    const double* committed_state_ptr;
    size_t state_vars;
    double* stresses_out_ptr;
    double* tangents_out_ptr;
    double* trial_state_out_ptr;
}} ConstitutiveBatchAbiArgs;

_Static_assert(sizeof(PluginAbiHeader) == {hdr_size}, "PluginAbiHeader size mismatch");
_Static_assert(sizeof(ConstitutiveBatchAbiArgs) == {args_size}, "ConstitutiveBatchAbiArgs size mismatch");

static const uint8_t SLOT_ID[] = "constitutive";
static const uint8_t PLUGIN_ID[] = "mat.dyn_so_elastic_v1";

static const PluginAbiHeader HEADER = {{
    .abi_version = {abi_ver}u,
    .struct_size = (uint32_t)sizeof(PluginAbiHeader),
    .slot_id_ptr = SLOT_ID,
    .slot_id_len = sizeof(SLOT_ID) - 1,
    .plugin_id_ptr = PLUGIN_ID,
    .plugin_id_len = sizeof(PLUGIN_ID) - 1,
    .flags = {flags}u,
}};

const PluginAbiHeader* rustulation_plugin_header(void) {{
    return &HEADER;
}}

int32_t rustulation_constitutive_eval(const ConstitutiveBatchAbiArgs* args) {{
    if (args == NULL) {{
        return -1;
    }}
    if (args->num_points == 0) {{
        return 0;
    }}
    if (args->strains_ptr == NULL || args->stresses_out_ptr == NULL) {{
        return -1;
    }}

    const double E = {e:.17e};
    const double nu = {nu:.17e};
    const double G = E / (2.0 * (1.0 + nu));
    const double lam = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
    double D[36];
    for (int i = 0; i < 36; ++i) D[i] = 0.0;

    if (args->analysis_mode == 0u) {{
        /* PlaneStress */
        const double c = E / (1.0 - nu * nu);
        D[0] = c;      D[1] = c * nu;
        D[6] = c * nu; D[7] = c;
        D[21] = G;
    }} else if (args->analysis_mode == 1u) {{
        /* PlaneStrain */
        const double c11 = lam + 2.0 * G;
        D[0] = c11; D[1] = lam;
        D[6] = lam; D[7] = c11;
        D[12] = lam; D[13] = lam;
        D[21] = G;
    }} else if (args->analysis_mode == 2u) {{
        /* Solid3D */
        const double c11 = lam + 2.0 * G;
        D[0] = c11; D[1] = lam; D[2] = lam;
        D[6] = lam; D[7] = c11; D[8] = lam;
        D[12] = lam; D[13] = lam; D[14] = c11;
        D[21] = G;
        D[28] = G;
        D[35] = G;
    }} else {{
        return -3;
    }}

    for (size_t pt = 0; pt < args->num_points; ++pt) {{
        const double* ep = args->strains_ptr + pt * 6;
        double* sp = args->stresses_out_ptr + pt * 6;
        for (int i = 0; i < 6; ++i) {{
            double sum = 0.0;
            for (int j = 0; j < 6; ++j) {{
                sum += D[6 * i + j] * ep[j];
            }}
            sp[i] = sum;
        }}
        if (args->tangents_out_ptr != NULL) {{
            double* tp = args->tangents_out_ptr + pt * 36;
            for (int k = 0; k < 36; ++k) {{
                tp[k] = D[k];
            }}
        }}
    }}
    return 0;
}}
"#
    )
}

fn solve_sol101_with_model(case: &CaseIR, model: Arc<dyn ConstitutiveModel>) -> Vec<f64> {
    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    });
    for &mat_id in case.materials.keys() {
        assembler.register_material(mat_id, Arc::clone(&model));
    }

    let physical = assembler
        .assemble_linear_subcase(case, 1, VersionChain::new())
        .expect("assemble physical system");
    let cset = case.constraint_sets.get(&1).expect("constraint set 1");
    let spc_pass = Arc::new(
        SpcEliminationPass::try_new(
            fem_ir::extract_spc_prescribed(cset, &physical.dof_layout).expect("extract spc"),
        )
        .expect("spc pass"),
    );

    let (reduced, undo_tok) = spc_pass
        .forward(physical.into_initial_reduced())
        .expect("forward spc pass");
    let mut stack = RecoveryStack::new();
    stack.push(spc_pass, undo_tok);

    let solver = FaerLltSolver::new(FaerLltConfig::default()).expect("create FaerLltSolver");
    let sym = solver
        .analyze(&reduced.matrix.pattern(), reduced.versions.pattern)
        .expect("analyze");
    let num = solver
        .factorize(sym.as_ref(), &reduced.matrix, reduced.versions.numeric)
        .expect("factorize");
    let mut u_red = vec![0.0; reduced.rhs.len()];
    num.solve(&reduced.rhs, &mut u_red).expect("solve");

    let sol = SystemSolution {
        u: u_red,
        lambda_support: None,
        lambda_mpc: None,
        versions: reduced.versions,
        subcase_id: reduced.subcase_id,
    };
    stack.recover(sol).expect("recover full displacement").u
}

fn build_3d_hex8_cantilever_case(e: f64, nu: f64) -> CaseIR {
    let mesh = generate_hex8_grid(3.0, 1.0, 1.0, 3, 2, 2, PropertyId(1)).unwrap();
    let mat_id = MaterialId(1);
    let prop_id = PropertyId(1);
    let materials = BTreeMap::from([(
        mat_id,
        MaterialSpec {
            id: mat_id,
            name: "steel_3d".to_string(),
            model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
            params: BTreeMap::from([("E".to_string(), e), ("nu".to_string(), nu)]),
            aliases: vec![],
        },
    )]);
    let properties = BTreeMap::from([(
        prop_id,
        PropertySpec {
            id: prop_id,
            name: "solid_hex8".to_string(),
            material_id: mat_id,
            section: SectionSpec::Solid3D,
            aliases: vec![],
        },
    )]);

    // Clamp x = 0 face (Tx = Ty = Tz = 0) and apply tip shear + axial nodal loads on x = 3.0 face.
    let mut cset = ConstraintSet::new(1, "fixed_root");
    let mut cid_seq = 1u32;
    let mut nodal_loads = Vec::new();
    for (idx, coord) in mesh.coords.iter().enumerate() {
        if coord[0].abs() < 1e-12 {
            for dof in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
                cset.add_spc(ConstraintId(cid_seq), NodeId(idx), dof, 0.0);
                cid_seq += 1;
            }
        } else if (coord[0] - 3.0).abs() < 1e-12 {
            nodal_loads.push(NodalLoad {
                node: NodeId(idx),
                dof: DofKind::Ty,
                value: -100.0,
            });
            nodal_loads.push(NodalLoad {
                node: NodeId(idx),
                dof: DofKind::Tx,
                value: 25.0,
            });
        }
    }

    let load_set = LoadSet {
        id: 1,
        name: "tip_load".to_string(),
        nodal_loads,
        tractions: Vec::new(),
        varying_tractions: Vec::new(),
        body_forces: Vec::new(),
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    CaseIR {
        name: "hex8_3d_cantilever".to_string(),
        mesh: Arc::new(mesh),
        materials,
        properties,
        load_sets: BTreeMap::from([(1, load_set)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "SOL101_3D".to_string(),
            load_set_id: Some(1),
            constraint_set_id: Some(1),
            temp_load_set_id: None,
            temp_init_set_id: None,
            method_id: None,
            statsub_id: None,
            frequency_set_id: None,
            dload_set_id: None,
            sdamping_set_id: None,
            loadset_id: None,
            tstep_set_id: None,
            nlparm_set_id: None,
        }]),
        metadata: BTreeMap::new(),
        auto_spc: None,
        auto_spc_eps: None,
        springs: Vec::new(),
        bushings: Vec::new(),
        point_masses: Vec::new(),
        scalar_masses: Vec::new(),
        scalar_points: Vec::new(),
        wtmass: 1.0,
        sol_type: SolutionType::Static101,
        eigen_methods: BTreeMap::new(),
        coupled_mass: false,
        frequency_tables: BTreeMap::new(),
        table_d1s: BTreeMap::new(),
        darea_loads: Vec::new(),
        rload1s: Vec::new(),
        rload2s: Vec::new(),
        dload_combos: BTreeMap::new(),
        lseqs: Vec::new(),
        tabdmp1s: BTreeMap::new(),
        param_g: 0.0,
        param_w3: 0.0,
        param_w4: 0.0,
        tsteps: BTreeMap::new(),
        tload1s: Vec::new(),
        tload2s: Vec::new(),
        nlparms: BTreeMap::new(),
        nlgeom: false,
        contact_pairs: Vec::new(),
    }
}

fn rel_l2_error(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f64 = b.iter().map(|y| y * y).sum();
    num.sqrt() / den.sqrt().max(1.0)
}

// ============================================================================
// Track C2: Dynamic `.so` C-ABI Plugin Hot-Loader End-to-End Tests
// ============================================================================

#[cfg(unix)]
#[test]
fn track_c2_hot_load_real_so_sol101_2d_and_3d_matches_native_below_1e_13() {
    let tmp = TempDirGuard::new("c2_valid_so");
    let so_path = compile_c_so(
        tmp.path(),
        "elastic_plugin",
        &valid_elastic_c_source(VALID_ELASTIC_E, VALID_ELASTIC_NU),
    );

    let dyn_model = DynamicCAbiConstitutive::load_so(&so_path).expect("hot-load elastic .so");
    assert_eq!(dyn_model.id(), "mat.dyn_so_elastic_v1");
    assert_eq!(dyn_model.slot_id(), "constitutive");
    assert_eq!(dyn_model.library_path(), so_path.as_path());
    assert_eq!(dyn_model.strong_handle_count(), 1);

    // Clone shares the `Arc<DynamicLibraryHandle>` so `dlclose` only runs when all clones drop.
    let dyn_clone = dyn_model.clone();
    assert_eq!(dyn_model.strong_handle_count(), 2);
    assert_eq!(dyn_clone.strong_handle_count(), 2);

    // Register plugin descriptor into kernel PluginRegistry.
    let mut reg = PluginRegistry::new();
    reg.register(dyn_model.descriptor())
        .expect("register dynamic .so plugin descriptor");
    assert!(reg.get("mat.dyn_so_elastic_v1").is_some());

    let native_model: Arc<dyn ConstitutiveModel> =
        Arc::new(Elastic::try_new(VALID_ELASTIC_E, VALID_ELASTIC_NU).unwrap());
    let dyn_arc: Arc<dyn ConstitutiveModel> = Arc::new(dyn_model);

    // 1. 2D PlaneStress SOL 101 comparison
    let case_2d = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length: 2.0,
        nx: 4,
        ny: 4,
        e: VALID_ELASTIC_E,
        nu: VALID_ELASTIC_NU,
        traction: 150.0,
        thickness: 1.0,
        units_tag: Some("MPa".to_string()),
    })
    .unwrap();
    let u_native_2d = solve_sol101_with_model(&case_2d, Arc::clone(&native_model));
    let u_dyn_2d = solve_sol101_with_model(&case_2d, Arc::clone(&dyn_arc));
    let rel_err_2d = rel_l2_error(&u_dyn_2d, &u_native_2d);
    println!("[track_c2] 2D PlaneStress SOL 101 rel_err = {rel_err_2d:.3e}");
    assert!(
        rel_err_2d < 1e-13,
        "2D SOL 101 dynamic .so vs native Elastic rel_err = {rel_err_2d:.3e} >= 1e-13"
    );

    // 2. 3D Hex8 Solid3D SOL 101 comparison
    let case_3d = build_3d_hex8_cantilever_case(VALID_ELASTIC_E, VALID_ELASTIC_NU);
    let u_native_3d = solve_sol101_with_model(&case_3d, Arc::clone(&native_model));
    let u_dyn_3d = solve_sol101_with_model(&case_3d, Arc::clone(&dyn_arc));
    let rel_err_3d = rel_l2_error(&u_dyn_3d, &u_native_3d);
    println!("[track_c2] 3D Hex8 Solid3D SOL 101 rel_err = {rel_err_3d:.3e}");
    assert!(
        rel_err_3d < 1e-13,
        "3D SOL 101 dynamic .so vs native Elastic rel_err = {rel_err_3d:.3e} >= 1e-13"
    );

    // Drop the original Arc; the clone MUST remain 100% live and callable (library not closed!).
    drop(dyn_arc);
    assert_eq!(dyn_clone.strong_handle_count(), 1);
    let strains = [EngineeringStrain::from_components(1e-3, -3e-4, -3e-4, 0.0, 0.0, 0.0)];
    let mut stresses = [Stress::ZERO];
    dyn_clone
        .evaluate_batch(
            &ConstitutiveBatchInput {
                mode: AnalysisMode::Solid3D,
                strains: &strains,
                committed_state: None,
            },
            &mut ConstitutiveBatchOutput {
                stresses: &mut stresses,
                tangents: None,
                trial_state: None,
            },
        )
        .expect("clone remains live after primary adapter drops");
    assert!((stresses[0].0[0] - VALID_ELASTIC_E * 1e-3).abs() < 1e-9);
}

#[cfg(unix)]
#[test]
fn track_c2_rejects_bad_abi_version_bad_size_bad_slot_missing_symbol_and_nan_output() {
    let tmp = TempDirGuard::new("c2_rejections");
    let hdr_size = std::mem::size_of::<PluginAbiHeader>();

    // 1. Bad ABI version (v99)
    let bad_ver_src = format!(
        r#"
#include <stddef.h>
#include <stdint.h>
typedef struct PluginAbiHeader {{
    uint32_t abi_version;
    uint32_t struct_size;
    const uint8_t* slot_id_ptr;
    size_t slot_id_len;
    const uint8_t* plugin_id_ptr;
    size_t plugin_id_len;
    uint32_t flags;
}} PluginAbiHeader;
static const uint8_t SLOT_ID[] = "constitutive";
static const uint8_t PLUGIN_ID[] = "mat.bad_ver";
static const PluginAbiHeader HEADER = {{
    99u, {hdr_size}u, SLOT_ID, sizeof(SLOT_ID) - 1, PLUGIN_ID, sizeof(PLUGIN_ID) - 1, 0u
}};
const PluginAbiHeader* rustulation_plugin_header(void) {{ return &HEADER; }}
int32_t rustulation_constitutive_eval(const void* a) {{ (void)a; return 0; }}
"#
    );
    let bad_ver_so = compile_c_so(tmp.path(), "bad_ver", &bad_ver_src);
    let err_ver = DynamicCAbiConstitutive::load_so(&bad_ver_so).unwrap_err();
    assert_eq!(err_ver.domain.as_str(), ErrorDomain::PLUGIN);
    assert_eq!(err_ver.code.as_str(), ErrorCode::PROTOCOL_VERSION_MISMATCH);

    // 2. Bad struct_size (truncated 8-byte struct — verifies safe prefix read with zero OOB!)
    let bad_size_src = r#"
#include <stdint.h>
typedef struct SmallHeader {
    uint32_t abi_version;
    uint32_t struct_size;
} SmallHeader;
static const SmallHeader HEADER = { 1u, 8u };
const SmallHeader* rustulation_plugin_header(void) { return &HEADER; }
int32_t rustulation_constitutive_eval(const void* a) { (void)a; return 0; }
"#;
    let bad_size_so = compile_c_so(tmp.path(), "bad_size", bad_size_src);
    let err_size = DynamicCAbiConstitutive::load_so(&bad_size_so).unwrap_err();
    assert_eq!(err_size.code.as_str(), ErrorCode::PROTOCOL_VERSION_MISMATCH);

    // 3. Wrong slot_id ("solver" instead of "constitutive")
    let bad_slot_src = format!(
        r#"
#include <stddef.h>
#include <stdint.h>
typedef struct PluginAbiHeader {{
    uint32_t abi_version;
    uint32_t struct_size;
    const uint8_t* slot_id_ptr;
    size_t slot_id_len;
    const uint8_t* plugin_id_ptr;
    size_t plugin_id_len;
    uint32_t flags;
}} PluginAbiHeader;
static const uint8_t SLOT_ID[] = "solver";
static const uint8_t PLUGIN_ID[] = "solver.wrong_slot";
static const PluginAbiHeader HEADER = {{
    1u, {hdr_size}u, SLOT_ID, sizeof(SLOT_ID) - 1, PLUGIN_ID, sizeof(PLUGIN_ID) - 1, 0u
}};
const PluginAbiHeader* rustulation_plugin_header(void) {{ return &HEADER; }}
int32_t rustulation_constitutive_eval(const void* a) {{ (void)a; return 0; }}
"#
    );
    let bad_slot_so = compile_c_so(tmp.path(), "bad_slot", &bad_slot_src);
    let err_slot = DynamicCAbiConstitutive::load_so(&bad_slot_so).unwrap_err();
    assert_eq!(err_slot.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);

    // 4. Missing required eval symbol
    let missing_sym_src = format!(
        r#"
#include <stddef.h>
#include <stdint.h>
typedef struct PluginAbiHeader {{
    uint32_t abi_version;
    uint32_t struct_size;
    const uint8_t* slot_id_ptr;
    size_t slot_id_len;
    const uint8_t* plugin_id_ptr;
    size_t plugin_id_len;
    uint32_t flags;
}} PluginAbiHeader;
static const uint8_t SLOT_ID[] = "constitutive";
static const uint8_t PLUGIN_ID[] = "mat.no_eval";
static const PluginAbiHeader HEADER = {{
    1u, {hdr_size}u, SLOT_ID, sizeof(SLOT_ID) - 1, PLUGIN_ID, sizeof(PLUGIN_ID) - 1, 0u
}};
const PluginAbiHeader* rustulation_plugin_header(void) {{ return &HEADER; }}
"#
    );
    let missing_sym_so = compile_c_so(tmp.path(), "missing_sym", &missing_sym_src);
    let err_sym = DynamicCAbiConstitutive::load_so(&missing_sym_so).unwrap_err();
    assert_eq!(err_sym.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);

    // 5. Missing file path
    let err_missing = DynamicCAbiConstitutive::load_so(tmp.path().join("does_not_exist.so"))
        .unwrap_err();
    assert_eq!(err_missing.code.as_str(), ErrorCode::INVALID_ARGUMENT);

    // 6. Faulty .so writing NaN into output stresses -> rejected fail-closed by adapter guard!
    let nan_src = format!(
        r#"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
typedef struct PluginAbiHeader {{
    uint32_t abi_version;
    uint32_t struct_size;
    const uint8_t* slot_id_ptr;
    size_t slot_id_len;
    const uint8_t* plugin_id_ptr;
    size_t plugin_id_len;
    uint32_t flags;
}} PluginAbiHeader;
typedef struct ConstitutiveBatchAbiArgs {{
    size_t num_points;
    uint32_t analysis_mode;
    double thickness;
    const double* strains_ptr;
    const double* committed_state_ptr;
    size_t state_vars;
    double* stresses_out_ptr;
    double* tangents_out_ptr;
    double* trial_state_out_ptr;
}} ConstitutiveBatchAbiArgs;
static const uint8_t SLOT_ID[] = "constitutive";
static const uint8_t PLUGIN_ID[] = "mat.dyn_nan_fault";
static const PluginAbiHeader HEADER = {{
    1u, {hdr_size}u, SLOT_ID, sizeof(SLOT_ID) - 1, PLUGIN_ID, sizeof(PLUGIN_ID) - 1, 0u
}};
const PluginAbiHeader* rustulation_plugin_header(void) {{ return &HEADER; }}
int32_t rustulation_constitutive_eval(const ConstitutiveBatchAbiArgs* args) {{
    if (args->num_points > 0) {{
        args->stresses_out_ptr[0] = NAN;
    }}
    return 0;
}}
"#
    );
    let nan_so = compile_c_so(tmp.path(), "nan_fault", &nan_src);
    let nan_model = DynamicCAbiConstitutive::load_so(&nan_so).expect("load nan fault .so");
    let strains = [EngineeringStrain::from_components(1e-3, 0.0, 0.0, 0.0, 0.0, 0.0)];
    let mut stresses = [Stress::ZERO];
    let nan_err = nan_model
        .evaluate_batch(
            &ConstitutiveBatchInput {
                mode: AnalysisMode::Solid3D,
                strains: &strains,
                committed_state: None,
            },
            &mut ConstitutiveBatchOutput {
                stresses: &mut stresses,
                tangents: None,
                trial_state: None,
            },
        )
        .unwrap_err();
    assert_eq!(
        nan_err.code.as_str(),
        DomainErrorCode::NonFiniteValue.as_str()
    );
}

// ============================================================================
// Track B3: Pure-Rust `io.xdmf_binary` Output Sink End-to-End Tests
// ============================================================================

/// Constructs a valid mixed-topology `MeshIR` containing ONE element of EVERY supported
/// `CellType` (all 11: Line2, Tri3, Quad4, Quad8, Tet4, Tet10, Hex8, Hex20, Wedge6, Wedge15,
/// Pyramid5) with distinct property IDs and non-contiguous external IDs.
fn build_all_11_cell_types_mesh() -> MeshIR {
    let all_types = [
        CellType::Line2,
        CellType::Tri3,
        CellType::Quad4,
        CellType::Quad8,
        CellType::Tet4,
        CellType::Tet10,
        CellType::Hex8,
        CellType::Hex20,
        CellType::Wedge6,
        CellType::Wedge15,
        CellType::Pyramid5,
    ];

    let mut coords = Vec::new();
    let mut blocks = Vec::new();
    let mut ext = ExternalIdMap::default();

    for (elem_idx, &ct) in all_types.iter().enumerate() {
        let base_x = (elem_idx as f64) * 5.0;
        let ref_coords = ct.reference_node_coords();
        let mut elem_nodes = Vec::with_capacity(ref_coords.len());
        for &[rx, ry, rz] in ref_coords {
            let nid = NodeId(coords.len());
            coords.push([base_x + rx, ry, rz]);
            let ext_nid = 1000 + (nid.0 as i64);
            ext.node_int_to_ext.push(ext_nid);
            ext.node_ext_to_int.insert(ext_nid, nid);
            elem_nodes.push(nid);
        }

        let prop_id = PropertyId((elem_idx as u32) + 10);
        let eid = ElemId(elem_idx);
        let mut block = ElementBlock::new(ct, prop_id);
        block.push_element(eid, &elem_nodes).unwrap();
        blocks.push(block);

        let ext_eid = 9000 + (elem_idx as i64);
        ext.elem_int_to_ext.push(ext_eid);
        ext.elem_ext_to_int.insert(ext_eid, eid);
    }

    let mesh = MeshIR {
        coords,
        blocks,
        groups: vec![],
        frames: BTreeMap::new(),
        node_frames: BTreeMap::new(),
        external_ids: ext,
        units_tag: Some("SI".to_string()),
    };
    mesh.validate().unwrap();
    mesh
}

#[test]
fn track_b3_xdmf_binary_all_11_cell_types_multistep_temporal_and_bit_exact_roundtrip() {
    // Verify plugin registration in PluginRegistry
    let mut reg = PluginRegistry::new();
    plugin_io::register_plugins(&mut reg).unwrap();
    let desc = reg
        .get(IO_XDMF_PLUGIN_ID)
        .expect("io.xdmf_binary registered");
    assert_eq!(desc.id, "io.xdmf_binary");
    assert!(desc.deterministic);

    let mesh = build_all_11_cell_types_mesh();
    let num_nodes = mesh.num_nodes();
    let num_elems = mesh.num_elements();
    assert_eq!(num_elems, 11);

    let tmp = TempDirGuard::new("b3_all_11_cells");
    let mut cfg = XdmfConfig::new(tmp.path());
    cfg.collection_name = "all_11_transient".to_string();
    let mut sink = XdmfSink::new(mesh.clone(), cfg).unwrap();

    // Stream 5 temporal steps (simulating SOL 106 / transient stepping with O(1) append).
    let mut golden_disp = Vec::new();
    let mut golden_temp = Vec::new();
    let mut golden_stress = Vec::new();
    let mut golden_energy = Vec::new();

    for step in 0..5u32 {
        let t = 0.1 * f64::from(step);
        sink.set_timestep("sol106", 1, step, t);

        let disp: Vec<f64> = (0..num_nodes * 3)
            .map(|i| (f64::from(step) + 0.5) * 1e-4 * ((i as f64) + 0.314159265358979))
            .collect();
        let temp: Vec<f64> = (0..num_nodes)
            .map(|i| 293.15 + f64::from(step) * 12.5 + (i as f64) * 0.25)
            .collect();
        let stress: Vec<f64> = (0..num_elems * 6)
            .map(|i| -120.0 + f64::from(step) * 35.75 + (i as f64) * 2.718281828459045)
            .collect();
        let energy = vec![42.0 * (f64::from(step) + 1.0).powi(2)];

        golden_disp.push(disp.clone());
        golden_temp.push(temp.clone());
        golden_stress.push(stress.clone());
        golden_energy.push(energy.clone());

        sink.write_field(
            &ResultKey {
                branch_id: "sol106".to_string(),
                subcase_id: 1,
                step_id: step,
                location: LocationTag::new(LOC_NODE),
            },
            &FieldBuffer::new_f64(
                "displacement",
                vec![num_nodes, 3],
                LocationTag::new(LOC_NODE),
                Some("m".to_string()),
                disp,
            )
            .unwrap(),
        )
        .unwrap();

        sink.write_field(
            &ResultKey {
                branch_id: "sol106".to_string(),
                subcase_id: 1,
                step_id: step,
                location: LocationTag::new(LOC_NODE),
            },
            &FieldBuffer::new_f64(
                "temperature",
                vec![num_nodes],
                LocationTag::new(LOC_NODE),
                Some("K".to_string()),
                temp,
            )
            .unwrap(),
        )
        .unwrap();

        sink.write_field(
            &ResultKey {
                branch_id: "sol106".to_string(),
                subcase_id: 1,
                step_id: step,
                location: LocationTag::new(LOC_ELEMENT_CENTER),
            },
            &FieldBuffer::new_f64(
                "cauchy_stress",
                vec![num_elems, 6],
                LocationTag::new(LOC_ELEMENT_CENTER),
                Some("Pa".to_string()),
                stress,
            )
            .unwrap(),
        )
        .unwrap();

        sink.write_field(
            &ResultKey {
                branch_id: "sol106".to_string(),
                subcase_id: 1,
                step_id: step,
                location: LocationTag::new(LOC_GLOBAL),
            },
            &FieldBuffer::new_f64(
                "strain_energy",
                vec![1],
                LocationTag::new(LOC_GLOBAL),
                Some("J".to_string()),
                energy,
            )
            .unwrap(),
        )
        .unwrap();
    }
    sink.flush().unwrap();

    let report = sink.report();
    assert_eq!(report.num_steps, 5);
    assert_eq!(report.fields_written, 20);
    assert_eq!(report.topology_type, "Mixed");
    assert_eq!(report.num_nodes, num_nodes);
    assert_eq!(report.num_elements, 11);

    let bin_len = fs::metadata(&report.bin_path).unwrap().len();
    assert_eq!(bin_len, report.total_binary_bytes);

    // Verify JSON manifest sidecar matches report identically.
    let manifest: XdmfExportReport =
        serde_json::from_slice(&fs::read(&report.manifest_path).unwrap()).unwrap();
    assert_eq!(manifest, report);

    // Verify Mixed topology binary stream encodes exact XDMF topology codes for all 11 CellTypes!
    let mixed_topo = read_xdmf_heavy_i32(
        &report.bin_path,
        report.topology_seek,
        report.topology_dimensions[0],
    )
    .unwrap();
    let mut cursor = 0usize;
    let expected_types = [
        CellType::Line2,
        CellType::Tri3,
        CellType::Quad4,
        CellType::Quad8,
        CellType::Tet4,
        CellType::Tet10,
        CellType::Hex8,
        CellType::Hex20,
        CellType::Wedge6,
        CellType::Wedge15,
        CellType::Pyramid5,
    ];
    for ct in expected_types {
        let spec = xdmf_topology_spec(ct);
        assert_eq!(mixed_topo[cursor], spec.mixed_id, "mixed ID mismatch for {ct:?}");
        cursor += 1;
        if spec.mixed_needs_node_count {
            assert_eq!(mixed_topo[cursor], spec.nodes_per_element as i32);
            cursor += 1;
        }
        cursor += spec.nodes_per_element;
    }
    assert_eq!(cursor, mixed_topo.len());

    // Verify Geometry coordinates round-trip bit-exactly.
    let got_coords =
        read_xdmf_heavy_f64(&report.bin_path, report.geometry_seek, num_nodes * 3).unwrap();
    for (n, &[x, y, z]) in mesh.coords.iter().enumerate() {
        assert_eq!(got_coords[3 * n].to_bits(), x.to_bits());
        assert_eq!(got_coords[3 * n + 1].to_bits(), y.to_bits());
        assert_eq!(got_coords[3 * n + 2].to_bits(), z.to_bits());
    }

    // Verify bit-exact round-trip of ALL 4 fields across ALL 5 temporal steps!
    for (s_idx, step) in report.steps.iter().enumerate() {
        assert!((step.timestep - 0.1 * (s_idx as f64)).abs() < 1e-15);

        let check_f64 = |field_name: &str, expected: &[f64], exp_center: &str, exp_atype: &str| {
            let rec = step
                .fields
                .iter()
                .find(|f| f.name == field_name)
                .expect("field present");
            assert_eq!(rec.center, exp_center);
            assert_eq!(rec.attribute_type, exp_atype);
            assert_eq!(rec.seek_offset % 8, 0, "f64 field must be 8-byte aligned");
            let got = read_xdmf_heavy_f64(&report.bin_path, rec.seek_offset, rec.num_values)
                .expect("read_xdmf_heavy_f64");
            assert_eq!(got.len(), expected.len());
            for (g, e) in got.iter().zip(expected.iter()) {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "bit-exact mismatch in {field_name} step {s_idx}"
                );
            }
        };

        check_f64("displacement", &golden_disp[s_idx], "Node", "Vector");
        check_f64("temperature", &golden_temp[s_idx], "Node", "Scalar");
        check_f64("cauchy_stress", &golden_stress[s_idx], "Cell", "Tensor6");
        check_f64("strain_energy", &golden_energy[s_idx], "Grid", "Scalar");
    }

    // Parse `.xmf` with quick-xml and validate every DataItem's Seek, Endian, Format, and XML tags.
    let xmf_xml = fs::read_to_string(&report.xmf_path).unwrap();
    let mut reader = Reader::from_str(&xmf_xml);
    reader.config_mut().trim_text(true);
    let mut stack = Vec::new();
    let mut saw_xdmf_3 = false;
    let mut saw_temporal = false;
    let mut data_item_count = 0usize;
    let mut ext_node_seek: Option<u64> = None;
    let mut active_attr: Option<String> = None;

    loop {
        match reader.read_event().expect("valid XDMF 3.0 XML") {
            XmlEvent::Start(e) => {
                let tag = e.name().as_ref().to_string();
                match tag.as_str() {
                    "Xdmf" => {
                        for a in e.attributes().flatten() {
                            if a.key.as_ref() == "Version"
                                && a.normalized_value(XmlVersion::default()).unwrap() == "3.0"
                            {
                                saw_xdmf_3 = true;
                            }
                        }
                    }
                    "Grid" => {
                        let mut gt = String::new();
                        let mut ct = String::new();
                        for a in e.attributes().flatten() {
                            let v = a.normalized_value(XmlVersion::default()).unwrap().into_owned();
                            if a.key.as_ref() == "GridType" {
                                gt = v;
                            } else if a.key.as_ref() == "CollectionType" {
                                ct = v;
                            }
                        }
                        if gt == "Collection" && ct == "Temporal" {
                            saw_temporal = true;
                        }
                    }
                    "Attribute" => {
                        for a in e.attributes().flatten() {
                            if a.key.as_ref() == "Name" {
                                active_attr = Some(
                                    a.normalized_value(XmlVersion::default()).unwrap().into_owned(),
                                );
                            }
                        }
                    }
                    "DataItem" => {
                        let mut fmt = String::new();
                        let mut endian = String::new();
                        let mut seek: Option<u64> = None;
                        for a in e.attributes().flatten() {
                            let v = a.normalized_value(XmlVersion::default()).unwrap().into_owned();
                            match a.key.as_ref() {
                                "Format" => fmt = v,
                                "Endian" => endian = v,
                                "Seek" => seek = Some(v.parse().unwrap()),
                                _ => {}
                            }
                        }
                        assert_eq!(fmt, "Binary");
                        assert_eq!(endian, "Little");
                        let s = seek.expect("Seek attribute present");
                        assert!(s < report.total_binary_bytes);
                        if active_attr.as_deref() == Some("external_node_id")
                            && ext_node_seek.is_none()
                        {
                            ext_node_seek = Some(s);
                        }
                        data_item_count += 1;
                    }
                    _ => {}
                }
                stack.push(tag);
            }
            XmlEvent::End(e) => {
                let tag = e.name().as_ref().to_string();
                if tag == "Attribute" {
                    active_attr = None;
                }
                assert_eq!(stack.pop().as_deref(), Some(tag.as_str()));
            }
            XmlEvent::Eof => break,
            _ => {}
        }
    }
    assert!(stack.is_empty());
    assert!(saw_xdmf_3);
    assert!(saw_temporal);
    assert!(data_item_count >= 5 * (2 + 3 + 4)); // 5 steps * (topo+geom + 3 mesh IDs + 4 fields)

    // Verify `external_node_id` read back from binary file matches ExternalIdMap exactly!
    let ext_ids = read_xdmf_heavy_i64(&report.bin_path, ext_node_seek.unwrap(), num_nodes).unwrap();
    assert_eq!(ext_ids[0], 1000);
    assert_eq!(ext_ids[num_nodes - 1], 1000 + (num_nodes as i64) - 1);
}

#[cfg(unix)]
#[test]
fn track_bc_combined_hot_loaded_so_sol101_exported_to_xdmf_binary() {
    let tmp = TempDirGuard::new("bc_combined");
    let so_path = compile_c_so(
        tmp.path(),
        "elastic_combined",
        &valid_elastic_c_source(VALID_ELASTIC_E, VALID_ELASTIC_NU),
    );

    let dyn_model: Arc<dyn ConstitutiveModel> =
        Arc::new(DynamicCAbiConstitutive::load_so(&so_path).unwrap());
    let case_3d = build_3d_hex8_cantilever_case(VALID_ELASTIC_E, VALID_ELASTIC_NU);
    let u = solve_sol101_with_model(&case_3d, dyn_model);

    let num_nodes = case_3d.mesh.num_nodes();
    assert_eq!(u.len(), num_nodes * 3);

    let xdmf_dir = tmp.path().join("xdmf_out");
    let mut cfg = XdmfConfig::new(&xdmf_dir);
    cfg.collection_name = "cantilever_3d".to_string();
    let mut sink = XdmfSink::new((*case_3d.mesh).clone(), cfg).unwrap();
    sink.set_timestep("dyn_so", 1, 1, 1.0);
    sink.write_field(
        &ResultKey {
            branch_id: "dyn_so".to_string(),
            subcase_id: 1,
            step_id: 1,
            location: LocationTag::new(LOC_NODE),
        },
        &FieldBuffer::new_f64(
            "displacement",
            vec![num_nodes, 3],
            LocationTag::new(LOC_NODE),
            Some("mm".to_string()),
            u.clone(),
        )
        .unwrap(),
    )
    .unwrap();
    sink.flush().unwrap();

    let report = sink.report();
    assert_eq!(report.topology_type, "Hexahedron");
    assert_eq!(report.num_steps, 1);
    let rec = &report.steps[0].fields[0];
    let roundtrip_u = read_xdmf_heavy_f64(&report.bin_path, rec.seek_offset, rec.num_values).unwrap();
    assert_eq!(roundtrip_u.len(), u.len());
    for (g, e) in roundtrip_u.iter().zip(u.iter()) {
        assert_eq!(g.to_bits(), e.to_bits());
    }
}
