//! Stage 2 NASTRAN `.bdf`/`.dat` semantic resolver and `CaseIR` builder.
//!
//! Resolves out-of-order declarations (`CORD2R/C/S` with chained `RID`, `GRID` with `CP`/`CD`,
//! elements with VTK canonical node permutation, `PSOLID`/`PSHELL`, `MAT1`, `SPC`/`SPC1`/`SPCADD`,
//! `MPC`/`MPCADD`, `RBE2`, `FORCE`/`MOMENT`/`PLOAD4`/`GRAV`/`LOAD`), maps NASTRAN `SUBCASE`
//! strictly to `IndependentLoadCase`, enforces Fail-Closed `UnsupportedPhysics`, and runs
//! positive-Jacobian mesh quality inspection.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use fem_ir::{
    AnalysisSequence, BodyForce, BushingElement, CaseIR, CellType, CompositePly, ConstraintId,
    ConstraintRowKind, ConstraintSet, ConstraintTerm, ContactFormulation, ContactPairSpec,
    ContactSurfaceSpec, DareaLoad, DloadCombo, DofKind, DynamicLoadType, EigenMethodSpec,
    EigenNormSpec, ElemId, ElementBlock, ExternalIdMap, FrameId, FrameKind, FrequencySpec,
    FrequencyTable, GroupId, IndependentLoadCase, Line2ElementAux, LineDistributedLoad,
    LineLoadScale, LineLoadType, LinearConstraintRow, LoadSet, LocalFrame, LseqEntry, MaterialId,
    MaterialSpec, MeshIR, ModalDampingType, MortarContactPairSpec, NlparmSpec, NodalLoad, NodeId,
    PhysicalGroup, PointMassElement, PropertyId, PropertySpec, Quad4Formulation, Rload1, Rload2,
    RotationalBodyForce, ScalarMassElement, ScalarSpringElement, SectionSpec,
    ShellMaterialOrientation, ShellThermalLoad, Solid3DFormulation, SolutionType, SuportDof,
    SurfaceTraction, TabDmp1, TableD1, TableInterpMode, ThermalAnalysisMode, ThermalBoundarySet,
    ThermalConvectionBc, ThermalDirichletBc, ThermalFluxBc, ThermalLoadSet, ThermalMaterialSpec,
    TieConstraintSpec, TieMasterSurface, Tload1, Tload2, TstepSpec, VaryingSurfaceTraction,
};

use crate::error::DeckError;
use crate::nastran::lexer::{
    lex_nastran, parse_nastran_f64, parse_nastran_i64, ParsedNastranDeck, RawBulkCard,
    RawCaseLine, SemanticName,
};
use crate::nastran::rbe3::{expand_rbe3_to_mpc_rows, Rbe3Entry};
use crate::nastran::sections::{compute_standard_section, required_dim_count};
use crate::protocol::{DeckFormat, DeckImporter, ImportOptions};
use crate::quality::inspect_mesh_quality_for_case;
use crate::report::{ImportReport, ReportItem};
use crate::topology::{apply_permutation, nastran_to_vtk_perm};

const ELASTIC_PLUGIN_ID: &str = "mat.elastic";
const ORTHOTROPIC2D_PLUGIN_ID: &str = "mat.orthotropic2d";
const ANISOTROPIC2D_PLUGIN_ID: &str = "mat.anisotropic2d";
const ANISOTROPIC3D_PLUGIN_ID: &str = "mat.anisotropic3d";
const J2_PLASTIC_PLUGIN_ID: &str = "material.j2_plastic";

/// NASTRAN `.bdf` / `.dat` two-stage streaming importer.
#[derive(Debug, Default, Clone, Copy)]
pub struct NastranImporter;

impl DeckImporter for NastranImporter {
    fn format(&self) -> DeckFormat {
        DeckFormat::NastranBdf
    }

    fn import_str(
        &self,
        input: &str,
        options: &ImportOptions,
    ) -> Result<(CaseIR, ImportReport), DeckError> {
        let parsed = lex_nastran(input, None, options)?;
        build_case_ir(parsed, None, options)
    }

    fn import_path(
        &self,
        path: &std::path::Path,
        options: &ImportOptions,
    ) -> Result<(CaseIR, ImportReport), DeckError> {
        let content = crate::protocol::read_deck_text(path)?;
        let mut opts = options.clone();
        if opts.base_dir.is_none() {
            opts.base_dir = path.parent().map(std::path::Path::to_path_buf);
        }
        let path_str = path.display().to_string();
        let parsed = lex_nastran(&content, Some(&path_str), &opts)?;
        build_case_ir(parsed, Some(path_str), &opts)
    }
}

#[derive(Debug, Clone)]
struct RawCord2 {
    cid: i64,
    rid: i64,
    kind: FrameKind,
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawCord1 {
    cid: i64,
    kind: FrameKind,
    g1: i64,
    g2: i64,
    g3: i64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone, Copy)]
enum RawShellOrient {
    ThetaDeg(f64),
    Mcid(i64),
}

impl Default for RawShellOrient {
    fn default() -> Self {
        Self::ThetaDeg(0.0)
    }
}

#[derive(Debug, Clone)]
struct RawPcompPly {
    mid_ext: i64,
    thickness: f64,
    theta_deg: f64,
    sout: bool,
}

#[derive(Debug, Clone)]
struct RawPcompSpec {
    z0: Option<f64>,
    nsm: f64,
    tref: Option<f64>,
    symmetric: bool,
    plies: Vec<RawPcompPly>,
}

#[derive(Debug, Clone)]
struct RawTempEntry {
    sid: i64,
    gid: i64,
    temp: f64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawTempp1Entry {
    sid: i64,
    eids: Vec<i64>,
    eid_ranges: Vec<(i64, i64)>,
    t_avg: f64,
    t_prime: f64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone, Default)]
struct RawGrdset {
    cp: Option<i64>,
    cd: Option<i64>,
    ps: Option<Vec<DofKind>>,
}

#[derive(Debug, Clone)]
struct RawGrid {
    gid: i64,
    cp: Option<i64>,
    coords: [f64; 3],
    cd: Option<i64>,
    ps: Option<Vec<DofKind>>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone, Copy)]
enum RawBeamOrient {
    Node(i64),
    Vec([f64; 3]),
}

#[derive(Debug, Clone, Default)]
struct RawBaror {
    pid: Option<i64>,
    orient: Option<RawBeamOrient>,
    offt: Option<[char; 3]>,
}

#[derive(Debug, Clone, Copy)]
struct RawBeamAux {
    pid_explicit: bool,
    orient: Option<RawBeamOrient>,
    offt: Option<[char; 3]>,
    pa: u8,
    pb: u8,
    wa: [f64; 3],
    wb: [f64; 3],
}

#[derive(Debug, Clone)]
struct RawElement {
    eid: i64,
    pid: i64,
    cell_type: CellType,
    nodes_ext: Vec<i64>,
    z_offset: f64,
    shell_orient: RawShellOrient,
    is_kirchhoff: bool,
    has_drilling_dof: bool,
    beam_aux: Option<RawBeamAux>,
    /// Inline property for `CONROD` `(mid_ext, SectionSpec::Rod { .. })`.
    conrod_prop: Option<(i64, SectionSpec)>,
    card_name: String,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawPload1 {
    sid: i64,
    eid: i64,
    load_type: LineLoadType,
    scale: LineLoadScale,
    x1: f64,
    p1: f64,
    x2: Option<f64>,
    p2: f64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawPshellSpec {
    mid1: Option<i64>,
    thickness: f64,
    mid2: Option<i64>,
    bending_inertia_ratio: f64,
    mid3: Option<i64>,
    shear_thickness_ratio: f64,
    mid4: Option<i64>,
    nsm: f64,
    z1: Option<f64>,
    z2: Option<f64>,
}

#[derive(Debug, Clone)]
struct RawPload2 {
    sid: i64,
    pressure: f64,
    eids: Vec<i64>,
    eid_ranges: Vec<(i64, i64, i64)>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawDirectedForceMoment {
    sid: i64,
    gid: i64,
    scale: f64,
    g1: i64,
    g2: i64,
    g3_g4: Option<(i64, i64)>,
    is_moment: bool,
    card_name: &'static str,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawSpcEntry {
    sid: i64,
    gid: i64,
    dofs: Vec<DofKind>,
    value: f64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawSpc1Range {
    sid: i64,
    dofs: Vec<DofKind>,
    nodes: Vec<i64>,
    /// Inclusive `(start, end, step)` ranges from `G1 THRU G2 [BY step]`.
    ranges: Vec<(i64, i64, i64)>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawMpcEntry {
    sid: i64,
    terms: Vec<(i64, DofKind, f64)>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawRbe2 {
    eid: i64,
    gn: i64,
    dofs: Vec<DofKind>,
    gms: Vec<i64>,
    /// Inclusive `(start, end, step)` ranges from `GM1 THRU GM2 [BY step]`.
    gm_ranges: Vec<(i64, i64, i64)>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawRbe3Group {
    weight: f64,
    dofs: Vec<DofKind>,
    grids: Vec<i64>,
    grid_ranges: Vec<(i64, i64, i64)>,
}

#[derive(Debug, Clone)]
struct RawRbe3 {
    eid: i64,
    refgrid: i64,
    refc: Vec<DofKind>,
    groups: Vec<RawRbe3Group>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone, Copy)]
struct RawPelas {
    k: f64,
    ge: f64,
    s: f64,
}

#[derive(Debug, Clone)]
struct RawCelas {
    eid: i64,
    pid: Option<i64>,
    inline_k: Option<f64>,
    g1: i64,
    c1: Option<DofKind>,
    g2: Option<i64>,
    c2: Option<DofKind>,
    ge: f64,
    s: f64,
    is_scalar_point: bool,
    card_name: &'static str,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone, Copy, Default)]
struct RawPbush {
    k: [f64; 6],
    b: [f64; 6],
    mass: f64,
}

#[derive(Debug, Clone)]
struct RawCbush {
    eid: i64,
    pid: i64,
    ga: i64,
    gb: Option<i64>,
    orient: Option<RawBeamOrient>,
    cid: Option<i64>,
    s: f64,
    ocid: i64,
    s_vec: [f64; 3],
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawConm2 {
    eid: i64,
    gid: i64,
    cid: i64,
    mass: f64,
    x: [f64; 3],
    i11: f64,
    i21: f64,
    i22: f64,
    i31: f64,
    i32: f64,
    i33: f64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawCmass {
    eid: i64,
    pid: Option<i64>,
    inline_m: Option<f64>,
    g1: i64,
    c1: Option<DofKind>,
    g2: Option<i64>,
    c2: Option<DofKind>,
    is_scalar_point: bool,
    card_name: &'static str,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawRforce {
    sid: i64,
    gid: i64,
    cid: i64,
    a: f64,
    r: [f64; 3],
    racc: f64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawSload {
    sid: i64,
    spoint: i64,
    value: f64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawForceMoment {
    sid: i64,
    gid: i64,
    cid: i64,
    scale: f64,
    dir: [f64; 3],
    is_moment: bool,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawPload4 {
    sid: i64,
    eid: i64,
    /// Optional inclusive end element ID for NASTRAN `PLOAD4` Format 2 (`THRU EID2`).
    eid_end: Option<i64>,
    pressures: [f64; 4],
    g1: Option<i64>,
    g34: Option<i64>,
    cid: i64,
    dir: Option<[f64; 3]>,
    sorl: Option<String>,
    ldir: Option<String>,
    file: Option<String>,
    line: usize,
}

enum ElementParseOutcome {
    Supported {
        elem: RawElement,
        item: ReportItem,
    },
    UnsupportedPartialMidside {
        item: ReportItem,
    },
}

#[derive(Debug, Clone)]
struct RawGrav {
    sid: i64,
    cid: i64,
    scale: f64,
    dir: [f64; 3],
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawLoadCombo {
    sid: i64,
    overall_scale: f64,
    components: Vec<(f64, i64)>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawDarea {
    sid: i64,
    gid: i64,
    dofs: Vec<DofKind>,
    scale: f64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawMats1 {
    mid: i64,
    h: f64,
    limit1: f64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawBcBody {
    bsid: i64,
    fric: f64,
}

#[derive(Debug, Clone)]
struct RawBcTablePair {
    slave_bid: i64,
    master_bid: i64,
    fric: Option<f64>,
    error_tol: Option<f64>,
    glued: bool,
}

#[derive(Debug, Clone)]
struct RawBctSetPair {
    src_id: i64,
    tgt_id: i64,
    fric: f64,
}

#[derive(Debug, Clone)]
struct RawMatt1 {
    mid: i64,
    t_e: Option<i64>,
    t_g: Option<i64>,
    t_nu: Option<i64>,
    t_rho: Option<i64>,
    t_a: Option<i64>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone, Default)]
struct ParsedSubcase {
    id: u32,
    label: Option<String>,
    spc: Option<i64>,
    mpc: Option<i64>,
    load: Option<i64>,
    temp_load: Option<i64>,
    temp_init: Option<i64>,
    method: Option<i64>,
    statsub: Option<i64>,
    frequency: Option<i64>,
    dload: Option<i64>,
    sdamping: Option<i64>,
    loadset: Option<i64>,
    tstep: Option<i64>,
    nlparm: Option<i64>,
    suport1: Option<i64>,
    bcontact: Option<i64>,
    bcset: Option<i64>,
}

fn build_case_ir(
    parsed: ParsedNastranDeck,
    source_path: Option<String>,
    options: &ImportOptions,
) -> Result<(CaseIR, ImportReport), DeckError> {
    let mut report = ImportReport::new(DeckFormat::NastranBdf, source_path);
    let mut metadata: BTreeMap<String, String> = BTreeMap::new();
    let mut model_name = String::from("nastran_model");
    let mut sol_type = SolutionType::Static101;
    let mut thermal_mode: Option<ThermalAnalysisMode> = None;

    // --- 1. Executive Control ---
    if let Some(ref sol) = parsed.executive.sol {
        metadata.insert("nastran.sol".to_string(), sol.clone());
        match sol.as_str() {
            "1" | "101" | "SESTATIC" | "SESTATICS" => {
                sol_type = SolutionType::Static101;
                let msg = if sol == "1" {
                    "Linear static analysis (SOL 1 aliased to SOL 101)"
                } else {
                    "Linear static analysis (SOL 101)"
                };
                report.record(ReportItem::exact(
                    "SOL",
                    Some("SOL 101".to_string()),
                    msg,
                ));
            }
            "3" | "103" | "SEMODES" | "MODES" => {
                sol_type = SolutionType::NormalModes103;
                report.record(ReportItem::exact(
                    "SOL",
                    Some("SOL 103".to_string()),
                    format!("Real normal modes eigenvalue analysis (SOL {sol} -> SOL 103)"),
                ));
            }
            "5" | "105" | "SEBUCKL" | "BUCK" | "BUCKLING" => {
                sol_type = SolutionType::LinearBuckling105;
                report.record(ReportItem::exact(
                    "SOL",
                    Some("SOL 105".to_string()),
                    format!("Linear buckling analysis (SOL {sol} -> SOL 105)"),
                ));
            }
            "106" | "601" | "NLSTATIC" | "NLSTATICS" => {
                sol_type = SolutionType::NonlinearStatic106;
                report.record(ReportItem::exact(
                    "SOL",
                    Some("SOL 106".to_string()),
                    format!("Nonlinear static analysis (SOL {sol} -> SOL 106)"),
                ));
            }
            "108" | "SEDFREQ" | "DFREQ" => {
                sol_type = SolutionType::DirectFreqResponse108;
                report.record(ReportItem::exact(
                    "SOL",
                    Some("SOL 108".to_string()),
                    format!("Direct frequency response analysis (SOL {sol} -> SOL 108)"),
                ));
            }
            "111" | "SEMFREQ" | "MFREQ" => {
                sol_type = SolutionType::ModalFreqResponse111;
                report.record(ReportItem::exact(
                    "SOL",
                    Some("SOL 111".to_string()),
                    format!("Modal frequency response analysis (SOL {sol} -> SOL 111)"),
                ));
            }
            "109" | "SEDTRAN" | "DTRAN" => {
                sol_type = SolutionType::DirectTransient109;
                report.record(ReportItem::exact(
                    "SOL",
                    Some("SOL 109".to_string()),
                    format!("Direct transient response analysis (SOL {sol} -> SOL 109)"),
                ));
            }
            "112" | "SEMTRAN" | "MTRAN" => {
                sol_type = SolutionType::ModalTransient112;
                report.record(ReportItem::exact(
                    "SOL",
                    Some("SOL 112".to_string()),
                    format!("Modal transient response analysis (SOL {sol} -> SOL 112)"),
                ));
            }
            "153" | "SESTATHT" | "HEAT" | "STATHT" => {
                sol_type = SolutionType::Static101;
                thermal_mode = Some(ThermalAnalysisMode::Steady);
                report.record(ReportItem::exact(
                    "SOL",
                    Some("SOL 153".to_string()),
                    format!("Steady-state thermal conduction analysis (SOL {sol} -> SOL 153)"),
                ));
            }
            "159" | "SETRANHT" | "TRANHT" => {
                sol_type = SolutionType::Static101;
                thermal_mode = Some(ThermalAnalysisMode::Transient);
                report.record(ReportItem::exact(
                    "SOL",
                    Some("SOL 159".to_string()),
                    format!("Transient thermal conduction analysis (SOL {sol} -> SOL 159)"),
                ));
            }
            other => {
                report.record(ReportItem::unsupported_physics(
                    format!("SOL {other}"),
                    format!("NASTRAN solution sequence SOL {other} is not supported in Tier 1"),
                ));
            }
        }
    }

    // --- 2. Case Control ---
    let (case_title, subcases) = parse_case_control(&parsed.case_control, &mut report, &mut metadata);
    if let Some(title) = case_title {
        if !title.is_empty() {
            model_name = title.clone();
            metadata.insert("nastran.title".to_string(), title);
        }
    }

    // --- 3. Collect semantic comments ($ HMNAME / $ ANSA_NAME) ---
    let mut mat_names: HashMap<i64, Vec<String>> = HashMap::new();
    let mut prop_names: HashMap<i64, Vec<String>> = HashMap::new();
    let mut load_names: HashMap<i64, Vec<String>> = HashMap::new();
    let mut spc_names: HashMap<i64, Vec<String>> = HashMap::new();
    let mut group_names: Vec<SemanticName> = Vec::new();

    for sem in &parsed.semantic_names {
        let key = format!(
            "semantic.{}.{}.{}",
            sem.source_tag.to_ascii_lowercase(),
            sem.entity_kind.to_ascii_lowercase(),
            sem.external_id
        );
        metadata.insert(key, sem.name.clone());
        match sem.entity_kind.as_str() {
            "MAT" | "MAT1" | "MAT2" | "MAT8" | "MAT9" | "MATERIAL" => {
                mat_names.entry(sem.external_id).or_default().push(sem.name.clone());
            }
            "COMP" | "PROP" | "PSOLID" | "PSHELL" | "PCOMP" | "PCOMPG" | "PROPERTY" => {
                prop_names.entry(sem.external_id).or_default().push(sem.name.clone());
            }
            "LOADCOL" | "LOAD" | "FORCE" | "PLOAD4" => {
                load_names.entry(sem.external_id).or_default().push(sem.name.clone());
                spc_names.entry(sem.external_id).or_default().push(sem.name.clone());
            }
            "SPC" | "SPC1" | "MPC" => {
                spc_names.entry(sem.external_id).or_default().push(sem.name.clone());
            }
            _ => {
                group_names.push(sem.clone());
            }
        }
    }

    // --- 4. Parse Bulk Data cards into intermediate tables (order-independent) ---
    let mut raw_cords: BTreeMap<i64, RawCord2> = BTreeMap::new();
    let mut raw_cord1s: BTreeMap<i64, RawCord1> = BTreeMap::new();
    let mut raw_grdset: Option<RawGrdset> = None;
    let mut raw_baror: Option<RawBaror> = None;
    let mut raw_beamor: Option<RawBaror> = None;
    let mut raw_grids: Vec<RawGrid> = Vec::new();
    let mut raw_elems: Vec<RawElement> = Vec::new();
    let mut raw_materials: BTreeMap<i64, MaterialSpec> = BTreeMap::new();
    let mut incomplete_mat1s: BTreeMap<i64, (&'static str, Option<String>, usize)> = BTreeMap::new();
    let mut raw_properties: BTreeMap<i64, (i64, SectionSpec, Option<String>)> = BTreeMap::new();
    let mut raw_pshells: BTreeMap<i64, RawPshellSpec> = BTreeMap::new();
    let mut raw_pcomps: BTreeMap<i64, RawPcompSpec> = BTreeMap::new();
    let mut raw_psolid_formulations: BTreeMap<i64, Solid3DFormulation> = BTreeMap::new();
    let mut raw_psolid_cordm: BTreeMap<i64, i64> = BTreeMap::new();
    let mut raw_temps: Vec<RawTempEntry> = Vec::new();
    let mut raw_tempds: BTreeMap<i64, f64> = BTreeMap::new();
    let mut raw_tempp1s: Vec<RawTempp1Entry> = Vec::new();
    let mut raw_bsurfs: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut raw_bcbodies: BTreeMap<i64, RawBcBody> = BTreeMap::new();
    let mut raw_bctables: BTreeMap<i64, Vec<RawBcTablePair>> = BTreeMap::new();
    let mut raw_bsurfs_faces: BTreeMap<i64, Vec<(i64, [i64; 3])>> = BTreeMap::new();
    let mut raw_bctsets: BTreeMap<i64, Vec<RawBctSetPair>> = BTreeMap::new();
    let mut raw_bgsets: BTreeMap<i64, Vec<RawBctSetPair>> = BTreeMap::new();
    let mut raw_bctadds: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut raw_bgadds: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut raw_bctpara_tied: BTreeMap<i64, bool> = BTreeMap::new();
    let mut raw_tablem1s: BTreeMap<i64, Vec<(f64, f64)>> = BTreeMap::new();
    let mut raw_matt1s: BTreeMap<i64, RawMatt1> = BTreeMap::new();
    let mut raw_spcs: Vec<RawSpcEntry> = Vec::new();
    let mut raw_spc1s: Vec<RawSpc1Range> = Vec::new();
    let mut raw_spcadds: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut raw_mpcs: Vec<RawMpcEntry> = Vec::new();
    let mut raw_mpcadds: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut raw_rbe2s: Vec<RawRbe2> = Vec::new();
    let mut raw_rbe3s: Vec<RawRbe3> = Vec::new();
    let mut raw_spoints: BTreeSet<i64> = BTreeSet::new();
    let mut raw_pelas: BTreeMap<i64, RawPelas> = BTreeMap::new();
    let mut raw_celas: Vec<RawCelas> = Vec::new();
    let mut raw_pbush: BTreeMap<i64, RawPbush> = BTreeMap::new();
    let mut raw_cbush: Vec<RawCbush> = Vec::new();
    let mut raw_conm2s: Vec<RawConm2> = Vec::new();
    let mut raw_pmass: BTreeMap<i64, f64> = BTreeMap::new();
    let mut raw_cmass: Vec<RawCmass> = Vec::new();
    let mut raw_sloads: Vec<RawSload> = Vec::new();
    let mut raw_rforces: Vec<RawRforce> = Vec::new();
    let mut raw_forces: Vec<RawForceMoment> = Vec::new();
    let mut raw_directed_forces: Vec<RawDirectedForceMoment> = Vec::new();
    let mut raw_pload1s: Vec<RawPload1> = Vec::new();
    let mut raw_pload2s: Vec<RawPload2> = Vec::new();
    let mut raw_pload4s: Vec<RawPload4> = Vec::new();
    let mut raw_gravs: Vec<RawGrav> = Vec::new();
    let mut raw_load_combos: Vec<RawLoadCombo> = Vec::new();
    let mut eigen_methods: BTreeMap<u32, EigenMethodSpec> = BTreeMap::new();
    let mut frequency_tables: BTreeMap<u32, FrequencyTable> = BTreeMap::new();
    let mut table_d1s: BTreeMap<u32, TableD1> = BTreeMap::new();
    let mut raw_dareas: Vec<RawDarea> = Vec::new();
    let mut rload1s: Vec<Rload1> = Vec::new();
    let mut rload2s: Vec<Rload2> = Vec::new();
    let mut dload_combos: BTreeMap<u32, DloadCombo> = BTreeMap::new();
    let mut lseqs: Vec<LseqEntry> = Vec::new();
    let mut tabdmp1s: BTreeMap<u32, TabDmp1> = BTreeMap::new();
    let mut tsteps: BTreeMap<u32, TstepSpec> = BTreeMap::new();
    let mut tload1s: Vec<Tload1> = Vec::new();
    let mut tload2s: Vec<Tload2> = Vec::new();
    let mut nlparms: BTreeMap<u32, NlparmSpec> = BTreeMap::new();
    let mut raw_mats1s: BTreeMap<i64, RawMats1> = BTreeMap::new();
    let mut raw_suports: Vec<(i64, Vec<DofKind>)> = Vec::new();
    let mut raw_suport1s: BTreeMap<i64, Vec<(i64, Vec<DofKind>)>> = BTreeMap::new();
    let mut raw_mat4s: BTreeMap<i64, ThermalMaterialSpec> = BTreeMap::new();
    let mut raw_pconvs: BTreeMap<i64, i64> = BTreeMap::new();
    let mut raw_chbdyes: BTreeMap<i64, (i64, usize)> = BTreeMap::new();
    let mut raw_chbdygs: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut raw_convs: Vec<(i64, i64, i64)> = Vec::new(); // (eid, pconid, ta1_gid)
    let mut raw_qbdy1s: Vec<(i64, f64, Vec<i64>)> = Vec::new(); // (sid, q0, eids)

    for card in &parsed.bulk_cards {
        match card.name.as_str() {
            "CORD2R" | "CORD2C" | "CORD2S" => {
                let c = parse_cord2(card)?;
                raw_cords.insert(c.cid, c);
                report.record(
                    ReportItem::exact(
                        &card.name,
                        Some(format!("Frame({})", card.fields.first().cloned().unwrap_or_default())),
                        format!("Coordinate frame {}", card.name),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "CORD1R" | "CORD1C" | "CORD1S" => {
                let entries = parse_cord1(card)?;
                for c in entries {
                    let cid = c.cid;
                    raw_cord1s.insert(cid, c);
                    report.record(
                        ReportItem::exact(
                            &card.name,
                            Some(format!("Frame({cid})")),
                            format!("Grid-referenced coordinate frame {}", card.name),
                        )
                        .with_source(card.file.clone(), Some(card.line)),
                    );
                }
            }
            "BAROR" | "BEAMOR" => {
                match parse_baror_or_beamor(card)? {
                    Ok(spec) => {
                        if card.name == "BAROR" {
                            raw_baror = Some(spec);
                        } else {
                            raw_beamor = Some(spec);
                        }
                        report.record(
                            ReportItem::exact(&card.name, None, format!("Default {} PID/orientation/OFFT settings", if card.name == "BAROR" { "CBAR" } else { "CBEAM" }))
                                .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                    Err(msg) => {
                        report.record(
                            ReportItem::unsupported_physics(&card.name, msg)
                                .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                }
            }
            "GRDSET" => {
                let seid = opt_i64(card, 7)?.unwrap_or(0);
                if seid != 0 {
                    report.record(
                        ReportItem::unsupported_physics(
                            "GRDSET",
                            format!("GRDSET specifies non-zero superelement SEID={seid} (Fail-Closed)"),
                        )
                        .with_source(card.file.clone(), Some(card.line)),
                    );
                } else {
                    let cp = opt_i64(card, 1)?;
                    let cd = opt_i64(card, 5)?;
                    let ps_raw = card.fields.get(6).map(|s| s.trim()).unwrap_or("");
                    let ps = if ps_raw.is_empty() {
                        None
                    } else {
                        Some(parse_nastran_dofs(ps_raw, card)?)
                    };
                    raw_grdset = Some(RawGrdset { cp, cd, ps });
                    report.record(
                        ReportItem::exact("GRDSET", None, "Default GRID CP/CD/PS settings")
                            .with_source(card.file.clone(), Some(card.line)),
                    );
                }
            }
            "GRID" => {
                let g = parse_grid(card)?;
                raw_grids.push(g);
                report.record(
                    ReportItem::exact("GRID", None, "Grid point")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "CROD" => {
                let elem = parse_crod(card)?;
                let eid = elem.eid;
                raw_elems.push(elem);
                report.record(
                    ReportItem::exact("CROD", Some("Line2(Rod)".to_string()), format!("Element {eid} -> Line2 Rod"))
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "CONROD" => {
                let elem = parse_conrod(card)?;
                let eid = elem.eid;
                raw_elems.push(elem);
                report.record(
                    ReportItem::exact("CONROD", Some("Line2(Rod)".to_string()), format!("Element {eid} -> Line2 Rod (inline property)"))
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "CBAR" | "CBEAM" => {
                match parse_cbar_or_cbeam(card)? {
                    ElementParseOutcome::Supported { elem, item } => {
                        report.record(item.with_source(card.file.clone(), Some(card.line)));
                        raw_elems.push(elem);
                    }
                    ElementParseOutcome::UnsupportedPartialMidside { item } => {
                        report.record(item.with_source(card.file.clone(), Some(card.line)));
                    }
                }
            }
            "CTRIA3" | "CTRIA3K" | "CTRIAR" | "CTRIA6" | "CQUAD4" | "CQUAD4K" | "CQUADR"
            | "CQUAD8" | "CTETRA" | "CHEXA" | "CPENTA" | "CPYRAM" | "CPYRA" => {
                match parse_element(card)? {
                    ElementParseOutcome::Supported { elem, item } => {
                        report.record(item.with_source(card.file.clone(), Some(card.line)));
                        raw_elems.push(elem);
                    }
                    ElementParseOutcome::UnsupportedPartialMidside { item } => {
                        report.record(item.with_source(card.file.clone(), Some(card.line)));
                    }
                }
            }
            "SPOINT" => {
                let (singles, ranges) = parse_int_list_with_thru(&card.fields, card, false)?;
                for id in singles {
                    raw_spoints.insert(id);
                }
                for (s, e, step) in ranges {
                    let mut id = s;
                    while id <= e {
                        raw_spoints.insert(id);
                        id += step;
                    }
                }
                report.record(
                    ReportItem::exact("SPOINT", None, "Scalar point declaration")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "PELAS" => {
                let entries = parse_pelas(card)?;
                for (pid, p) in entries {
                    raw_pelas.insert(pid, p);
                }
                report.record(
                    ReportItem::exact("PELAS", None, "Scalar elastic spring property")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "CELAS1" | "CELAS2" | "CELAS3" | "CELAS4" => {
                let sp = parse_celas(card)?;
                let eid = sp.eid;
                raw_celas.push(sp);
                report.record(
                    ReportItem::exact(&card.name, Some(format!("Spring({eid})")), "Scalar elastic spring element")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "PBUSH" => {
                match parse_pbush(card)? {
                    Ok((pid, pb)) => {
                        raw_pbush.insert(pid, pb);
                        report.record(
                            ReportItem::exact("PBUSH", Some(format!("PBUSH({pid})")), "6-DOF generalized bushing property")
                                .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                    Err(msg) => {
                        report.record(
                            ReportItem::unsupported_physics("PBUSH", msg)
                                .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                }
            }
            "CBUSH" => {
                let cb = parse_cbush(card)?;
                let eid = cb.eid;
                raw_cbush.push(cb);
                report.record(
                    ReportItem::exact("CBUSH", Some(format!("CBUSH({eid})")), "6-DOF generalized bushing element")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "CONM2" => {
                let cm = parse_conm2(card)?;
                let eid = cm.eid;
                raw_conm2s.push(cm);
                report.record(
                    ReportItem::exact("CONM2", Some(format!("CONM2({eid})")), "Concentrated 6-DOF point mass")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "PMASS" => {
                let entries = parse_pmass(card)?;
                for (pid, m) in entries {
                    raw_pmass.insert(pid, m);
                }
                report.record(
                    ReportItem::exact("PMASS", None, "Scalar concentrated mass property")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "CMASS1" | "CMASS2" | "CMASS3" | "CMASS4" => {
                let cm = parse_cmass(card)?;
                let eid = cm.eid;
                raw_cmass.push(cm);
                report.record(
                    ReportItem::exact(&card.name, Some(format!("Mass({eid})")), "Scalar concentrated mass element")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "SLOAD" => {
                let entries = parse_sload(card)?;
                raw_sloads.extend(entries);
                report.record(
                    ReportItem::exact("SLOAD", None, "Scalar point load")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "RFORCE" => {
                let rf = parse_rforce(card)?;
                raw_rforces.push(rf);
                report.record(
                    ReportItem::exact("RFORCE", None, "Rotational centrifugal and angular acceleration load")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "MAT1" => {
                let (mid, mat, incomplete_reason) = parse_mat1(card, &mat_names)?;
                raw_materials.insert(mid, mat);
                if let Some(reason) = incomplete_reason {
                    incomplete_mat1s.insert(mid, (reason, card.file.clone(), card.line));
                } else {
                    report.record(
                        ReportItem::exact(
                            "MAT1",
                            Some(format!("Material({mid})")),
                            "Isotropic linear elastic material",
                        )
                        .with_source(card.file.clone(), Some(card.line)),
                    );
                }
            }
            "MAT8" => {
                let (mid, mat) = parse_mat8(card, &mat_names)?;
                raw_materials.insert(mid, mat);
                report.record(
                    ReportItem::exact(
                        "MAT8",
                        Some(format!("Material({mid})")),
                        "2D orthotropic plane-stress + transverse shear material",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "MAT2" => {
                let (mid, mat) = parse_mat2(card, &mat_names)?;
                raw_materials.insert(mid, mat);
                report.record(
                    ReportItem::exact(
                        "MAT2",
                        Some(format!("Material({mid})")),
                        "2D general anisotropic plane-stress material",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "MAT9" => {
                let (mid, mat) = parse_mat9(card, &mat_names)?;
                raw_materials.insert(mid, mat);
                report.record(
                    ReportItem::exact(
                        "MAT9",
                        Some(format!("Material({mid})")),
                        "3D general anisotropic linear elastic material",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "MAT4" => {
                let mid_ext = req_i64(card, 0, "MID")?;
                let k = opt_f64(card, 1)?.unwrap_or(0.0);
                let cp = opt_f64(card, 2)?.unwrap_or(0.0);
                let rho = opt_f64(card, 3)?.unwrap_or(1.0);
                let h = opt_f64(card, 4)?;
                let mid_u32 = u32::try_from(mid_ext).map_err(|_| {
                    DeckError::parse_error(
                        card.file.as_deref(),
                        card.line,
                        Some("MAT4"),
                        format!("MAT4 MID {mid_ext} must be non-negative u32"),
                    )
                })?;
                raw_mat4s.insert(
                    mid_ext,
                    ThermalMaterialSpec {
                        id: MaterialId(mid_u32),
                        conductivity: k,
                        specific_heat: cp,
                        density: rho,
                        convection_h: h,
                    },
                );
                report.record(
                    ReportItem::exact(
                        "MAT4",
                        Some(format!("ThermalMaterial({mid_ext})")),
                        "Isotropic heat-transfer material (MAT4)",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "PCONV" => {
                let pconid = req_i64(card, 0, "PCONID")?;
                let mid = req_i64(card, 1, "MID")?;
                raw_pconvs.insert(pconid, mid);
                report.record(
                    ReportItem::exact(
                        "PCONV",
                        Some(format!("PCONV({pconid})")),
                        "Thermal convection boundary property",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "CHBDYE" => {
                let eid = req_i64(card, 0, "EID")?;
                let eid2 = req_i64(card, 1, "EID2")?;
                let side = req_i64(card, 2, "SIDE")?;
                if side < 1 {
                    return Err(DeckError::parse_error(
                        card.file.as_deref(),
                        card.line,
                        Some("CHBDYE"),
                        format!("CHBDYE {eid} SIDE must be >= 1, got {side}"),
                    ));
                }
                raw_chbdyes.insert(eid, (eid2, (side - 1) as usize));
                report.record(
                    ReportItem::exact(
                        "CHBDYE",
                        Some(format!("CHBDYE({eid})")),
                        "Element-referenced thermal boundary surface element",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "CHBDYG" => {
                let eid = req_i64(card, 0, "EID")?;
                let mut gids = Vec::new();
                for f_idx in 8..card.fields.len() {
                    if let Some(g) = opt_i64(card, f_idx)? {
                        if g > 0 {
                            gids.push(g);
                        }
                    }
                }
                if gids.is_empty() {
                    for f_idx in 3..card.fields.len().min(8) {
                        if let Some(g) = opt_i64(card, f_idx)? {
                            if g > 0 {
                                gids.push(g);
                            }
                        }
                    }
                }
                raw_chbdygs.insert(eid, gids);
                report.record(
                    ReportItem::exact(
                        "CHBDYG",
                        Some(format!("CHBDYG({eid})")),
                        "Grid-referenced thermal boundary surface element",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "CONV" => {
                let eid = req_i64(card, 0, "EID")?;
                let pconid = req_i64(card, 1, "PCONID")?;
                let ta1 = opt_i64(card, 4)?.unwrap_or(0);
                raw_convs.push((eid, pconid, ta1));
                report.record(
                    ReportItem::exact(
                        "CONV",
                        Some(format!("CONV(EID={eid})")),
                        "Free convection Robin thermal boundary condition",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "QBDY1" => {
                let sid = req_i64(card, 0, "SID")?;
                let q0 = opt_f64(card, 1)?.unwrap_or(0.0);
                let mut eids = Vec::new();
                for f_idx in 2..card.fields.len() {
                    if let Some(e) = opt_i64(card, f_idx)? {
                        if e > 0 {
                            eids.push(e);
                        }
                    }
                }
                raw_qbdy1s.push((sid, q0, eids));
                report.record(
                    ReportItem::exact(
                        "QBDY1",
                        Some(format!("QBDY1(SID={sid})")),
                        "Uniform surface heat flux thermal load",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "PCOMP" => {
                let (pid, pcomp_spec) = parse_pcomp(card)?;
                let first_mid = pcomp_spec.plies[0].mid_ext;
                let n_plies = pcomp_spec.plies.len();
                let is_sym = pcomp_spec.symmetric;
                raw_pcomps.insert(pid, pcomp_spec);
                raw_properties.insert(
                    pid,
                    (
                        first_mid,
                        SectionSpec::CompositeShell {
                            z0: None,
                            plies: Vec::new(),
                            symmetric: is_sym,
                            nsm: 0.0,
                            tref: None,
                            k6rot: 100.0,
                            z_offset: 0.0,
                        },
                        None,
                    ),
                );
                report.record(
                    ReportItem::exact(
                        "PCOMP",
                        Some(format!("Property({pid})")),
                        format!(
                            "Composite laminate shell PCOMP ({n_plies} listed plies, sym={is_sym})"
                        ),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "PCOMPG" => {
                let (pid, pcomp_spec) = parse_pcompg(card)?;
                let first_mid = pcomp_spec.plies[0].mid_ext;
                let n_plies = pcomp_spec.plies.len();
                let is_sym = pcomp_spec.symmetric;
                raw_pcomps.insert(pid, pcomp_spec);
                raw_properties.insert(
                    pid,
                    (
                        first_mid,
                        SectionSpec::CompositeShell {
                            z0: None,
                            plies: Vec::new(),
                            symmetric: is_sym,
                            nsm: 0.0,
                            tref: None,
                            k6rot: 100.0,
                            z_offset: 0.0,
                        },
                        None,
                    ),
                );
                report.record(
                    ReportItem::exact(
                        "PCOMPG",
                        Some(format!("Property({pid})")),
                        format!(
                            "Composite laminate shell PCOMPG ({n_plies} listed plies, sym={is_sym})"
                        ),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "TEMP" => {
                let entries = parse_temp(card)?;
                raw_temps.extend(entries);
                report.record(
                    ReportItem::exact("TEMP", None, "Grid point temperature load")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "TEMPD" => {
                let entries = parse_tempd(card)?;
                for (sid, t) in entries {
                    raw_tempds.insert(sid, t);
                }
                report.record(
                    ReportItem::exact("TEMPD", None, "Default grid point temperature load")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "TEMPP1" => {
                let entry = parse_tempp1(card)?;
                raw_tempp1s.push(entry);
                report.record(
                    ReportItem::exact("TEMPP1", None, "Shell element thermal gradient load")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "PROD" => {
                let (pid, mid, section) = parse_prod(card)?;
                raw_properties.insert(pid, (mid, section, None));
                report.record(
                    ReportItem::exact("PROD", Some(format!("Property({pid})")), "1D rod property")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "PBAR" => {
                let (pid, mid, section) = parse_pbar(card)?;
                raw_properties.insert(pid, (mid, section, None));
                report.record(
                    ReportItem::exact("PBAR", Some(format!("Property({pid})")), "1D bar/beam property")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "PBARL" => {
                match parse_pbarl(card)? {
                    Ok((pid, mid, section, shape)) => {
                        raw_properties.insert(pid, (mid, section, None));
                        report.record(
                            ReportItem::exact(
                                "PBARL",
                                Some(format!("Property({pid})")),
                                format!("1D bar standard cross-section PBARL ({shape})"),
                            )
                            .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                    Err(msg) => {
                        report.record(
                            ReportItem::unsupported_physics("PBARL", msg)
                                .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                }
            }
            "PBEAM" => {
                match parse_pbeam(card)? {
                    Ok((pid, mid, section)) => {
                        raw_properties.insert(pid, (mid, section, None));
                        report.record(
                            ReportItem::exact(
                                "PBEAM",
                                Some(format!("Property({pid})")),
                                "Uniform 1D beam property (PBEAM)",
                            )
                            .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                    Err(msg) => {
                        report.record(
                            ReportItem::unsupported_physics("PBEAM", msg)
                                .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                }
            }
            "PBEAML" => {
                match parse_pbeaml(card)? {
                    Ok((pid, mid, section, shape)) => {
                        raw_properties.insert(pid, (mid, section, None));
                        report.record(
                            ReportItem::exact(
                                "PBEAML",
                                Some(format!("Property({pid})")),
                                format!("Uniform 1D beam standard cross-section PBEAML ({shape})"),
                            )
                            .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                    Err(msg) => {
                        report.record(
                            ReportItem::unsupported_physics("PBEAML", msg)
                                .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                }
            }
            "PSOLID" => {
                let pid = req_i64(card, 0, "PID")?;
                let mid = req_i64(card, 1, "MID")?;
                let cordm_opt = opt_i64(card, 2)?;
                let in_opt = card
                    .fields
                    .get(3)
                    .map(|s| s.trim().to_ascii_uppercase())
                    .unwrap_or_default();
                let isop_opt = card
                    .fields
                    .get(5)
                    .map(|s| s.trim().to_ascii_uppercase())
                    .unwrap_or_default();

                let in_is_bubble = matches!(in_opt.as_str(), "" | "0" | "BUBBLE");
                let in_is_full_net = matches!(in_opt.as_str(), "2" | "TWO" | "3" | "THREE");
                let isop_is_reduced = matches!(isop_opt.as_str(), "" | "0" | "REDUCED");
                let isop_is_full = matches!(isop_opt.as_str(), "1" | "FULL");

                let (formulation, item) = if in_is_bubble && isop_is_reduced {
                    (
                        Solid3DFormulation::Eas21,
                        ReportItem::exact(
                            "PSOLID",
                            Some(format!("Property({pid})")),
                            "3D solid property (MSC default IN=BUBBLE/ISOP=REDUCED -> Hex8 EAS-21)",
                        ),
                    )
                } else if in_is_bubble && isop_is_full {
                    (
                        Solid3DFormulation::IncompatibleBubble,
                        ReportItem::exact(
                            "PSOLID",
                            Some(format!("Property({pid})")),
                            "3D solid property (IN=BUBBLE/ISOP=FULL -> Hex8 Wilson-Taylor incompatible bubble)",
                        ),
                    )
                } else if (in_is_full_net && isop_is_full)
                    || (in_opt == "FULL" && (isop_opt.is_empty() || isop_is_full))
                {
                    (
                        Solid3DFormulation::Standard,
                        ReportItem::exact(
                            "PSOLID",
                            Some(format!("Property({pid})")),
                            "3D solid property (full isoparametric Gauss integration)",
                        ),
                    )
                } else {
                    (
                        Solid3DFormulation::Standard,
                        ReportItem::approximate(
                            "PSOLID",
                            Some(format!("Property({pid})")),
                            format!(
                                "3D solid property specifies non-standard integration combination (IN='{in_opt}', ISOP='{isop_opt}')"
                            ),
                            "Standard full isoparametric Gauss quadrature (2x2x2 Hex8, 3x3x3 Hex20, 4-pt Tet10) is used",
                            "Coarse-mesh bending stiffness may differ from reduced-without-bubble NASTRAN formulations",
                        ),
                    )
                };

                raw_properties.insert(pid, (mid, SectionSpec::Solid3D, None));
                raw_psolid_formulations.insert(pid, formulation);
                if let Some(cordm) = cordm_opt {
                    if cordm > 0 {
                        raw_psolid_cordm.insert(pid, cordm);
                    }
                }
                report.record(item.with_source(card.file.clone(), Some(card.line)));
            }
            "PSHELL" => {
                let pid = req_i64(card, 0, "PID")?;
                let mid1_opt = opt_i64(card, 1)?.filter(|&m| m > 0);
                let t = opt_f64(card, 2)?.unwrap_or(1.0);
                let mid2_opt = opt_i64(card, 3)?.filter(|&m| m > 0);
                let r12 = opt_f64(card, 4)?.unwrap_or(1.0);
                let mid3_opt = opt_i64(card, 5)?.filter(|&m| m > 0);
                let tst = opt_f64(card, 6)?.unwrap_or(5.0 / 6.0);
                let nsm = opt_f64(card, 7)?.unwrap_or(0.0);
                let z1 = opt_f64(card, 8)?;
                let z2 = opt_f64(card, 9)?;
                let mid4_opt = opt_i64(card, 10)?.filter(|&m| m > 0);

                if !t.is_finite() || t <= 0.0 {
                    report.record(
                        ReportItem::unsupported_physics(
                            "PSHELL",
                            format!(
                                "PSHELL (PID={pid}) specifies non-positive thickness T={t} (variable element thickness T1..T4 unsupported, Fail-Closed)"
                            ),
                        )
                        .with_source(card.file.clone(), Some(card.line)),
                    );
                } else if mid2_opt.is_some() || mid4_opt.is_some() {
                    let primary_mid = mid1_opt.or(mid2_opt).or(mid4_opt).unwrap_or(0);
                    raw_pshells.insert(
                        pid,
                        RawPshellSpec {
                            mid1: mid1_opt,
                            thickness: t,
                            mid2: mid2_opt,
                            bending_inertia_ratio: r12,
                            mid3: mid3_opt,
                            shear_thickness_ratio: tst,
                            mid4: mid4_opt,
                            nsm,
                            z1,
                            z2,
                        },
                    );
                    raw_properties.insert(
                        pid,
                        (
                            primary_mid,
                            SectionSpec::Shell {
                                thickness: t,
                                membrane_material_id: None,
                                bending_material_id: None,
                                bending_inertia_ratio: r12,
                                shear_material_id: None,
                                shear_thickness_ratio: tst,
                                coupling_material_id: None,
                                z1,
                                z2,
                                k6rot: 100.0,
                                z_offset: 0.0,
                                nsm,
                            },
                            None,
                        ),
                    );
                    let shear_desc = if mid3_opt.is_some() {
                        format!("Mindlin-Reissner shear (TS/T={tst:.4})")
                    } else {
                        "Kirchhoff thin-plate limit (MID3 blank)".to_string()
                    };
                    let coupling_desc = match mid4_opt {
                        Some(m4) => format!(", MID4={m4} coupling"),
                        None => String::new(),
                    };
                    report.record(
                        ReportItem::exact(
                            "PSHELL",
                            Some(format!("Property({pid})")),
                            format!(
                                "3D 6-DOF bending shell PSHELL (t={t}, MID1={mid1_opt:?}, MID2={mid2_opt:?}, 12I/T^3={r12}, {shear_desc}{coupling_desc})"
                            ),
                        )
                        .with_source(card.file.clone(), Some(card.line)),
                    );
                } else if let Some(mid1) = mid1_opt {
                    if mid3_opt.is_some() {
                        raw_properties.insert(
                            pid,
                            (mid1, SectionSpec::Solid2DPlaneStress { thickness: t }, None),
                        );
                        report.record(
                            ReportItem::unsupported_physics(
                                "PSHELL",
                                format!(
                                    "PSHELL (PID={pid}) specifies MID3={mid3_opt:?} without bending MID2 (Fail-Closed)"
                                ),
                            )
                            .with_source(card.file.clone(), Some(card.line)),
                        );
                    } else {
                        raw_properties.insert(
                            pid,
                            (mid1, SectionSpec::Solid2DPlaneStress { thickness: t }, None),
                        );
                        report.record(
                            ReportItem::equivalent(
                                "PSHELL",
                                Some(format!("Property({pid})")),
                                format!(
                                    "Membrane PSHELL (no MID2/MID3/MID4) mapped to Solid2DPlaneStress (t={t})"
                                ),
                            )
                            .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                } else {
                    report.record(
                        ReportItem::unsupported_physics(
                            "PSHELL",
                            format!(
                                "PSHELL (PID={pid}) defines neither MID1 nor MID2 (Fail-Closed)"
                            ),
                        )
                        .with_source(card.file.clone(), Some(card.line)),
                    );
                }
            }
            "SPC" => {
                let entries = parse_spc(card)?;
                raw_spcs.extend(entries);
                report.record(
                    ReportItem::exact("SPC", None, "Single-point constraint")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "SPC1" => {
                let entry = parse_spc1(card)?;
                raw_spc1s.push(entry);
                report.record(
                    ReportItem::exact("SPC1", None, "Single-point zero constraint set")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "SPCADD" => {
                let sid = req_i64(card, 0, "SID")?;
                let mut refs = Vec::new();
                for idx in 1..card.fields.len() {
                    if let Some(r) = opt_i64(card, idx)? {
                        refs.push(r);
                    }
                }
                raw_spcadds.entry(sid).or_default().extend(refs);
                report.record(
                    ReportItem::exact("SPCADD", Some(format!("SPCADD({sid})")), "Combined SPC set")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "SUPORT" => {
                let pairs = parse_suport_pairs(card, 0)?;
                raw_suports.extend(pairs);
                report.record(
                    ReportItem::exact(
                        "SUPORT",
                        None,
                        "Inertia relief global statically-determinate reference support DOFs",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "SUPORT1" => {
                let sid = req_i64(card, 0, "SID")?;
                let pairs = parse_suport_pairs(card, 1)?;
                raw_suport1s.entry(sid).or_default().extend(pairs);
                report.record(
                    ReportItem::exact(
                        "SUPORT1",
                        Some(format!("SUPORT1({sid})")),
                        "Inertia relief named reference support set",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "MPC" => {
                let entry = parse_mpc(card)?;
                raw_mpcs.push(entry);
                report.record(
                    ReportItem::exact("MPC", None, "Multi-point linear constraint")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "MPCADD" => {
                let sid = req_i64(card, 0, "SID")?;
                let mut refs = Vec::new();
                for idx in 1..card.fields.len() {
                    if let Some(r) = opt_i64(card, idx)? {
                        refs.push(r);
                    }
                }
                raw_mpcadds.entry(sid).or_default().extend(refs);
                report.record(
                    ReportItem::exact("MPCADD", Some(format!("MPCADD({sid})")), "Combined MPC set")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "RBE2" => {
                let entry = parse_rbe2(card)?;
                report.record(
                    ReportItem::equivalent(
                        "RBE2",
                        Some(format!("RBE2({})", entry.eid)),
                        "Rigid body element expanded to exact linearized kinematic C_m u = 0 rows",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
                raw_rbe2s.push(entry);
            }
            "RBE3" => {
                match parse_rbe3(card)? {
                    Ok(entry) => {
                        report.record(
                            ReportItem::equivalent(
                                "RBE3",
                                Some(format!("RBE3({})", entry.eid)),
                                "Weighted least-squares interpolation element expanded to exact C_m u = 0 rows",
                            )
                            .with_source(card.file.clone(), Some(card.line)),
                        );
                        raw_rbe3s.push(entry);
                    }
                    Err(msg) => {
                        report.record(
                            ReportItem::unsupported_physics("RBE3", msg)
                                .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                }
            }
            "FORCE" => {
                let f = parse_force_or_moment(card, false)?;
                raw_forces.push(f);
                report.record(
                    ReportItem::exact("FORCE", None, "Concentrated nodal force")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "FORCE1" => {
                let f = parse_directed_force_or_moment(card, false, false)?;
                raw_directed_forces.push(f);
                report.record(
                    ReportItem::exact("FORCE1", None, "Node-directed concentrated nodal force")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "EIGRL" => {
                let spec = parse_eigrl(card)?;
                let sid = spec.id;
                eigen_methods.insert(sid, spec);
                report.record(
                    ReportItem::exact(
                        "EIGRL",
                        Some(format!("EigenMethod({sid})")),
                        "Block Lanczos real eigenvalue extraction parameters (EIGRL)",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "EIGR" => {
                let spec = parse_eigr(card)?;
                let sid = spec.id;
                eigen_methods.insert(sid, spec);
                report.record(
                    ReportItem::exact(
                        "EIGR",
                        Some(format!("EigenMethod({sid})")),
                        "Real eigenvalue extraction parameters (EIGR -> Shift-Invert Lanczos)",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "EIGB" => {
                let spec = parse_eigb(card)?;
                let sid = spec.id;
                eigen_methods.insert(sid, spec);
                report.record(
                    ReportItem::exact(
                        "EIGB",
                        Some(format!("EigenMethod({sid})")),
                        "Linear buckling eigenvalue extraction parameters (EIGB)",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "FORCE2" => {
                let f = parse_directed_force_or_moment(card, false, true)?;
                raw_directed_forces.push(f);
                report.record(
                    ReportItem::exact("FORCE2", None, "Cross-product-directed concentrated nodal force")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "MOMENT" => {
                let m = parse_force_or_moment(card, true)?;
                raw_forces.push(m);
                report.record(
                    ReportItem::exact("MOMENT", None, "Concentrated nodal moment")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "MOMENT1" => {
                let m = parse_directed_force_or_moment(card, true, false)?;
                raw_directed_forces.push(m);
                report.record(
                    ReportItem::exact("MOMENT1", None, "Node-directed concentrated nodal moment")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "MOMENT2" => {
                let m = parse_directed_force_or_moment(card, true, true)?;
                raw_directed_forces.push(m);
                report.record(
                    ReportItem::exact("MOMENT2", None, "Cross-product-directed concentrated nodal moment")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "PLOAD1" => {
                let p = parse_pload1(card)?;
                raw_pload1s.push(p);
                report.record(
                    ReportItem::exact("PLOAD1", None, "1D distributed/concentrated beam line load")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "PLOAD2" => {
                let p = parse_pload2(card)?;
                raw_pload2s.push(p);
            }
            "PLOAD4" => {
                let p = parse_pload4(card)?;
                let unsupported_sorl = p
                    .sorl
                    .as_deref()
                    .map(|s| !s.eq_ignore_ascii_case("SURF"))
                    .unwrap_or(false);
                let unsupported_ldir = p.ldir.is_some();
                if unsupported_sorl || unsupported_ldir {
                    report.record(
                        ReportItem::unsupported_physics(
                            "PLOAD4",
                            format!(
                                "PLOAD4 {} uses unsupported SORL={:?} / LDIR={:?} option (Fail-Closed)",
                                p.sid, p.sorl, p.ldir
                            ),
                        )
                        .with_source(card.file.clone(), Some(card.line)),
                    );
                } else {
                    raw_pload4s.push(p);
                }
            }
            "GRAV" => {
                let g = parse_grav(card)?;
                raw_gravs.push(g);
                report.record(
                    ReportItem::exact("GRAV", None, "Gravity body force acceleration")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "LOAD" => {
                let lc = parse_load_combo(card)?;
                raw_load_combos.push(lc);
                report.record(
                    ReportItem::exact("LOAD", None, "Linear load combination")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "FREQ" => {
                let (sid, spec) = parse_freq(card)?;
                let entry = frequency_tables
                    .entry(sid)
                    .or_insert_with(|| FrequencyTable {
                        id: sid,
                        specs: Vec::new(),
                    });
                entry.specs.push(spec);
                report.record(
                    ReportItem::exact(
                        "FREQ",
                        Some(format!("FrequencyTable({sid})")),
                        "Explicit excitation frequency list",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "FREQ1" => {
                let (sid, spec) = parse_freq1(card)?;
                let entry = frequency_tables
                    .entry(sid)
                    .or_insert_with(|| FrequencyTable {
                        id: sid,
                        specs: Vec::new(),
                    });
                entry.specs.push(spec);
                report.record(
                    ReportItem::exact(
                        "FREQ1",
                        Some(format!("FrequencyTable({sid})")),
                        "Linear excitation frequency sweep",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "FREQ2" => {
                let (sid, spec) = parse_freq2(card)?;
                let entry = frequency_tables
                    .entry(sid)
                    .or_insert_with(|| FrequencyTable {
                        id: sid,
                        specs: Vec::new(),
                    });
                entry.specs.push(spec);
                report.record(
                    ReportItem::exact(
                        "FREQ2",
                        Some(format!("FrequencyTable({sid})")),
                        "Logarithmic excitation frequency sweep",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "TABLED1" => {
                let tbl = parse_tabled1(card)?;
                let tid = tbl.id;
                table_d1s.insert(tid, tbl);
                report.record(
                    ReportItem::exact(
                        "TABLED1",
                        Some(format!("TableD1({tid})")),
                        "Dynamic frequency-response tabular function",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "TABDMP1" => {
                let td = parse_tabdmp1(card)?;
                let tid = td.id;
                tabdmp1s.insert(tid, td);
                report.record(
                    ReportItem::exact(
                        "TABDMP1",
                        Some(format!("TabDmp1({tid})")),
                        "Modal damping vs frequency table",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "DAREA" => {
                let entries = parse_darea(card)?;
                raw_dareas.extend(entries);
                report.record(
                    ReportItem::exact("DAREA", None, "Dynamic load spatial scale factor")
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "RLOAD1" => {
                let rl = parse_rload1(card)?;
                let sid = rl.sid;
                rload1s.push(rl);
                report.record(
                    ReportItem::exact(
                        "RLOAD1",
                        Some(format!("Rload1({sid})")),
                        "Frequency-dependent dynamic load (real/imaginary form)",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "RLOAD2" => {
                let rl = parse_rload2(card)?;
                let sid = rl.sid;
                rload2s.push(rl);
                report.record(
                    ReportItem::exact(
                        "RLOAD2",
                        Some(format!("Rload2({sid})")),
                        "Frequency-dependent dynamic load (magnitude/phase form)",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "DLOAD" => {
                let dl = parse_dload_combo(card)?;
                let sid = dl.sid;
                dload_combos.insert(sid, dl);
                report.record(
                    ReportItem::exact(
                        "DLOAD",
                        Some(format!("DloadCombo({sid})")),
                        "Dynamic load linear combination",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "LSEQ" => {
                let ls = parse_lseq(card)?;
                let sid = ls.sid;
                lseqs.push(ls);
                report.record(
                    ReportItem::exact(
                        "LSEQ",
                        Some(format!("Lseq({sid})")),
                        "Static-to-dynamic spatial load set mapping",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "TSTEP" => {
                let ts = parse_tstep(card)?;
                let sid = ts.sid;
                tsteps
                    .entry(sid)
                    .and_modify(|existing| existing.segments.extend(ts.segments.iter().copied()))
                    .or_insert(ts);
                report.record(
                    ReportItem::exact(
                        "TSTEP",
                        Some(format!("TstepSpec({sid})")),
                        "Transient time-step integration schedule",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "TLOAD1" => {
                let tl = parse_tload1(card)?;
                let sid = tl.sid;
                let load_type = tl.load_type;
                tload1s.push(tl);
                if load_type != DynamicLoadType::Load {
                    report.record(
                        ReportItem::unsupported_physics(
                            "TLOAD1 (enforced motion)",
                            format!(
                                "TLOAD1 {sid} with TYPE={load_type:?} (enforced displacement/velocity/acceleration) is unsupported (Fail-Closed)"
                            ),
                        )
                        .with_source(card.file.clone(), Some(card.line)),
                    );
                } else {
                    report.record(
                        ReportItem::exact(
                            "TLOAD1",
                            Some(format!("Tload1({sid})")),
                            "Time-dependent tabular dynamic load",
                        )
                        .with_source(card.file.clone(), Some(card.line)),
                    );
                }
            }
            "TLOAD2" => {
                let tl = parse_tload2(card)?;
                let sid = tl.sid;
                let load_type = tl.load_type;
                tload2s.push(tl);
                if load_type != DynamicLoadType::Load {
                    report.record(
                        ReportItem::unsupported_physics(
                            "TLOAD2 (enforced motion)",
                            format!(
                                "TLOAD2 {sid} with TYPE={load_type:?} (enforced displacement/velocity/acceleration) is unsupported (Fail-Closed)"
                            ),
                        )
                        .with_source(card.file.clone(), Some(card.line)),
                    );
                } else {
                    report.record(
                        ReportItem::exact(
                            "TLOAD2",
                            Some(format!("Tload2({sid})")),
                            "Time-dependent analytic dynamic load",
                        )
                        .with_source(card.file.clone(), Some(card.line)),
                    );
                }
            }
            "MATS1" => {
                match parse_mats1(card)? {
                    Ok(m1) => {
                        let mid = m1.mid;
                        raw_mats1s.insert(mid, m1);
                        report.record(
                            ReportItem::exact(
                                "MATS1",
                                Some(format!("J2Plastic({mid})")),
                                "Associative von Mises (J2) elastoplastic material extension",
                            )
                            .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                    Err(reason) => {
                        report.record(
                            ReportItem::unsupported_physics("MATS1", reason)
                                .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                }
            }
            "PARAM" => {
                classify_param_card(card, &mut report, &mut metadata);
            }
            "DEBUG" => {
                report.record(
                    ReportItem::ignored_non_physical(
                        "DEBUG",
                        "MYSTRAN diagnostic debug print switch card ignored",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "PLOTEL" => {
                report.record(
                    ReportItem::ignored_non_physical(
                        "PLOTEL",
                        "Display-only dummy plotting element ignored",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "NLPARM" => {
                let nlp = parse_nlparm(card)?;
                let id = nlp.id;
                nlparms.insert(id, nlp);
                metadata.insert(format!("nastran.nlparm.{id}"), card.fields.join(","));
                report.record(
                    ReportItem::exact(
                        "NLPARM",
                        Some(format!("NlparmSpec({id})")),
                        "Nonlinear static iteration control parameters",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "BSURF" => {
                let sid = req_i64(card, 0, "ID")?;
                let mut eids = Vec::new();
                let mut i = 1usize;
                while i < card.fields.len() {
                    let tok = card.fields[i].trim();
                    if tok.is_empty() {
                        i += 1;
                        continue;
                    }
                    if tok.eq_ignore_ascii_case("THRU") {
                        if let (Some(&start), Some(end_raw)) = (eids.last(), card.fields.get(i + 1)) {
                            if let Ok(end) = parse_nastran_i64(end_raw) {
                                for e in (start + 1)..=end {
                                    eids.push(e);
                                }
                                i += 2;
                                continue;
                            }
                        }
                    }
                    if let Ok(eid) = parse_nastran_i64(tok) {
                        eids.push(eid);
                    }
                    i += 1;
                }
                let n = eids.len();
                raw_bsurfs.entry(sid).or_default().extend(eids);
                report.record(
                    ReportItem::exact(
                        "BSURF",
                        Some(format!("BSURF({sid}, {n} elems)")),
                        "MSC NASTRAN contact body element surface definition",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "BCBODY" => {
                let bid = req_i64(card, 0, "BID")?;
                let bsid = opt_i64(card, 3)?.unwrap_or(bid);
                let fric = opt_f64(card, 5)?.unwrap_or(0.0).max(0.0);
                raw_bcbodies.insert(bid, RawBcBody { bsid, fric });
                report.record(
                    ReportItem::exact(
                        "BCBODY",
                        Some(format!("BCBODY({bid}, BSURF={bsid}, mu={fric})")),
                        "MSC NASTRAN deformable 3D contact body",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "BCTABLE" => {
                let tid = req_i64(card, 0, "ID")?;
                let mut pairs = Vec::new();
                let mut cur_slave: Option<(i64, Option<f64>, Option<f64>, bool)> = None;
                let mut i = 1usize;
                while i < card.fields.len() {
                    let tok = card.fields[i].trim().to_ascii_uppercase();
                    if tok == "SLAVE" {
                        let sbid = opt_i64(card, i + 1)?.unwrap_or(0);
                        let error_tol = opt_f64(card, i + 2)?.filter(|v| v.is_finite() && *v > 0.0);
                        let fric = opt_f64(card, i + 4)?.filter(|v| v.is_finite() && *v >= 0.0);
                        let glued = opt_i64(card, i + 6)?.is_some_and(|v| v > 0);
                        cur_slave = Some((sbid, error_tol, fric, glued));
                        i += 2;
                        continue;
                    }
                    if tok == "MASTERS" {
                        if let Some((sbid, error_tol, fric, glued)) = cur_slave {
                            let mut j = i + 1;
                            while j < card.fields.len() {
                                let mtok = card.fields[j].trim();
                                if mtok.eq_ignore_ascii_case("SLAVE")
                                    || mtok.eq_ignore_ascii_case("MASTERS")
                                {
                                    break;
                                }
                                if let Ok(mbid) = parse_nastran_i64(mtok) {
                                    pairs.push(RawBcTablePair {
                                        slave_bid: sbid,
                                        master_bid: mbid,
                                        fric,
                                        error_tol,
                                        glued,
                                    });
                                }
                                j += 1;
                            }
                            i = j;
                            continue;
                        }
                    }
                    i += 1;
                }
                let np = pairs.len();
                raw_bctables.entry(tid).or_default().extend(pairs);
                report.record(
                    ReportItem::exact(
                        "BCTABLE",
                        Some(format!("BCTABLE({tid}, {np} pair(s))")),
                        "MSC NASTRAN contact pair table",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "BSURFS" => {
                let sid = req_i64(card, 0, "ID")?;
                let mut faces = Vec::new();
                // First line has ID at field 0, blanks at 1..3, then groups of (EID, G1, G2, G3) starting at field 3.
                // Continuation lines are padded to multiples of 8 fields, each holding two 4-tuples (EID, G1, G2, G3).
                let mut idx = 3usize;
                while idx + 3 < card.fields.len() {
                    let f0 = card.fields[idx].trim();
                    if f0.is_empty() {
                        idx += 1;
                        continue;
                    }
                    if let (Ok(eid), Ok(g1), Ok(g2), Ok(g3)) = (
                        parse_nastran_i64(f0),
                        parse_nastran_i64(card.fields[idx + 1].trim()),
                        parse_nastran_i64(card.fields[idx + 2].trim()),
                        parse_nastran_i64(card.fields[idx + 3].trim()),
                    ) {
                        faces.push((eid, [g1, g2, g3]));
                        idx += 4;
                    } else {
                        idx += 1;
                    }
                }
                let nf = faces.len();
                raw_bsurfs_faces.entry(sid).or_default().extend(faces);
                report.record(
                    ReportItem::exact(
                        "BSURFS",
                        Some(format!("BSURFS({sid}, {nf} faces)")),
                        "NX NASTRAN solid element face contact region",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "BCRPARA" => {
                let rid = req_i64(card, 0, "CRID")?;
                report.record(
                    ReportItem::exact(
                        "BCRPARA",
                        Some(format!("BCRPARA({rid})")),
                        "NX NASTRAN contact region parameters",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "BCTSET" => {
                let sid = req_i64(card, 0, "CSID")?;
                let mut idx = 1usize;
                let mut count = 0usize;
                while idx + 1 < card.fields.len() {
                    let s_raw = card.fields[idx].trim();
                    let t_raw = card.fields[idx + 1].trim();
                    if !s_raw.is_empty() && !t_raw.is_empty() {
                        if let (Ok(src_id), Ok(tgt_id)) =
                            (parse_nastran_i64(s_raw), parse_nastran_i64(t_raw))
                        {
                            let fric = opt_f64(card, idx + 2)?.unwrap_or(0.0).max(0.0);
                            raw_bctsets.entry(sid).or_default().push(RawBctSetPair {
                                src_id,
                                tgt_id,
                                fric,
                            });
                            count += 1;
                        }
                    }
                    idx += 7;
                }
                report.record(
                    ReportItem::exact(
                        "BCTSET",
                        Some(format!("BCTSET({sid}, {count} pair(s))")),
                        "NX NASTRAN surface-to-surface contact/tie set",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "BCTPARA" | "BCTPARM" => {
                let pid = req_i64(card, 0, "CSID")?;
                let mut tied = false;
                let mut idx = 1usize;
                while idx + 1 < card.fields.len() {
                    let key = card.fields[idx].trim().to_ascii_uppercase();
                    let val = card.fields[idx + 1].trim();
                    if key == "TIED" && parse_nastran_i64(val).ok() == Some(1) {
                        tied = true;
                    }
                    if key == "TYPE" && parse_nastran_i64(val).ok() == Some(2) {
                        tied = true;
                    }
                    idx += 2;
                }
                raw_bctpara_tied.insert(pid, tied);
                report.record(
                    ReportItem::exact(
                        card.name.clone(),
                        Some(format!("{}({pid}, tied={tied})", card.name)),
                        "Simcenter/NX NASTRAN contact set parameters",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "BGSET" => {
                let sid = req_i64(card, 0, "GSID")?;
                let mut idx = 1usize;
                let mut count = 0usize;
                while idx + 1 < card.fields.len() {
                    let s_raw = card.fields[idx].trim();
                    let t_raw = card.fields[idx + 1].trim();
                    if !s_raw.is_empty() && !t_raw.is_empty() {
                        if let (Ok(src_id), Ok(tgt_id)) =
                            (parse_nastran_i64(s_raw), parse_nastran_i64(t_raw))
                        {
                            raw_bgsets.entry(sid).or_default().push(RawBctSetPair {
                                src_id,
                                tgt_id,
                                fric: 0.0,
                            });
                            count += 1;
                        }
                    }
                    idx += 7;
                }
                report.record(
                    ReportItem::exact(
                        "BGSET",
                        Some(format!("BGSET({sid}, {count} pair(s))")),
                        "Simcenter/NX NASTRAN surface-to-surface glue set (*TIE)",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "BGPARM" => {
                let pid = req_i64(card, 0, "GPID")?;
                report.record(
                    ReportItem::exact(
                        "BGPARM",
                        Some(format!("BGPARM({pid})")),
                        "Simcenter/NX NASTRAN glue parameter card",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "BCTADD" | "BGADD" => {
                let sid = req_i64(card, 0, "SID")?;
                let mut members = Vec::new();
                for f in card.fields.iter().skip(1) {
                    let t = f.trim();
                    if !t.is_empty() {
                        if let Ok(mid) = parse_nastran_i64(t) {
                            members.push(mid);
                        }
                    }
                }
                if card.name == "BGADD" {
                    raw_bgadds.entry(sid).or_default().extend(members.iter().copied());
                } else {
                    raw_bctadds.entry(sid).or_default().extend(members.iter().copied());
                }
                report.record(
                    ReportItem::exact(
                        card.name.clone(),
                        Some(format!("{}({sid}, {} sets)", card.name, members.len())),
                        "Simcenter/NX NASTRAN contact/glue set union",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "BLSEG" => {
                let sid = req_i64(card, 0, "ID")?;
                report.record(
                    ReportItem::exact(
                        "BLSEG",
                        Some(format!("BLSEG({sid})")),
                        "Simcenter/NX NASTRAN 2D boundary line segment contact region",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "TABLEM1" => {
                let tbl = parse_tabled1(card)?;
                let tid = i64::from(tbl.id);
                raw_tablem1s.insert(tid, tbl.points);
                report.record(
                    ReportItem::exact(
                        "TABLEM1",
                        Some(format!("TABLEM1({tid})")),
                        "Temperature-dependent material property table",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "MATT1" => {
                let mid = req_i64(card, 0, "MID")?;
                raw_matt1s.insert(
                    mid,
                    RawMatt1 {
                        mid,
                        t_e: opt_i64(card, 1)?,
                        t_g: opt_i64(card, 2)?,
                        t_nu: opt_i64(card, 3)?,
                        t_rho: opt_i64(card, 4)?,
                        t_a: opt_i64(card, 5)?,
                        file: card.file.clone(),
                        line: card.line,
                    },
                );
            }
            "MDLPRM" => {
                // `MDLPRM` carries key-value pairs `(NAME1, VAL1, NAME2, VAL2, ...)`.
                // Pure output/format switches (e.g., `MDLPRM,HDF5,1`) are non-physical and safely
                // ignored; any unrecognized or physics-affecting key remains Fail-Closed.
                let mut idx = 0usize;
                let mut had_any_key = false;
                while idx < card.fields.len() {
                    let key = card.fields[idx].trim().to_ascii_uppercase();
                    if key.is_empty() {
                        idx += 2;
                        continue;
                    }
                    had_any_key = true;
                    let val = card
                        .fields
                        .get(idx + 1)
                        .map(|s| s.trim().to_ascii_uppercase())
                        .unwrap_or_default();
                    if matches!(
                        key.as_str(),
                        "HDF5"
                            | "HDF5OUT"
                            | "HDF5COMP"
                            | "HDF5MTX"
                            | "HDF5PREC"
                            | "HDF5XDB"
                            | "PRTMAXIM"
                    ) {
                        report.record(
                            ReportItem::ignored_non_physical(
                                format!("MDLPRM,{key}"),
                                format!(
                                    "Non-physical output format directive MDLPRM,{key},{val} ignored"
                                ),
                            )
                            .with_source(card.file.clone(), Some(card.line)),
                        );
                    } else {
                        report.record(
                            ReportItem::unsupported_physics(
                                format!("MDLPRM,{key}"),
                                format!(
                                    "Unsupported physics-affecting MDLPRM,{key},{val} (Fail-Closed)"
                                ),
                            )
                            .with_source(card.file.clone(), Some(card.line)),
                        );
                    }
                    idx += 2;
                }
                if !had_any_key {
                    report.record(
                        ReportItem::ignored_non_physical(
                            "MDLPRM",
                            "Empty MDLPRM card ignored",
                        )
                        .with_source(card.file.clone(), Some(card.line)),
                    );
                }
            }
            other => {
                report.record(
                    ReportItem::unsupported_physics(
                        other,
                        format!(
                            "Unsupported NASTRAN bulk card `{other}` (Fail-Closed: cannot prove physics-neutral)"
                        ),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
        }
    }

    // Classify single-constant MAT1 cards (E-only or G-only) now that all properties are known.
    // Per NASTRAN QRG, E-only MAT1 is valid for 1D rods/bars without torsion or shear flexibility;
    // 2D/3D continuum properties (PSOLID/PSHELL) and 1D members requiring G (J>0 or K1/K2) Fail-Closed!
    for (mid, (reason, file, line)) in incomplete_mat1s {
        let is_e_only = reason.starts_with("E-only");
        let mut bad_pids: Vec<i64> = Vec::new();
        for (&pid, (prop_mid, section, _)) in &raw_properties {
            if *prop_mid != mid {
                continue;
            }
            let ok_for_single_const = match &section {
                SectionSpec::Rod {
                    torsional_constant, ..
                } => is_e_only && *torsional_constant == 0.0,
                SectionSpec::Beam { j, k1, k2, .. } => {
                    is_e_only && *j == 0.0 && k1.is_none() && k2.is_none()
                }
                _ => false,
            };
            if !ok_for_single_const {
                bad_pids.push(pid);
            }
        }
        for el in &raw_elems {
            if let Some((cmid, SectionSpec::Rod { torsional_constant, .. })) = &el.conrod_prop {
                if *cmid == mid && !(is_e_only && *torsional_constant == 0.0) {
                    bad_pids.push(el.eid);
                }
            }
        }
        for (&pid, ps) in &raw_pshells {
            if (ps.mid1 == Some(mid)
                || ps.mid2 == Some(mid)
                || ps.mid3 == Some(mid)
                || ps.mid4 == Some(mid))
                && !bad_pids.contains(&pid)
            {
                bad_pids.push(pid);
            }
        }
        for (&pid, pc) in &raw_pcomps {
            if pc.plies.iter().any(|p| p.mid_ext == mid) && !bad_pids.contains(&pid) {
                bad_pids.push(pid);
            }
        }
        if !bad_pids.is_empty() {
            report.record(
                ReportItem::unsupported_physics(
                    "MAT1",
                    format!(
                        "MAT1 {mid} defines only {reason}, which is insufficient for property/element ID(s) {bad_pids:?} requiring both (E, G/nu) (Fail-Closed)"
                    ),
                )
                .with_source(file, Some(line)),
            );
        } else {
            report.record(
                ReportItem::equivalent(
                    "MAT1",
                    Some(format!("Material({mid})")),
                    format!("Single-constant MAT1 ({reason}); valid for 1D axial/Euler-Bernoulli members without torsion/shear"),
                )
                .with_source(file, Some(line)),
            );
        }
    }

    // Build element type + property lookup for deferred PLOAD2 / PLOAD4 classification.
    let raw_elem_info: BTreeMap<i64, (CellType, i64)> = raw_elems
        .iter()
        .map(|e| (e.eid, (e.cell_type, e.pid)))
        .collect();
    let is_bending_shell_elem = |eid: i64| -> bool {
        raw_elem_info
            .get(&eid)
            .map(|&(ct, pid)| {
                ct.dimension() == 2
                    && (raw_pshells.contains_key(&pid) || raw_pcomps.contains_key(&pid))
            })
            .unwrap_or(false)
    };

    // Classify deferred PLOAD2 cards (expanding `THRU` ranges) now that all elements & PSHELLs are known.
    let mut supported_pload2s: Vec<(i64, f64, i64, Option<String>, usize)> = Vec::new();
    for pl2 in raw_pload2s {
        let mut target_eids: Vec<i64> = Vec::new();
        let mut seen_eids: BTreeSet<i64> = BTreeSet::new();
        for &eid in &pl2.eids {
            if seen_eids.insert(eid) {
                target_eids.push(eid);
            }
        }
        for &(start_e, end_e, step) in &pl2.eid_ranges {
            for (&eid, _) in raw_elem_info.range(start_e..=end_e) {
                if (eid - start_e) % step == 0 && seen_eids.insert(eid) {
                    target_eids.push(eid);
                }
            }
        }
        let non_shell_eid = target_eids
            .iter()
            .copied()
            .find(|&eid| !is_bending_shell_elem(eid));
        if let Some(bad_eid) = non_shell_eid {
            report.record(
                ReportItem::unsupported_physics(
                    "PLOAD2",
                    format!(
                        "PLOAD2 {} targets non-bending-shell element {} (requires bending PSHELL, Fail-Closed)",
                        pl2.sid, bad_eid
                    ),
                )
                .with_source(pl2.file.clone(), Some(pl2.line)),
            );
        } else {
            report.record(
                ReportItem::exact("PLOAD2", None, "Uniform shell normal surface pressure")
                    .with_source(pl2.file.clone(), Some(pl2.line)),
            );
            for eid in target_eids {
                supported_pload2s.push((pl2.sid, pl2.pressure, eid, pl2.file.clone(), pl2.line));
            }
        }
    }

    // Classify deferred PLOAD4 cards (expanding Format 2 `THRU EID2` ranges) now that all elements
    // (order-independent) are known.
    let mut supported_pload4s: Vec<RawPload4> = Vec::with_capacity(raw_pload4s.len());
    for pl in raw_pload4s {
        let target_eids: Vec<i64> = if let Some(eid2) = pl.eid_end {
            let matched: Vec<i64> = raw_elem_info
                .range(pl.eid..=eid2)
                .map(|(&eid, _)| eid)
                .collect();
            if matched.is_empty() && report.unsupported_physics_count == 0 {
                vec![pl.eid]
            } else {
                matched
            }
        } else {
            vec![pl.eid]
        };

        let first_unsupported_2d = target_eids.iter().copied().find(|&eid| {
            raw_elem_info
                .get(&eid)
                .map(|&(ct, _)| {
                    ct.dimension() == 2
                        && pl.g1.is_none()
                        && pl.g34.is_none()
                        && !is_bending_shell_elem(eid)
                })
                .unwrap_or(false)
        });
        if let Some(eid_2d) = first_unsupported_2d {
            report.record(
                ReportItem::unsupported_physics(
                    "PLOAD4",
                    format!(
                        "PLOAD4 {} applies out-of-plane surface pressure to 2D membrane element {} (requires bending PSHELL, Fail-Closed)",
                        pl.sid, eid_2d
                    ),
                )
                .with_source(pl.file.clone(), Some(pl.line)),
            );
        } else {
            let is_non_uniform = !(pl.pressures[0] == pl.pressures[1]
                && pl.pressures[1] == pl.pressures[2]
                && pl.pressures[2] == pl.pressures[3]);
            let msg = if is_non_uniform {
                "Exact corner-varying isoparametric face/shell pressure traction"
            } else {
                "Face/shell pressure traction"
            };
            report.record(
                ReportItem::exact("PLOAD4", None, msg)
                    .with_source(pl.file.clone(), Some(pl.line)),
            );
            for eid in target_eids {
                supported_pload4s.push(RawPload4 {
                    eid,
                    eid_end: None,
                    ..pl.clone()
                });
            }
        }
    }

    // Evaluate MATT1 temperature-dependent material tables when temperature is uniform (TEMPD only).
    if !raw_matt1s.is_empty() {
        let has_varying_temp = !raw_temps.is_empty() || !raw_tempp1s.is_empty();
        let uniform_t_init: Option<f64> = subcases
            .iter()
            .filter_map(|sc| sc.temp_init)
            .find_map(|tid| raw_tempds.get(&tid).copied())
            .or_else(|| raw_tempds.values().next().copied());
        let eval_table = |pts: &[(f64, f64)], t: f64| -> Option<f64> {
            if pts.is_empty() {
                return None;
            }
            if t <= pts[0].0 {
                return Some(pts[0].1);
            }
            for w in pts.windows(2) {
                if t >= w[0].0 && t <= w[1].0 {
                    let denom = (w[1].0 - w[0].0).max(1e-30);
                    let alpha = (t - w[0].0) / denom;
                    return Some(w[0].1 + alpha * (w[1].1 - w[0].1));
                }
            }
            Some(pts.last().unwrap().1)
        };
        for m in raw_matt1s.values() {
            if has_varying_temp || uniform_t_init.is_none() {
                report.record(
                    ReportItem::unsupported_physics(
                        "MATT1",
                        format!(
                            "Temperature-dependent MATT1({}) with spatially varying temperature is unsupported (Fail-Closed)",
                            m.mid
                        ),
                    )
                    .with_source(m.file.clone(), Some(m.line)),
                );
            } else if let (Some(t0), Some(mat)) = (uniform_t_init, raw_materials.get_mut(&m.mid)) {
                if let Some(val) = m.t_e.and_then(|tid| raw_tablem1s.get(&tid)).and_then(|pts| eval_table(pts, t0)) {
                    mat.params.insert("E".to_string(), val);
                }
                if let Some(val) = m.t_nu.and_then(|tid| raw_tablem1s.get(&tid)).and_then(|pts| eval_table(pts, t0)) {
                    mat.params.insert("nu".to_string(), val);
                }
                if let Some(val) = m.t_rho.and_then(|tid| raw_tablem1s.get(&tid)).and_then(|pts| eval_table(pts, t0)) {
                    mat.params.insert("rho".to_string(), val);
                }
                if let Some(val) = m.t_a.and_then(|tid| raw_tablem1s.get(&tid)).and_then(|pts| eval_table(pts, t0)) {
                    mat.params.insert("alpha".to_string(), val);
                }
                if let Some(val) = m.t_g.and_then(|tid| raw_tablem1s.get(&tid)).and_then(|pts| eval_table(pts, t0)) {
                    mat.params.insert("G".to_string(), val);
                } else if let (Some(&e), Some(&nu)) = (mat.params.get("E"), mat.params.get("nu")) {
                    mat.params.insert("G".to_string(), e / (2.0 * (1.0 + nu)));
                }
                report.record(
                    ReportItem::exact(
                        "MATT1",
                        Some(format!("MAT1({}) @ T={t0}", m.mid)),
                        "Evaluated MATT1/TABLEM1 material properties at uniform initial temperature TEMPD",
                    )
                    .with_source(m.file.clone(), Some(m.line)),
                );
            }
        }
    }

    // --- 5. Fail-Closed gate on UnsupportedPhysics ---
    let unconfirmed = report.evaluate_unsupported_physics(&options.downgrade_confirmations);
    if !unconfirmed.is_empty() && options.fail_on_unsupported_physics {
        return Err(DeckError::unsupported_physics_blocked(unconfirmed));
    }

    // --- 6 & 7. Joint Topological Resolution of CORD2*, CORD1*, and GRID nodes ---
    // Handles arbitrary dependencies: CORD2 -> GRID -> CORD1 -> GRID -> CORD1 ...
    let mut frames: BTreeMap<FrameId, LocalFrame> = BTreeMap::new();
    frames.insert(FrameId(0), LocalFrame::global());
    let mut ext_cid_to_frame: HashMap<i64, FrameId> = HashMap::new();
    ext_cid_to_frame.insert(0, FrameId(0));

    let (resolved_frames, resolved_grid_xyz) =
        resolve_frames_and_grids(&raw_cords, &raw_cord1s, &raw_grids, raw_grdset.as_ref())?;
    for (cid, frame) in resolved_frames {
        let fid = FrameId(u32::try_from(cid).map_err(|_| {
            DeckError::InvalidModel(format!("CORD CID {cid} must be non-negative u32"))
        })?);
        frames.insert(
            fid,
            LocalFrame {
                id: fid,
                ..frame
            },
        );
        ext_cid_to_frame.insert(cid, fid);
    }

    raw_grids.sort_by_key(|g| g.gid);
    let mut coords = Vec::with_capacity(raw_grids.len());
    let mut external_ids = ExternalIdMap::default();
    let mut node_frames: BTreeMap<NodeId, FrameId> = BTreeMap::new();
    let mut raw_grid_ps: Vec<(NodeId, DofKind)> = Vec::new();

    for g in &raw_grids {
        if external_ids.node_ext_to_int.contains_key(&g.gid) {
            return Err(DeckError::parse_error(
                g.file.as_deref(),
                g.line,
                Some("GRID"),
                format!("duplicate GRID ID {}", g.gid),
            ));
        }
        let cd = g
            .cd
            .or_else(|| raw_grdset.as_ref().and_then(|gs| gs.cd))
            .unwrap_or(0);
        let ps_slice: &[DofKind] = g
            .ps
            .as_deref()
            .or_else(|| raw_grdset.as_ref().and_then(|gs| gs.ps.as_deref()))
            .unwrap_or(&[]);

        let global_xyz = resolved_grid_xyz[&g.gid];

        let nid = NodeId(coords.len());
        coords.push(global_xyz);
        external_ids.node_int_to_ext.push(g.gid);
        external_ids.node_ext_to_int.insert(g.gid, nid);

        if cd != 0 {
            let cd_fid = *ext_cid_to_frame.get(&cd).ok_or_else(|| {
                DeckError::parse_error(
                    g.file.as_deref(),
                    g.line,
                    Some("GRID"),
                    format!("GRID {} references undefined CD frame {}", g.gid, cd),
                )
            })?;
            node_frames.insert(nid, cd_fid);
        }
        for &dof in ps_slice {
            raw_grid_ps.push((nid, dof));
        }
    }

    // Register SPOINT scalar points as synthetic nodes at the origin (1 DOF: DofKind::Tx).
    let mut scalar_points: Vec<NodeId> = Vec::with_capacity(raw_spoints.len());
    for &spid in &raw_spoints {
        if !external_ids.node_ext_to_int.contains_key(&spid) {
            let nid = NodeId(coords.len());
            coords.push([0.0, 0.0, 0.0]);
            external_ids.node_int_to_ext.push(spid);
            external_ids.node_ext_to_int.insert(spid, nid);
            scalar_points.push(nid);
        }
    }

    // --- 8. Resolve Materials & Properties ---
    let mut materials: BTreeMap<MaterialId, MaterialSpec> = BTreeMap::new();
    for (ext_mid, mut mat) in raw_materials {
        let mid = MaterialId(u32::try_from(ext_mid).map_err(|_| {
            DeckError::InvalidModel(format!("MAT1 MID {ext_mid} must be non-negative u32"))
        })?);
        mat.id = mid;
        if let Some(m1) = raw_mats1s.get(&ext_mid) {
            mat.model_plugin_id = J2_PLASTIC_PLUGIN_ID.to_string();
            mat.params.insert("sigma_y".to_string(), m1.limit1);
            mat.params.insert("H".to_string(), m1.h);
        }
        external_ids.mat_int_to_ext.insert(mid, ext_mid);
        external_ids.mat_ext_to_int.insert(ext_mid, mid);
        materials.insert(mid, mat);
    }
    // Pure thermal MAT4-only materials (no matching MAT1) get a minimal MaterialSpec stub
    // carrying thermal params so PSOLID/PSHELL material ID resolution & CaseIR::validate succeed!
    for (&ext_mid, tmat) in &raw_mat4s {
        if !external_ids.mat_ext_to_int.contains_key(&ext_mid) {
            let mid = tmat.id;
            let mut params = BTreeMap::new();
            params.insert("E".to_string(), 1.0);
            params.insert("nu".to_string(), 0.0);
            params.insert("k".to_string(), tmat.conductivity);
            params.insert("cp".to_string(), tmat.specific_heat);
            params.insert("rho".to_string(), tmat.density);
            if let Some(h) = tmat.convection_h {
                params.insert("h".to_string(), h);
            }
            let mat = MaterialSpec {
                id: mid,
                name: format!("MAT4_{ext_mid}"),
                model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
                params,
                aliases: vec![format!("MAT4_{ext_mid}")],
            };
            external_ids.mat_int_to_ext.insert(mid, ext_mid);
            external_ids.mat_ext_to_int.insert(ext_mid, mid);
            materials.insert(mid, mat);
        }
    }

    for (ext_mid, m1) in &raw_mats1s {
        if !external_ids.mat_ext_to_int.contains_key(ext_mid) {
            return Err(DeckError::parse_error(
                m1.file.as_deref(),
                m1.line,
                Some("MATS1"),
                format!("MATS1 references undefined MAT1 MID {ext_mid}"),
            ));
        }
    }

    let k6rot_value: f64 = metadata
        .get("nastran.param.K6ROT")
        .and_then(|s| parse_nastran_f64(s).ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(100.0);

    let quad4_formulation = match metadata
        .get("nastran.param.QUAD4TYP")
        .map(|s| s.trim().to_ascii_uppercase())
        .as_deref()
    {
        Some("MITC4") => Quad4Formulation::Mitc4,
        Some("MITC4+") => Quad4Formulation::Mitc4Plus,
        Some("MIN4") => Quad4Formulation::Min4,
        Some("MIN4T") => Quad4Formulation::Min4T,
        _ => Quad4Formulation::Default,
    };

    let mut properties: BTreeMap<PropertyId, PropertySpec> = BTreeMap::new();
    let mut prop_nsm: BTreeMap<PropertyId, f64> = BTreeMap::new();
    for (ext_pid, (ext_mid, mut section, _)) in raw_properties {
        let pid = PropertyId(u32::try_from(ext_pid).map_err(|_| {
            DeckError::InvalidModel(format!("Property PID {ext_pid} must be non-negative u32"))
        })?);
        let mid = *external_ids.mat_ext_to_int.get(&ext_mid).ok_or_else(|| {
            DeckError::InvalidModel(format!(
                "Property PID {ext_pid} references undefined MAT1 MID {ext_mid}"
            ))
        })?;
        if let Some(ps) = raw_pshells.get(&ext_pid) {
            let m1 = match ps.mid1 {
                Some(m) => Some(*external_ids.mat_ext_to_int.get(&m).ok_or_else(|| {
                    DeckError::InvalidModel(format!(
                        "PSHELL PID {ext_pid} references undefined MID1 {m}"
                    ))
                })?),
                None => None,
            };
            let m2 = match ps.mid2 {
                Some(m) => Some(*external_ids.mat_ext_to_int.get(&m).ok_or_else(|| {
                    DeckError::InvalidModel(format!(
                        "PSHELL PID {ext_pid} references undefined MID2 {m}"
                    ))
                })?),
                None => None,
            };
            let m3 = match ps.mid3 {
                Some(m) => Some(*external_ids.mat_ext_to_int.get(&m).ok_or_else(|| {
                    DeckError::InvalidModel(format!(
                        "PSHELL PID {ext_pid} references undefined MID3 {m}"
                    ))
                })?),
                None => None,
            };
            let m4 = match ps.mid4 {
                Some(m) => Some(*external_ids.mat_ext_to_int.get(&m).ok_or_else(|| {
                    DeckError::InvalidModel(format!(
                        "PSHELL PID {ext_pid} references undefined MID4 {m}"
                    ))
                })?),
                None => None,
            };
            section = SectionSpec::Shell {
                thickness: ps.thickness,
                membrane_material_id: m1,
                bending_material_id: m2,
                bending_inertia_ratio: ps.bending_inertia_ratio,
                shear_material_id: m3,
                shear_thickness_ratio: ps.shear_thickness_ratio,
                coupling_material_id: m4,
                z1: ps.z1,
                z2: ps.z2,
                k6rot: k6rot_value,
                z_offset: 0.0,
                nsm: ps.nsm,
            };
            if ps.nsm > 0.0 {
                prop_nsm.insert(pid, ps.nsm);
            }
        } else if let Some(pc) = raw_pcomps.get(&ext_pid) {
            let mut plies = Vec::with_capacity(pc.plies.len());
            for (k, rp) in pc.plies.iter().enumerate() {
                let pmid = *external_ids.mat_ext_to_int.get(&rp.mid_ext).ok_or_else(|| {
                    DeckError::InvalidModel(format!(
                        "PCOMP/PCOMPG PID {ext_pid} ply {} references undefined MID {}",
                        k + 1,
                        rp.mid_ext
                    ))
                })?;
                plies.push(CompositePly {
                    material_id: pmid,
                    thickness: rp.thickness,
                    theta_deg: rp.theta_deg,
                    sout: rp.sout,
                });
            }
            section = SectionSpec::CompositeShell {
                z0: pc.z0,
                plies,
                symmetric: pc.symmetric,
                nsm: pc.nsm,
                tref: pc.tref,
                k6rot: k6rot_value,
                z_offset: 0.0,
            };
        }
        let names = prop_names.get(&ext_pid);
        let (name, aliases) = match names {
            Some(list) if !list.is_empty() => (list[0].clone(), list[1..].to_vec()),
            _ => (format!("PROP_{ext_pid}"), Vec::new()),
        };
        external_ids.prop_int_to_ext.insert(pid, ext_pid);
        external_ids.prop_ext_to_int.insert(ext_pid, pid);
        properties.insert(
            pid,
            PropertySpec {
                id: pid,
                name,
                material_id: mid,
                section,
                aliases,
            },
        );
    }

    // --- 9. Resolve Elements into (CellType, PropertyId) SoA ElementBlocks with VTK permutation ---
    raw_elems.sort_by_key(|e| e.eid);
    let mut blocks_map: BTreeMap<(CellType, PropertyId), ElementBlock> = BTreeMap::new();
    let mut elem_lookup: HashMap<i64, (ElemId, CellType, PropertyId, Vec<NodeId>)> = HashMap::new();
    let mut prop_elems: BTreeMap<PropertyId, Vec<ElemId>> = BTreeMap::new();
    // Track per-(ext_pid, z_offset_bits, is_kirchhoff, has_drilling_dof) property variants cleanly
    // without mutating base PropertyIds when all elements share the same variant.
    let mut next_synth_pid = properties.keys().map(|p| p.0).max().unwrap_or(0) + 1;
    let mut base_pid_first_variant: HashMap<PropertyId, (u64, bool, bool)> = HashMap::new();
    let mut shell_variant_pids: HashMap<(PropertyId, u64, bool, bool), PropertyId> =
        HashMap::new();

    for el in &raw_elems {
        if external_ids.elem_ext_to_int.contains_key(&el.eid) {
            return Err(DeckError::parse_error(
                el.file.as_deref(),
                el.line,
                Some(&el.card_name),
                format!("duplicate element ID {}", el.eid),
            ));
        }
        let resolved_ext_pid = if let Some(baux) = el.beam_aux {
            if baux.pid_explicit {
                el.pid
            } else {
                let default_or = if el.card_name == "CBEAM" {
                    raw_beamor.as_ref()
                } else {
                    raw_baror.as_ref()
                };
                default_or.and_then(|b| b.pid).unwrap_or(el.eid)
            }
        } else {
            el.pid
        };

        let base_pid = if let Some((mid_ext, section)) = &el.conrod_prop {
            let mid = *external_ids.mat_ext_to_int.get(mid_ext).ok_or_else(|| {
                DeckError::parse_error(
                    el.file.as_deref(),
                    el.line,
                    Some("CONROD"),
                    format!("CONROD {} references undefined MAT1 MID {mid_ext}", el.eid),
                )
            })?;
            let spid = PropertyId(next_synth_pid);
            next_synth_pid += 1;
            properties.insert(
                spid,
                PropertySpec {
                    id: spid,
                    name: format!("CONROD_{}", el.eid),
                    material_id: mid,
                    section: section.clone(),
                    aliases: Vec::new(),
                },
            );
            spid
        } else {
            *external_ids.prop_ext_to_int.get(&resolved_ext_pid).ok_or_else(|| {
                DeckError::parse_error(
                    el.file.as_deref(),
                    el.line,
                    Some(&el.card_name),
                    format!(
                        "Element {} references undefined property PID {}",
                        el.eid, resolved_ext_pid
                    ),
                )
            })?
        };

        let pid = if properties[&base_pid].section.is_shell()
            && (el.z_offset != 0.0 || el.is_kirchhoff || el.has_drilling_dof)
        {
            let key_variant = (el.z_offset.to_bits(), el.is_kirchhoff, el.has_drilling_dof);
            if let Some(&first_v) = base_pid_first_variant.get(&base_pid) {
                if first_v == key_variant {
                    base_pid
                } else {
                    *shell_variant_pids
                        .entry((base_pid, key_variant.0, key_variant.1, key_variant.2))
                        .or_insert_with(|| {
                            let spid = PropertyId(next_synth_pid);
                            next_synth_pid += 1;
                            let mut pspec = properties[&base_pid].clone();
                            pspec.id = spid;
                            match &mut pspec.section {
                                SectionSpec::Shell {
                                    z_offset,
                                    shear_material_id,
                                    k6rot,
                                    ..
                                } => {
                                    *z_offset = el.z_offset;
                                    if el.is_kirchhoff {
                                        *shear_material_id = None;
                                    }
                                    if el.has_drilling_dof && *k6rot <= 0.0 {
                                        *k6rot = 100.0;
                                    }
                                }
                                SectionSpec::CompositeShell {
                                    z_offset, k6rot, ..
                                } => {
                                    *z_offset = el.z_offset;
                                    if el.has_drilling_dof && *k6rot <= 0.0 {
                                        *k6rot = 100.0;
                                    }
                                }
                                _ => {}
                            }
                            if let Some(&nsm_v) = prop_nsm.get(&base_pid) {
                                prop_nsm.insert(spid, nsm_v);
                            }
                            properties.insert(spid, pspec);
                            spid
                        })
                }
            } else {
                base_pid_first_variant.insert(base_pid, key_variant);
                if let Some(pspec) = properties.get_mut(&base_pid) {
                    match &mut pspec.section {
                        SectionSpec::Shell {
                            z_offset,
                            shear_material_id,
                            k6rot,
                            ..
                        } => {
                            *z_offset = el.z_offset;
                            if el.is_kirchhoff {
                                *shear_material_id = None;
                            }
                            if el.has_drilling_dof && *k6rot <= 0.0 {
                                *k6rot = 100.0;
                            }
                        }
                        SectionSpec::CompositeShell {
                            z_offset, k6rot, ..
                        } => {
                            *z_offset = el.z_offset;
                            if el.has_drilling_dof && *k6rot <= 0.0 {
                                *k6rot = 100.0;
                            }
                        }
                        _ => {}
                    }
                }
                base_pid
            }
        } else {
            if properties[&base_pid].section.is_shell() {
                base_pid_first_variant
                    .entry(base_pid)
                    .or_insert((0.0_f64.to_bits(), false, false));
            }
            base_pid
        };

        let mut raw_node_ids = Vec::with_capacity(el.nodes_ext.len());
        for &gid in &el.nodes_ext {
            let nid = external_ids.internal_node_id(gid).ok_or_else(|| {
                DeckError::parse_error(
                    el.file.as_deref(),
                    el.line,
                    Some(&el.card_name),
                    format!("Element {} references undefined GRID {}", el.eid, gid),
                )
            })?;
            raw_node_ids.push(nid);
        }

        let perm = nastran_to_vtk_perm(el.cell_type);
        let vtk_nodes = apply_permutation(&raw_node_ids, perm);

        let elem_id = ElemId(external_ids.elem_int_to_ext.len());
        external_ids.elem_int_to_ext.push(el.eid);
        external_ids.elem_ext_to_int.insert(el.eid, elem_id);

        let cordm_fid = if let Some(&cordm_cid) = raw_psolid_cordm.get(&el.pid) {
            Some(*ext_cid_to_frame.get(&cordm_cid).ok_or_else(|| {
                DeckError::parse_error(
                    el.file.as_deref(),
                    el.line,
                    Some(&el.card_name),
                    format!(
                        "PSOLID {} references undefined CORDM coordinate system {}",
                        el.pid, cordm_cid
                    ),
                )
            })?)
        } else {
            None
        };

        let resolved_shell_orient = match el.shell_orient {
            RawShellOrient::ThetaDeg(deg) => ShellMaterialOrientation::ThetaDeg(deg),
            RawShellOrient::Mcid(cid) => {
                let fid = *ext_cid_to_frame.get(&cid).ok_or_else(|| {
                    DeckError::parse_error(
                        el.file.as_deref(),
                        el.line,
                        Some(&el.card_name),
                        format!(
                            "{} {} references undefined MCID coordinate system {}",
                            el.card_name, el.eid, cid
                        ),
                    )
                })?;
                ShellMaterialOrientation::Frame(fid)
            }
        };

        let block = blocks_map.entry((el.cell_type, pid)).or_insert_with(|| {
            let mut blk = ElementBlock::new(el.cell_type, pid);
            if matches!(el.cell_type, CellType::Hex8 | CellType::Wedge6) {
                if let Some(&formulation) = raw_psolid_formulations.get(&el.pid) {
                    blk.solid3d_formulation = formulation;
                }
            }
            if el.cell_type == CellType::Quad4 {
                blk.quad4_formulation = quad4_formulation;
            }
            if let Some(fid) = cordm_fid {
                blk.material_frame_id = Some(fid);
            }
            blk
        });
        if let Some(baux) = el.beam_aux {
            let default_or = if el.card_name == "CBEAM" {
                raw_beamor.as_ref()
            } else {
                raw_baror.as_ref()
            };
            let orient = baux
                .orient
                .or_else(|| default_or.and_then(|b| b.orient))
                .ok_or_else(|| {
                    DeckError::parse_error(
                        el.file.as_deref(),
                        el.line,
                        Some(&el.card_name),
                        format!(
                            "{} {} missing orientation vector (X1,X2,X3) or G0 (and no BAROR/BEAMOR default)",
                            el.card_name, el.eid
                        ),
                    )
                })?;
            let offt = baux
                .offt
                .or_else(|| default_or.and_then(|b| b.offt))
                .unwrap_or(['G', 'G', 'G']);

            let na = vtk_nodes[0];
            let nb = vtk_nodes[1];
            let basis_a = node_frames
                .get(&na)
                .map(|fid| frames[fid].basis_at(coords[na.0]))
                .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
            let basis_b = node_frames
                .get(&nb)
                .map(|fid| frames[fid].basis_at(coords[nb.0]))
                .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

            let v_orient = match orient {
                RawBeamOrient::Node(g0) => {
                    let n0 = external_ids.internal_node_id(g0).ok_or_else(|| {
                        DeckError::parse_error(
                            el.file.as_deref(),
                            el.line,
                            Some(&el.card_name),
                            format!(
                                "{} {} references undefined orientation GRID G0={}",
                                el.card_name, el.eid, g0
                            ),
                        )
                    })?;
                    sub3(coords[n0.0], coords[na.0])
                }
                RawBeamOrient::Vec(v_raw) => match offt[0] {
                    'B' => v_raw,
                    'G' => rotate_vector(&basis_a, v_raw),
                    _ => v_raw,
                },
            };

            let elem_basis_init = || -> [[f64; 3]; 3] {
                let e1 = normalize3(sub3(coords[nb.0], coords[na.0])).unwrap_or([1.0, 0.0, 0.0]);
                let e3 = normalize3(cross3(e1, v_orient)).unwrap_or([0.0, 0.0, 1.0]);
                let e2 = cross3(e3, e1);
                [e1, e2, e3]
            };

            let wa = match offt[1] {
                'B' => baux.wa,
                'G' => rotate_vector(&basis_a, baux.wa),
                'O' => rotate_vector(&elem_basis_init(), baux.wa),
                _ => baux.wa,
            };
            let wb = match offt[2] {
                'B' => baux.wb,
                'G' => rotate_vector(&basis_b, baux.wb),
                'O' => rotate_vector(&elem_basis_init(), baux.wb),
                _ => baux.wb,
            };
            block.push_line2_element(
                elem_id,
                [na, nb],
                Line2ElementAux {
                    v_orient,
                    pa: baux.pa,
                    pb: baux.pb,
                    wa,
                    wb,
                },
            )?;
        } else if el.cell_type.dimension() == 2 {
            block.push_shell_element_with_orient(elem_id, &vtk_nodes, resolved_shell_orient)?;
        } else {
            block.push_element(elem_id, &vtk_nodes)?;
        }

        prop_elems.entry(pid).or_default().push(elem_id);
        elem_lookup.insert(el.eid, (elem_id, el.cell_type, pid, vtk_nodes));
    }

    let blocks: Vec<ElementBlock> = blocks_map.into_values().collect();

    // Re-check Fail-Closed gate for geometry-dependent UnsupportedPhysics (e.g. curved 3D CQUAD8).
    let unconfirmed_geom = report.evaluate_unsupported_physics(&options.downgrade_confirmations);
    if !unconfirmed_geom.is_empty() && options.fail_on_unsupported_physics {
        return Err(DeckError::unsupported_physics_blocked(unconfirmed_geom));
    }

    // Build PhysicalGroups from named properties ($ HMNAME COMP / $ ANSA_NAME) + extra groups.
    let mut groups: Vec<PhysicalGroup> = Vec::new();
    let mut next_group_id = 1u32;
    for (pid, elems) in &prop_elems {
        if let Some(pspec) = properties.get(pid) {
            groups.push(PhysicalGroup {
                id: GroupId(next_group_id),
                name: pspec.name.clone(),
                aliases: pspec.aliases.clone(),
                nodes: Vec::new(),
                elements: elems.clone(),
            });
            next_group_id += 1;
        }
    }
    for sem in group_names {
        groups.push(PhysicalGroup {
            id: GroupId(next_group_id),
            name: sem.name,
            aliases: vec![format!("{}_{}", sem.entity_kind, sem.external_id)],
            nodes: Vec::new(),
            elements: Vec::new(),
        });
        next_group_id += 1;
    }

    let mesh = MeshIR {
        coords,
        blocks,
        groups,
        frames,
        node_frames,
        external_ids,
        units_tag: None,
    };

    // --- 9b. Resolve Discrete Elements (CELAS1-4, CBUSH, CONM2, CMASS1-4) ---
    let mut next_discrete_elem_idx = mesh.external_ids.elem_int_to_ext.len();
    let mut alloc_discrete_eid = || -> ElemId {
        let id = ElemId(next_discrete_elem_idx);
        next_discrete_elem_idx += 1;
        id
    };

    let mut springs: Vec<ScalarSpringElement> = Vec::with_capacity(raw_celas.len());
    for sp in &raw_celas {
        let (stiffness, ge, s_coeff) = if let Some(k) = sp.inline_k {
            (k, sp.ge, sp.s)
        } else {
            let pid = sp.pid.unwrap_or(sp.eid);
            let p = raw_pelas.get(&pid).ok_or_else(|| {
                DeckError::parse_error(
                    sp.file.as_deref(),
                    sp.line,
                    Some(sp.card_name),
                    format!("{} {} references undefined PELAS PID {pid}", sp.card_name, sp.eid),
                )
            })?;
            (p.k, p.ge, p.s)
        };
        let n1 = mesh.external_ids.internal_node_id(sp.g1).ok_or_else(|| {
            DeckError::parse_error(
                sp.file.as_deref(),
                sp.line,
                Some(sp.card_name),
                format!("{} {} references undefined G1/S1 {}", sp.card_name, sp.eid, sp.g1),
            )
        })?;
        let d1 = if sp.is_scalar_point || raw_spoints.contains(&sp.g1) {
            DofKind::Tx
        } else {
            sp.c1.ok_or_else(|| {
                DeckError::parse_error(
                    sp.file.as_deref(),
                    sp.line,
                    Some(sp.card_name),
                    format!("{} {} missing component C1 for GRID {}", sp.card_name, sp.eid, sp.g1),
                )
            })?
        };
        let node2 = match sp.g2 {
            Some(g2) if g2 != 0 => {
                let n2 = mesh.external_ids.internal_node_id(g2).ok_or_else(|| {
                    DeckError::parse_error(
                        sp.file.as_deref(),
                        sp.line,
                        Some(sp.card_name),
                        format!("{} {} references undefined G2/S2 {g2}", sp.card_name, sp.eid),
                    )
                })?;
                let d2 = if sp.is_scalar_point || raw_spoints.contains(&g2) {
                    DofKind::Tx
                } else {
                    sp.c2.ok_or_else(|| {
                        DeckError::parse_error(
                            sp.file.as_deref(),
                            sp.line,
                            Some(sp.card_name),
                            format!("{} {} missing component C2 for GRID {g2}", sp.card_name, sp.eid),
                        )
                    })?
                };
                Some((n2, d2))
            }
            _ => None,
        };
        springs.push(ScalarSpringElement {
            id: alloc_discrete_eid(),
            node1: n1,
            dof1: d1,
            node2,
            stiffness,
            stress_coeff: s_coeff,
            damping: ge,
        });
    }

    let mut bushings: Vec<BushingElement> = Vec::with_capacity(raw_cbush.len());
    for cb in &raw_cbush {
        let pb = raw_pbush.get(&cb.pid).ok_or_else(|| {
            DeckError::parse_error(
                cb.file.as_deref(),
                cb.line,
                Some("CBUSH"),
                format!("CBUSH {} references undefined PBUSH PID {}", cb.eid, cb.pid),
            )
        })?;
        let na = mesh.external_ids.internal_node_id(cb.ga).ok_or_else(|| {
            DeckError::parse_error(
                cb.file.as_deref(),
                cb.line,
                Some("CBUSH"),
                format!("CBUSH {} references undefined GA {}", cb.eid, cb.ga),
            )
        })?;
        let nb_opt = match cb.gb {
            Some(gb) if gb != 0 => Some(mesh.external_ids.internal_node_id(gb).ok_or_else(|| {
                DeckError::parse_error(
                    cb.file.as_deref(),
                    cb.line,
                    Some("CBUSH"),
                    format!("CBUSH {} references undefined GB {gb}", cb.eid),
                )
            })?),
            _ => None,
        };
        let xa = mesh.coord(na);
        let xb_opt = nb_opt.map(|nb| mesh.coord(nb));

        // Spring location x_s per NASTRAN QRG CBUSH:
        // - OCID == -1 (default): x_s = (1 - S) x_A + S x_B (or x_A if grounded).
        // - OCID >= 0: x_s = x_A + Q_{OCID}(x_A) * [S1, S2, S3].
        let xs = if cb.ocid >= 0 {
            let ofid = *ext_cid_to_frame.get(&cb.ocid).ok_or_else(|| {
                DeckError::parse_error(
                    cb.file.as_deref(),
                    cb.line,
                    Some("CBUSH"),
                    format!("CBUSH {} references undefined OCID {}", cb.eid, cb.ocid),
                )
            })?;
            let obasis = mesh.frames[&ofid].basis_at(xa);
            let off = rotate_vector(&obasis, cb.s_vec);
            [xa[0] + off[0], xa[1] + off[1], xa[2] + off[2]]
        } else if let Some(xb) = xb_opt {
            let s = cb.s;
            [
                (1.0 - s) * xa[0] + s * xb[0],
                (1.0 - s) * xa[1] + s * xb[1],
                (1.0 - s) * xa[2] + s * xb[2],
            ]
        } else {
            xa
        };

        // Element coordinate frame Q_e = [e1, e2, e3]:
        // - Explicit CID >= 0: frame(CID).basis_at(x_s)
        // - Else: along e1 = normalize(x_B - x_A) with orientation vector G0 / (X1..X3 in GA's CD)
        let axes = if let Some(cid) = cb.cid {
            let fid = *ext_cid_to_frame.get(&cid).ok_or_else(|| {
                DeckError::parse_error(
                    cb.file.as_deref(),
                    cb.line,
                    Some("CBUSH"),
                    format!("CBUSH {} references undefined CID {cid}", cb.eid),
                )
            })?;
            mesh.frames[&fid].basis_at(xs)
        } else if let Some(xb) = xb_opt {
            let d = sub3(xb, xa);
            if let Some(e1) = normalize3(d) {
                let basis_a = mesh
                    .node_frames
                    .get(&na)
                    .map(|fid| mesh.frames[fid].basis_at(xa))
                    .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
                let v_orient = match cb.orient {
                    Some(RawBeamOrient::Node(g0)) => {
                        let n0 = mesh.external_ids.internal_node_id(g0).ok_or_else(|| {
                            DeckError::parse_error(
                                cb.file.as_deref(),
                                cb.line,
                                Some("CBUSH"),
                                format!("CBUSH {} references undefined G0 {g0}", cb.eid),
                            )
                        })?;
                        sub3(mesh.coord(n0), xa)
                    }
                    Some(RawBeamOrient::Vec(v_raw)) => rotate_vector(&basis_a, v_raw),
                    None => {
                        // Fallback perpendicular vector when neither CID nor orientation vector is given.
                        if e1[0].abs() < 0.9 {
                            [1.0, 0.0, 0.0]
                        } else {
                            [0.0, 1.0, 0.0]
                        }
                    }
                };
                let e3 = normalize3(cross3(e1, v_orient)).ok_or_else(|| {
                    DeckError::parse_error(
                        cb.file.as_deref(),
                        cb.line,
                        Some("CBUSH"),
                        format!("CBUSH {} orientation vector is collinear with GA-GB axis", cb.eid),
                    )
                })?;
                let e2 = cross3(e3, e1);
                [e1, e2, e3]
            } else {
                LocalFrame::global().axes
            }
        } else {
            LocalFrame::global().axes
        };

        let offset_a = sub3(xs, xa);
        let offset_b = xb_opt.map(|xb| sub3(xs, xb)).unwrap_or([0.0; 3]);
        bushings.push(BushingElement {
            id: alloc_discrete_eid(),
            node_a: na,
            node_b: nb_opt,
            stiffness: pb.k,
            axes,
            offset_a,
            offset_b,
            damping: pb.b,
            mass: pb.mass,
        });
    }

    let mut point_masses: Vec<PointMassElement> = Vec::with_capacity(raw_conm2s.len());
    for cm in &raw_conm2s {
        let nid = mesh.external_ids.internal_node_id(cm.gid).ok_or_else(|| {
            DeckError::parse_error(
                cm.file.as_deref(),
                cm.line,
                Some("CONM2"),
                format!("CONM2 {} references undefined GRID {}", cm.eid, cm.gid),
            )
        })?;
        let x_node = mesh.coord(nid);
        // NASTRAN QRG CONM2:
        // - CID == -1: (X1, X2, X3) are basic global coordinates of CG directly; inertia in basic frame.
        // - CID >= 0: (X1, X2, X3) is offset vector from grid G in CID; inertia in CID frame.
        let (offset_global, q_cid) = if cm.cid == -1 {
            (sub3(cm.x, x_node), LocalFrame::global().axes)
        } else {
            let fid = *ext_cid_to_frame.get(&cm.cid).ok_or_else(|| {
                DeckError::parse_error(
                    cm.file.as_deref(),
                    cm.line,
                    Some("CONM2"),
                    format!("CONM2 {} references undefined CID {}", cm.eid, cm.cid),
                )
            })?;
            let basis = mesh.frames[&fid].basis_at(x_node);
            (rotate_vector(&basis, cm.x), basis)
        };
        let j_loc = [
            [cm.i11, -cm.i21, -cm.i31],
            [-cm.i21, cm.i22, -cm.i32],
            [-cm.i31, -cm.i32, cm.i33],
        ];
        // J_global = Q * J_loc * Q^T where column c of Q is q_cid[c].
        let mut qj = [[0.0_f64; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                qj[r][c] = q_cid[0][r] * j_loc[0][c]
                    + q_cid[1][r] * j_loc[1][c]
                    + q_cid[2][r] * j_loc[2][c];
            }
        }
        let mut j_glob = [[0.0_f64; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                j_glob[r][c] = qj[r][0] * q_cid[0][c]
                    + qj[r][1] * q_cid[1][c]
                    + qj[r][2] * q_cid[2][c];
            }
        }
        point_masses.push(PointMassElement {
            id: alloc_discrete_eid(),
            node: nid,
            mass: cm.mass,
            offset_global,
            inertia_cg_global: j_glob,
        });
    }

    let mut scalar_masses: Vec<ScalarMassElement> = Vec::with_capacity(raw_cmass.len());
    for cm in &raw_cmass {
        let mass = if let Some(m) = cm.inline_m {
            m
        } else {
            let pid = cm.pid.unwrap_or(cm.eid);
            *raw_pmass.get(&pid).ok_or_else(|| {
                DeckError::parse_error(
                    cm.file.as_deref(),
                    cm.line,
                    Some(cm.card_name),
                    format!("{} {} references undefined PMASS PID {pid}", cm.card_name, cm.eid),
                )
            })?
        };
        let n1 = mesh.external_ids.internal_node_id(cm.g1).ok_or_else(|| {
            DeckError::parse_error(
                cm.file.as_deref(),
                cm.line,
                Some(cm.card_name),
                format!("{} {} references undefined G1/S1 {}", cm.card_name, cm.eid, cm.g1),
            )
        })?;
        let d1 = if cm.is_scalar_point || raw_spoints.contains(&cm.g1) {
            DofKind::Tx
        } else {
            cm.c1.ok_or_else(|| {
                DeckError::parse_error(
                    cm.file.as_deref(),
                    cm.line,
                    Some(cm.card_name),
                    format!("{} {} missing component C1 for GRID {}", cm.card_name, cm.eid, cm.g1),
                )
            })?
        };
        let node2 = match cm.g2 {
            Some(g2) if g2 != 0 => {
                let n2 = mesh.external_ids.internal_node_id(g2).ok_or_else(|| {
                    DeckError::parse_error(
                        cm.file.as_deref(),
                        cm.line,
                        Some(cm.card_name),
                        format!("{} {} references undefined G2/S2 {g2}", cm.card_name, cm.eid),
                    )
                })?;
                let d2 = if cm.is_scalar_point || raw_spoints.contains(&g2) {
                    DofKind::Tx
                } else {
                    cm.c2.ok_or_else(|| {
                        DeckError::parse_error(
                            cm.file.as_deref(),
                            cm.line,
                            Some(cm.card_name),
                            format!("{} {} missing component C2 for GRID {g2}", cm.card_name, cm.eid),
                        )
                    })?
                };
                Some((n2, d2))
            }
            _ => None,
        };
        scalar_masses.push(ScalarMassElement {
            id: alloc_discrete_eid(),
            node1: n1,
            dof1: d1,
            node2,
            mass,
        });
    }

    // --- 10. Resolve Constraints (SPC, SPC1, SPCADD, MPC, MPCADD, RBE2) ---
    let mut spc_sets: BTreeMap<i64, Vec<LinearConstraintRow>> = BTreeMap::new();
    let mut next_cid = 1u32;

    for spc in &raw_spcs {
        let nid = mesh.external_ids.internal_node_id(spc.gid).ok_or_else(|| {
            DeckError::parse_error(
                spc.file.as_deref(),
                spc.line,
                Some("SPC"),
                format!("SPC {} references undefined GRID {}", spc.sid, spc.gid),
            )
        })?;
        let eff_dofs: Vec<DofKind> = if spc.dofs.is_empty() && raw_spoints.contains(&spc.gid) {
            vec![DofKind::Tx]
        } else {
            spc.dofs.clone()
        };
        for dof in eff_dofs {
            spc_sets.entry(spc.sid).or_default().push(LinearConstraintRow {
                id: ConstraintId(next_cid),
                kind: ConstraintRowKind::Support,
                terms: vec![ConstraintTerm {
                    node: nid,
                    dof,
                    coeff: 1.0,
                }],
                rhs: spc.value,
                label: None,
            });
            next_cid += 1;
        }
    }

    for spc1 in &raw_spc1s {
        let mut target_gids: Vec<i64> = Vec::with_capacity(spc1.nodes.len());
        let mut seen_gids: BTreeSet<i64> = BTreeSet::new();
        for &gid in &spc1.nodes {
            if seen_gids.insert(gid) {
                target_gids.push(gid);
            }
        }
        for &(start_g, end_g, step) in &spc1.ranges {
            for &gid in &mesh.external_ids.node_int_to_ext {
                if gid >= start_g && gid <= end_g && (gid - start_g) % step == 0 {
                    if seen_gids.insert(gid) {
                        target_gids.push(gid);
                    }
                }
            }
        }
        for gid in target_gids {
            let nid = mesh.external_ids.internal_node_id(gid).ok_or_else(|| {
                DeckError::parse_error(
                    spc1.file.as_deref(),
                    spc1.line,
                    Some("SPC1"),
                    format!("SPC1 {} references undefined GRID {}", spc1.sid, gid),
                )
            })?;
            let eff_dofs: Vec<DofKind> = if spc1.dofs.is_empty() && raw_spoints.contains(&gid) {
                vec![DofKind::Tx]
            } else {
                spc1.dofs.clone()
            };
            for dof in eff_dofs {
                spc_sets.entry(spc1.sid).or_default().push(LinearConstraintRow {
                    id: ConstraintId(next_cid),
                    kind: ConstraintRowKind::Support,
                    terms: vec![ConstraintTerm {
                        node: nid,
                        dof,
                        coeff: 1.0,
                    }],
                    rhs: 0.0,
                    label: None,
                });
                next_cid += 1;
            }
        }
    }

    // Expand SPCADD.
    for (&sid, refs) in &raw_spcadds {
        let mut expanded = Vec::new();
        let mut visited = BTreeSet::new();
        expand_set_refs(sid, refs, &raw_spcadds, &spc_sets, &mut visited, &mut expanded);
        spc_sets.entry(sid).or_default().extend(expanded);
    }

    let mut mpc_sets: BTreeMap<i64, Vec<LinearConstraintRow>> = BTreeMap::new();
    for mpc in &raw_mpcs {
        let mut terms = Vec::with_capacity(mpc.terms.len());
        for &(gid, dof, coeff) in &mpc.terms {
            let nid = mesh.external_ids.internal_node_id(gid).ok_or_else(|| {
                DeckError::parse_error(
                    mpc.file.as_deref(),
                    mpc.line,
                    Some("MPC"),
                    format!("MPC {} references undefined GRID {}", mpc.sid, gid),
                )
            })?;
            terms.push(ConstraintTerm {
                node: nid,
                dof,
                coeff,
            });
        }
        mpc_sets.entry(mpc.sid).or_default().push(LinearConstraintRow {
            id: ConstraintId(next_cid),
            kind: ConstraintRowKind::InternalMpc,
            terms,
            rhs: 0.0,
            label: Some(format!("MPC:{}", mpc.sid)),
        });
        next_cid += 1;
    }
    for (&sid, refs) in &raw_mpcadds {
        let mut expanded = Vec::new();
        let mut visited = BTreeSet::new();
        expand_set_refs(sid, refs, &raw_mpcadds, &mpc_sets, &mut visited, &mut expanded);
        mpc_sets.entry(sid).or_default().extend(expanded);
    }

    // Expand model-level RBE2 rigid body kinematic equations expressed in each node's local CD
    // frame (matching `LocalFrameRotationPass` where `u_glob = Q_cd * u_loc`, `theta_glob = Q_cd * theta_loc`):
    //   Q_s^T (Q_s u_s_loc - Q_m u_m_loc + [r]_x Q_m theta_m_loc) = 0
    //   Q_s^T (Q_s theta_s_loc - Q_m theta_m_loc) = 0
    // where `r = x_s - x_m` in global Cartesian coordinates and slave rows are selected by CM.
    const TRANS_DOFS: [DofKind; 3] = [DofKind::Tx, DofKind::Ty, DofKind::Tz];
    const ROT_DOFS: [DofKind; 3] = [DofKind::Rx, DofKind::Ry, DofKind::Rz];
    let mut rbe2_rows: Vec<LinearConstraintRow> = Vec::new();
    for rbe in &raw_rbe2s {
        let gn = mesh.external_ids.internal_node_id(rbe.gn).ok_or_else(|| {
            DeckError::parse_error(
                rbe.file.as_deref(),
                rbe.line,
                Some("RBE2"),
                format!("RBE2 {} references undefined independent GRID {}", rbe.eid, rbe.gn),
            )
        })?;
        let xn = mesh.coord(gn);
        let em = mesh
            .node_frames
            .get(&gn)
            .map(|fid| mesh.frames[fid].basis_at(xn))
            .unwrap_or_else(|| LocalFrame::global().axes);

        let mut target_gms: Vec<i64> = Vec::with_capacity(rbe.gms.len());
        let mut seen_gms: BTreeSet<i64> = BTreeSet::new();
        for &gm_ext in &rbe.gms {
            if seen_gms.insert(gm_ext) {
                target_gms.push(gm_ext);
            }
        }
        for &(start_g, end_g, step) in &rbe.gm_ranges {
            for &gid in &mesh.external_ids.node_int_to_ext {
                if gid != rbe.gn && gid >= start_g && gid <= end_g && (gid - start_g) % step == 0 {
                    if seen_gms.insert(gid) {
                        target_gms.push(gid);
                    }
                }
            }
        }

        for gm_ext in target_gms {
            let gm = mesh.external_ids.internal_node_id(gm_ext).ok_or_else(|| {
                DeckError::parse_error(
                    rbe.file.as_deref(),
                    rbe.line,
                    Some("RBE2"),
                    format!("RBE2 {} references undefined dependent GRID {}", rbe.eid, gm_ext),
                )
            })?;
            let xm = mesh.coord(gm);
            let es = mesh
                .node_frames
                .get(&gm)
                .map(|fid| mesh.frames[fid].basis_at(xm))
                .unwrap_or_else(|| LocalFrame::global().axes);
            let r = [xm[0] - xn[0], xm[1] - xn[1], xm[2] - xn[2]];

            for &dof in &rbe.dofs {
                let mut terms = vec![ConstraintTerm {
                    node: gm,
                    dof,
                    coeff: 1.0,
                }];
                match dof {
                    DofKind::Tx | DofKind::Ty | DofKind::Tz => {
                        let a = match dof {
                            DofKind::Tx => 0,
                            DofKind::Ty => 1,
                            DofKind::Tz => 2,
                            _ => unreachable!(),
                        };
                        let esa = es[a];
                        for b in 0..3 {
                            let c_u = -dot3(esa, em[b]);
                            if c_u.abs() > 1e-15 {
                                terms.push(ConstraintTerm {
                                    node: gn,
                                    dof: TRANS_DOFS[b],
                                    coeff: c_u,
                                });
                            }
                        }
                        for b in 0..3 {
                            let c_th = dot3(esa, cross3(r, em[b]));
                            if c_th.abs() > 1e-15 {
                                terms.push(ConstraintTerm {
                                    node: gn,
                                    dof: ROT_DOFS[b],
                                    coeff: c_th,
                                });
                            }
                        }
                    }
                    DofKind::Rx | DofKind::Ry | DofKind::Rz => {
                        let a = match dof {
                            DofKind::Rx => 0,
                            DofKind::Ry => 1,
                            DofKind::Rz => 2,
                            _ => unreachable!(),
                        };
                        let esa = es[a];
                        for b in 0..3 {
                            let c_th = -dot3(esa, em[b]);
                            if c_th.abs() > 1e-15 {
                                terms.push(ConstraintTerm {
                                    node: gn,
                                    dof: ROT_DOFS[b],
                                    coeff: c_th,
                                });
                            }
                        }
                    }
                    _ => {}
                }
                rbe2_rows.push(LinearConstraintRow {
                    id: ConstraintId(next_cid),
                    kind: ConstraintRowKind::InternalMpc,
                    terms,
                    rhs: 0.0,
                    label: Some(format!("RBE2:{}", rbe.eid)),
                });
                next_cid += 1;
            }
        }
    }

    // Expand model-level RBE3 weighted least-squares interpolation equations into InternalMpc rows.
    for rbe3 in &raw_rbe3s {
        let ref_node = mesh.external_ids.internal_node_id(rbe3.refgrid).ok_or_else(|| {
            DeckError::parse_error(
                rbe3.file.as_deref(),
                rbe3.line,
                Some("RBE3"),
                format!("RBE3 {} references undefined REFGRID {}", rbe3.eid, rbe3.refgrid),
            )
        })?;
        let mut ind_entries: Vec<Rbe3Entry> = Vec::new();
        for grp in &rbe3.groups {
            let mut gids: Vec<i64> = grp.grids.clone();
            for &(s, e, step) in &grp.grid_ranges {
                for &gid in &mesh.external_ids.node_int_to_ext {
                    if gid >= s && gid <= e && (gid - s) % step == 0 {
                        gids.push(gid);
                    }
                }
            }
            for gid in gids {
                let nid = mesh.external_ids.internal_node_id(gid).ok_or_else(|| {
                    DeckError::parse_error(
                        rbe3.file.as_deref(),
                        rbe3.line,
                        Some("RBE3"),
                        format!("RBE3 {} references undefined independent GRID {gid}", rbe3.eid),
                    )
                })?;
                for &dof in &grp.dofs {
                    ind_entries.push(Rbe3Entry {
                        node: nid,
                        dof,
                        weight: grp.weight,
                    });
                }
            }
        }
        let rows = expand_rbe3_to_mpc_rows(
            &mesh,
            rbe3.eid,
            ref_node,
            &rbe3.refc,
            &ind_entries,
            &mut next_cid,
            rbe3.file.as_deref(),
            rbe3.line,
        )?;
        rbe2_rows.extend(rows);
    }

    // Permanent single-point constraints from GRID field 8 (`PS`) apply to all subcases.
    let mut perm_spc_rows: Vec<LinearConstraintRow> = Vec::with_capacity(raw_grid_ps.len());
    for (nid, dof) in raw_grid_ps {
        perm_spc_rows.push(LinearConstraintRow {
            id: ConstraintId(next_cid),
            kind: ConstraintRowKind::Support,
            terms: vec![ConstraintTerm {
                node: nid,
                dof,
                coeff: 1.0,
            }],
            rhs: 0.0,
            label: Some("GRID:PS".to_string()),
        });
        next_cid += 1;
    }

    // --- 11. Resolve Loads (FORCE/1/2, MOMENT/1/2, PLOAD2, PLOAD4, GRAV, LOAD combinations) ---
    let mut base_loads: BTreeMap<i64, LoadSet> = BTreeMap::new();

    for fm in &raw_forces {
        let nid = mesh.external_ids.internal_node_id(fm.gid).ok_or_else(|| {
            DeckError::parse_error(
                fm.file.as_deref(),
                fm.line,
                Some(if fm.is_moment { "MOMENT" } else { "FORCE" }),
                format!("Load {} references undefined GRID {}", fm.sid, fm.gid),
            )
        })?;
        let fid = *ext_cid_to_frame.get(&fm.cid).ok_or_else(|| {
            DeckError::parse_error(
                fm.file.as_deref(),
                fm.line,
                Some(if fm.is_moment { "MOMENT" } else { "FORCE" }),
                format!("Load {} references undefined CID {}", fm.sid, fm.cid),
            )
        })?;
        let frame = mesh.frames[&fid];
        let basis = frame.basis_at(mesh.coord(nid));
        let vec_g = rotate_vector(&basis, [
            fm.scale * fm.dir[0],
            fm.scale * fm.dir[1],
            fm.scale * fm.dir[2],
        ]);
        let dofs = if fm.is_moment {
            [DofKind::Rx, DofKind::Ry, DofKind::Rz]
        } else {
            [DofKind::Tx, DofKind::Ty, DofKind::Tz]
        };
        let lset = base_loads.entry(fm.sid).or_insert_with(|| {
            let name = load_names
                .get(&fm.sid)
                .and_then(|v| v.first())
                .cloned()
                .unwrap_or_else(|| format!("LOAD_{}", fm.sid));
            LoadSet {
                id: fm.sid as u32,
                name,
                ..Default::default()
            }
        });
        for k in 0..3 {
            if vec_g[k].abs() > 0.0 {
                lset.nodal_loads.push(NodalLoad {
                    node: nid,
                    dof: dofs[k],
                    value: vec_g[k],
                });
            }
        }
    }

    for dfm in &raw_directed_forces {
        let nid = mesh.external_ids.internal_node_id(dfm.gid).ok_or_else(|| {
            DeckError::parse_error(
                dfm.file.as_deref(),
                dfm.line,
                Some(dfm.card_name),
                format!("{} {} references undefined GRID {}", dfm.card_name, dfm.sid, dfm.gid),
            )
        })?;
        let n1 = mesh.external_ids.internal_node_id(dfm.g1).ok_or_else(|| {
            DeckError::parse_error(
                dfm.file.as_deref(),
                dfm.line,
                Some(dfm.card_name),
                format!("{} {} references undefined G1 {}", dfm.card_name, dfm.sid, dfm.g1),
            )
        })?;
        let n2 = mesh.external_ids.internal_node_id(dfm.g2).ok_or_else(|| {
            DeckError::parse_error(
                dfm.file.as_deref(),
                dfm.line,
                Some(dfm.card_name),
                format!("{} {} references undefined G2 {}", dfm.card_name, dfm.sid, dfm.g2),
            )
        })?;
        let v12 = sub3(mesh.coord(n2), mesh.coord(n1));
        let raw_dir = if let Some((g3, g4)) = dfm.g3_g4 {
            let n3 = mesh.external_ids.internal_node_id(g3).ok_or_else(|| {
                DeckError::parse_error(
                    dfm.file.as_deref(),
                    dfm.line,
                    Some(dfm.card_name),
                    format!("{} {} references undefined G3 {}", dfm.card_name, dfm.sid, g3),
                )
            })?;
            let n4 = mesh.external_ids.internal_node_id(g4).ok_or_else(|| {
                DeckError::parse_error(
                    dfm.file.as_deref(),
                    dfm.line,
                    Some(dfm.card_name),
                    format!("{} {} references undefined G4 {}", dfm.card_name, dfm.sid, g4),
                )
            })?;
            cross3(v12, sub3(mesh.coord(n4), mesh.coord(n3)))
        } else {
            v12
        };
        let unit = normalize3(raw_dir).ok_or_else(|| {
            DeckError::parse_error(
                dfm.file.as_deref(),
                dfm.line,
                Some(dfm.card_name),
                format!("{} {} has degenerate zero direction vector", dfm.card_name, dfm.sid),
            )
        })?;
        let vec_g = [
            dfm.scale * unit[0],
            dfm.scale * unit[1],
            dfm.scale * unit[2],
        ];
        let dofs = if dfm.is_moment {
            [DofKind::Rx, DofKind::Ry, DofKind::Rz]
        } else {
            [DofKind::Tx, DofKind::Ty, DofKind::Tz]
        };
        let lset = base_loads.entry(dfm.sid).or_insert_with(|| {
            let name = load_names
                .get(&dfm.sid)
                .and_then(|v| v.first())
                .cloned()
                .unwrap_or_else(|| format!("LOAD_{}", dfm.sid));
            LoadSet {
                id: dfm.sid as u32,
                name,
                ..Default::default()
            }
        });
        for k in 0..3 {
            if vec_g[k].abs() > 0.0 {
                lset.nodal_loads.push(NodalLoad {
                    node: nid,
                    dof: dofs[k],
                    value: vec_g[k],
                });
            }
        }
    }

    for (sid, pressure, eid, file, line) in &supported_pload2s {
        let (elem_id, cell_type, _pid, vtk_nodes) = elem_lookup.get(eid).ok_or_else(|| {
            DeckError::parse_error(
                file.as_deref(),
                *line,
                Some("PLOAD2"),
                format!("PLOAD2 {sid} references undefined element {eid}"),
            )
        })?;
        let e3 = compute_shell_element_normal(*cell_type, vtk_nodes, &mesh.coords);
        let lset = base_loads.entry(*sid).or_insert_with(|| {
            let name = load_names
                .get(sid)
                .and_then(|v| v.first())
                .cloned()
                .unwrap_or_else(|| format!("LOAD_{sid}"));
            LoadSet {
                id: *sid as u32,
                name,
                ..Default::default()
            }
        });
        lset.tractions.push(SurfaceTraction {
            elem: *elem_id,
            face_idx: 0,
            traction: [*pressure * e3[0], *pressure * e3[1], *pressure * e3[2]],
        });
    }

    for pl in &supported_pload4s {
        let (elem_id, cell_type, pid, vtk_nodes) = elem_lookup.get(&pl.eid).ok_or_else(|| {
            DeckError::parse_error(
                pl.file.as_deref(),
                pl.line,
                Some("PLOAD4"),
                format!("PLOAD4 {} references undefined element {}", pl.sid, pl.eid),
            )
        })?;
        let is_shell_surface = cell_type.dimension() == 2
            && pl.g1.is_none()
            && pl.g34.is_none()
            && properties
                .get(pid)
                .map(|p| p.section.is_shell())
                .unwrap_or(false);

        if is_shell_surface {
            let n_corners = match *cell_type {
                CellType::Tri3 | CellType::Tri6 => 3usize,
                CellType::Quad4 | CellType::Quad8 => 4usize,
                _ => unreachable!(),
            };
            let corner_pressures: Vec<f64> = (0..n_corners).map(|c| pl.pressures[c]).collect();
            let pressures_uniform = corner_pressures
                .iter()
                .all(|&p| (p - corner_pressures[0]).abs() <= 0.0);

            let lset = base_loads.entry(pl.sid).or_insert_with(|| {
                let name = load_names
                    .get(&pl.sid)
                    .and_then(|v| v.first())
                    .cloned()
                    .unwrap_or_else(|| format!("LOAD_{}", pl.sid));
                LoadSet {
                    id: pl.sid as u32,
                    name,
                    ..Default::default()
                }
            });

            let mut corner_tractions: Vec<[f64; 3]> = Vec::with_capacity(n_corners);
            if let Some(dir_vec) = pl.dir {
                let fid = *ext_cid_to_frame.get(&pl.cid).ok_or_else(|| {
                    DeckError::parse_error(
                        pl.file.as_deref(),
                        pl.line,
                        Some("PLOAD4"),
                        format!("PLOAD4 {} references undefined CID {}", pl.sid, pl.cid),
                    )
                })?;
                let frame = mesh.frames[&fid];
                let unit = normalize3(dir_vec).unwrap_or([0.0, 0.0, 0.0]);
                for (c, &p_c) in corner_pressures.iter().enumerate() {
                    let basis = frame.basis_at(mesh.coord(vtk_nodes[c]));
                    let g_dir = rotate_vector(&basis, unit);
                    corner_tractions.push([p_c * g_dir[0], p_c * g_dir[1], p_c * g_dir[2]]);
                }
            } else {
                // NASTRAN 2D shell PLOAD4 positive pressure acts in the positive element normal +e3.
                let e3 = compute_shell_element_normal(*cell_type, vtk_nodes, &mesh.coords);
                for &p_c in &corner_pressures {
                    corner_tractions.push([p_c * e3[0], p_c * e3[1], p_c * e3[2]]);
                }
            }

            let tractions_uniform = pressures_uniform
                && corner_tractions.iter().all(|t| {
                    (t[0] - corner_tractions[0][0]).abs() <= 1e-14
                        && (t[1] - corner_tractions[0][1]).abs() <= 1e-14
                        && (t[2] - corner_tractions[0][2]).abs() <= 1e-14
                });
            if tractions_uniform {
                lset.tractions.push(SurfaceTraction {
                    elem: *elem_id,
                    face_idx: 0,
                    traction: corner_tractions[0],
                });
            } else {
                lset.varying_tractions.push(VaryingSurfaceTraction {
                    elem: *elem_id,
                    face_idx: 0,
                    corner_tractions,
                });
            }
            continue;
        }

        let g1_nid = pl.g1.and_then(|g| mesh.external_ids.internal_node_id(g));
        let g34_nid = pl.g34.and_then(|g| mesh.external_ids.internal_node_id(g));
        let face_idx = resolve_pload4_face(*cell_type, vtk_nodes, g1_nid, g34_nid, pl)?;
        let face = cell_type.canonical_faces()[face_idx];
        let n_corners = match *cell_type {
            CellType::Line2 => 2,
            CellType::Tri3 | CellType::Tri6 | CellType::Quad4 | CellType::Quad8 => 2,
            CellType::Tet4 | CellType::Tet10 => 3,
            CellType::Hex8 | CellType::Hex20 => 4,
            CellType::Wedge6 | CellType::Wedge15 | CellType::Pyramid5 => {
                if face.len() == 3 || face.len() == 6 {
                    3
                } else {
                    4
                }
            }
        };
        let corner_pressures = map_pload4_corner_pressures(
            &pl.pressures,
            face,
            vtk_nodes,
            n_corners,
            g1_nid,
        );
        let pressures_uniform = corner_pressures
            .iter()
            .all(|&p| (p - corner_pressures[0]).abs() <= 0.0);

        let lset = base_loads.entry(pl.sid).or_insert_with(|| {
            let name = load_names
                .get(&pl.sid)
                .and_then(|v| v.first())
                .cloned()
                .unwrap_or_else(|| format!("LOAD_{}", pl.sid));
            LoadSet {
                id: pl.sid as u32,
                name,
                ..Default::default()
            }
        });

        let mut corner_tractions: Vec<[f64; 3]> = Vec::with_capacity(n_corners);
        if let Some(dir_vec) = pl.dir {
            let fid = *ext_cid_to_frame.get(&pl.cid).ok_or_else(|| {
                DeckError::parse_error(
                    pl.file.as_deref(),
                    pl.line,
                    Some("PLOAD4"),
                    format!("PLOAD4 {} references undefined CID {}", pl.sid, pl.cid),
                )
            })?;
            let frame = mesh.frames[&fid];
            let norm = (dir_vec[0] * dir_vec[0]
                + dir_vec[1] * dir_vec[1]
                + dir_vec[2] * dir_vec[2])
            .sqrt();
            let unit = if norm > 1e-15 {
                [dir_vec[0] / norm, dir_vec[1] / norm, dir_vec[2] / norm]
            } else {
                [0.0, 0.0, 0.0]
            };
            for (c, &p_c) in corner_pressures.iter().enumerate() {
                let basis = frame.basis_at(mesh.coord(vtk_nodes[face[c]]));
                let g_dir = rotate_vector(&basis, unit);
                corner_tractions.push([p_c * g_dir[0], p_c * g_dir[1], p_c * g_dir[2]]);
            }
        } else {
            for (c, &p_c) in corner_pressures.iter().enumerate() {
                let n_out = compute_face_corner_outward_normal(
                    *cell_type,
                    vtk_nodes,
                    face_idx,
                    c,
                    &mesh.coords,
                );
                // NASTRAN positive pressure acts inward (-outward_normal) in tension-positive convention.
                corner_tractions.push([-p_c * n_out[0], -p_c * n_out[1], -p_c * n_out[2]]);
            }
        }

        let tractions_uniform = pressures_uniform
            && corner_tractions.iter().all(|t| {
                (t[0] - corner_tractions[0][0]).abs() <= 1e-14
                    && (t[1] - corner_tractions[0][1]).abs() <= 1e-14
                    && (t[2] - corner_tractions[0][2]).abs() <= 1e-14
            });

        if tractions_uniform {
            lset.tractions.push(SurfaceTraction {
                elem: *elem_id,
                face_idx,
                traction: corner_tractions[0],
            });
        } else {
            lset.varying_tractions.push(VaryingSurfaceTraction {
                elem: *elem_id,
                face_idx,
                corner_tractions,
            });
        }
    }

    for pl1 in &raw_pload1s {
        let (elem_id, cell_type, pid, _) = elem_lookup.get(&pl1.eid).ok_or_else(|| {
            DeckError::parse_error(
                pl1.file.as_deref(),
                pl1.line,
                Some("PLOAD1"),
                format!("PLOAD1 {} references undefined element {}", pl1.sid, pl1.eid),
            )
        })?;
        if *cell_type != CellType::Line2
            || !properties
                .get(pid)
                .map(|p| p.section.is_beam())
                .unwrap_or(false)
        {
            return Err(DeckError::parse_error(
                pl1.file.as_deref(),
                pl1.line,
                Some("PLOAD1"),
                format!(
                    "PLOAD1 {} targets non-beam element {} ({:?})",
                    pl1.sid, pl1.eid, cell_type
                ),
            ));
        }
        let lset = base_loads.entry(pl1.sid).or_insert_with(|| {
            let name = load_names
                .get(&pl1.sid)
                .and_then(|v| v.first())
                .cloned()
                .unwrap_or_else(|| format!("LOAD_{}", pl1.sid));
            LoadSet {
                id: pl1.sid as u32,
                name,
                ..Default::default()
            }
        });
        lset.line_loads.push(LineDistributedLoad {
            elem: *elem_id,
            load_type: pl1.load_type,
            scale: pl1.scale,
            x1: pl1.x1,
            p1: pl1.p1,
            x2: pl1.x2,
            p2: pl1.p2,
        });
    }

    let wtmass: f64 = metadata
        .get("nastran.param.WTMASS")
        .and_then(|v| parse_nastran_f64(v).ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);
    let coupled_mass: bool = metadata
        .get("nastran.param.COUPMASS")
        .and_then(|v| {
            parse_nastran_i64(v)
                .map(|i| i > 0)
                .or_else(|_| parse_nastran_f64(v).map(|f| f > 0.0))
                .ok()
        })
        .unwrap_or(false);

    for sl in &raw_sloads {
        let nid = mesh.external_ids.internal_node_id(sl.spoint).ok_or_else(|| {
            DeckError::parse_error(
                sl.file.as_deref(),
                sl.line,
                Some("SLOAD"),
                format!("SLOAD {} references undefined SPOINT {}", sl.sid, sl.spoint),
            )
        })?;
        let lset = base_loads.entry(sl.sid).or_insert_with(|| {
            let name = load_names
                .get(&sl.sid)
                .and_then(|v| v.first())
                .cloned()
                .unwrap_or_else(|| format!("LOAD_{}", sl.sid));
            LoadSet {
                id: sl.sid as u32,
                name,
                ..Default::default()
            }
        });
        if sl.value.abs() > 0.0 {
            lset.nodal_loads.push(NodalLoad {
                node: nid,
                dof: DofKind::Tx,
                value: sl.value,
            });
        }
    }

    for gr in &raw_gravs {
        let fid = *ext_cid_to_frame.get(&gr.cid).ok_or_else(|| {
            DeckError::parse_error(
                gr.file.as_deref(),
                gr.line,
                Some("GRAV"),
                format!("GRAV {} references undefined CID {}", gr.sid, gr.cid),
            )
        })?;
        let frame = mesh.frames[&fid];
        let accel_g = rotate_vector(&frame.axes, [
            gr.scale * gr.dir[0],
            gr.scale * gr.dir[1],
            gr.scale * gr.dir[2],
        ]);
        let lset = base_loads.entry(gr.sid).or_insert_with(|| {
            let name = load_names
                .get(&gr.sid)
                .and_then(|v| v.first())
                .cloned()
                .unwrap_or_else(|| format!("LOAD_{}", gr.sid));
            LoadSet {
                id: gr.sid as u32,
                name,
                ..Default::default()
            }
        });
        lset.mass_gravity_accelerations.push(accel_g);
        if properties.is_empty() {
            lset.body_forces.push(BodyForce {
                property_id: None,
                force_per_vol: [
                    wtmass * accel_g[0],
                    wtmass * accel_g[1],
                    wtmass * accel_g[2],
                ],
            });
        } else {
            for (&pid, pspec) in &properties {
                let mut rho = materials
                    .get(&pspec.material_id)
                    .and_then(|m| m.params.get("rho").copied())
                    .unwrap_or(0.0);
                match &pspec.section {
                    SectionSpec::Shell { thickness, .. } => {
                        if let Some(&nsm) = prop_nsm.get(&pid) {
                            if *thickness > 0.0 {
                                rho += nsm / *thickness;
                            }
                        }
                    }
                    SectionSpec::CompositeShell {
                        plies,
                        symmetric,
                        nsm,
                        ..
                    } => {
                        let mult = if *symmetric { 2.0 } else { 1.0 };
                        let total_t: f64 = mult * plies.iter().map(|p| p.thickness).sum::<f64>();
                        let ply_mass: f64 = mult
                            * plies
                                .iter()
                                .map(|p| {
                                    let r = materials
                                        .get(&p.material_id)
                                        .map(|m| m.density())
                                        .unwrap_or(0.0);
                                    r * p.thickness
                                })
                                .sum::<f64>();
                        rho = if total_t > 0.0 {
                            (ply_mass + *nsm) / total_t
                        } else {
                            0.0
                        };
                    }
                    SectionSpec::Rod { area, nsm, .. } | SectionSpec::Beam { area, nsm, .. } => {
                        if *nsm > 0.0 {
                            if *area > 0.0 {
                                rho += *nsm / *area;
                            } else {
                                rho = *nsm;
                            }
                        }
                    }
                    _ => {}
                }
                let rho_phys = wtmass * rho;
                lset.body_forces.push(BodyForce {
                    property_id: Some(pid),
                    force_per_vol: [
                        rho_phys * accel_g[0],
                        rho_phys * accel_g[1],
                        rho_phys * accel_g[2],
                    ],
                });
            }
        }
    }

    for rf in &raw_rforces {
        let fid = *ext_cid_to_frame.get(&rf.cid).ok_or_else(|| {
            DeckError::parse_error(
                rf.file.as_deref(),
                rf.line,
                Some("RFORCE"),
                format!("RFORCE {} references undefined CID {}", rf.sid, rf.cid),
            )
        })?;
        let frame = mesh.frames[&fid];
        let origin = if rf.gid != 0 {
            let nid = mesh.external_ids.internal_node_id(rf.gid).ok_or_else(|| {
                DeckError::parse_error(
                    rf.file.as_deref(),
                    rf.line,
                    Some("RFORCE"),
                    format!("RFORCE {} references undefined origin GRID {}", rf.sid, rf.gid),
                )
            })?;
            mesh.coord(nid)
        } else {
            frame.origin
        };
        let dir_g = rotate_vector(&frame.axes, rf.r);
        let two_pi = std::f64::consts::TAU;
        let omega = [
            two_pi * rf.a * dir_g[0],
            two_pi * rf.a * dir_g[1],
            two_pi * rf.a * dir_g[2],
        ];
        let alpha = [
            two_pi * rf.racc * dir_g[0],
            two_pi * rf.racc * dir_g[1],
            two_pi * rf.racc * dir_g[2],
        ];
        let lset = base_loads.entry(rf.sid).or_insert_with(|| {
            let name = load_names
                .get(&rf.sid)
                .and_then(|v| v.first())
                .cloned()
                .unwrap_or_else(|| format!("LOAD_{}", rf.sid));
            LoadSet {
                id: rf.sid as u32,
                name,
                ..Default::default()
            }
        });
        lset.rotational_loads.push(RotationalBodyForce {
            origin,
            omega,
            alpha,
            scale: 1.0,
        });
    }

    // Resolve LOAD linear combinations (preserving & merging any direct loads sharing the same SID).
    let mut final_load_sets: BTreeMap<u32, LoadSet> = BTreeMap::new();
    for (&sid, lset) in &base_loads {
        let id_u32 = u32::try_from(sid).map_err(|_| {
            DeckError::InvalidModel(format!("Load set SID {sid} must be non-negative u32"))
        })?;
        final_load_sets.insert(id_u32, lset.clone());
    }
    let mut warned_shared_sids: BTreeSet<i64> = BTreeSet::new();
    for combo in &raw_load_combos {
        let id_u32 = u32::try_from(combo.sid).map_err(|_| {
            DeckError::InvalidModel(format!("LOAD SID {} must be non-negative u32", combo.sid))
        })?;
        // Fail-Closed on self-referencing LOAD cycle (`LOAD sid ... li` where `li == sid`).
        for &(_, li) in &combo.components {
            if li == combo.sid {
                return Err(DeckError::parse_error(
                    combo.file.as_deref(),
                    combo.line,
                    Some("LOAD"),
                    format!(
                        "LOAD {} recursively references its own SID {} (cycle detected, Fail-Closed)",
                        combo.sid, li
                    ),
                ));
            }
        }
        if base_loads.contains_key(&combo.sid) && warned_shared_sids.insert(combo.sid) {
            report.warnings.push(format!(
                "LOAD {} shares SID with direct load cards (FORCE/MOMENT/PLOAD4/GRAV); preserving and summing direct loads with scaled LOAD combination terms",
                combo.sid
            ));
        }
        let combined = final_load_sets.entry(id_u32).or_insert_with(|| {
            let name = load_names
                .get(&combo.sid)
                .and_then(|v| v.first())
                .cloned()
                .unwrap_or_else(|| format!("LOAD_{}", combo.sid));
            LoadSet {
                id: id_u32,
                name,
                ..Default::default()
            }
        });
        for &(si, li) in &combo.components {
            let factor = combo.overall_scale * si;
            if let Some(src) = base_loads.get(&li) {
                for nl in &src.nodal_loads {
                    combined.nodal_loads.push(NodalLoad {
                        node: nl.node,
                        dof: nl.dof,
                        value: factor * nl.value,
                    });
                }
                for tr in &src.tractions {
                    combined.tractions.push(SurfaceTraction {
                        elem: tr.elem,
                        face_idx: tr.face_idx,
                        traction: [
                            factor * tr.traction[0],
                            factor * tr.traction[1],
                            factor * tr.traction[2],
                        ],
                    });
                }
                for vtr in &src.varying_tractions {
                    combined.varying_tractions.push(VaryingSurfaceTraction {
                        elem: vtr.elem,
                        face_idx: vtr.face_idx,
                        corner_tractions: vtr
                            .corner_tractions
                            .iter()
                            .map(|t| [factor * t[0], factor * t[1], factor * t[2]])
                            .collect(),
                    });
                }
                for bf in &src.body_forces {
                    combined.body_forces.push(BodyForce {
                        property_id: bf.property_id,
                        force_per_vol: [
                            factor * bf.force_per_vol[0],
                            factor * bf.force_per_vol[1],
                            factor * bf.force_per_vol[2],
                        ],
                    });
                }
                for ll in &src.line_loads {
                    combined.line_loads.push(LineDistributedLoad {
                        elem: ll.elem,
                        load_type: ll.load_type,
                        scale: ll.scale,
                        x1: ll.x1,
                        p1: factor * ll.p1,
                        x2: ll.x2,
                        p2: factor * ll.p2,
                    });
                }
                for &ag in &src.mass_gravity_accelerations {
                    combined
                        .mass_gravity_accelerations
                        .push([factor * ag[0], factor * ag[1], factor * ag[2]]);
                }
                for rf in &src.rotational_loads {
                    combined.rotational_loads.push(RotationalBodyForce {
                        origin: rf.origin,
                        omega: rf.omega,
                        alpha: rf.alpha,
                        scale: factor * rf.scale,
                    });
                }
            } else {
                return Err(DeckError::parse_error(
                    combo.file.as_deref(),
                    combo.line,
                    Some("LOAD"),
                    format!("LOAD {} references undefined load set {}", combo.sid, li),
                ));
            }
        }
    }

    // --- 11b. Resolve Thermal Load Sets (TEMP, TEMPD, TEMPP1) ---
    let mut thermal_load_sets: BTreeMap<u32, ThermalLoadSet> = BTreeMap::new();
    for (&sid, &t_def) in &raw_tempds {
        let uid = u32::try_from(sid).map_err(|_| {
            DeckError::InvalidModel(format!("TEMPD SID {sid} must be non-negative u32"))
        })?;
        let tls = thermal_load_sets.entry(uid).or_insert_with(|| ThermalLoadSet {
            id: uid,
            name: format!("TEMP_{uid}"),
            ..Default::default()
        });
        tls.default_temp = Some(t_def);
    }
    for te in &raw_temps {
        let uid = u32::try_from(te.sid).map_err(|_| {
            DeckError::parse_error(
                te.file.as_deref(),
                te.line,
                Some("TEMP"),
                format!("TEMP SID {} must be non-negative u32", te.sid),
            )
        })?;
        let nid = mesh.external_ids.internal_node_id(te.gid).ok_or_else(|| {
            DeckError::parse_error(
                te.file.as_deref(),
                te.line,
                Some("TEMP"),
                format!("TEMP {} references undefined GRID {}", te.sid, te.gid),
            )
        })?;
        let tls = thermal_load_sets.entry(uid).or_insert_with(|| ThermalLoadSet {
            id: uid,
            name: format!("TEMP_{uid}"),
            ..Default::default()
        });
        tls.nodal_temps.insert(nid, te.temp);
    }
    for tp1 in &raw_tempp1s {
        let uid = u32::try_from(tp1.sid).map_err(|_| {
            DeckError::parse_error(
                tp1.file.as_deref(),
                tp1.line,
                Some("TEMPP1"),
                format!("TEMPP1 SID {} must be non-negative u32", tp1.sid),
            )
        })?;
        let tls = thermal_load_sets.entry(uid).or_insert_with(|| ThermalLoadSet {
            id: uid,
            name: format!("TEMP_{uid}"),
            ..Default::default()
        });
        let load = ShellThermalLoad {
            t_avg: tp1.t_avg,
            t_prime: tp1.t_prime,
        };
        for &eid_ext in &tp1.eids {
            if let Some(&(eid, _, _, _)) = elem_lookup.get(&eid_ext) {
                tls.shell_temp_gradients.insert(eid, load);
            } else {
                return Err(DeckError::parse_error(
                    tp1.file.as_deref(),
                    tp1.line,
                    Some("TEMPP1"),
                    format!("TEMPP1 {} references undefined EID {}", tp1.sid, eid_ext),
                ));
            }
        }
        for &(start, end) in &tp1.eid_ranges {
            let (lo, hi) = if start <= end { (start, end) } else { (end, start) };
            for (&eid_ext, &(eid, _, _, _)) in &elem_lookup {
                if eid_ext >= lo && eid_ext <= hi {
                    tls.shell_temp_gradients.insert(eid, load);
                }
            }
        }
    }

    // --- 12. Build IndependentLoadCases (NASTRAN SUBCASE NEVER chained into SequentialSteps!) ---
    let mut constraint_sets: BTreeMap<u32, ConstraintSet> = BTreeMap::new();
    let mut combo_cset_cache: BTreeMap<(Option<i64>, Option<i64>), u32> = BTreeMap::new();
    let mut next_synth_cset_id = spc_sets
        .keys()
        .chain(mpc_sets.keys())
        .copied()
        .max()
        .unwrap_or(0)
        .max(0) as u32
        + 1;

    let mut darea_loads: Vec<DareaLoad> = Vec::with_capacity(raw_dareas.len());
    for da in &raw_dareas {
        let sid = u32::try_from(da.sid).map_err(|_| {
            DeckError::parse_error(
                da.file.as_deref(),
                da.line,
                Some("DAREA"),
                format!("DAREA SID {} must be a positive integer", da.sid),
            )
        })?;
        let nid = mesh.external_ids.internal_node_id(da.gid).ok_or_else(|| {
            DeckError::parse_error(
                da.file.as_deref(),
                da.line,
                Some("DAREA"),
                format!("DAREA {sid} references undefined GRID/SPOINT {}", da.gid),
            )
        })?;
        let dofs: Vec<DofKind> = if da.dofs.is_empty() {
            vec![DofKind::Tx]
        } else {
            da.dofs.clone()
        };
        for dof in dofs {
            darea_loads.push(DareaLoad {
                sid,
                node_id: nid,
                dof,
                scale: da.scale,
            });
        }
    }

    let effective_subcases = if subcases.is_empty() {
        // Synthesize a single default independent load case for bulk-only decks.
        let default_spc = spc_sets.keys().next().copied();
        let default_mpc = mpc_sets.keys().next().copied();
        let default_load = final_load_sets.keys().next().copied().map(|v| v as i64);
        let default_temp = thermal_load_sets.keys().next().copied().map(|v| v as i64);
        let default_method = eigen_methods.keys().next().copied().map(|v| v as i64);
        let default_freq = frequency_tables.keys().next().copied().map(|v| v as i64);
        let default_dload = dload_combos
            .keys()
            .next()
            .copied()
            .or_else(|| rload1s.first().map(|r| r.sid))
            .or_else(|| rload2s.first().map(|r| r.sid))
            .or_else(|| tload1s.first().map(|t| t.sid))
            .or_else(|| tload2s.first().map(|t| t.sid))
            .map(|v| v as i64);
        let default_loadset = lseqs.first().map(|l| l.sid as i64);
        let default_tstep = tsteps.keys().next().map(|&v| v as i64);
        let default_nlparm = nlparms.keys().next().map(|&v| v as i64);
        vec![ParsedSubcase {
            id: 1,
            label: Some("DEFAULT".to_string()),
            spc: default_spc,
            mpc: default_mpc,
            load: default_load,
            temp_load: default_temp,
            temp_init: None,
            method: default_method,
            statsub: None,
            frequency: default_freq,
            dload: default_dload,
            sdamping: None,
            loadset: default_loadset,
            tstep: default_tstep,
            nlparm: default_nlparm,
            suport1: None,
            bcontact: None,
            bcset: None,
        }]
    } else {
        subcases
    };

    let active_bcontacts: BTreeSet<i64> = effective_subcases.iter().filter_map(|sc| sc.bcontact).collect();
    let active_bcsets: BTreeSet<i64> = effective_subcases.iter().filter_map(|sc| sc.bcset).collect();

    let mut independent_cases = Vec::with_capacity(effective_subcases.len());
    let mut subcase_suport1s: Vec<(u32, u32)> = Vec::new();
    for sc in effective_subcases {
        let load_set_id = match sc.load {
            Some(lid) => {
                let uid = u32::try_from(lid).map_err(|_| {
                    DeckError::InvalidModel(format!("SUBCASE {} LOAD={lid} invalid", sc.id))
                })?;
                if !final_load_sets.contains_key(&uid) {
                    if sol_type == SolutionType::NormalModes103 {
                        report.record(ReportItem::ignored_non_physical(
                            "LOAD=",
                            format!(
                                "Warning: SUBCASE {} references undefined LOAD set {lid}, unused in SOL 103 normal modes (ignored)",
                                sc.id
                            ),
                        ));
                        None
                    } else {
                        return Err(DeckError::InvalidModel(format!(
                            "SUBCASE {} references undefined LOAD set {lid}",
                            sc.id
                        )));
                    }
                } else {
                    Some(uid)
                }
            }
            None => None,
        };
        let temp_load_set_id = match sc.temp_load {
            Some(tid) => {
                let uid = u32::try_from(tid).map_err(|_| {
                    DeckError::InvalidModel(format!("SUBCASE {} TEMP(LOAD)={tid} invalid", sc.id))
                })?;
                if !thermal_load_sets.contains_key(&uid) {
                    return Err(DeckError::InvalidModel(format!(
                        "SUBCASE {} references undefined TEMPERATURE set {tid}",
                        sc.id
                    )));
                }
                Some(uid)
            }
            None => None,
        };
        let temp_init_set_id = match sc.temp_init {
            Some(tid) => {
                let uid = u32::try_from(tid).map_err(|_| {
                    DeckError::InvalidModel(format!("SUBCASE {} TEMP(INIT)={tid} invalid", sc.id))
                })?;
                if !thermal_load_sets.contains_key(&uid) {
                    return Err(DeckError::InvalidModel(format!(
                        "SUBCASE {} references undefined TEMPERATURE(INITIAL) set {tid}",
                        sc.id
                    )));
                }
                Some(uid)
            }
            None => None,
        };

        let needs_cset = sc.spc.is_some()
            || sc.mpc.is_some()
            || !rbe2_rows.is_empty()
            || !perm_spc_rows.is_empty();
        let constraint_set_id = if !needs_cset {
            None
        } else {
            let key = (sc.spc, sc.mpc);
            if let Some(&existing) = combo_cset_cache.get(&key) {
                Some(existing)
            } else {
                let mut rows = Vec::new();
                // Deduplicate identical single-term Support SPCs (overlapping SPC/SPC1/SPCADD/GRID:PS
                // entries on the same (node, dof) with identical enforced displacement are legal in
                // NASTRAN; conflicting values are preserved so downstream constraint validation
                // rejects them with `SingularConstraint`).
                let mut seen_spc: HashMap<(NodeId, DofKind), f64> = HashMap::new();
                let mut push_support_dedup = |row: LinearConstraintRow| {
                    if row.kind == ConstraintRowKind::Support && row.terms.len() == 1 {
                        let t = row.terms[0];
                        if t.coeff != 0.0 {
                            let g = row.rhs / t.coeff;
                            if let Some(&prev_g) = seen_spc.get(&(t.node, t.dof)) {
                                let scale = 1.0 + prev_g.abs().max(g.abs());
                                if (prev_g - g).abs() <= 1e-15 * scale {
                                    return;
                                }
                            } else {
                                seen_spc.insert((t.node, t.dof), g);
                            }
                        }
                    }
                    rows.push(row);
                };
                if let Some(spc_sid) = sc.spc {
                    let srows = spc_sets.get(&spc_sid).ok_or_else(|| {
                        DeckError::InvalidModel(format!(
                            "SUBCASE {} references undefined SPC set {spc_sid}",
                            sc.id
                        ))
                    })?;
                    for r in srows {
                        push_support_dedup(r.clone());
                    }
                }
                for r in &perm_spc_rows {
                    push_support_dedup(r.clone());
                }
                if let Some(mpc_sid) = sc.mpc {
                    let mrows = mpc_sets.get(&mpc_sid).ok_or_else(|| {
                        DeckError::InvalidModel(format!(
                            "SUBCASE {} references undefined MPC set {mpc_sid}",
                            sc.id
                        ))
                    })?;
                    rows.extend(mrows.clone());
                }
                rows.extend(rbe2_rows.clone());

                let chosen_id = if sc.mpc.is_none() && rbe2_rows.is_empty() && sc.spc.is_some() {
                    sc.spc.unwrap() as u32
                } else if sc.spc.is_some() && sc.mpc.is_none() && !rbe2_rows.is_empty() {
                    let uid = sc.spc.unwrap() as u32;
                    if let Some(cs) = constraint_sets.get_mut(&uid) {
                        cs.rows = rows.clone();
                    }
                    uid
                } else {
                    let uid = next_synth_cset_id;
                    next_synth_cset_id += 1;
                    uid
                };

                let name = match (sc.spc, sc.mpc) {
                    (Some(s), Some(m)) => format!("SPC_{s}_MPC_{m}"),
                    (Some(s), None) => spc_names
                        .get(&s)
                        .and_then(|v| v.first())
                        .cloned()
                        .unwrap_or_else(|| format!("SPC_{s}")),
                    (None, Some(m)) => format!("MPC_{m}"),
                    (None, None) => {
                        if !rbe2_rows.is_empty() {
                            "RBE2_CONSTRAINTS".to_string()
                        } else {
                            "GRID_PS_CONSTRAINTS".to_string()
                        }
                    }
                };
                let mut cs = ConstraintSet::new(chosen_id, name);
                cs.rows = rows;
                constraint_sets.insert(chosen_id, cs);
                combo_cset_cache.insert(key, chosen_id);
                Some(chosen_id)
            }
        };

        let method_id = match sc.method {
            Some(mid) => {
                let uid = u32::try_from(mid).map_err(|_| {
                    DeckError::InvalidModel(format!("SUBCASE {} METHOD={mid} invalid", sc.id))
                })?;
                if !eigen_methods.contains_key(&uid) {
                    return Err(DeckError::InvalidModel(format!(
                        "SUBCASE {} references undefined METHOD set {mid}",
                        sc.id
                    )));
                }
                Some(uid)
            }
            None => None,
        };
        let statsub_id = match sc.statsub {
            Some(ssid) => {
                let uid = u32::try_from(ssid).map_err(|_| {
                    DeckError::InvalidModel(format!("SUBCASE {} STATSUB={ssid} invalid", sc.id))
                })?;
                Some(uid)
            }
            None => None,
        };
        let frequency_set_id = match sc.frequency {
            Some(fid) => {
                let uid = u32::try_from(fid).map_err(|_| {
                    DeckError::InvalidModel(format!("SUBCASE {} FREQUENCY={fid} invalid", sc.id))
                })?;
                if !frequency_tables.contains_key(&uid) {
                    return Err(DeckError::InvalidModel(format!(
                        "SUBCASE {} references undefined FREQUENCY set {fid}",
                        sc.id
                    )));
                }
                Some(uid)
            }
            None => None,
        };
        let dload_set_id = match sc.dload {
            Some(did) => {
                let uid = u32::try_from(did).map_err(|_| {
                    DeckError::InvalidModel(format!("SUBCASE {} DLOAD={did} invalid", sc.id))
                })?;
                let exists = dload_combos.contains_key(&uid)
                    || rload1s.iter().any(|r| r.sid == uid)
                    || rload2s.iter().any(|r| r.sid == uid)
                    || tload1s.iter().any(|t| t.sid == uid)
                    || tload2s.iter().any(|t| t.sid == uid);
                if !exists {
                    return Err(DeckError::InvalidModel(format!(
                        "SUBCASE {} references undefined DLOAD/RLOAD/TLOAD set {did}",
                        sc.id
                    )));
                }
                Some(uid)
            }
            None => None,
        };
        let sdamping_set_id = match sc.sdamping {
            Some(sdid) => {
                let uid = u32::try_from(sdid).map_err(|_| {
                    DeckError::InvalidModel(format!("SUBCASE {} SDAMPING={sdid} invalid", sc.id))
                })?;
                if !tabdmp1s.contains_key(&uid) {
                    return Err(DeckError::InvalidModel(format!(
                        "SUBCASE {} references undefined SDAMPING (TABDMP1) set {sdid}",
                        sc.id
                    )));
                }
                Some(uid)
            }
            None => None,
        };
        let loadset_id = match sc.loadset {
            Some(lsid) => {
                let uid = u32::try_from(lsid).map_err(|_| {
                    DeckError::InvalidModel(format!("SUBCASE {} LOADSET={lsid} invalid", sc.id))
                })?;
                Some(uid)
            }
            None => None,
        };
        let tstep_set_id = match sc.tstep {
            Some(tsid) => {
                let uid = u32::try_from(tsid).map_err(|_| {
                    DeckError::InvalidModel(format!("SUBCASE {} TSTEP={tsid} invalid", sc.id))
                })?;
                if !tsteps.contains_key(&uid) {
                    return Err(DeckError::InvalidModel(format!(
                        "SUBCASE {} references undefined TSTEP set {tsid}",
                        sc.id
                    )));
                }
                Some(uid)
            }
            None => None,
        };
        let nlparm_set_id = match sc.nlparm {
            Some(nlid) => {
                let uid = u32::try_from(nlid).map_err(|_| {
                    DeckError::InvalidModel(format!("SUBCASE {} NLPARM={nlid} invalid", sc.id))
                })?;
                if nlparms.contains_key(&uid) {
                    Some(uid)
                } else if sol_type == SolutionType::NonlinearStatic106 {
                    return Err(DeckError::InvalidModel(format!(
                        "SUBCASE {} references undefined NLPARM set {nlid}",
                        sc.id
                    )));
                } else {
                    None
                }
            }
            None => None,
        };

        if let Some(s1_raw) = sc.suport1 {
            if let Ok(sid) = u32::try_from(s1_raw) {
                subcase_suport1s.push((sc.id, sid));
            }
        }
        let name = sc
            .label
            .unwrap_or_else(|| format!("SUBCASE_{}", sc.id));
        independent_cases.push(IndependentLoadCase {
            id: sc.id,
            name,
            load_set_id,
            constraint_set_id,
            temp_load_set_id,
            temp_init_set_id,
            method_id,
            statsub_id,
            frequency_set_id,
            dload_set_id,
            sdamping_set_id,
            loadset_id,
            tstep_set_id,
            nlparm_set_id,
        });
    }

    let param_g = metadata
        .get("nastran.param.G")
        .and_then(|v| parse_nastran_f64(v).ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let param_w3 = metadata
        .get("nastran.param.W3")
        .and_then(|v| parse_nastran_f64(v).ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let param_w4 = metadata
        .get("nastran.param.W4")
        .and_then(|v| parse_nastran_f64(v).ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);

    let has_discrete_or_1d = !springs.is_empty()
        || !bushings.is_empty()
        || !raw_rbe3s.is_empty()
        || mesh
            .blocks
            .iter()
            .any(|b| b.cell_type == CellType::Line2);
    let auto_spc = metadata
        .get("nastran.param.AUTOSPC")
        .and_then(|v| match v.trim().to_ascii_uppercase().as_str() {
            "YES" | "Y" | "" => Some(true),
            "NO" | "N" => Some(false),
            _ => None,
        })
        .or(if has_discrete_or_1d || k6rot_value == 0.0 {
            // NASTRAN SOL 101 defaults AUTOSPC=YES; enabling it when 1D/RBE3/bushing/spring
            // elements or PARAM,K6ROT,0.0 are present removes uncoupled local zero-stiffness
            // nodal DOFs (e.g. transverse CROD DOFs or coplanar shell RZ) while preserving
            // RHS-only factorization reuse on solid models.
            Some(true)
        } else {
            None
        });
    let auto_spc_eps = metadata
        .get("nastran.param.EPZERO")
        .and_then(|v| parse_nastran_f64(v).ok())
        .filter(|v| v.is_finite() && *v >= 0.0);
    let lgdisp_enabled = metadata
        .get("nastran.param.LGDISP")
        .and_then(|v| {
            parse_nastran_i64(v)
                .ok()
                .or_else(|| parse_nastran_f64(v).ok().map(|f| if f > 0.0 { 1 } else { -1 }))
        })
        .is_some_and(|v| v > 0);
    let nlgeom = lgdisp_enabled && sol_type == SolutionType::NonlinearStatic106;

    let mut case = CaseIR {
        name: model_name,
        mesh: std::sync::Arc::new(mesh),
        materials,
        properties,
        load_sets: final_load_sets,
        constraint_sets,
        analysis: AnalysisSequence::IndependentCases(independent_cases),
        metadata,
        auto_spc,
        auto_spc_eps,
        springs,
        bushings,
        point_masses,
        scalar_masses,
        scalar_points,
        wtmass,
        thermal_load_sets,
        sol_type,
        eigen_methods,
        coupled_mass,
        frequency_tables,
        table_d1s,
        darea_loads,
        rload1s,
        rload2s,
        dload_combos,
        lseqs,
        tabdmp1s,
        param_g,
        param_w3,
        param_w4,
        tsteps,
        tload1s,
        tload2s,
        nlparms,
        nlgeom,
        contact_pairs: Vec::new(),
    };

    // Resolve SUPORT / SUPORT1 reference DOFs into CaseIR inertia-relief tables.
    if !raw_suports.is_empty() {
        let mut resolved = Vec::new();
        for (gid, dofs) in &raw_suports {
            let nid = case.mesh.external_ids.internal_node_id(*gid).ok_or_else(|| {
                DeckError::InvalidModel(format!("SUPORT references undefined GRID {gid}"))
            })?;
            for &dof in dofs {
                resolved.push(SuportDof { node: nid, dof });
            }
        }
        case.set_suport_dofs(&resolved);
    }
    for (sid_raw, entries) in &raw_suport1s {
        if let Ok(sid) = u32::try_from(*sid_raw) {
            let mut resolved = Vec::new();
            for (gid, dofs) in entries {
                let nid = case.mesh.external_ids.internal_node_id(*gid).ok_or_else(|| {
                    DeckError::InvalidModel(format!(
                        "SUPORT1({sid}) references undefined GRID {gid}"
                    ))
                })?;
                for &dof in dofs {
                    resolved.push(SuportDof { node: nid, dof });
                }
            }
            case.set_suport1_set(sid, &resolved);
        }
    }
    for (sc_id, sid) in subcase_suport1s {
        case.set_subcase_suport1_id(sc_id, sid);
    }

    // Resolve thermal analysis mode, MAT4 materials, and thermal BCs (CONV / QBDY1 / TEMP / SPC).
    if let Some(tm) = thermal_mode {
        case.set_thermal_analysis_mode(tm);
    }
    for tmat in raw_mat4s.values() {
        case.set_thermal_material(tmat);
    }
    if thermal_mode.is_some() || !raw_mat4s.is_empty() || !raw_convs.is_empty() || !raw_qbdy1s.is_empty() {
        // Helper to resolve a CHBDYE / CHBDYG surface element ID to `(ElemId, face_idx)`.
        let resolve_surface_face = |surf_eid: i64| -> Option<(ElemId, usize)> {
            if let Some(&(solid_ext, fidx)) = raw_chbdyes.get(&surf_eid) {
                let eid = case.mesh.external_ids.internal_elem_id(solid_ext)?;
                return Some((eid, fidx));
            }
            if let Some(gids) = raw_chbdygs.get(&surf_eid) {
                let target: BTreeSet<NodeId> = gids
                    .iter()
                    .filter_map(|&g| case.mesh.external_ids.internal_node_id(g))
                    .collect();
                if !target.is_empty() {
                    for block in &case.mesh.blocks {
                        let faces = block.cell_type.canonical_faces();
                        for (li, &eid) in block.elem_ids.iter().enumerate() {
                            let conn = block.nodes_of(li);
                            for (fi, &floc) in faces.iter().enumerate() {
                                if floc.len() == target.len()
                                    && floc.iter().all(|&k| target.contains(&conn[k]))
                                {
                                    return Some((eid, fi));
                                }
                            }
                        }
                    }
                }
            }
            None
        };

        // Lookup nodal temperature across all parsed TEMP / TEMPD load sets
        let lookup_grid_temp = |ext_gid: i64| -> Option<f64> {
            let nid = case.mesh.external_ids.internal_node_id(ext_gid)?;
            for tls in case.thermal_load_sets.values() {
                if let Some(&t) = tls.nodal_temps.get(&nid) {
                    return Some(t);
                }
            }
            for tls in case.thermal_load_sets.values() {
                if let Some(t) = tls.default_temp {
                    return Some(t);
                }
            }
            None
        };

        let mut bc_set = ThermalBoundarySet {
            id: 1,
            dirichlet: Vec::new(),
            convection: Vec::new(),
            fluxes: Vec::new(),
            sources: Vec::new(),
        };

        // Collect ambient grid IDs used by CONV so they aren't confused with structural Dirichlet nodes
        let mut ambient_nodes: BTreeSet<NodeId> = BTreeSet::new();
        for &(surf_eid, pconid, ta1_gid) in &raw_convs {
            if let Some(nid) = case.mesh.external_ids.internal_node_id(ta1_gid) {
                ambient_nodes.insert(nid);
            }
            let Some((elem, face_idx)) = resolve_surface_face(surf_eid) else {
                continue;
            };
            let h = raw_pconvs
                .get(&pconid)
                .and_then(|mid| raw_mat4s.get(mid))
                .and_then(|m| m.convection_h)
                .unwrap_or(0.0);
            let t_ambient = lookup_grid_temp(ta1_gid).unwrap_or(0.0);
            bc_set.convection.push(ThermalConvectionBc {
                elem,
                face_idx,
                h,
                t_ambient,
            });
        }

        for &(_sid, q0, ref eids) in &raw_qbdy1s {
            for &surf_eid in eids {
                if let Some((elem, face_idx)) = resolve_surface_face(surf_eid) {
                    bc_set.fluxes.push(ThermalFluxBc {
                        elem,
                        face_idx,
                        flux: q0,
                    });
                }
            }
        }

        // Fixed boundary temperatures from SPC rows (component 1 = Tx in thermal BDF)
        let mut dirichlet_map: BTreeMap<NodeId, f64> = BTreeMap::new();
        for cs in case.constraint_sets.values() {
            for row in cs.support_rows() {
                if row.terms.len() == 1 && row.terms[0].dof == DofKind::Tx {
                    let nid = row.terms[0].node;
                    if !ambient_nodes.contains(&nid) {
                        let val = row.rhs / row.terms[0].coeff;
                        dirichlet_map.insert(nid, val);
                    }
                }
            }
        }
        // If no SPC-based Dirichlet temperatures were specified on a thermal model,
        // accept TEMP cards on mesh-attached (non-ambient) nodes as Dirichlet BCs.
        if dirichlet_map.is_empty() {
            for tls in case.thermal_load_sets.values() {
                for (&nid, &t) in &tls.nodal_temps {
                    if !ambient_nodes.contains(&nid) {
                        dirichlet_map.insert(nid, t);
                    }
                }
            }
        }
        for (node, temperature) in dirichlet_map {
            bc_set.dirichlet.push(ThermalDirichletBc { node, temperature });
        }
        case.set_thermal_bc_set(&bc_set);
    }

    // --- Resolve MSC NASTRAN BCONTACT (BCTABLE/BCBODY/BSURF) & NX NASTRAN BCSET (BCTSET/BCTPARA/BSURFS) ---
    let max_e_mat = case
        .materials
        .values()
        .filter_map(|m| m.params.get("E").copied())
        .fold(0.0_f64, f64::max);
    let auto_contact_penalty = if max_e_mat > 0.0 { 10.0 * max_e_mat } else { 1.0e6 };

    // Helper: map internal ElemId -> (block_idx, local_idx)
    let mut elem_loc: HashMap<ElemId, (usize, usize)> = HashMap::new();
    for (bi, block) in case.mesh.blocks.iter().enumerate() {
        for (li, &eid) in block.elem_ids.iter().enumerate() {
            elem_loc.insert(eid, (bi, li));
        }
    }

    // Active MSC BCONTACT IDs from subcases
    if !active_bcontacts.is_empty() && !raw_bctables.is_empty() {
        // Count sorted face node tuples across all 3D solid elements to find exterior boundary faces
        let mut solid_face_counts: HashMap<Vec<usize>, usize> = HashMap::new();
        for block in &case.mesh.blocks {
            if block.cell_type.dimension() == 3 {
                for li in 0..block.num_elems() {
                    let conn = block.nodes_of(li);
                    for &f in block.cell_type.canonical_faces() {
                        let mut key: Vec<usize> = f.iter().map(|&k| conn[k].0).collect();
                        key.sort_unstable();
                        *solid_face_counts.entry(key).or_insert(0) += 1;
                    }
                }
            }
        }
        let resolve_bsurf_body = |bid: i64| -> (Vec<NodeId>, Vec<(ElemId, usize)>, f64, bool) {
            let mut nodes = BTreeSet::new();
            let mut faces = Vec::new();
            let mut has_solid = false;
            let Some(body) = raw_bcbodies.get(&bid) else {
                return (Vec::new(), Vec::new(), 0.0, false);
            };
            let Some(eids) = raw_bsurfs.get(&body.bsid) else {
                return (Vec::new(), Vec::new(), body.fric, false);
            };
            for &ext_eid in eids {
                let Some(eid) = case.mesh.external_ids.internal_elem_id(ext_eid) else {
                    continue;
                };
                let Some(&(bi, li)) = elem_loc.get(&eid) else {
                    continue;
                };
                let block = &case.mesh.blocks[bi];
                let conn = block.nodes_of(li);
                if block.cell_type.dimension() == 2 {
                    faces.push((eid, 0));
                    for &n in conn {
                        nodes.insert(n);
                    }
                } else if block.cell_type.dimension() == 3 {
                    has_solid = true;
                    for (fi, &f) in block.cell_type.canonical_faces().iter().enumerate() {
                        let mut key: Vec<usize> = f.iter().map(|&k| conn[k].0).collect();
                        key.sort_unstable();
                        if solid_face_counts.get(&key).copied().unwrap_or(0) == 1 {
                            faces.push((eid, fi));
                            for &k in f {
                                nodes.insert(conn[k]);
                            }
                        }
                    }
                }
            }
            (nodes.into_iter().collect(), faces, body.fric, has_solid)
        };
        let mut glued_ties: Vec<TieConstraintSpec> = Vec::new();
        for tid in active_bcontacts {
            if let Some(pairs) = raw_bctables.get(&tid) {
                for (pi, p) in pairs.iter().enumerate() {
                    let (slave_nodes, slave_faces, s_fric, slave_is_solid) =
                        resolve_bsurf_body(p.slave_bid);
                    let (master_nodes, master_faces, m_fric, master_is_solid) =
                        resolve_bsurf_body(p.master_bid);
                    if !slave_nodes.is_empty() && !master_faces.is_empty() {
                        if p.glued {
                            // For shell-edge-to-solid-face glued T-joints (IGLUE=1), orient the
                            // 2D shell nodes as slave projecting onto the 3D solid exterior faces.
                            let (tie_slaves, tie_master_faces) =
                                if slave_is_solid && !master_is_solid && !slave_faces.is_empty() {
                                    (master_nodes, slave_faces)
                                } else {
                                    (slave_nodes, master_faces)
                                };
                            glued_ties.push(TieConstraintSpec {
                                name: format!("BCTABLE_GLUE_{tid}_{}", pi + 1),
                                slave_nodes: tie_slaves,
                                slave_faces: Vec::new(),
                                master: TieMasterSurface::ElementFaces {
                                    faces: tie_master_faces,
                                },
                                position_tolerance: p.error_tol,
                                coupled_dofs: vec![DofKind::Tx, DofKind::Ty, DofKind::Tz],
                            });
                        } else {
                            let mu = p.fric.unwrap_or_else(|| s_fric.max(m_fric));
                            case.contact_pairs.push(ContactPairSpec {
                                name: format!("BCTABLE_{tid}_{}", pi + 1),
                                slave_nodes,
                                slave_areas: Vec::new(),
                                master: ContactSurfaceSpec::ElementFaces { faces: master_faces },
                                formulation: ContactFormulation::Penalty,
                                normal_penalty: auto_contact_penalty,
                                friction_coeff: mu,
                                tangential_penalty: None,
                                al_penetration_tol: 1e-9,
                                al_max_augments: 25,
                            });
                        }
                    }
                }
            }
        }
        if !glued_ties.is_empty() {
            case.set_tie_specs(&glued_ties);
        }
        if !case.contact_pairs.is_empty() {
            case.sol_type = SolutionType::NonlinearStatic106;
        }
    }

    // Active NX BCSET / BGSET (BCTSET / BCTADD / BGSET / BGADD / BCTPARA / BSURFS / BSURF)
    if (!active_bcsets.is_empty() && (!raw_bctsets.is_empty() || !raw_bctadds.is_empty()))
        || !raw_bgsets.is_empty()
    {
        let resolve_bsurfs_region = |rid: i64| -> (Vec<NodeId>, Vec<(ElemId, usize)>) {
            let mut nodes = BTreeSet::new();
            let mut faces = Vec::new();
            if let Some(entries) = raw_bsurfs_faces.get(&rid) {
                for &(ext_eid, g3) in entries {
                    let Some(eid) = case.mesh.external_ids.internal_elem_id(ext_eid) else {
                        continue;
                    };
                    let Some(&(bi, li)) = elem_loc.get(&eid) else {
                        continue;
                    };
                    let req_nids: Vec<NodeId> = g3
                        .iter()
                        .filter_map(|&g| case.mesh.external_ids.internal_node_id(g))
                        .collect();
                    if req_nids.len() < 3 {
                        continue;
                    }
                    let block = &case.mesh.blocks[bi];
                    let conn = block.nodes_of(li);
                    for (fi, &f) in block.cell_type.canonical_faces().iter().enumerate() {
                        if req_nids.iter().all(|rn| f.iter().any(|&k| conn[k] == *rn)) {
                            faces.push((eid, fi));
                            for &k in f {
                                nodes.insert(conn[k]);
                            }
                            break;
                        }
                    }
                }
            } else if let Some(ext_eids) = raw_bsurfs.get(&rid) {
                // Simcenter BSURF shell/2D element list fallback
                for &ext_eid in ext_eids {
                    let Some(eid) = case.mesh.external_ids.internal_elem_id(ext_eid) else {
                        continue;
                    };
                    let Some(&(bi, li)) = elem_loc.get(&eid) else {
                        continue;
                    };
                    let block = &case.mesh.blocks[bi];
                    let conn = block.nodes_of(li);
                    for &nid in conn {
                        nodes.insert(nid);
                    }
                    faces.push((eid, 0));
                }
            }
            (nodes.into_iter().collect(), faces)
        };
        let mut nx_ties: Vec<TieConstraintSpec> = Vec::new();
        let mut nx_mortars: Vec<MortarContactPairSpec> = Vec::new();

        // Expand BCTADD / BGADD unions into active contact & glue set IDs
        let mut expanded_bcsets: BTreeSet<i64> = BTreeSet::new();
        let mut expanded_bgsets: BTreeSet<i64> = BTreeSet::new();
        for csid in active_bcsets {
            if let Some(children) = raw_bctadds.get(&csid) {
                for &child in children {
                    expanded_bcsets.insert(child);
                }
            } else if raw_bctsets.contains_key(&csid) {
                expanded_bcsets.insert(csid);
            }
            if let Some(children) = raw_bgadds.get(&csid) {
                for &child in children {
                    expanded_bgsets.insert(child);
                }
            } else if raw_bgsets.contains_key(&csid) {
                expanded_bgsets.insert(csid);
            }
        }
        // Always materialize BGSET glue pairs referenced by BGSET/BGADD
        for gsid in expanded_bgsets {
            if let Some(pairs) = raw_bgsets.get(&gsid) {
                for (pi, p) in pairs.iter().enumerate() {
                    let (slave_nodes, slave_faces) = resolve_bsurfs_region(p.src_id);
                    let (_master_nodes, master_faces) = resolve_bsurfs_region(p.tgt_id);
                    if slave_nodes.is_empty() || master_faces.is_empty() {
                        continue;
                    }
                    nx_ties.push(TieConstraintSpec {
                        name: format!("BGSET_{gsid}_{}", pi + 1),
                        slave_nodes,
                        slave_faces,
                        master: TieMasterSurface::ElementFaces { faces: master_faces },
                        position_tolerance: None,
                        coupled_dofs: Vec::new(),
                    });
                }
            }
        }
        for csid in expanded_bcsets {
            let is_tied = raw_bctpara_tied.get(&csid).copied().unwrap_or(false);
            if let Some(pairs) = raw_bctsets.get(&csid) {
                for (pi, p) in pairs.iter().enumerate() {
                    let (slave_nodes, slave_faces) = resolve_bsurfs_region(p.src_id);
                    let (_master_nodes, master_faces) = resolve_bsurfs_region(p.tgt_id);
                    if slave_nodes.is_empty() || master_faces.is_empty() {
                        continue;
                    }
                    let pname = format!("BCTSET_{csid}_{}", pi + 1);
                    if is_tied {
                        nx_ties.push(TieConstraintSpec {
                            name: pname,
                            slave_nodes,
                            slave_faces,
                            master: TieMasterSurface::ElementFaces { faces: master_faces },
                            position_tolerance: None,
                            coupled_dofs: Vec::new(),
                        });
                    } else {
                        if !slave_faces.is_empty() {
                            nx_mortars.push(MortarContactPairSpec {
                                name: pname.clone(),
                                slave_faces,
                                master_faces: master_faces.clone(),
                                formulation: ContactFormulation::Penalty,
                                normal_penalty: auto_contact_penalty,
                                friction_coeff: p.fric,
                                tangential_penalty: None,
                                al_penetration_tol: 1e-9,
                                al_max_augments: 25,
                                position_tolerance: None,
                            });
                        }
                        case.contact_pairs.push(ContactPairSpec {
                            name: pname,
                            slave_nodes,
                            slave_areas: Vec::new(),
                            master: ContactSurfaceSpec::ElementFaces { faces: master_faces },
                            formulation: ContactFormulation::Penalty,
                            normal_penalty: auto_contact_penalty,
                            friction_coeff: p.fric,
                            tangential_penalty: None,
                            al_penetration_tol: 1e-9,
                            al_max_augments: 25,
                        });
                    }
                }
            }
        }
        if !nx_ties.is_empty() {
            case.set_tie_specs(&nx_ties);
        }
        if !nx_mortars.is_empty() {
            case.set_mortar_contact_pairs(&nx_mortars);
        }
    }

    case.validate()?;

    if options.check_mesh_quality {
        report.mesh_quality = inspect_mesh_quality_for_case(&case);
    }

    let total_elems = case.total_structural_elements();
    if case.mesh.num_nodes() == 0 || total_elems == 0 {
        report.mesh_quality.num_nodes = case.mesh.num_nodes();
        report.mesh_quality.num_elements = total_elems;
        report.mesh_quality.valid = false;
        if report.accepted_downgrades.is_empty() && options.fail_on_unsupported_physics {
            return Err(DeckError::InvalidModel(format!(
                "Deck contains an empty mesh (nodes={}, elements={}); at least 1 node and 1 element are required",
                case.mesh.num_nodes(),
                total_elems
            )));
        }
        report.blocked_by_unsupported_physics = true;
        report.warnings.push(format!(
            "Empty mesh cannot be solved (nodes={}, elements={})",
            case.mesh.num_nodes(),
            total_elems
        ));
    }

    Ok((case, report))
}

fn parse_case_control(
    lines: &[RawCaseLine],
    report: &mut ImportReport,
    metadata: &mut BTreeMap<String, String>,
) -> (Option<String>, Vec<ParsedSubcase>) {
    let mut title: Option<String> = None;
    let mut global_spc: Option<i64> = None;
    let mut global_mpc: Option<i64> = None;
    let mut global_load: Option<i64> = None;
    let mut global_temp_load: Option<i64> = None;
    let mut global_temp_init: Option<i64> = None;
    let mut global_method: Option<i64> = None;
    let mut global_statsub: Option<i64> = None;
    let mut global_frequency: Option<i64> = None;
    let mut global_dload: Option<i64> = None;
    let mut global_sdamping: Option<i64> = None;
    let mut global_loadset: Option<i64> = None;
    let mut global_tstep: Option<i64> = None;
    let mut global_nlparm: Option<i64> = None;
    let mut global_suport1: Option<i64> = None;
    let mut global_bcontact: Option<i64> = None;
    let mut global_bcset: Option<i64> = None;
    let mut global_label: Option<String> = None;
    let mut subcases: Vec<ParsedSubcase> = Vec::new();
    let mut in_subcase = false;
    let mut in_set_continuation = false;

    for cl in lines {
        let text = cl.text.trim();
        let upper = text.to_ascii_uppercase();

        if in_set_continuation {
            in_set_continuation = text.ends_with(',');
            report.record(
                ReportItem::ignored_non_physical(
                    "SET",
                    format!("Non-physical Case Control SET continuation `{text}` ignored"),
                )
                .with_source(cl.file.clone(), Some(cl.line)),
            );
            continue;
        }

        // SUBCASE <id>
        if let Some(rest) = strip_keyword_prefix(&upper, "SUBCASE") {
            let id_str = rest
                .trim_start_matches(|c: char| c.is_whitespace() || c == '=')
                .split_whitespace()
                .next()
                .unwrap_or("1");
            let id = id_str.parse::<u32>().unwrap_or((subcases.len() + 1) as u32);
            subcases.push(ParsedSubcase {
                id,
                label: global_label.clone(),
                spc: global_spc,
                mpc: global_mpc,
                load: global_load,
                temp_load: global_temp_load,
                temp_init: global_temp_init,
                method: global_method,
                statsub: global_statsub,
                frequency: global_frequency,
                dload: global_dload,
                sdamping: global_sdamping,
                loadset: global_loadset,
                tstep: global_tstep,
                nlparm: global_nlparm,
                suport1: global_suport1,
                bcontact: global_bcontact,
                bcset: global_bcset,
            });
            in_subcase = true;
            report.record(
                ReportItem::exact(
                    "SUBCASE",
                    Some(format!("IndependentLoadCase({id})")),
                    "NASTRAN SUBCASE mapped strictly to IndependentLoadCase",
                )
                .with_source(cl.file.clone(), Some(cl.line)),
            );
            continue;
        }

        // Case Control `PARAM,NAME,VAL` or `PARAM NAME VAL`: route through `classify_param_card`
        // identically to Bulk Data `PARAM` cards!
        if let Some(rest) = strip_param_prefix(text) {
            let fields: Vec<String> = if rest.contains(',') {
                rest.split(',').map(|s| s.trim().to_string()).collect()
            } else {
                rest.split_whitespace().map(|s| s.to_string()).collect()
            };
            let synthetic_card = RawBulkCard {
                name: "PARAM".to_string(),
                fields,
                file: cl.file.clone(),
                line: cl.line,
            };
            classify_param_card(&synthetic_card, report, metadata);
            continue;
        }

        // Split key = value (handling parenthesized modifiers like DISPLACEMENT(PLOT) = ALL).
        let (lhs_raw, rhs_raw) = match text.split_once('=') {
            Some((l, r)) => (l.trim(), r.trim()),
            None => (text, ""),
        };
        let key_base = lhs_raw
            .split('(')
            .next()
            .unwrap_or(lhs_raw)
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_uppercase();

        if matches_nastran_abbrev(&key_base, "TITLE", 4) {
            if title.is_none() {
                title = Some(rhs_raw.to_string());
            }
            report.record(
                ReportItem::ignored_non_physical("TITLE", "Display title preserved in metadata")
                    .with_source(cl.file.clone(), Some(cl.line)),
            );
        } else if matches_nastran_abbrev(&key_base, "SUBTITLE", 4) {
            metadata.insert("nastran.subtitle".to_string(), rhs_raw.to_string());
            report.record(
                ReportItem::ignored_non_physical(
                    "SUBTITLE",
                    "Display subtitle preserved in metadata",
                )
                .with_source(cl.file.clone(), Some(cl.line)),
            );
        } else if matches_nastran_abbrev(&key_base, "LABEL", 4) {
            if in_subcase {
                if let Some(sc) = subcases.last_mut() {
                    sc.label = Some(rhs_raw.to_string());
                }
            } else {
                global_label = Some(rhs_raw.to_string());
            }
            report.record(
                ReportItem::exact("LABEL", None, format!("Subcase label `{rhs_raw}`"))
                    .with_source(cl.file.clone(), Some(cl.line)),
            );
        } else if key_base == "SPC" {
            if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.spc = Some(val);
                    }
                } else {
                    global_spc = Some(val);
                }
                report.record(
                    ReportItem::exact("SPC=", Some(format!("SPC({val})")), "Case Control SPC selection")
                        .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if key_base == "MPC" {
            if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.mpc = Some(val);
                    }
                } else {
                    global_mpc = Some(val);
                }
                report.record(
                    ReportItem::exact("MPC=", Some(format!("MPC({val})")), "Case Control MPC selection")
                        .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if key_base == "SUPORT1" {
            if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.suport1 = Some(val);
                    }
                } else {
                    global_suport1 = Some(val);
                }
                report.record(
                    ReportItem::exact(
                        "SUPORT1=",
                        Some(format!("SUPORT1({val})")),
                        "Case Control inertia-relief SUPORT1 selection",
                    )
                    .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if key_base == "LOAD" {
            if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.load = Some(val);
                    }
                } else {
                    global_load = Some(val);
                }
                report.record(
                    ReportItem::exact("LOAD=", Some(format!("LOAD({val})")), "Case Control LOAD selection")
                        .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if matches_nastran_abbrev(&key_base, "TEMPERATURE", 4) {
            if let Ok(val) = rhs_raw.parse::<i64>() {
                let modifier = lhs_raw
                    .split_once('(')
                    .and_then(|(_, after)| after.split(')').next())
                    .map(|s| s.trim().to_ascii_uppercase())
                    .unwrap_or_default();
                let is_init = matches_nastran_abbrev(&modifier, "INITIAL", 4);
                let is_mat_only = matches_nastran_abbrev(&modifier, "MATERIAL", 3);
                if is_init {
                    if in_subcase {
                        if let Some(sc) = subcases.last_mut() {
                            sc.temp_init = Some(val);
                        }
                    } else {
                        global_temp_init = Some(val);
                    }
                    report.record(
                        ReportItem::exact(
                            "TEMPERATURE(INITIAL)",
                            Some(format!("TEMP_INIT({val})")),
                            "Case Control initial reference temperature selection",
                        )
                        .with_source(cl.file.clone(), Some(cl.line)),
                    );
                } else if is_mat_only {
                    report.record(
                        ReportItem::ignored_non_physical(
                            "TEMPERATURE(MATERIAL)",
                            format!("Material temperature reference set {val} noted"),
                        )
                        .with_source(cl.file.clone(), Some(cl.line)),
                    );
                } else {
                    // Bare TEMPERATURE=sid, TEMPERATURE(LOAD)=sid, or TEMPERATURE(BOTH)=sid
                    // all select the static thermal load set `sid` (with T_ref from INITIAL or MAT.TREF).
                    if in_subcase {
                        if let Some(sc) = subcases.last_mut() {
                            sc.temp_load = Some(val);
                        }
                    } else {
                        global_temp_load = Some(val);
                    }
                    report.record(
                        ReportItem::exact(
                            "TEMPERATURE",
                            Some(format!("TEMP_LOAD({val})")),
                            "Case Control static thermal load selection",
                        )
                        .with_source(cl.file.clone(), Some(cl.line)),
                    );
                }
            }
        } else if matches_nastran_abbrev(&key_base, "METHOD", 4) {
            let modifier = lhs_raw
                .split_once('(')
                .and_then(|(_, after)| after.split(')').next())
                .map(|s| s.trim().to_ascii_uppercase())
                .unwrap_or_default();
            if !modifier.is_empty() && !matches_nastran_abbrev(&modifier, "STRUCTURE", 4) {
                report.record(
                    ReportItem::unsupported_physics(
                        &key_base,
                        format!("Unsupported METHOD({modifier}) directive `{text}` (Fail-Closed)"),
                    )
                    .with_source(cl.file.clone(), Some(cl.line)),
                );
            } else if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.method = Some(val);
                    }
                } else {
                    global_method = Some(val);
                }
                report.record(
                    ReportItem::exact(
                        "METHOD=",
                        Some(format!("METHOD({val})")),
                        "Case Control real eigenvalue extraction method selection",
                    )
                    .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if matches_nastran_abbrev(&key_base, "STATSUB", 4) {
            if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.statsub = Some(val);
                    }
                } else {
                    global_statsub = Some(val);
                }
                report.record(
                    ReportItem::exact(
                        "STATSUB=",
                        Some(format!("STATSUB({val})")),
                        "Case Control buckling static preload subcase selection",
                    )
                    .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if matches_nastran_abbrev(&key_base, "FREQUENCY", 4) {
            if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.frequency = Some(val);
                    }
                } else {
                    global_frequency = Some(val);
                }
                report.record(
                    ReportItem::exact(
                        "FREQUENCY=",
                        Some(format!("FREQUENCY({val})")),
                        "Case Control excitation frequency table selection",
                    )
                    .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if matches_nastran_abbrev(&key_base, "DLOAD", 4) {
            if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.dload = Some(val);
                    }
                } else {
                    global_dload = Some(val);
                }
                report.record(
                    ReportItem::exact(
                        "DLOAD=",
                        Some(format!("DLOAD({val})")),
                        "Case Control dynamic load set selection",
                    )
                    .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if matches_nastran_abbrev(&key_base, "SDAMPING", 5) {
            let modifier = lhs_raw
                .split_once('(')
                .and_then(|(_, after)| after.split(')').next())
                .map(|s| s.trim().to_ascii_uppercase())
                .unwrap_or_default();
            if !modifier.is_empty() && !matches_nastran_abbrev(&modifier, "STRUCTURE", 4) {
                report.record(
                    ReportItem::unsupported_physics(
                        &key_base,
                        format!("Unsupported SDAMPING({modifier}) directive `{text}` (Fail-Closed)"),
                    )
                    .with_source(cl.file.clone(), Some(cl.line)),
                );
            } else if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.sdamping = Some(val);
                    }
                } else {
                    global_sdamping = Some(val);
                }
                report.record(
                    ReportItem::exact(
                        "SDAMPING=",
                        Some(format!("SDAMPING({val})")),
                        "Case Control modal damping table selection",
                    )
                    .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if matches_nastran_abbrev(&key_base, "LOADSET", 5) {
            if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.loadset = Some(val);
                    }
                } else {
                    global_loadset = Some(val);
                }
                report.record(
                    ReportItem::exact(
                        "LOADSET=",
                        Some(format!("LOADSET({val})")),
                        "Case Control static-to-dynamic LSEQ loadset selection",
                    )
                    .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if matches_nastran_abbrev(&key_base, "TSTEP", 4) {
            if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.tstep = Some(val);
                    }
                } else {
                    global_tstep = Some(val);
                }
                report.record(
                    ReportItem::exact(
                        "TSTEP=",
                        Some(format!("TSTEP({val})")),
                        "Case Control transient time-step schedule selection",
                    )
                    .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if key_base == "NLPARM" {
            if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.nlparm = Some(val);
                    }
                } else {
                    global_nlparm = Some(val);
                }
                report.record(
                    ReportItem::exact(
                        "NLPARM=",
                        Some(format!("NLPARM({val})")),
                        "Case Control nonlinear static iteration control selection",
                    )
                    .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if key_base == "BCONTACT" {
            if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.bcontact = Some(val);
                    }
                } else {
                    global_bcontact = Some(val);
                }
                report.record(
                    ReportItem::exact(
                        "BCONTACT=",
                        Some(format!("BCTABLE({val})")),
                        "MSC NASTRAN Case Control contact table selection",
                    )
                    .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if key_base == "BCSET" || key_base == "BGSET" {
            if let Ok(val) = rhs_raw.parse::<i64>() {
                if in_subcase {
                    if let Some(sc) = subcases.last_mut() {
                        sc.bcset = Some(val);
                    }
                } else {
                    global_bcset = Some(val);
                }
                report.record(
                    ReportItem::exact(
                        format!("{key_base}="),
                        Some(format!("{key_base}({val})")),
                        "Simcenter/NX NASTRAN Case Control contact/glue set selection",
                    )
                    .with_source(cl.file.clone(), Some(cl.line)),
                );
            }
        } else if key_base == "BCTPARM" || key_base == "BGPARM" {
            report.record(
                ReportItem::exact(
                    format!("{key_base}="),
                    Some(format!("{key_base}({rhs_raw})")),
                    "Simcenter/NX NASTRAN Case Control contact/glue parameter reference",
                )
                .with_source(cl.file.clone(), Some(cl.line)),
            );
        } else if key_base == "RESVEC"
            && (rhs_raw.eq_ignore_ascii_case("NO")
                || rhs_raw.eq_ignore_ascii_case("NONE")
                || lhs_raw.to_ascii_uppercase().contains("(NO)"))
        {
            report.record(
                ReportItem::exact(
                    "RESVEC=NO",
                    Some("ResidualVectors(disabled)".to_string()),
                    "Case Control residual vector augmentation explicitly disabled",
                )
                .with_source(cl.file.clone(), Some(cl.line)),
            );
        } else if is_non_physical_case_control_key(&key_base) {
            if key_base == "SET" && text.ends_with(',') {
                in_set_continuation = true;
            }
            report.record(
                ReportItem::ignored_non_physical(
                    &key_base,
                    format!("Non-physical Case Control output/display request `{text}` ignored"),
                )
                .with_source(cl.file.clone(), Some(cl.line)),
            );
        } else {
            report.record(
                ReportItem::unsupported_physics(
                    &key_base,
                    format!("Unsupported Case Control directive `{text}` (Fail-Closed)"),
                )
                .with_source(cl.file.clone(), Some(cl.line)),
            );
        }
    }

    if subcases.is_empty()
        && (global_spc.is_some()
            || global_mpc.is_some()
            || global_load.is_some()
            || global_temp_load.is_some()
            || global_temp_init.is_some()
            || global_method.is_some()
            || global_statsub.is_some()
            || global_frequency.is_some()
            || global_dload.is_some()
            || global_sdamping.is_some()
            || global_loadset.is_some()
            || global_tstep.is_some()
            || global_nlparm.is_some()
            || global_suport1.is_some()
            || global_bcontact.is_some()
            || global_bcset.is_some())
    {
        subcases.push(ParsedSubcase {
            id: 1,
            label: global_label,
            spc: global_spc,
            mpc: global_mpc,
            load: global_load,
            temp_load: global_temp_load,
            temp_init: global_temp_init,
            method: global_method,
            statsub: global_statsub,
            frequency: global_frequency,
            dload: global_dload,
            sdamping: global_sdamping,
            loadset: global_loadset,
            tstep: global_tstep,
            nlparm: global_nlparm,
            suport1: global_suport1,
            bcontact: global_bcontact,
            bcset: global_bcset,
        });
    }

    (title, subcases)
}

fn classify_param_card(
    card: &RawBulkCard,
    report: &mut ImportReport,
    metadata: &mut BTreeMap<String, String>,
) {
    let param_name = card
        .fields
        .first()
        .map(|s| s.trim().to_ascii_uppercase())
        .unwrap_or_default();
    let param_val = card
        .fields
        .get(1)
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    let card_tag = format!("PARAM,{param_name}");
    metadata.insert(format!("nastran.param.{param_name}"), param_val.clone());

    if param_name == "AUTOSPC" {
        let val_upper = param_val.to_ascii_uppercase();
        match val_upper.as_str() {
            "YES" | "Y" | "" => {
                report.record(
                    ReportItem::exact(
                        card_tag,
                        Some("CaseIR.auto_spc(true)".to_string()),
                        "Automatic single-point constraint enabled (PARAM,AUTOSPC,YES)",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "NO" | "N" => {
                report.record(
                    ReportItem::exact(
                        card_tag,
                        Some("CaseIR.auto_spc(false)".to_string()),
                        "Automatic single-point constraint disabled (PARAM,AUTOSPC,NO)",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            _ => {
                report.record(
                    ReportItem::unsupported_physics(
                        card_tag,
                        format!("Invalid PARAM,AUTOSPC,{param_val} (expected YES/NO, Fail-Closed)"),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
        }
        return;
    }

    if param_name == "COUPMASS" {
        let parsed_val = if param_val.is_empty() {
            Ok(-1)
        } else {
            parse_nastran_i64(&param_val)
                .or_else(|_| parse_nastran_f64(&param_val).map(|f| if f > 0.0 { 1 } else { -1 }))
        };
        match parsed_val {
            Ok(v) => {
                let coupled = v > 0;
                report.record(
                    ReportItem::exact(
                        card_tag,
                        Some(format!("CaseIR.coupled_mass({coupled})")),
                        format!(
                            "Mass matrix formulation PARAM,COUPMASS,{v} ({})",
                            if coupled { "coupled/consistent" } else { "lumped" }
                        ),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            Err(_) => {
                report.record(
                    ReportItem::unsupported_physics(
                        card_tag,
                        format!("Invalid PARAM,COUPMASS,{param_val} (expected integer, Fail-Closed)"),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
        }
        return;
    }

    if param_name == "LGDISP" {
        let parsed_val = if param_val.is_empty() {
            Ok(-1)
        } else {
            parse_nastran_i64(&param_val)
                .or_else(|_| parse_nastran_f64(&param_val).map(|f| if f > 0.0 { 1 } else { -1 }))
        };
        let is_sol106 = metadata
            .get("nastran.sol")
            .is_some_and(|s| s == "106" || s.eq_ignore_ascii_case("NLSTATIC"));
        match parsed_val {
            Ok(v) if v <= 0 => {
                report.record(
                    ReportItem::exact(
                        card_tag,
                        Some("CaseIR.nlgeom(false)".to_string()),
                        format!("Small displacement linear geometry PARAM,LGDISP,{v}"),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            Ok(v) if is_sol106 => {
                report.record(
                    ReportItem::exact(
                        card_tag,
                        Some("CaseIR.nlgeom(true)".to_string()),
                        format!(
                            "Geometric nonlinearity PARAM,LGDISP,{v} (Total Lagrangian large displacement enabled for SOL 106)"
                        ),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            Ok(v) => {
                report.record(
                    ReportItem::unsupported_physics(
                        card_tag,
                        format!(
                            "PARAM,LGDISP,{v} requires SOL 106 (large displacement cannot be silently ignored in linear SOL, Fail-Closed)"
                        ),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            Err(_) => {
                report.record(
                    ReportItem::unsupported_physics(
                        card_tag,
                        format!("Invalid PARAM,LGDISP,{param_val} (expected integer, Fail-Closed)"),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
        }
        return;
    }

    if param_name == "WTMASS" {
        let parsed_val = if param_val.is_empty() {
            Ok(1.0)
        } else {
            parse_nastran_f64(&param_val)
        };
        match parsed_val {
            Ok(v) if v.is_finite() && v > 0.0 => {
                report.record(
                    ReportItem::exact(
                        card_tag,
                        Some(format!("CaseIR.wtmass({v:.6})")),
                        format!("Weight-to-mass scaling parameter PARAM,WTMASS,{v}"),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            _ => {
                report.record(
                    ReportItem::unsupported_physics(
                        card_tag,
                        format!(
                            "Invalid PARAM,WTMASS,{param_val} (expected finite positive float, Fail-Closed)"
                        ),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
        }
        return;
    }

    if param_name == "EPZERO" {
        match parse_nastran_f64(&param_val) {
            Ok(v) if v.is_finite() && v >= 0.0 => {
                report.record(
                    ReportItem::exact(
                        card_tag,
                        Some(format!("CaseIR.auto_spc_eps({v:.3e})")),
                        format!("AUTOSPC singularity threshold PARAM,EPZERO,{v}"),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            _ => {
                report.record(
                    ReportItem::unsupported_physics(
                        card_tag,
                        format!("Invalid PARAM,EPZERO,{param_val} (expected finite non-negative float, Fail-Closed)"),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
        }
        return;
    }

    if param_name == "K6ROT" {
        let parsed_val = if param_val.is_empty() {
            Ok(100.0)
        } else {
            parse_nastran_f64(&param_val)
        };
        match parsed_val {
            Ok(v) if v.is_finite() && v >= 0.0 => {
                let desc = if v == 0.0 {
                    "Shell drilling stiffness disabled (PARAM,K6ROT,0.0; AutoSpc handles zero-stiffness coplanar drilling DOFs)".to_string()
                } else {
                    format!("Shell drilling stiffness parameter PARAM,K6ROT,{v}")
                };
                report.record(
                    ReportItem::exact(card_tag, Some(format!("Shell.k6rot({v})")), desc)
                        .with_source(card.file.clone(), Some(card.line)),
                );
            }
            _ => {
                report.record(
                    ReportItem::unsupported_physics(
                        card_tag,
                        format!(
                            "Invalid PARAM,K6ROT,{param_val} (expected finite positive value, Fail-Closed)"
                        ),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
        }
        return;
    }

    if param_name == "QUAD4TYP" {
        let val_upper = param_val.to_ascii_uppercase();
        match val_upper.as_str() {
            "MITC4" => {
                report.record(
                    ReportItem::exact(
                        card_tag,
                        Some("Quad4(MITC4)".to_string()),
                        "Quad4 shell formulation PARAM,QUAD4TYP,MITC4",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            "MITC4+" | "MIN4" | "MIN4T" => {
                report.record(
                    ReportItem::approximate(
                        card_tag,
                        Some(format!("Quad4({val_upper})")),
                        format!("Quad4 shell formulation PARAM,QUAD4TYP,{val_upper}"),
                        "Mean-plane MITC4 shear with the original MITC4+ covariant membrane field or MIN4 selective shear",
                        "Warped-shell director and membrane interpolation conventions vary by solver revision",
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            _ => {
                report.record(
                    ReportItem::unsupported_physics(
                        card_tag,
                        format!(
                            "Unsupported PARAM,QUAD4TYP,{param_val} (expected MITC4/MITC4+/MIN4/MIN4T, Fail-Closed)"
                        ),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
        }
        return;
    }

    if param_name == "BAILOUT" {
        let is_default_abort = if param_val.is_empty() {
            true
        } else if let Ok(v) = parse_nastran_i64(&param_val) {
            v >= 0
        } else if let Ok(v) = parse_nastran_f64(&param_val) {
            v >= 0.0
        } else {
            false
        };
        if is_default_abort {
            report.record(
                ReportItem::ignored_non_physical(
                    card_tag,
                    format!(
                        "Default PARAM,BAILOUT,{param_val} (>= 0, abort on singular matrix) matches Fail-Closed solver behavior"
                    ),
                )
                .with_source(card.file.clone(), Some(card.line)),
            );
        } else {
            report.record(
                ReportItem::unsupported_physics(
                    card_tag,
                    format!(
                        "PARAM,BAILOUT,{param_val} requests continuing through a singular stiffness matrix (Fail-Closed)"
                    ),
                )
                .with_source(card.file.clone(), Some(card.line)),
            );
        }
        return;
    }

    if matches!(param_name.as_str(), "G" | "W3" | "W4") {
        let parsed_val = if param_val.is_empty() {
            Ok(0.0)
        } else {
            parse_nastran_f64(&param_val)
        };
        match parsed_val {
            Ok(v) if v.is_finite() => {
                let slot = match param_name.as_str() {
                    "G" => format!("CaseIR.param_g({v})"),
                    "W3" => format!("CaseIR.param_w3({v})"),
                    _ => format!("CaseIR.param_w4({v})"),
                };
                report.record(
                    ReportItem::exact(
                        card_tag,
                        Some(slot),
                        format!("Structural damping parameter PARAM,{param_name},{v}"),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
            _ => {
                report.record(
                    ReportItem::unsupported_physics(
                        card_tag,
                        format!(
                            "Invalid PARAM,{param_name},{param_val} (expected finite float, Fail-Closed)"
                        ),
                    )
                    .with_source(card.file.clone(), Some(card.line)),
                );
            }
        }
        return;
    }

    if param_name == "INREL" {
        metadata.insert("nastran.param.INREL".to_string(), param_val.trim().to_string());
        report.record(
            ReportItem::exact(
                card_tag,
                Some(format!("InertiaRelief(INREL={})", param_val.trim())),
                format!("Inertia relief control parameter PARAM,INREL,{param_val}"),
            )
            .with_source(card.file.clone(), Some(card.line)),
        );
        return;
    }

    if param_name == "RESVEC" {
        let val_upper = param_val.trim().to_ascii_uppercase();
        if matches!(val_upper.as_str(), "NO" | "NONE") {
            report.record(
                ReportItem::exact(
                    card_tag,
                    Some("ResidualVectors(disabled)".to_string()),
                    format!("Residual vector augmentation disabled via PARAM,RESVEC,{val_upper}"),
                )
                .with_source(card.file.clone(), Some(card.line)),
            );
        } else {
            report.record(
                ReportItem::unsupported_physics(
                    card_tag,
                    format!(
                        "Residual vector augmentation PARAM,RESVEC,{param_val} is unsupported (Fail-Closed)"
                    ),
                )
                .with_source(card.file.clone(), Some(card.line)),
            );
        }
        return;
    }

    if matches!(param_name.as_str(), "ALPHA1" | "ALPHA2") {
        let is_zero = param_val.is_empty()
            || parse_nastran_f64(&param_val).ok().is_some_and(|v| v == 0.0);
        if is_zero {
            report.record(
                ReportItem::exact(
                    card_tag,
                    Some(format!("RayleighDamping({param_name}=0)")),
                    format!("Zero Rayleigh damping parameter PARAM,{param_name},{param_val}"),
                )
                .with_source(card.file.clone(), Some(card.line)),
            );
        } else {
            report.record(
                ReportItem::unsupported_physics(
                    card_tag,
                    format!(
                        "Non-zero Rayleigh damping PARAM,{param_name},{param_val} is unsupported (Fail-Closed)"
                    ),
                )
                .with_source(card.file.clone(), Some(card.line)),
            );
        }
        return;
    }

    let is_non_physical_param = param_name.starts_with("PRT")
        || matches!(
            param_name.as_str(),
            "POST"
                | "POSTEXT"
                | "PRGPST"
                | "OGEOM"
                | "OUGCORD"
                | "OUTOPT"
                | "OMID"
                | "PCOMPRM"
                | "NOCOMPS"
                | "GRDPNT"
                | "NEWSEQ"
                | "SRCOMPS"
                | "OMACHPR"
                | "STR_CID"
                | "SOLLIB"
                | "LANCMETH"
                | "SPARSTOR"
                | "EQCHECK"
                | "MAXRATIO"
                | "USETPRT"
                | "USETSEL"
                | "NASPRT"
                | "RCONDK"
                | "F56"
                | "OIBULK"
                | "UNITSYS"
        );

    if is_non_physical_param {
        report.record(
            ReportItem::ignored_non_physical(
                card_tag,
                format!("Output/print/solver-library parameter PARAM,{param_name},{param_val} ignored"),
            )
            .with_source(card.file.clone(), Some(card.line)),
        );
    } else {
        report.record(
            ReportItem::unsupported_physics(
                card_tag,
                format!(
                    "Physics-affecting parameter PARAM,{param_name},{param_val} is unsupported (Fail-Closed)"
                ),
            )
            .with_source(card.file.clone(), Some(card.line)),
        );
    }
}

fn strip_param_prefix(text: &str) -> Option<&str> {
    let trimmed = text.trim();
    if trimmed.len() < 5 || !trimmed[..5].eq_ignore_ascii_case("PARAM") {
        return None;
    }
    let rest = &trimmed[5..];
    let first = rest.chars().next()?;
    if first == ',' || first.is_whitespace() {
        Some(rest.trim_start_matches(|c: char| c == ',' || c.is_whitespace()))
    } else {
        None
    }
}

fn matches_nastran_abbrev(key: &str, full: &str, min_len: usize) -> bool {
    key.len() >= min_len && key.len() <= full.len() && full.starts_with(key)
}

fn is_non_physical_case_control_key(key: &str) -> bool {
    matches!(
        key,
        "ECHO"
            | "SET"
            | "LINE"
            | "LINES"
            | "PAGE"
            | "ESE"
            | "GPKE"
            | "EKIN"
            | "MODES"
            | "BMODES"
            | "MODALSE"
            | "ELDATA"
    )
        || matches_nastran_abbrev(key, "DISPLACEMENTS", 4)
        || matches_nastran_abbrev(key, "EIGENVECTORS", 4)
        || matches_nastran_abbrev(key, "VECTORS", 4)
        || matches_nastran_abbrev(key, "ACCELERATIONS", 4)
        || matches_nastran_abbrev(key, "VELOCITY", 4)
        || matches_nastran_abbrev(key, "VELOCITIES", 4)
        || matches_nastran_abbrev(key, "SDISPLACEMENTS", 4)
        || matches_nastran_abbrev(key, "SVELOCITY", 4)
        || matches_nastran_abbrev(key, "SACCELERATIONS", 4)
        || matches_nastran_abbrev(key, "MEFFMASS", 4)
        || matches_nastran_abbrev(key, "MPFACTOR", 4)
        || matches_nastran_abbrev(key, "GROUNDCHECK", 4)
        || matches_nastran_abbrev(key, "WEIGHTCHECK", 4)
        || matches_nastran_abbrev(key, "MAXMIN", 4)
        || matches_nastran_abbrev(key, "STRESSES", 4)
        || matches_nastran_abbrev(key, "ELSTRESS", 4)
        || matches_nastran_abbrev(key, "STRAINS", 4)
        || matches_nastran_abbrev(key, "SPCFORCES", 4)
        || matches_nastran_abbrev(key, "MPCFORCES", 4)
        || matches_nastran_abbrev(key, "OLOADS", 4)
        || matches_nastran_abbrev(key, "ELFORCES", 4)
        || matches_nastran_abbrev(key, "FORCES", 4)
        || matches_nastran_abbrev(key, "GPFORCES", 4)
        || matches_nastran_abbrev(key, "GPSTRESS", 4)
        || matches_nastran_abbrev(key, "STRFIELD", 4)
        || matches_nastran_abbrev(key, "GPSDCON", 4)
        || matches_nastran_abbrev(key, "ELSDCON", 4)
        || matches_nastran_abbrev(key, "VOLUME", 4)
        || matches_nastran_abbrev(key, "SURFACE", 4)
        || matches_nastran_abbrev(key, "MAXLINES", 4)
        || matches_nastran_abbrev(key, "OUTPUT", 4)
}

fn strip_keyword_prefix<'a>(upper: &'a str, kw: &str) -> Option<&'a str> {
    let rest = upper.strip_prefix(kw)?;
    match rest.chars().next() {
        None => Some(""),
        Some(c) if c.is_whitespace() || c == '=' => Some(rest),
        _ => None,
    }
}

fn req_i64(card: &RawBulkCard, idx: usize, field_name: &str) -> Result<i64, DeckError> {
    let raw = card.fields.get(idx).map(|s| s.as_str()).unwrap_or("");
    parse_nastran_i64(raw).map_err(|e| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some(&card.name),
            format!("field {field_name}: {e}"),
        )
    })
}

fn opt_i64(card: &RawBulkCard, idx: usize) -> Result<Option<i64>, DeckError> {
    let raw = card.fields.get(idx).map(|s| s.trim()).unwrap_or("");
    if raw.is_empty() {
        return Ok(None);
    }
    parse_nastran_i64(raw).map(Some).map_err(|e| {
        DeckError::parse_error(card.file.as_deref(), card.line, Some(&card.name), e)
    })
}

fn opt_f64(card: &RawBulkCard, idx: usize) -> Result<Option<f64>, DeckError> {
    let raw = card.fields.get(idx).map(|s| s.trim()).unwrap_or("");
    if raw.is_empty() {
        return Ok(None);
    }
    parse_nastran_f64(raw).map(Some).map_err(|e| {
        DeckError::parse_error(card.file.as_deref(), card.line, Some(&card.name), e)
    })
}

fn parse_cord2(card: &RawBulkCard) -> Result<RawCord2, DeckError> {
    let kind = match card.name.as_str() {
        "CORD2R" => FrameKind::Rectangular,
        "CORD2C" => FrameKind::Cylindrical,
        "CORD2S" => FrameKind::Spherical,
        _ => unreachable!(),
    };
    let cid = req_i64(card, 0, "CID")?;
    let rid = opt_i64(card, 1)?.unwrap_or(0);
    let a = [
        opt_f64(card, 2)?.unwrap_or(0.0),
        opt_f64(card, 3)?.unwrap_or(0.0),
        opt_f64(card, 4)?.unwrap_or(0.0),
    ];
    let b = [
        opt_f64(card, 5)?.unwrap_or(0.0),
        opt_f64(card, 6)?.unwrap_or(0.0),
        opt_f64(card, 7)?.unwrap_or(0.0),
    ];
    let c = [
        opt_f64(card, 8)?.unwrap_or(0.0),
        opt_f64(card, 9)?.unwrap_or(0.0),
        opt_f64(card, 10)?.unwrap_or(0.0),
    ];
    Ok(RawCord2 {
        cid,
        rid,
        kind,
        a,
        b,
        c,
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_grid(card: &RawBulkCard) -> Result<RawGrid, DeckError> {
    let gid = req_i64(card, 0, "ID")?;
    let cp = opt_i64(card, 1)?;
    let x1 = opt_f64(card, 2)?.unwrap_or(0.0);
    let x2 = opt_f64(card, 3)?.unwrap_or(0.0);
    let x3 = opt_f64(card, 4)?.unwrap_or(0.0);
    let cd = opt_i64(card, 5)?;
    let ps_raw = card.fields.get(6).map(|s| s.trim()).unwrap_or("");
    let ps = if ps_raw.is_empty() {
        None
    } else {
        Some(parse_nastran_dofs(ps_raw, card)?)
    };
    Ok(RawGrid {
        gid,
        cp,
        coords: [x1, x2, x3],
        cd,
        ps,
        file: card.file.clone(),
        line: card.line,
    })
}

fn dofs_to_pin_mask(dofs: &[DofKind]) -> u8 {
    let mut mask = 0u8;
    for &d in dofs {
        match d {
            DofKind::Tx => mask |= 1 << 0,
            DofKind::Ty => mask |= 1 << 1,
            DofKind::Tz => mask |= 1 << 2,
            DofKind::Rx => mask |= 1 << 3,
            DofKind::Ry => mask |= 1 << 4,
            DofKind::Rz => mask |= 1 << 5,
            _ => {}
        }
    }
    mask
}

fn parse_crod(card: &RawBulkCard) -> Result<RawElement, DeckError> {
    let eid = req_i64(card, 0, "EID")?;
    let pid = opt_i64(card, 1)?.unwrap_or(eid);
    let g1 = req_i64(card, 2, "G1")?;
    let g2 = req_i64(card, 3, "G2")?;
    Ok(RawElement {
        eid,
        pid,
        cell_type: CellType::Line2,
        nodes_ext: vec![g1, g2],
        z_offset: 0.0,
        shell_orient: RawShellOrient::default(),
        is_kirchhoff: false,
        has_drilling_dof: false,
        beam_aux: None,
        conrod_prop: None,
        card_name: card.name.clone(),
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_conrod(card: &RawBulkCard) -> Result<RawElement, DeckError> {
    let eid = req_i64(card, 0, "EID")?;
    let g1 = req_i64(card, 1, "G1")?;
    let g2 = req_i64(card, 2, "G2")?;
    let mid = req_i64(card, 3, "MID")?;
    let area = opt_f64(card, 4)?.unwrap_or(0.0);
    let j = opt_f64(card, 5)?.unwrap_or(0.0);
    let c = opt_f64(card, 6)?.unwrap_or(0.0);
    let nsm = opt_f64(card, 7)?.unwrap_or(0.0);
    Ok(RawElement {
        eid,
        pid: eid,
        cell_type: CellType::Line2,
        nodes_ext: vec![g1, g2],
        z_offset: 0.0,
        shell_orient: RawShellOrient::default(),
        is_kirchhoff: false,
        has_drilling_dof: false,
        beam_aux: None,
        conrod_prop: Some((
            mid,
            SectionSpec::Rod {
                area,
                torsional_constant: j,
                stress_coeff_c: c,
                nsm,
            },
        )),
        card_name: card.name.clone(),
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_orient_fields(card: &RawBulkCard) -> Result<Option<RawBeamOrient>, DeckError> {
    let f4 = card.fields.get(4).map(|s| s.trim()).unwrap_or("");
    let f5 = card.fields.get(5).map(|s| s.trim()).unwrap_or("");
    let f6 = card.fields.get(6).map(|s| s.trim()).unwrap_or("");
    if f4.is_empty() && f5.is_empty() && f6.is_empty() {
        return Ok(None);
    }
    if f5.is_empty() && f6.is_empty() {
        if let Ok(g0) = parse_nastran_i64(f4) {
            return Ok(Some(RawBeamOrient::Node(g0)));
        }
        let x1 = parse_nastran_f64(f4).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some(&card.name), e)
        })?;
        return Ok(Some(RawBeamOrient::Vec([x1, 0.0, 0.0])));
    }
    let x1 = opt_f64(card, 4)?.unwrap_or(0.0);
    let x2 = opt_f64(card, 5)?.unwrap_or(0.0);
    let x3 = opt_f64(card, 6)?.unwrap_or(0.0);
    Ok(Some(RawBeamOrient::Vec([x1, x2, x3])))
}

fn parse_offt_field(card: &RawBulkCard) -> Result<Option<[char; 3]>, String> {
    let offt_raw = card
        .fields
        .get(7)
        .map(|s| s.trim().to_ascii_uppercase())
        .unwrap_or_default();
    if offt_raw.is_empty() {
        return Ok(None);
    }
    if offt_raw == "0" {
        return Ok(Some(['G', 'G', 'G']));
    }
    if offt_raw.len() == 3 {
        let chars: Vec<char> = offt_raw.chars().collect();
        let valid0 = matches!(chars[0], 'G' | 'B');
        let valid1 = matches!(chars[1], 'G' | 'B' | 'O');
        let valid2 = matches!(chars[2], 'G' | 'B' | 'O');
        if valid0 && valid1 && valid2 {
            return Ok(Some([chars[0], chars[1], chars[2]]));
        }
    }
    Err(format!(
        "{} specifies unsupported OFFT/BIT='{offt_raw}' (Fail-Closed)",
        card.name
    ))
}

fn parse_baror_or_beamor(card: &RawBulkCard) -> Result<Result<RawBaror, String>, DeckError> {
    let pid = opt_i64(card, 1)?;
    let orient = parse_orient_fields(card)?;
    let offt = match parse_offt_field(card) {
        Ok(o) => o,
        Err(msg) => return Ok(Err(msg)),
    };
    Ok(Ok(RawBaror { pid, orient, offt }))
}

fn parse_cbar_or_cbeam(card: &RawBulkCard) -> Result<ElementParseOutcome, DeckError> {
    let eid = req_i64(card, 0, "EID")?;
    let pid_opt = opt_i64(card, 1)?;
    let pid = pid_opt.unwrap_or(eid);
    let ga = req_i64(card, 2, "GA")?;
    let gb = req_i64(card, 3, "GB")?;

    let orient = parse_orient_fields(card)?;
    let offt = match parse_offt_field(card) {
        Ok(o) => o,
        Err(msg) => {
            return Ok(ElementParseOutcome::UnsupportedPartialMidside {
                item: ReportItem::unsupported_physics(&card.name, format!("{msg} (EID {eid})")),
            });
        }
    };

    let pa_raw = card.fields.get(8).map(|s| s.as_str()).unwrap_or("");
    let pb_raw = card.fields.get(9).map(|s| s.as_str()).unwrap_or("");
    let pa = dofs_to_pin_mask(&parse_nastran_dofs(pa_raw, card)?);
    let pb = dofs_to_pin_mask(&parse_nastran_dofs(pb_raw, card)?);

    let wa = [
        opt_f64(card, 10)?.unwrap_or(0.0),
        opt_f64(card, 11)?.unwrap_or(0.0),
        opt_f64(card, 12)?.unwrap_or(0.0),
    ];
    let wb = [
        opt_f64(card, 13)?.unwrap_or(0.0),
        opt_f64(card, 14)?.unwrap_or(0.0),
        opt_f64(card, 15)?.unwrap_or(0.0),
    ];

    // CBEAM warping scalar points SA/SB (fields 16, 17): Fail-Closed if non-zero!
    if card.name == "CBEAM" {
        let sa = opt_i64(card, 16)?.unwrap_or(0);
        let sb = opt_i64(card, 17)?.unwrap_or(0);
        if sa != 0 || sb != 0 {
            return Ok(ElementParseOutcome::UnsupportedPartialMidside {
                item: ReportItem::unsupported_physics(
                    "CBEAM",
                    format!("CBEAM {eid} specifies non-zero warping scalar points SA={sa}, SB={sb} (Fail-Closed)"),
                ),
            });
        }
    }

    Ok(ElementParseOutcome::Supported {
        elem: RawElement {
            eid,
            pid,
            cell_type: CellType::Line2,
            nodes_ext: vec![ga, gb],
            z_offset: 0.0,
            shell_orient: RawShellOrient::default(),
            is_kirchhoff: false,
            has_drilling_dof: false,
            beam_aux: Some(RawBeamAux {
                pid_explicit: pid_opt.is_some(),
                orient,
                offt,
                pa,
                pb,
                wa,
                wb,
            }),
            conrod_prop: None,
            card_name: card.name.clone(),
            file: card.file.clone(),
            line: card.line,
        },
        item: ReportItem::exact(
            &card.name,
            Some("Line2(Beam)".to_string()),
            format!("Element {eid} -> Line2 3D Beam"),
        ),
    })
}

fn parse_prod(card: &RawBulkCard) -> Result<(i64, i64, SectionSpec), DeckError> {
    let pid = req_i64(card, 0, "PID")?;
    let mid = req_i64(card, 1, "MID")?;
    let area = opt_f64(card, 2)?.unwrap_or(0.0);
    let j = opt_f64(card, 3)?.unwrap_or(0.0);
    let c = opt_f64(card, 4)?.unwrap_or(0.0);
    let nsm = opt_f64(card, 5)?.unwrap_or(0.0);
    Ok((
        pid,
        mid,
        SectionSpec::Rod {
            area,
            torsional_constant: j,
            stress_coeff_c: c,
            nsm,
        },
    ))
}

fn parse_pbar(card: &RawBulkCard) -> Result<(i64, i64, SectionSpec), DeckError> {
    let pid = req_i64(card, 0, "PID")?;
    let mid = req_i64(card, 1, "MID")?;
    let area = opt_f64(card, 2)?.unwrap_or(0.0);
    let i1 = opt_f64(card, 3)?.unwrap_or(0.0);
    let i2 = opt_f64(card, 4)?.unwrap_or(0.0);
    let j = opt_f64(card, 5)?.unwrap_or(0.0);
    let nsm = opt_f64(card, 6)?.unwrap_or(0.0);
    // Line 3 (fields 16, 17, 18): K1, K2, I12. Blank or 0.0 -> None (rigid shear per NASTRAN QRG).
    let k1 = opt_f64(card, 16)?.filter(|&v| v > 0.0);
    let k2 = opt_f64(card, 17)?.filter(|&v| v > 0.0);
    let i12 = opt_f64(card, 18)?.unwrap_or(0.0);
    Ok((
        pid,
        mid,
        SectionSpec::Beam {
            area,
            iy: i1,
            iz: i2,
            j,
            i12,
            k1,
            k2,
            nsm,
            neutral_axis_offset_a: [0.0; 2],
            neutral_axis_offset_b: [0.0; 2],
        },
    ))
}

fn parse_pbarl(
    card: &RawBulkCard,
) -> Result<Result<(i64, i64, SectionSpec, String), String>, DeckError> {
    let pid = req_i64(card, 0, "PID")?;
    let mid = req_i64(card, 1, "MID")?;
    let shape = card
        .fields
        .get(3)
        .map(|s| s.trim().to_ascii_uppercase())
        .unwrap_or_default();
    let Some(n_dims) = required_dim_count(&shape) else {
        return Ok(Err(format!(
            "PBARL (PID={pid}) uses unsupported cross-section TYPE='{shape}' (Fail-Closed)"
        )));
    };
    let mut dims = Vec::with_capacity(n_dims);
    for k in 0..n_dims {
        let Some(val) = opt_f64(card, 8 + k)? else {
            return Ok(Err(format!(
                "PBARL (PID={pid}, TYPE={shape}) missing required dimension DIM{}",
                k + 1
            )));
        };
        dims.push(val);
    }
    let nsm = opt_f64(card, 8 + n_dims)?.unwrap_or(0.0);
    match compute_standard_section(&shape, &dims) {
        Ok(p) => Ok(Ok((
            pid,
            mid,
            SectionSpec::Beam {
                area: p.area,
                iy: p.i1,
                iz: p.i2,
                j: p.j,
                i12: p.i12,
                k1: p.k1,
                k2: p.k2,
                nsm,
                neutral_axis_offset_a: [0.0; 2],
                neutral_axis_offset_b: [0.0; 2],
            },
            shape,
        ))),
        Err(reason) => Ok(Err(format!("PBARL (PID={pid}): {reason} (Fail-Closed)"))),
    }
}

fn parse_pbeam(
    card: &RawBulkCard,
) -> Result<Result<(i64, i64, SectionSpec), String>, DeckError> {
    let pid = req_i64(card, 0, "PID")?;
    let mid = req_i64(card, 1, "MID")?;
    let area = opt_f64(card, 2)?.unwrap_or(0.0);
    let i1 = opt_f64(card, 3)?.unwrap_or(0.0);
    let i2 = opt_f64(card, 4)?.unwrap_or(0.0);
    let i12 = opt_f64(card, 5)?.unwrap_or(0.0);
    let j = opt_f64(card, 6)?.unwrap_or(0.0);
    let nsm = opt_f64(card, 7)?.unwrap_or(0.0);

    // Split continuation lines into 8-field logical rows starting at index 8.
    let mut lines: Vec<&[String]> = Vec::new();
    let mut pos = 8usize;
    while pos < card.fields.len() {
        let end = (pos + 8).min(card.fields.len());
        lines.push(&card.fields[pos..end]);
        pos += 8;
    }

    fn field_str(row: &[String], idx: usize) -> &str {
        row.get(idx).map(|s| s.trim()).unwrap_or("")
    }
    let field_f64 = |row: &[String], idx: usize| -> Result<Option<f64>, DeckError> {
        let s = field_str(row, idx);
        if s.is_empty() {
            return Ok(None);
        }
        parse_nastran_f64(s).map(Some).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some("PBEAM"), e)
        })
    };

    let is_station_so = |s: &str| -> bool {
        let u = s.to_ascii_uppercase();
        matches!(u.as_str(), "YES" | "YESA" | "NO")
    };

    // Per NASTRAN QRG PBEAM:
    // - Optional Line 2: End-A stress recovery C1..F2 (only if first field is not YES/NO/YESA)
    // - 0+ station blocks: [SO, X/XB, A, I1, I2, I12, J, NSM] (+ optional C1..F2 if SO == "YES")
    // - Optional final 2 lines: K1, K2, S1, S2, NSI(A), NSI(B), CW(A), CW(B)
    //                           M1(A), M2(A), M1(B), M2(B), N1(A), N2(A), N1(B), N2(B)
    let mut idx: usize;
    let mut k1 = Some(1.0); // NASTRAN QRG PBEAM default K1 = K2 = 1.0
    let mut k2 = Some(1.0);

    // Check if there is an End-A stress recovery line before stations or final K/M lines:
    // If any line starts with YES/NO/YESA, everything before the first such line is End-A C1..F2.
    let first_station = lines
        .iter()
        .position(|r| is_station_so(field_str(r, 0)));

    if let Some(st_pos) = first_station {
        idx = st_pos;
        // Parse all station blocks
        while idx < lines.len() && is_station_so(field_str(lines[idx], 0)) {
            let so = field_str(lines[idx], 0).to_ascii_uppercase();
            let a_s = field_f64(lines[idx], 2)?.unwrap_or(area);
            let i1_s = field_f64(lines[idx], 3)?.unwrap_or(i1);
            let i2_s = field_f64(lines[idx], 4)?.unwrap_or(i2);
            let i12_s = field_f64(lines[idx], 5)?.unwrap_or(i12);
            let j_s = field_f64(lines[idx], 6)?.unwrap_or(j);
            let close = |v1: f64, v2: f64| -> bool {
                (v1 - v2).abs() <= 1e-3 * v1.abs().max(v2.abs()).max(1e-12)
            };
            if !close(a_s, area)
                || !close(i1_s, i1)
                || !close(i2_s, i2)
                || !close(i12_s, i12)
                || !close(j_s, j)
            {
                return Ok(Err(format!(
                    "PBEAM (PID={pid}) defines tapered/non-uniform cross-section along beam length (Fail-Closed)"
                )));
            }
            idx += 1;
            if so == "YES" && idx < lines.len() && !is_station_so(field_str(lines[idx], 0)) {
                // Skip station stress recovery line C1..F2
                idx += 1;
            }
        }
    } else if lines.len() >= 2 {
        // No station lines; first continuation line is C1..F2, remaining 1-2 lines are K1/K2 and M/N!
        idx = 1;
    } else {
        // Only 0 or 1 continuation line with no station marker -> End-A stress recovery only.
        idx = lines.len();
    }

    // Parse optional K1/K2/CW line
    if idx < lines.len() {
        let krow = lines[idx];
        k1 = match field_f64(krow, 0)? {
            Some(v) if v > 0.0 => Some(v),
            Some(_) => None, // explicit 0.0 -> rigid shear
            None => Some(1.0),
        };
        k2 = match field_f64(krow, 1)? {
            Some(v) if v > 0.0 => Some(v),
            Some(_) => None,
            None => Some(1.0),
        };
        let cw_a = field_f64(krow, 6)?.unwrap_or(0.0);
        let cw_b = field_f64(krow, 7)?.unwrap_or(0.0);
        if cw_a.abs() > 0.0 || cw_b.abs() > 0.0 {
            return Ok(Err(format!(
                "PBEAM (PID={pid}) specifies non-zero warping coefficient CW(A)={cw_a}, CW(B)={cw_b} (Fail-Closed)"
            )));
        }
        idx += 1;
    }

    // Parse optional M1/M2/N1/N2 line:
    // M1(A), M2(A), M1(B), M2(B): non-structural mass CG offsets (Fail-Closed if non-zero)
    // N1(A), N2(A), N1(B), N2(B): neutral-axis offsets relative to shear center (supported!)
    let mut neutral_axis_offset_a = [0.0; 2];
    let mut neutral_axis_offset_b = [0.0; 2];
    if idx < lines.len() {
        let mrow = lines[idx];
        for (col, label) in [
            (0, "M1(A)"),
            (1, "M2(A)"),
            (2, "M1(B)"),
            (3, "M2(B)"),
        ] {
            let val = field_f64(mrow, col)?.unwrap_or(0.0);
            if val.abs() > 1e-12 {
                return Ok(Err(format!(
                    "PBEAM (PID={pid}) specifies non-zero non-structural mass CG offset {label}={val} (Fail-Closed)"
                )));
            }
        }
        neutral_axis_offset_a[0] = field_f64(mrow, 4)?.unwrap_or(0.0);
        neutral_axis_offset_a[1] = field_f64(mrow, 5)?.unwrap_or(0.0);
        neutral_axis_offset_b[0] = field_f64(mrow, 6)?.unwrap_or(neutral_axis_offset_a[0]);
        neutral_axis_offset_b[1] = field_f64(mrow, 7)?.unwrap_or(neutral_axis_offset_a[1]);
    }

    Ok(Ok((
        pid,
        mid,
        SectionSpec::Beam {
            area,
            iy: i1,
            iz: i2,
            j,
            i12,
            k1,
            k2,
            nsm,
            neutral_axis_offset_a,
            neutral_axis_offset_b,
        },
    )))
}

fn parse_pbeaml(
    card: &RawBulkCard,
) -> Result<Result<(i64, i64, SectionSpec, String), String>, DeckError> {
    let pid = req_i64(card, 0, "PID")?;
    let mid = req_i64(card, 1, "MID")?;
    let shape = card
        .fields
        .get(3)
        .map(|s| s.trim().to_ascii_uppercase())
        .unwrap_or_default();
    let Some(n_dims) = required_dim_count(&shape) else {
        return Ok(Err(format!(
            "PBEAML (PID={pid}) uses unsupported cross-section TYPE='{shape}' (Fail-Closed)"
        )));
    };

    // PBEAML continuation stream starting at field 8:
    // DIM1(A)..DIMn(A), NSM(A), [SO, X/XB, DIM1..DIMn, NSM]*
    let mut dims_a = Vec::with_capacity(n_dims);
    for k in 0..n_dims {
        let Some(val) = opt_f64(card, 8 + k)? else {
            return Ok(Err(format!(
                "PBEAML (PID={pid}, TYPE={shape}) missing required dimension DIM{}",
                k + 1
            )));
        };
        dims_a.push(val);
    }
    let nsm = opt_f64(card, 8 + n_dims)?.unwrap_or(0.0);

    // Check any subsequent stations for taper (Fail-Closed if non-uniform)
    let mut pos = 8 + n_dims + 1;
    while pos < card.fields.len() {
        let tok = card.fields[pos].trim().to_ascii_uppercase();
        if tok.is_empty() {
            pos += 1;
            continue;
        }
        if matches!(tok.as_str(), "YES" | "YESA" | "NO") {
            // Next token is X/XB, followed by n_dims dimensions and optional NSM
            let dim_start = pos + 2;
            for k in 0..n_dims {
                if let Some(d_b) = opt_f64(card, dim_start + k)? {
                    if (d_b - dims_a[k]).abs() > 1e-4 * dims_a[k].abs().max(1e-12) {
                        return Ok(Err(format!(
                            "PBEAML (PID={pid}, TYPE={shape}) defines tapered beam dimensions (DIM{} varies {} -> {}, Fail-Closed)",
                            k + 1,
                            dims_a[k],
                            d_b
                        )));
                    }
                }
            }
            pos = dim_start + n_dims + 1;
        } else {
            break;
        }
    }

    match compute_standard_section(&shape, &dims_a) {
        Ok(p) => Ok(Ok((
            pid,
            mid,
            SectionSpec::Beam {
                area: p.area,
                iy: p.i1,
                iz: p.i2,
                j: p.j,
                i12: p.i12,
                k1: p.k1,
                k2: p.k2,
                nsm,
                neutral_axis_offset_a: [0.0; 2],
                neutral_axis_offset_b: [0.0; 2],
            },
            shape,
        ))),
        Err(reason) => Ok(Err(format!("PBEAML (PID={pid}): {reason} (Fail-Closed)"))),
    }
}

fn parse_pload1(card: &RawBulkCard) -> Result<RawPload1, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let eid = req_i64(card, 1, "EID")?;
    let type_str = card
        .fields
        .get(2)
        .map(|s| s.trim().to_ascii_uppercase())
        .unwrap_or_default();
    let load_type = match type_str.as_str() {
        "FX" => LineLoadType::Fx,
        "FY" => LineLoadType::Fy,
        "FZ" => LineLoadType::Fz,
        "FXE" => LineLoadType::Fxe,
        "FYE" => LineLoadType::Fye,
        "FZE" => LineLoadType::Fze,
        "MX" => LineLoadType::Mx,
        "MY" => LineLoadType::My,
        "MZ" => LineLoadType::Mz,
        "MXE" => LineLoadType::Mxe,
        "MYE" => LineLoadType::Mye,
        "MZE" => LineLoadType::Mze,
        other => {
            return Err(DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some("PLOAD1"),
                format!("unsupported PLOAD1 TYPE `{other}`"),
            ));
        }
    };
    let scale_str = card
        .fields
        .get(3)
        .map(|s| s.trim().to_ascii_uppercase())
        .unwrap_or_default();
    let scale = match scale_str.as_str() {
        "LE" => LineLoadScale::Le,
        "FR" => LineLoadScale::Fr,
        "LEPR" => LineLoadScale::Lepr,
        "FRPR" => LineLoadScale::Frpr,
        other => {
            return Err(DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some("PLOAD1"),
                format!("unsupported PLOAD1 SCALE `{other}`"),
            ));
        }
    };
    let x1 = opt_f64(card, 4)?.unwrap_or(0.0);
    let p1 = opt_f64(card, 5)?.unwrap_or(0.0);
    let x2 = opt_f64(card, 6)?;
    let p2 = opt_f64(card, 7)?.unwrap_or(0.0);
    Ok(RawPload1 {
        sid,
        eid,
        load_type,
        scale,
        x1,
        p1,
        x2,
        p2,
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_element(card: &RawBulkCard) -> Result<ElementParseOutcome, DeckError> {
    let eid = req_i64(card, 0, "EID")?;
    let pid = req_i64(card, 1, "PID")?;
    let is_kirchhoff = matches!(card.name.as_str(), "CTRIA3K" | "CQUAD4K");
    let has_drilling_dof = matches!(card.name.as_str(), "CTRIAR" | "CQUADR");
    let (corner_count, max_nodes) = match card.name.as_str() {
        "CTRIA3" | "CTRIA3K" | "CTRIAR" => (3usize, 3usize),
        "CTRIA6" => (3, 6),
        "CQUAD4" | "CQUAD4K" | "CQUADR" => (4, 4),
        "CQUAD8" => (4, 8),
        "CTETRA" => (4, 10),
        "CHEXA" => (8, 20),
        "CPENTA" => (6, 15),
        "CPYRAM" | "CPYRA" => (5, 13),
        _ => unreachable!(),
    };
    let mut corners = Vec::with_capacity(corner_count);
    for i in 0..corner_count {
        if let Some(g) = opt_i64(card, 2 + i)? {
            corners.push(g);
        }
    }
    if corners.len() != corner_count {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some(&card.name),
            format!(
                "missing corner node(s) for {} (EID {}): expected {} corners, got {}",
                card.name,
                eid,
                corner_count,
                corners.len()
            ),
        ));
    }

    let mut midsides = Vec::new();
    for i in corner_count..max_nodes {
        if let Some(g) = opt_i64(card, 2 + i)? {
            midsides.push(g);
        }
    }
    let total_nodes = corners.len() + midsides.len();
    let expected_midsides = max_nodes - corner_count;

    // NASTRAN allows blank midside node slots on higher-order elements (`CQUAD8`, `CTETRA`,
    // `CHEXA`):
    // - All midsides present -> full quadratic element (`Quad8`, `Tet10`, `Hex20`).
    // - All midsides omitted -> clean linear element (`Quad4`, `Tet4`, `Hex8`).
    // - Partially omitted midsides -> Fail-Closed `UnsupportedPhysics` (NOT `PARSE_ERROR`).
    if expected_midsides > 0 && !midsides.is_empty() && midsides.len() < expected_midsides {
        return Ok(ElementParseOutcome::UnsupportedPartialMidside {
            item: ReportItem::unsupported_physics(
                &card.name,
                format!(
                    "{} (EID {eid}) has {total_nodes} nodes (partially omitted midside nodes require variable-node serendipity element, Fail-Closed)",
                    card.name
                ),
            ),
        });
    }
    if matches!(card.name.as_str(), "CPYRAM" | "CPYRA") && !midsides.is_empty() {
        return Ok(ElementParseOutcome::UnsupportedPartialMidside {
            item: ReportItem::unsupported_physics(
                &card.name,
                format!(
                    "{} (EID {eid}) has {total_nodes} nodes (quadratic 13-node pyramid unsupported, Fail-Closed)",
                    card.name
                ),
            ),
        });
    }

    let shell_orient = match card.name.as_str() {
        "CTRIA3" | "CTRIA3K" | "CTRIAR" => parse_shell_orient_field(card, 5)?,
        "CTRIA6" => parse_shell_orient_field(card, 8)?,
        "CQUAD4" | "CQUAD4K" | "CQUADR" => parse_shell_orient_field(card, 6)?,
        "CQUAD8" => parse_shell_orient_field(card, 14)?,
        _ => RawShellOrient::default(),
    };
    let z_offset = match card.name.as_str() {
        "CTRIA3" | "CTRIA3K" | "CTRIAR" => opt_f64(card, 6)?.unwrap_or(0.0),
        "CTRIA6" => opt_f64(card, 9)?.unwrap_or(0.0),
        "CQUAD4" | "CQUAD4K" | "CQUADR" => opt_f64(card, 7)?.unwrap_or(0.0),
        "CQUAD8" => opt_f64(card, 15)?.unwrap_or(0.0),
        _ => 0.0,
    };

    let mut nodes = corners;
    nodes.extend(midsides);
    let (cell_type, item) = match (card.name.as_str(), nodes.len()) {
        ("CTRIA3", 3) => (
            CellType::Tri3,
            ReportItem::exact(
                "CTRIA3",
                Some("Tri3".to_string()),
                format!("Element {eid} -> Tri3"),
            ),
        ),
        ("CTRIA3K", 3) => (
            CellType::Tri3,
            ReportItem::exact(
                "CTRIA3K",
                Some("Tri3(Kirchhoff)".to_string()),
                format!("Element {eid} -> Tri3 DKT Kirchhoff shell"),
            ),
        ),
        ("CTRIAR", 3) => (
            CellType::Tri3,
            ReportItem::equivalent(
                "CTRIAR",
                Some("Tri3(drilling)".to_string()),
                format!("Element {eid} -> Tri3 shell with active Hughes-Brezzi drilling DOF"),
            ),
        ),
        ("CTRIA6", 3) => (
            CellType::Tri3,
            ReportItem::equivalent(
                "CTRIA6",
                Some("Tri3".to_string()),
                format!("3-node CTRIA6 (EID {eid}, all midside nodes omitted) mapped to Tri3"),
            ),
        ),
        ("CTRIA6", 6) => (
            CellType::Tri6,
            ReportItem::exact(
                "CTRIA6",
                Some("Tri6".to_string()),
                format!("Element {eid} -> Tri6"),
            ),
        ),
        ("CQUAD4", 4) => (
            CellType::Quad4,
            ReportItem::exact(
                "CQUAD4",
                Some("Quad4".to_string()),
                format!("Element {eid} -> Quad4"),
            ),
        ),
        ("CQUAD4K", 4) => (
            CellType::Quad4,
            ReportItem::exact(
                "CQUAD4K",
                Some("Quad4(Kirchhoff)".to_string()),
                format!("Element {eid} -> Quad4 Kirchhoff shell"),
            ),
        ),
        ("CQUADR", 4) => (
            CellType::Quad4,
            ReportItem::equivalent(
                "CQUADR",
                Some("Quad4(drilling)".to_string()),
                format!("Element {eid} -> Quad4 QM6+MITC4 shell with active drilling DOF"),
            ),
        ),
        ("CQUAD8", 4) => (
            CellType::Quad4,
            ReportItem::equivalent(
                "CQUAD8",
                Some("Quad4".to_string()),
                format!("4-node CQUAD8 (EID {eid}, all midside nodes omitted) mapped to Quad4"),
            ),
        ),
        ("CQUAD8", 8) => (
            CellType::Quad8,
            ReportItem::exact(
                "CQUAD8",
                Some("Quad8".to_string()),
                format!("Element {eid} -> Quad8"),
            ),
        ),
        ("CTETRA", 4) => (
            CellType::Tet4,
            ReportItem::exact(
                "CTETRA",
                Some("Tet4".to_string()),
                format!("Element {eid} -> Tet4"),
            ),
        ),
        ("CTETRA", 10) => (
            CellType::Tet10,
            ReportItem::exact(
                "CTETRA",
                Some("Tet10".to_string()),
                format!("Element {eid} -> Tet10"),
            ),
        ),
        ("CHEXA", 8) => (
            CellType::Hex8,
            ReportItem::exact(
                "CHEXA",
                Some("Hex8".to_string()),
                format!("Element {eid} -> Hex8"),
            ),
        ),
        ("CHEXA", 20) => (
            CellType::Hex20,
            ReportItem::exact(
                "CHEXA",
                Some("Hex20".to_string()),
                format!("Element {eid} -> Hex20"),
            ),
        ),
        ("CPENTA", 6) => (
            CellType::Wedge6,
            ReportItem::exact(
                "CPENTA",
                Some("Wedge6".to_string()),
                format!("Element {eid} -> Wedge6"),
            ),
        ),
        ("CPENTA", 15) => (
            CellType::Wedge15,
            ReportItem::exact(
                "CPENTA",
                Some("Wedge15".to_string()),
                format!("Element {eid} -> Wedge15"),
            ),
        ),
        ("CPYRAM" | "CPYRA", 5) => (
            CellType::Pyramid5,
            ReportItem::exact(
                &card.name,
                Some("Pyramid5".to_string()),
                format!("Element {eid} -> Pyramid5"),
            ),
        ),
        (name, n) => {
            return Err(DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some(name),
                format!("unsupported node count {n} for {name} (EID {eid})"),
            ));
        }
    };
    Ok(ElementParseOutcome::Supported {
        elem: RawElement {
            eid,
            pid,
            cell_type,
            nodes_ext: nodes,
            z_offset,
            shell_orient,
            is_kirchhoff,
            has_drilling_dof,
            beam_aux: None,
            conrod_prop: None,
            card_name: card.name.clone(),
            file: card.file.clone(),
            line: card.line,
        },
        item,
    })
}

fn parse_mat1(
    card: &RawBulkCard,
    mat_names: &HashMap<i64, Vec<String>>,
) -> Result<(i64, MaterialSpec, Option<&'static str>), DeckError> {
    let mid = req_i64(card, 0, "MID")?;
    let e_opt = opt_f64(card, 1)?;
    let g_opt = opt_f64(card, 2)?;
    let nu_opt = opt_f64(card, 3)?;
    let rho_opt = opt_f64(card, 4)?;
    let alpha_opt = opt_f64(card, 5)?;
    let tref_opt = opt_f64(card, 6)?;

    let mut params = BTreeMap::new();
    let incomplete_reason = match (e_opt, g_opt, nu_opt) {
        (Some(e), Some(g), Some(nu)) => {
            params.insert("E".to_string(), e);
            params.insert("nu".to_string(), nu);
            params.insert("G".to_string(), g);
            None
        }
        (Some(e), None, Some(nu)) => {
            params.insert("E".to_string(), e);
            params.insert("nu".to_string(), nu);
            params.insert("G".to_string(), e / (2.0 * (1.0 + nu)));
            None
        }
        (Some(e), Some(g), None) => {
            params.insert("E".to_string(), e);
            params.insert("nu".to_string(), e / (2.0 * g) - 1.0);
            params.insert("G".to_string(), g);
            None
        }
        (None, Some(g), Some(nu)) => {
            params.insert("E".to_string(), 2.0 * g * (1.0 + nu));
            params.insert("nu".to_string(), nu);
            params.insert("G".to_string(), g);
            None
        }
        // Per NASTRAN QRG, E-only (1D rods/bars) or G-only (shear panels) MAT1 is syntactically legal;
        // do NOT fabricate `nu` — continuum usage is checked Fail-Closed before Step 5.
        (Some(e), None, None) => {
            params.insert("E".to_string(), e);
            Some("E-only (missing G and NU)")
        }
        (None, Some(g), None) => {
            params.insert("G".to_string(), g);
            Some("G-only (missing E and NU)")
        }
        _ => {
            return Err(DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some("MAT1"),
                format!("MAT1 {mid} requires at least E or G"),
            ));
        }
    };

    if let Some(rho) = rho_opt {
        params.insert("rho".to_string(), rho);
    }
    if let Some(alpha) = alpha_opt {
        params.insert("alpha".to_string(), alpha);
    }
    if let Some(tref) = tref_opt {
        params.insert("tref".to_string(), tref);
    }

    let (name, aliases) = match mat_names.get(&mid) {
        Some(list) if !list.is_empty() => (list[0].clone(), list[1..].to_vec()),
        _ => (format!("MAT_{mid}"), Vec::new()),
    };

    Ok((
        mid,
        MaterialSpec {
            id: MaterialId(mid as u32),
            name,
            model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
            params,
            aliases,
        },
        incomplete_reason,
    ))
}

fn parse_nastran_dofs(raw: &str, card: &RawBulkCard) -> Result<Vec<DofKind>, DeckError> {
    let s = raw.trim();
    if s.is_empty() || s == "0" {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for ch in s.chars() {
        let dof = match ch {
            '1' => DofKind::Tx,
            '2' => DofKind::Ty,
            '3' => DofKind::Tz,
            '4' => DofKind::Rx,
            '5' => DofKind::Ry,
            '6' => DofKind::Rz,
            ' ' => continue,
            other => {
                return Err(DeckError::parse_error(
                    card.file.as_deref(),
                    card.line,
                    Some(&card.name),
                    format!("invalid NASTRAN DOF component `{other}` in `{raw}`"),
                ));
            }
        };
        if !out.contains(&dof) {
            out.push(dof);
        }
    }
    Ok(out)
}

fn parse_spc(card: &RawBulkCard) -> Result<Vec<RawSpcEntry>, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let mut out = Vec::new();
    for slot in [1usize, 4usize] {
        if let Some(gid) = opt_i64(card, slot)? {
            let comp_str = card.fields.get(slot + 1).map(|s| s.as_str()).unwrap_or("");
            let dofs = parse_nastran_dofs(comp_str, card)?;
            let value = opt_f64(card, slot + 2)?.unwrap_or(0.0);
            out.push(RawSpcEntry {
                sid,
                gid,
                dofs,
                value,
                file: card.file.clone(),
                line: card.line,
            });
        }
    }
    Ok(out)
}

/// Parses an integer list supporting individual IDs, `A THRU B`, and `A THRU B BY step`,
/// including space-separated tokens packed inside a single free-field entry (e.g. `"1 THRU 9"`).
fn parse_int_list_with_thru(
    fields: &[String],
    card: &RawBulkCard,
    allow_trailing_float: bool,
) -> Result<(Vec<i64>, Vec<(i64, i64, i64)>), DeckError> {
    let mut tokens: Vec<&str> = Vec::new();
    for f in fields {
        for tok in f.split_whitespace() {
            if !tok.is_empty() {
                tokens.push(tok);
            }
        }
    }

    let mut singles = Vec::new();
    let mut ranges = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = tokens[i];
        let start = match parse_nastran_i64(tok) {
            Ok(v) => v,
            Err(e) => {
                // On RBE2, an optional trailing ALPHA thermal expansion float may appear at the end.
                if allow_trailing_float && i + 1 == tokens.len() && parse_nastran_f64(tok).is_ok() {
                    break;
                }
                return Err(DeckError::parse_error(
                    card.file.as_deref(),
                    card.line,
                    Some(&card.name),
                    e,
                ));
            }
        };

        if tokens
            .get(i + 1)
            .map(|t| t.eq_ignore_ascii_case("THRU"))
            .unwrap_or(false)
        {
            let end_tok = tokens.get(i + 2).ok_or_else(|| {
                DeckError::parse_error(
                    card.file.as_deref(),
                    card.line,
                    Some(&card.name),
                    "expected end ID after `THRU`",
                )
            })?;
            let end = parse_nastran_i64(end_tok).map_err(|e| {
                DeckError::parse_error(card.file.as_deref(), card.line, Some(&card.name), e)
            })?;
            let mut step = 1i64;
            i += 3;
            if tokens
                .get(i)
                .map(|t| t.eq_ignore_ascii_case("BY"))
                .unwrap_or(false)
            {
                let step_tok = tokens.get(i + 1).ok_or_else(|| {
                    DeckError::parse_error(
                        card.file.as_deref(),
                        card.line,
                        Some(&card.name),
                        "expected step integer after `BY`",
                    )
                })?;
                step = parse_nastran_i64(step_tok).map_err(|e| {
                    DeckError::parse_error(card.file.as_deref(), card.line, Some(&card.name), e)
                })?;
                if step <= 0 {
                    return Err(DeckError::parse_error(
                        card.file.as_deref(),
                        card.line,
                        Some(&card.name),
                        format!("`THRU ... BY` step must be positive, got {step}"),
                    ));
                }
                i += 2;
            }
            ranges.push((start.min(end), start.max(end), step));
        } else {
            singles.push(start);
            i += 1;
        }
    }

    Ok((singles, ranges))
}

fn parse_suport_pairs(
    card: &RawBulkCard,
    start_field: usize,
) -> Result<Vec<(i64, Vec<DofKind>)>, DeckError> {
    let tail = card.fields.get(start_field..).unwrap_or(&[]);
    let non_empty: Vec<&str> = tail
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if non_empty.len() % 2 != 0 {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some(&card.name),
            format!(
                "{} expects (GRID_ID, COMP) pairs, got {} non-empty tokens",
                card.name,
                non_empty.len()
            ),
        ));
    }
    let mut pairs = Vec::with_capacity(non_empty.len() / 2);
    for chunk in non_empty.chunks_exact(2) {
        let gid = parse_nastran_i64(chunk[0]).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some(&card.name), e)
        })?;
        let dofs = parse_nastran_dofs(chunk[1], card)?;
        pairs.push((gid, dofs));
    }
    Ok(pairs)
}

fn parse_spc1(card: &RawBulkCard) -> Result<RawSpc1Range, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let comp_str = card.fields.get(1).map(|s| s.as_str()).unwrap_or("");
    let dofs = parse_nastran_dofs(comp_str, card)?;
    let tail = card.fields.get(2..).unwrap_or(&[]);
    let (nodes, ranges) = parse_int_list_with_thru(tail, card, false)?;
    Ok(RawSpc1Range {
        sid,
        dofs,
        nodes,
        ranges,
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_mpc(card: &RawBulkCard) -> Result<RawMpcEntry, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let non_empty: Vec<&str> = card.fields[1..]
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if non_empty.len() < 3 || non_empty.len() % 3 != 0 {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("MPC"),
            format!(
                "MPC {sid} expects (G, C, A) triplets, got {} non-empty tokens",
                non_empty.len()
            ),
        ));
    }
    let mut terms = Vec::with_capacity(non_empty.len() / 3);
    for chunk in non_empty.chunks_exact(3) {
        let gid = parse_nastran_i64(chunk[0]).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some("MPC"), e)
        })?;
        let dofs = parse_nastran_dofs(chunk[1], card)?;
        if dofs.len() != 1 {
            return Err(DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some("MPC"),
                format!("MPC {sid} component `{}` must specify exactly 1 DOF", chunk[1]),
            ));
        }
        let coeff = parse_nastran_f64(chunk[2]).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some("MPC"), e)
        })?;
        terms.push((gid, dofs[0], coeff));
    }
    Ok(RawMpcEntry {
        sid,
        terms,
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_rbe2(card: &RawBulkCard) -> Result<RawRbe2, DeckError> {
    let eid = req_i64(card, 0, "EID")?;
    let gn = req_i64(card, 1, "GN")?;
    let cm_str = card.fields.get(2).map(|s| s.as_str()).unwrap_or("");
    let dofs = parse_nastran_dofs(cm_str, card)?;
    let tail = card.fields.get(3..).unwrap_or(&[]);
    let (gms, gm_ranges) = parse_int_list_with_thru(tail, card, true)?;
    if gms.is_empty() && gm_ranges.is_empty() {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("RBE2"),
            format!("RBE2 {eid} has no dependent nodes GM_i"),
        ));
    }
    Ok(RawRbe2 {
        eid,
        gn,
        dofs,
        gms,
        gm_ranges,
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_force_or_moment(
    card: &RawBulkCard,
    is_moment: bool,
) -> Result<RawForceMoment, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let gid = req_i64(card, 1, "G")?;
    let cid = opt_i64(card, 2)?.unwrap_or(0);
    let scale = opt_f64(card, 3)?.unwrap_or(0.0);
    let n1 = opt_f64(card, 4)?.unwrap_or(0.0);
    let n2 = opt_f64(card, 5)?.unwrap_or(0.0);
    let n3 = opt_f64(card, 6)?.unwrap_or(0.0);
    Ok(RawForceMoment {
        sid,
        gid,
        cid,
        scale,
        dir: [n1, n2, n3],
        is_moment,
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_directed_force_or_moment(
    card: &RawBulkCard,
    is_moment: bool,
    is_cross_product: bool,
) -> Result<RawDirectedForceMoment, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let gid = req_i64(card, 1, "G")?;
    let scale = opt_f64(card, 2)?.unwrap_or(0.0);
    let g1 = req_i64(card, 3, "G1")?;
    let g2 = req_i64(card, 4, "G2")?;
    let g3_g4 = if is_cross_product {
        let g3 = req_i64(card, 5, "G3")?;
        let g4 = req_i64(card, 6, "G4")?;
        Some((g3, g4))
    } else {
        None
    };
    let card_name = match (is_moment, is_cross_product) {
        (false, false) => "FORCE1",
        (false, true) => "FORCE2",
        (true, false) => "MOMENT1",
        (true, true) => "MOMENT2",
    };
    Ok(RawDirectedForceMoment {
        sid,
        gid,
        scale,
        g1,
        g2,
        g3_g4,
        is_moment,
        card_name,
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_pload2(card: &RawBulkCard) -> Result<RawPload2, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let pressure = opt_f64(card, 1)?.unwrap_or(0.0);
    let tail = card.fields.get(2..).unwrap_or(&[]);
    let (eids, eid_ranges) = parse_int_list_with_thru(tail, card, false)?;
    if eids.is_empty() && eid_ranges.is_empty() {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("PLOAD2"),
            format!("PLOAD2 {sid} specifies no element IDs"),
        ));
    }
    Ok(RawPload2 {
        sid,
        pressure,
        eids,
        eid_ranges,
        file: card.file.clone(),
        line: card.line,
    })
}

/// Computes the positive shell element unit normal `+e3` matching `plugin_fem::shell`.
fn compute_shell_element_normal(
    cell_type: CellType,
    vtk_nodes: &[NodeId],
    coords: &[[f64; 3]],
) -> [f64; 3] {
    match cell_type {
        CellType::Tri3 | CellType::Tri6 => {
            let p0 = coords[vtk_nodes[0].0];
            let p1 = coords[vtk_nodes[1].0];
            let p2 = coords[vtk_nodes[2].0];
            normalize3(cross3(sub3(p1, p0), sub3(p2, p0))).unwrap_or([0.0, 0.0, 1.0])
        }
        CellType::Quad4 | CellType::Quad8 => {
            let p0 = coords[vtk_nodes[0].0];
            let p1 = coords[vtk_nodes[1].0];
            let p2 = coords[vtk_nodes[2].0];
            let p3 = coords[vtk_nodes[3].0];
            let v1 = [
                0.5 * ((p1[0] + p2[0]) - (p0[0] + p3[0])),
                0.5 * ((p1[1] + p2[1]) - (p0[1] + p3[1])),
                0.5 * ((p1[2] + p2[2]) - (p0[2] + p3[2])),
            ];
            let v2 = [
                0.5 * ((p2[0] + p3[0]) - (p0[0] + p1[0])),
                0.5 * ((p2[1] + p3[1]) - (p0[1] + p1[1])),
                0.5 * ((p2[2] + p3[2]) - (p0[2] + p1[2])),
            ];
            normalize3(cross3(v1, v2)).unwrap_or([0.0, 0.0, 1.0])
        }
        _ => [0.0, 0.0, 1.0],
    }
}

fn parse_pload4(card: &RawBulkCard) -> Result<RawPload4, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let eid = req_i64(card, 1, "EID")?;
    let p1 = opt_f64(card, 2)?.unwrap_or(0.0);
    let p2 = opt_f64(card, 3)?.unwrap_or(p1);
    let p3 = opt_f64(card, 4)?.unwrap_or(p1);
    let p4 = opt_f64(card, 5)?.unwrap_or(p1);
    // NASTRAN PLOAD4 Format 2: `PLOAD4, SID, EID1, P1, P2, P3, P4, THRU, EID2`
    let f6_upper = card
        .fields
        .get(6)
        .map(|s| s.trim().to_ascii_uppercase())
        .unwrap_or_default();
    let (eid_end, g1, g34) = if f6_upper == "THRU" {
        let eid2 = req_i64(card, 7, "EID2")?;
        if eid2 < eid {
            return Err(DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some("PLOAD4"),
                format!("PLOAD4 {sid} THRU range EID2 ({eid2}) < EID1 ({eid})"),
            ));
        }
        (Some(eid2), None, None)
    } else {
        (None, opt_i64(card, 6)?, opt_i64(card, 7)?)
    };
    let cid = opt_i64(card, 8)?.unwrap_or(0);
    let n1 = opt_f64(card, 9)?;
    let n2 = opt_f64(card, 10)?;
    let n3 = opt_f64(card, 11)?;
    let dir = if n1.is_some() || n2.is_some() || n3.is_some() {
        Some([n1.unwrap_or(0.0), n2.unwrap_or(0.0), n3.unwrap_or(0.0)])
    } else {
        None
    };
    let sorl = card
        .fields
        .get(12)
        .map(|s| s.trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty());
    let ldir = card
        .fields
        .get(13)
        .map(|s| s.trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty());
    Ok(RawPload4 {
        sid,
        eid,
        eid_end,
        pressures: [p1, p2, p3, p4],
        g1,
        g34,
        cid,
        dir,
        sorl,
        ldir,
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_grav(card: &RawBulkCard) -> Result<RawGrav, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let cid = opt_i64(card, 1)?.unwrap_or(0);
    let scale = opt_f64(card, 2)?.unwrap_or(0.0);
    let n1 = opt_f64(card, 3)?.unwrap_or(0.0);
    let n2 = opt_f64(card, 4)?.unwrap_or(0.0);
    let n3 = opt_f64(card, 5)?.unwrap_or(0.0);
    Ok(RawGrav {
        sid,
        cid,
        scale,
        dir: [n1, n2, n3],
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_load_combo(card: &RawBulkCard) -> Result<RawLoadCombo, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let overall_scale = opt_f64(card, 1)?.unwrap_or(1.0);
    let non_empty: Vec<&str> = card.fields[2..]
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if non_empty.len() % 2 != 0 {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("LOAD"),
            format!("LOAD {sid} expects (Si, Li) pairs"),
        ));
    }
    let mut components = Vec::with_capacity(non_empty.len() / 2);
    for pair in non_empty.chunks_exact(2) {
        let si = parse_nastran_f64(pair[0]).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some("LOAD"), e)
        })?;
        let li = parse_nastran_i64(pair[1]).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some("LOAD"), e)
        })?;
        components.push((si, li));
    }
    Ok(RawLoadCombo {
        sid,
        overall_scale,
        components,
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_cord1(card: &RawBulkCard) -> Result<Vec<RawCord1>, DeckError> {
    let kind = match card.name.as_str() {
        "CORD1R" => FrameKind::Rectangular,
        "CORD1C" => FrameKind::Cylindrical,
        "CORD1S" => FrameKind::Spherical,
        _ => unreachable!(),
    };
    let mut out = Vec::new();
    for base in [0usize, 4usize] {
        if let Some(cid) = opt_i64(card, base)? {
            let g1 = req_i64(card, base + 1, "G1")?;
            let g2 = req_i64(card, base + 2, "G2")?;
            let g3 = req_i64(card, base + 3, "G3")?;
            out.push(RawCord1 {
                cid,
                kind,
                g1,
                g2,
                g3,
                file: card.file.clone(),
                line: card.line,
            });
        }
    }
    Ok(out)
}

fn parse_shell_orient_field(card: &RawBulkCard, idx: usize) -> Result<RawShellOrient, DeckError> {
    let raw = card.fields.get(idx).map(|s| s.trim()).unwrap_or("");
    if raw.is_empty() {
        return Ok(RawShellOrient::ThetaDeg(0.0));
    }
    if looks_like_nastran_float(raw) {
        let deg = parse_nastran_f64(raw).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some(&card.name), e)
        })?;
        Ok(RawShellOrient::ThetaDeg(deg))
    } else {
        let cid = parse_nastran_i64(raw).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some(&card.name), e)
        })?;
        if cid < 0 {
            return Err(DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some(&card.name),
                format!("MCID must be non-negative, got {cid}"),
            ));
        }
        Ok(RawShellOrient::Mcid(cid))
    }
}

fn parse_mat8(
    card: &RawBulkCard,
    mat_names: &HashMap<i64, Vec<String>>,
) -> Result<(i64, MaterialSpec), DeckError> {
    let mid = req_i64(card, 0, "MID")?;
    let e1 = opt_f64(card, 1)?.ok_or_else(|| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("MAT8"),
            format!("MAT8 {mid} requires E1"),
        )
    })?;
    let e2 = opt_f64(card, 2)?.ok_or_else(|| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("MAT8"),
            format!("MAT8 {mid} requires E2"),
        )
    })?;
    let nu12 = opt_f64(card, 3)?.unwrap_or(0.0);
    let g12 = opt_f64(card, 4)?.ok_or_else(|| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("MAT8"),
            format!("MAT8 {mid} requires G12"),
        )
    })?;
    let g1z = opt_f64(card, 5)?.filter(|&v| v > 0.0).unwrap_or(g12);
    let g2z = opt_f64(card, 6)?.filter(|&v| v > 0.0).unwrap_or(g12);
    let rho = opt_f64(card, 7)?;
    let a1 = opt_f64(card, 8)?;
    let a2 = opt_f64(card, 9)?;
    let tref = opt_f64(card, 10)?;

    let mut params = BTreeMap::new();
    params.insert("E1".to_string(), e1);
    params.insert("E2".to_string(), e2);
    params.insert("nu12".to_string(), nu12);
    params.insert("G12".to_string(), g12);
    params.insert("G1Z".to_string(), g1z);
    params.insert("G2Z".to_string(), g2z);
    if let Some(v) = rho {
        params.insert("rho".to_string(), v);
    }
    if let Some(v) = a1 {
        params.insert("a1".to_string(), v);
    }
    if let Some(v) = a2 {
        params.insert("a2".to_string(), v);
    }
    if let Some(v) = tref {
        params.insert("tref".to_string(), v);
    }

    let (name, aliases) = match mat_names.get(&mid) {
        Some(list) if !list.is_empty() => (list[0].clone(), list[1..].to_vec()),
        _ => (format!("MAT_{mid}"), Vec::new()),
    };

    Ok((
        mid,
        MaterialSpec {
            id: MaterialId(mid as u32),
            name,
            model_plugin_id: ORTHOTROPIC2D_PLUGIN_ID.to_string(),
            params,
            aliases,
        },
    ))
}

fn parse_mat2(
    card: &RawBulkCard,
    mat_names: &HashMap<i64, Vec<String>>,
) -> Result<(i64, MaterialSpec), DeckError> {
    let mid = req_i64(card, 0, "MID")?;
    let g11 = opt_f64(card, 1)?.unwrap_or(0.0);
    let g12 = opt_f64(card, 2)?.unwrap_or(0.0);
    let g13 = opt_f64(card, 3)?.unwrap_or(0.0);
    let g22 = opt_f64(card, 4)?.unwrap_or(0.0);
    let g23 = opt_f64(card, 5)?.unwrap_or(0.0);
    let g33 = opt_f64(card, 6)?.unwrap_or(0.0);
    let rho = opt_f64(card, 7)?;
    let a1 = opt_f64(card, 8)?;
    let a2 = opt_f64(card, 9)?;
    let a3 = opt_f64(card, 10)?;
    let tref = opt_f64(card, 11)?;

    let mut params = BTreeMap::new();
    params.insert("G11".to_string(), g11);
    params.insert("G12".to_string(), g12);
    params.insert("G13".to_string(), g13);
    params.insert("G22".to_string(), g22);
    params.insert("G23".to_string(), g23);
    params.insert("G33".to_string(), g33);
    if let Some(v) = rho {
        params.insert("rho".to_string(), v);
    }
    if let Some(v) = a1 {
        params.insert("a1".to_string(), v);
    }
    if let Some(v) = a2 {
        params.insert("a2".to_string(), v);
    }
    if let Some(v) = a3 {
        params.insert("a3".to_string(), v);
    }
    if let Some(v) = tref {
        params.insert("tref".to_string(), v);
    }

    let (name, aliases) = match mat_names.get(&mid) {
        Some(list) if !list.is_empty() => (list[0].clone(), list[1..].to_vec()),
        _ => (format!("MAT_{mid}"), Vec::new()),
    };

    Ok((
        mid,
        MaterialSpec {
            id: MaterialId(mid as u32),
            name,
            model_plugin_id: ANISOTROPIC2D_PLUGIN_ID.to_string(),
            params,
            aliases,
        },
    ))
}

fn parse_mat9(
    card: &RawBulkCard,
    mat_names: &HashMap<i64, Vec<String>>,
) -> Result<(i64, MaterialSpec), DeckError> {
    let mid = req_i64(card, 0, "MID")?;
    const KEYS: [&str; 21] = [
        "G11", "G12", "G13", "G14", "G15", "G16", "G22", "G23", "G24", "G25", "G26", "G33",
        "G34", "G35", "G36", "G44", "G45", "G46", "G55", "G56", "G66",
    ];
    let mut params = BTreeMap::new();
    for (offset, key) in KEYS.iter().enumerate() {
        let val = opt_f64(card, 1 + offset)?.unwrap_or(0.0);
        params.insert((*key).to_string(), val);
    }
    if let Some(rho) = opt_f64(card, 22)? {
        params.insert("rho".to_string(), rho);
    }
    for (k, key) in ["a1", "a2", "a3", "a4", "a5", "a6"].iter().enumerate() {
        if let Some(v) = opt_f64(card, 23 + k)? {
            params.insert((*key).to_string(), v);
        }
    }
    if let Some(tref) = opt_f64(card, 29)? {
        params.insert("tref".to_string(), tref);
    }

    let (name, aliases) = match mat_names.get(&mid) {
        Some(list) if !list.is_empty() => (list[0].clone(), list[1..].to_vec()),
        _ => (format!("MAT_{mid}"), Vec::new()),
    };

    Ok((
        mid,
        MaterialSpec {
            id: MaterialId(mid as u32),
            name,
            model_plugin_id: ANISOTROPIC3D_PLUGIN_ID.to_string(),
            params,
            aliases,
        },
    ))
}

fn parse_pcomp(card: &RawBulkCard) -> Result<(i64, RawPcompSpec), DeckError> {
    let pid = req_i64(card, 0, "PID")?;
    let z0 = opt_f64(card, 1)?;
    let nsm = opt_f64(card, 2)?.unwrap_or(0.0);
    let tref = opt_f64(card, 5)?;
    let lam = card
        .fields
        .get(7)
        .map(|s| s.trim().to_ascii_uppercase())
        .unwrap_or_default();
    let symmetric = lam == "SYM";
    if !lam.is_empty() && !symmetric {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("PCOMP"),
            format!("PCOMP {pid} has unsupported LAM option `{lam}` (only blank or SYM supported)"),
        ));
    }

    let mut plies = Vec::new();
    let mut last_mid: Option<i64> = None;
    let mut pos = 8usize;
    while pos < card.fields.len() {
        let mid_opt = opt_i64(card, pos)?;
        let t_opt = opt_f64(card, pos + 1)?;
        let theta = opt_f64(card, pos + 2)?.unwrap_or(0.0);
        let sout = card
            .fields
            .get(pos + 3)
            .map(|s| s.trim().eq_ignore_ascii_case("YES"))
            .unwrap_or(false);
        if mid_opt.is_none() && t_opt.is_none() {
            pos += 4;
            continue;
        }
        let mid_ext = mid_opt.or(last_mid).ok_or_else(|| {
            DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some("PCOMP"),
                format!("PCOMP {pid} ply missing MID"),
            )
        })?;
        let thickness = t_opt.ok_or_else(|| {
            DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some("PCOMP"),
                format!("PCOMP {pid} ply missing thickness T"),
            )
        })?;
        last_mid = Some(mid_ext);
        plies.push(RawPcompPly {
            mid_ext,
            thickness,
            theta_deg: theta,
            sout,
        });
        pos += 4;
    }

    if plies.is_empty() {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("PCOMP"),
            format!("PCOMP {pid} defines zero plies"),
        ));
    }

    Ok((
        pid,
        RawPcompSpec {
            z0,
            nsm,
            tref,
            symmetric,
            plies,
        },
    ))
}

fn parse_pcompg(card: &RawBulkCard) -> Result<(i64, RawPcompSpec), DeckError> {
    let pid = req_i64(card, 0, "PID")?;
    let z0 = opt_f64(card, 1)?;
    let nsm = opt_f64(card, 2)?.unwrap_or(0.0);
    let tref = opt_f64(card, 5)?;
    let lam = card
        .fields
        .get(7)
        .map(|s| s.trim().to_ascii_uppercase())
        .unwrap_or_default();
    let symmetric = lam == "SYM";
    if !lam.is_empty() && !symmetric {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("PCOMPG"),
            format!("PCOMPG {pid} has unsupported LAM option `{lam}` (only blank or SYM supported)"),
        ));
    }

    let mut plies = Vec::new();
    let mut last_mid: Option<i64> = None;
    let mut pos = 8usize;
    while pos < card.fields.len() {
        let gplyid = opt_i64(card, pos)?;
        let mid_opt = opt_i64(card, pos + 1)?;
        let t_opt = opt_f64(card, pos + 2)?;
        let theta = opt_f64(card, pos + 3)?.unwrap_or(0.0);
        let sout = card
            .fields
            .get(pos + 4)
            .map(|s| s.trim().eq_ignore_ascii_case("YES"))
            .unwrap_or(false);
        if gplyid.is_none() && mid_opt.is_none() && t_opt.is_none() {
            pos += 8;
            continue;
        }
        let mid_ext = mid_opt.or(last_mid).ok_or_else(|| {
            DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some("PCOMPG"),
                format!("PCOMPG {pid} ply missing MID"),
            )
        })?;
        let thickness = t_opt.ok_or_else(|| {
            DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some("PCOMPG"),
                format!("PCOMPG {pid} ply missing thickness T"),
            )
        })?;
        last_mid = Some(mid_ext);
        plies.push(RawPcompPly {
            mid_ext,
            thickness,
            theta_deg: theta,
            sout,
        });
        pos += 8;
    }

    if plies.is_empty() {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("PCOMPG"),
            format!("PCOMPG {pid} defines zero plies"),
        ));
    }

    Ok((
        pid,
        RawPcompSpec {
            z0,
            nsm,
            tref,
            symmetric,
            plies,
        },
    ))
}

fn parse_temp(card: &RawBulkCard) -> Result<Vec<RawTempEntry>, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let mut out = Vec::new();
    for slot in [1usize, 3, 5] {
        if let Some(gid) = opt_i64(card, slot)? {
            let temp = opt_f64(card, slot + 1)?.unwrap_or(0.0);
            out.push(RawTempEntry {
                sid,
                gid,
                temp,
                file: card.file.clone(),
                line: card.line,
            });
        }
    }
    Ok(out)
}

fn parse_tempd(card: &RawBulkCard) -> Result<Vec<(i64, f64)>, DeckError> {
    let mut out = Vec::new();
    for slot in [0usize, 2, 4, 6] {
        if let Some(sid) = opt_i64(card, slot)? {
            let temp = opt_f64(card, slot + 1)?.unwrap_or(0.0);
            out.push((sid, temp));
        }
    }
    Ok(out)
}

fn parse_tempp1(card: &RawBulkCard) -> Result<RawTempp1Entry, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let eid1 = req_i64(card, 1, "EID1")?;
    let t_avg = opt_f64(card, 2)?.unwrap_or(0.0);
    let t_prime = opt_f64(card, 3)?.unwrap_or(0.0);
    let mut eids = vec![eid1];
    let mut eid_ranges = Vec::new();
    if card.fields.len() > 8 {
        let (extra_eids, extra_ranges) = parse_int_list_with_thru(&card.fields[8..], card, false)?;
        eids.extend(extra_eids);
        for (a, b, _step) in extra_ranges {
            eid_ranges.push((a, b));
        }
    }
    Ok(RawTempp1Entry {
        sid,
        eids,
        eid_ranges,
        t_avg,
        t_prime,
        file: card.file.clone(),
        line: card.line,
    })
}

fn build_local_frame_from_points(
    cid: i64,
    kind: FrameKind,
    a_g: [f64; 3],
    b_g: [f64; 3],
    c_g: [f64; 3],
    card_tag: &str,
    file: Option<&str>,
    line: usize,
) -> Result<LocalFrame, DeckError> {
    let z_vec = sub3(b_g, a_g);
    let e3 = normalize3(z_vec).ok_or_else(|| {
        DeckError::parse_error(
            file,
            line,
            Some(card_tag),
            format!("{card_tag} {cid} has degenerate A==B z-axis"),
        )
    })?;
    let ac = sub3(c_g, a_g);
    let y_vec = cross3(e3, ac);
    let e2 = normalize3(y_vec).ok_or_else(|| {
        DeckError::parse_error(
            file,
            line,
            Some(card_tag),
            format!("{card_tag} {cid} has collinear points A, B, C"),
        )
    })?;
    let e1 = cross3(e2, e3);
    Ok(LocalFrame {
        id: FrameId(cid as u32),
        kind,
        origin: a_g,
        axes: [e1, e2, e3],
    })
}

fn resolve_frames_and_grids(
    raw_cord2s: &BTreeMap<i64, RawCord2>,
    raw_cord1s: &BTreeMap<i64, RawCord1>,
    raw_grids: &[RawGrid],
    raw_grdset: Option<&RawGrdset>,
) -> Result<(BTreeMap<i64, LocalFrame>, HashMap<i64, [f64; 3]>), DeckError> {
    let mut resolved_frames: BTreeMap<i64, LocalFrame> = BTreeMap::new();
    resolved_frames.insert(0, LocalFrame::global());
    let mut resolved_grids: HashMap<i64, [f64; 3]> = HashMap::with_capacity(raw_grids.len());

    let mut rem_cord2: BTreeSet<i64> = raw_cord2s.keys().copied().collect();
    let mut rem_cord1: BTreeSet<i64> = raw_cord1s.keys().copied().collect();
    let mut rem_grid_indices: Vec<usize> = (0..raw_grids.len()).collect();

    loop {
        let mut progressed = false;

        // 1. Resolve any CORD2* whose reference frame RID is already resolved.
        let c2_snap: Vec<i64> = rem_cord2.iter().copied().collect();
        for cid in c2_snap {
            let def = &raw_cord2s[&cid];
            if let Some(ref_frame) = resolved_frames.get(&def.rid).copied() {
                let a_g = transform_point_to_global(&ref_frame, def.a);
                let b_g = transform_point_to_global(&ref_frame, def.b);
                let c_g = transform_point_to_global(&ref_frame, def.c);
                let frame = build_local_frame_from_points(
                    cid,
                    def.kind,
                    a_g,
                    b_g,
                    c_g,
                    "CORD2",
                    def.file.as_deref(),
                    def.line,
                )?;
                resolved_frames.insert(cid, frame);
                rem_cord2.remove(&cid);
                progressed = true;
            }
        }

        // 2. Resolve any GRID whose position frame CP is already resolved.
        let mut next_rem_grids = Vec::with_capacity(rem_grid_indices.len());
        for idx in rem_grid_indices {
            let g = &raw_grids[idx];
            let cp = g.cp.or_else(|| raw_grdset.and_then(|gs| gs.cp)).unwrap_or(0);
            if let Some(cp_frame) = resolved_frames.get(&cp) {
                let xyz = transform_point_to_global(cp_frame, g.coords);
                resolved_grids.insert(g.gid, xyz);
                progressed = true;
            } else {
                next_rem_grids.push(idx);
            }
        }
        rem_grid_indices = next_rem_grids;

        // 3. Resolve any CORD1* whose three defining GRIDs (G1, G2, G3) are resolved.
        let c1_snap: Vec<i64> = rem_cord1.iter().copied().collect();
        for cid in c1_snap {
            let def = &raw_cord1s[&cid];
            if let (Some(&a_g), Some(&b_g), Some(&c_g)) = (
                resolved_grids.get(&def.g1),
                resolved_grids.get(&def.g2),
                resolved_grids.get(&def.g3),
            ) {
                let frame = build_local_frame_from_points(
                    cid,
                    def.kind,
                    a_g,
                    b_g,
                    c_g,
                    "CORD1",
                    def.file.as_deref(),
                    def.line,
                )?;
                resolved_frames.insert(cid, frame);
                rem_cord1.remove(&cid);
                progressed = true;
            }
        }

        if rem_cord2.is_empty() && rem_cord1.is_empty() && rem_grid_indices.is_empty() {
            break;
        }
        if !progressed {
            if let Some(&cid) = rem_cord2.iter().next() {
                let def = &raw_cord2s[&cid];
                return Err(DeckError::parse_error(
                    def.file.as_deref(),
                    def.line,
                    Some("CORD2"),
                    format!("CORD2 {cid} references missing or cyclic RID {}", def.rid),
                ));
            }
            if let Some(&cid) = rem_cord1.iter().next() {
                let def = &raw_cord1s[&cid];
                return Err(DeckError::parse_error(
                    def.file.as_deref(),
                    def.line,
                    Some("CORD1"),
                    format!(
                        "CORD1 {cid} references missing or cyclic GRID(s) ({}, {}, {})",
                        def.g1, def.g2, def.g3
                    ),
                ));
            }
            if let Some(&idx) = rem_grid_indices.first() {
                let g = &raw_grids[idx];
                let cp = g.cp.or_else(|| raw_grdset.and_then(|gs| gs.cp)).unwrap_or(0);
                return Err(DeckError::parse_error(
                    g.file.as_deref(),
                    g.line,
                    Some("GRID"),
                    format!("GRID {} references missing or cyclic CP frame {}", g.gid, cp),
                ));
            }
        }
    }

    resolved_frames.remove(&0);
    Ok((resolved_frames, resolved_grids))
}

/// Transforms a point given in `frame`'s native coordinates (Rectangular `[x,y,z]`,
/// Cylindrical `[R, theta_deg, z]`, Spherical `[R, theta_deg, phi_deg]`) to global Cartesian.
pub(crate) fn transform_point_to_global(frame: &LocalFrame, p: [f64; 3]) -> [f64; 3] {
    let local_cart = match frame.kind {
        FrameKind::Rectangular => p,
        FrameKind::Cylindrical => {
            let r = p[0];
            let theta = p[1].to_radians();
            let z = p[2];
            [r * theta.cos(), r * theta.sin(), z]
        }
        FrameKind::Spherical => {
            let r = p[0];
            let theta = p[1].to_radians();
            let phi = p[2].to_radians();
            [
                r * theta.sin() * phi.cos(),
                r * theta.sin() * phi.sin(),
                r * theta.cos(),
            ]
        }
    };
    let rotated = rotate_vector(&frame.axes, local_cart);
    [
        frame.origin[0] + rotated[0],
        frame.origin[1] + rotated[1],
        frame.origin[2] + rotated[2],
    ]
}

fn rotate_vector(axes: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        v[0] * axes[0][0] + v[1] * axes[1][0] + v[2] * axes[2][0],
        v[0] * axes[0][1] + v[1] * axes[1][1] + v[2] * axes[2][1],
        v[0] * axes[0][2] + v[1] * axes[1][2] + v[2] * axes[2][2],
    ]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n <= 1e-15 {
        None
    } else {
        Some([v[0] / n, v[1] / n, v[2] / n])
    }
}

fn expand_set_refs(
    sid: i64,
    refs: &[i64],
    adds: &BTreeMap<i64, Vec<i64>>,
    sets: &BTreeMap<i64, Vec<LinearConstraintRow>>,
    visited: &mut BTreeSet<i64>,
    out: &mut Vec<LinearConstraintRow>,
) {
    if !visited.insert(sid) {
        return;
    }
    for &r in refs {
        if let Some(rows) = sets.get(&r) {
            out.extend(rows.clone());
        }
        if let Some(sub_refs) = adds.get(&r) {
            expand_set_refs(r, sub_refs, adds, sets, visited, out);
        }
    }
}

fn resolve_pload4_face(
    cell_type: CellType,
    vtk_nodes: &[NodeId],
    g1: Option<NodeId>,
    g34: Option<NodeId>,
    pl: &RawPload4,
) -> Result<usize, DeckError> {
    let faces = cell_type.canonical_faces();
    match (cell_type, g1, g34) {
        (CellType::Tet4 | CellType::Tet10, Some(n1), Some(n_opp)) => {
            // NASTRAN CTETRA PLOAD4: G1 is on the face, G3/G4 is the corner OPPOSITE the face.
            for (f_idx, face) in faces.iter().enumerate() {
                let face_nodes: Vec<NodeId> = face.iter().map(|&i| vtk_nodes[i]).collect();
                if face_nodes.contains(&n1) && !face_nodes.contains(&n_opp) {
                    return Ok(f_idx);
                }
            }
            Err(DeckError::parse_error(
                pl.file.as_deref(),
                pl.line,
                Some("PLOAD4"),
                format!("PLOAD4 {} could not match CTETRA face for EID {}", pl.sid, pl.eid),
            ))
        }
        (CellType::Hex8 | CellType::Hex20, Some(n1), Some(n3)) => {
            // NASTRAN CHEXA PLOAD4: G1 and G3 are diagonally opposite corners on the loaded face.
            for (f_idx, face) in faces.iter().enumerate() {
                let face_nodes: Vec<NodeId> = face.iter().map(|&i| vtk_nodes[i]).collect();
                if face_nodes.contains(&n1) && face_nodes.contains(&n3) {
                    return Ok(f_idx);
                }
            }
            Err(DeckError::parse_error(
                pl.file.as_deref(),
                pl.line,
                Some("PLOAD4"),
                format!("PLOAD4 {} could not match CHEXA face for EID {}", pl.sid, pl.eid),
            ))
        }
        (CellType::Wedge6 | CellType::Wedge15, Some(n1), None) => {
            // NASTRAN CPENTA PLOAD4: G1 with blank G3 selects the triangular face containing G1.
            for (f_idx, face) in faces.iter().enumerate() {
                if face.len() == 3 || face.len() == 6 {
                    let corners = &face[..3];
                    if corners.iter().any(|&i| vtk_nodes[i] == n1) {
                        return Ok(f_idx);
                    }
                }
            }
            Err(DeckError::parse_error(
                pl.file.as_deref(),
                pl.line,
                Some("PLOAD4"),
                format!("PLOAD4 {} could not match CPENTA tri face for EID {}", pl.sid, pl.eid),
            ))
        }
        (CellType::Wedge6 | CellType::Wedge15, Some(n1), Some(n3)) => {
            // NASTRAN CPENTA PLOAD4: G1 and G3 diagonally opposite select a quad face;
            // if both lie on the same tri face, select that tri face.
            for (f_idx, face) in faces.iter().enumerate() {
                if face.len() == 4 || face.len() == 8 {
                    let c = [
                        vtk_nodes[face[0]],
                        vtk_nodes[face[1]],
                        vtk_nodes[face[2]],
                        vtk_nodes[face[3]],
                    ];
                    let is_diag = (c[0] == n1 && c[2] == n3)
                        || (c[2] == n1 && c[0] == n3)
                        || (c[1] == n1 && c[3] == n3)
                        || (c[3] == n1 && c[1] == n3);
                    if is_diag {
                        return Ok(f_idx);
                    }
                }
            }
            for (f_idx, face) in faces.iter().enumerate() {
                let nc = if face.len() == 3 || face.len() == 6 { 3 } else { 4 };
                let corners: Vec<NodeId> = face[..nc].iter().map(|&i| vtk_nodes[i]).collect();
                if corners.contains(&n1) && corners.contains(&n3) {
                    return Ok(f_idx);
                }
            }
            Err(DeckError::parse_error(
                pl.file.as_deref(),
                pl.line,
                Some("PLOAD4"),
                format!("PLOAD4 {} could not match CPENTA face for EID {}", pl.sid, pl.eid),
            ))
        }
        (CellType::Pyramid5, Some(n1), Some(n3)) => {
            // Quad base face [0, 3, 2, 1]: diagonal corners are (0,2) or (3,1).
            let base = faces[0];
            let bc = [
                vtk_nodes[base[0]],
                vtk_nodes[base[1]],
                vtk_nodes[base[2]],
                vtk_nodes[base[3]],
            ];
            let is_base_diag = (bc[0] == n1 && bc[2] == n3)
                || (bc[2] == n1 && bc[0] == n3)
                || (bc[1] == n1 && bc[3] == n3)
                || (bc[3] == n1 && bc[1] == n3);
            if is_base_diag {
                return Ok(0);
            }
            // Adjacent base corners (or apex+base) match the unique triangular face containing both.
            for (f_idx, face) in faces.iter().enumerate().skip(1) {
                let fnodes = [vtk_nodes[face[0]], vtk_nodes[face[1]], vtk_nodes[face[2]]];
                if fnodes.contains(&n1) && fnodes.contains(&n3) {
                    return Ok(f_idx);
                }
            }
            // Fallback: G1 on tri face and G3 opposite on base (not on face).
            for (f_idx, face) in faces.iter().enumerate().skip(1) {
                let fnodes = [vtk_nodes[face[0]], vtk_nodes[face[1]], vtk_nodes[face[2]]];
                if fnodes.contains(&n1) && !fnodes.contains(&n3) {
                    return Ok(f_idx);
                }
            }
            Err(DeckError::parse_error(
                pl.file.as_deref(),
                pl.line,
                Some("PLOAD4"),
                format!("PLOAD4 {} could not match CPYRAM face for EID {}", pl.sid, pl.eid),
            ))
        }
        (CellType::Tri3 | CellType::Tri6 | CellType::Quad4 | CellType::Quad8, Some(n1), Some(n2)) => {
            for (f_idx, edge) in faces.iter().enumerate() {
                let edge_nodes: Vec<NodeId> = edge.iter().map(|&i| vtk_nodes[i]).collect();
                if edge_nodes.contains(&n1) && edge_nodes.contains(&n2) {
                    return Ok(f_idx);
                }
            }
            Ok(0)
        }
        (_, None, None) => Ok(0),
        (_, Some(n1), None) => {
            for (f_idx, face) in faces.iter().enumerate() {
                let face_nodes: Vec<NodeId> = face.iter().map(|&i| vtk_nodes[i]).collect();
                if face_nodes.contains(&n1) {
                    return Ok(f_idx);
                }
            }
            Ok(0)
        }
        _ => Ok(0),
    }
}

fn map_pload4_corner_pressures(
    pressures: &[f64; 4],
    face: &[usize],
    vtk_nodes: &[NodeId],
    n_corners: usize,
    g1_nid: Option<NodeId>,
) -> Vec<f64> {
    let start_pos = g1_nid
        .and_then(|g1| (0..n_corners).position(|c| vtk_nodes[face[c]] == g1))
        .unwrap_or(0);
    (0..n_corners)
        .map(|c| pressures[(c + n_corners - start_pos) % n_corners])
        .collect()
}

fn compute_face_corner_outward_normal(
    cell_type: CellType,
    vtk_nodes: &[NodeId],
    face_idx: usize,
    corner_idx: usize,
    coords: &[[f64; 3]],
) -> [f64; 3] {
    let face = cell_type.canonical_faces()[face_idx];
    let is_3d_quad_face = cell_type.dimension() == 3 && (face.len() == 4 || face.len() == 8);
    if is_3d_quad_face {
        let p_cur = coords[vtk_nodes[face[corner_idx]].0];
        let p_next = coords[vtk_nodes[face[(corner_idx + 1) % 4]].0];
        let p_prev = coords[vtk_nodes[face[(corner_idx + 3) % 4]].0];
        // Outward CCW order: (p_next - p_cur) x (p_prev - p_cur) points outward.
        normalize3(cross3(sub3(p_next, p_cur), sub3(p_prev, p_cur)))
            .unwrap_or_else(|| compute_face_outward_normal(cell_type, vtk_nodes, face_idx, coords))
    } else {
        compute_face_outward_normal(cell_type, vtk_nodes, face_idx, coords)
    }
}

fn looks_like_nastran_float(tok: &str) -> bool {
    let s = tok.trim();
    if s.is_empty() {
        return false;
    }
    if s.starts_with('-') || s.contains('.') || s.contains('e') || s.contains('E') || s.contains('d') || s.contains('D') {
        return true;
    }
    // NASTRAN shorthand exponent like `1+3` or `1-6` (sign after first digit).
    s.as_bytes()[1..].iter().any(|&b| b == b'+' || b == b'-')
}

fn parse_single_dof_opt(raw: &str, card: &RawBulkCard) -> Result<Option<DofKind>, DeckError> {
    let s = raw.trim();
    if s.is_empty() || s == "0" {
        return Ok(None);
    }
    let dofs = parse_nastran_dofs(s, card)?;
    if dofs.len() != 1 {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some(&card.name),
            format!("expected single DOF component, got `{raw}`"),
        ));
    }
    Ok(Some(dofs[0]))
}

fn parse_rbe3(card: &RawBulkCard) -> Result<Result<RawRbe3, String>, DeckError> {
    let eid = req_i64(card, 0, "EID")?;
    // Field 1 is blank per NASTRAN QRG; Field 2 is REFGRID, Field 3 is REFC.
    let refgrid = req_i64(card, 2, "REFGRID")?;
    let refc_raw = card.fields.get(3).map(|s| s.as_str()).unwrap_or("");
    let refc = parse_nastran_dofs(refc_raw, card)?;
    if refc.is_empty() {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("RBE3"),
            format!("RBE3 {eid} has empty REFC"),
        ));
    }

    // Collect non-empty tokens from field 4 onward (respecting space-separated THRU).
    let mut tokens: Vec<&str> = Vec::new();
    for f in card.fields.get(4..).unwrap_or(&[]) {
        for tok in f.split_whitespace() {
            if !tok.is_empty() {
                tokens.push(tok);
            }
        }
    }

    let mut groups: Vec<RawRbe3Group> = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = tokens[i];
        if tok.eq_ignore_ascii_case("UM") {
            return Ok(Err(format!(
                "RBE3 (EID={eid}) specifies UM redistribution set, which is unsupported (Fail-Closed)"
            )));
        }
        if tok.eq_ignore_ascii_case("ALPHA") {
            let alpha = tokens
                .get(i + 1)
                .map(|s| parse_nastran_f64(s))
                .transpose()
                .map_err(|e| DeckError::parse_error(card.file.as_deref(), card.line, Some("RBE3"), e))?
                .unwrap_or(0.0);
            if alpha.abs() > 0.0 {
                return Ok(Err(format!(
                    "RBE3 (EID={eid}) specifies non-zero thermal expansion ALPHA={alpha} (Fail-Closed)"
                )));
            }
            break;
        }

        // Start of a (WT_k, C_k, G_{k,1}, ...) group.
        let weight = parse_nastran_f64(tok).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some("RBE3"), format!("WT: {e}"))
        })?;
        i += 1;
        let c_tok = tokens.get(i).ok_or_else(|| {
            DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some("RBE3"),
                format!("RBE3 {eid} missing component field Ci after weight {weight}"),
            )
        })?;
        let dofs = parse_nastran_dofs(c_tok, card)?;
        i += 1;

        let mut grids = Vec::new();
        let mut grid_ranges = Vec::new();
        while i < tokens.len() {
            let gt = tokens[i];
            if gt.eq_ignore_ascii_case("UM") || gt.eq_ignore_ascii_case("ALPHA") {
                break;
            }
            // A real number (with '.', exponent, or leading '-') starts the next WT_{k+1} group
            // once at least one grid has been read for the current group.
            if !grids.is_empty() || !grid_ranges.is_empty() {
                if looks_like_nastran_float(gt) {
                    break;
                }
            }
            let start = parse_nastran_i64(gt).map_err(|e| {
                DeckError::parse_error(card.file.as_deref(), card.line, Some("RBE3"), format!("Gij: {e}"))
            })?;
            if tokens
                .get(i + 1)
                .map(|t| t.eq_ignore_ascii_case("THRU"))
                .unwrap_or(false)
            {
                let end_tok = tokens.get(i + 2).ok_or_else(|| {
                    DeckError::parse_error(
                        card.file.as_deref(),
                        card.line,
                        Some("RBE3"),
                        "expected grid ID after THRU in RBE3",
                    )
                })?;
                let end = parse_nastran_i64(end_tok).map_err(|e| {
                    DeckError::parse_error(card.file.as_deref(), card.line, Some("RBE3"), e)
                })?;
                let mut step = 1i64;
                i += 3;
                if tokens
                    .get(i)
                    .map(|t| t.eq_ignore_ascii_case("BY"))
                    .unwrap_or(false)
                {
                    let step_tok = tokens.get(i + 1).ok_or_else(|| {
                        DeckError::parse_error(
                            card.file.as_deref(),
                            card.line,
                            Some("RBE3"),
                            "expected step after BY in RBE3",
                        )
                    })?;
                    step = parse_nastran_i64(step_tok).map_err(|e| {
                        DeckError::parse_error(card.file.as_deref(), card.line, Some("RBE3"), e)
                    })?;
                    i += 2;
                }
                grid_ranges.push((start.min(end), start.max(end), step.max(1)));
            } else {
                grids.push(start);
                i += 1;
            }
        }
        if grids.is_empty() && grid_ranges.is_empty() {
            return Err(DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some("RBE3"),
                format!("RBE3 {eid} weight group has no independent grids"),
            ));
        }
        groups.push(RawRbe3Group {
            weight,
            dofs,
            grids,
            grid_ranges,
        });
    }

    if groups.is_empty() {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("RBE3"),
            format!("RBE3 {eid} has no independent grid groups"),
        ));
    }

    Ok(Ok(RawRbe3 {
        eid,
        refgrid,
        refc,
        groups,
        file: card.file.clone(),
        line: card.line,
    }))
}

fn parse_pelas(card: &RawBulkCard) -> Result<Vec<(i64, RawPelas)>, DeckError> {
    let mut out = Vec::new();
    for base in [0usize, 4usize] {
        if let Some(pid) = opt_i64(card, base)? {
            let k = opt_f64(card, base + 1)?.unwrap_or(0.0);
            let ge = opt_f64(card, base + 2)?.unwrap_or(0.0);
            let s = opt_f64(card, base + 3)?.unwrap_or(0.0);
            out.push((pid, RawPelas { k, ge, s }));
        }
    }
    Ok(out)
}

fn parse_celas(card: &RawBulkCard) -> Result<RawCelas, DeckError> {
    let eid = req_i64(card, 0, "EID")?;
    match card.name.as_str() {
        "CELAS1" => {
            let pid = opt_i64(card, 1)?.unwrap_or(eid);
            let g1_opt = opt_i64(card, 2)?.filter(|&v| v != 0);
            let c1 = parse_single_dof_opt(card.fields.get(3).map(|s| s.as_str()).unwrap_or(""), card)?;
            let g2_opt = opt_i64(card, 4)?.filter(|&v| v != 0);
            let c2 = parse_single_dof_opt(card.fields.get(5).map(|s| s.as_str()).unwrap_or(""), card)?;
            let (g1, c1_eff, g2, c2_eff) = match (g1_opt, g2_opt) {
                (Some(a), b) => (a, c1, b, c2),
                (None, Some(b)) => (b, c2, None, None),
                (None, None) => {
                    return Err(DeckError::parse_error(
                        card.file.as_deref(),
                        card.line,
                        Some("CELAS1"),
                        format!("CELAS1 {eid} has neither G1 nor G2"),
                    ));
                }
            };
            Ok(RawCelas {
                eid,
                pid: Some(pid),
                inline_k: None,
                g1,
                c1: c1_eff,
                g2,
                c2: c2_eff,
                ge: 0.0,
                s: 0.0,
                is_scalar_point: false,
                card_name: "CELAS1",
                file: card.file.clone(),
                line: card.line,
            })
        }
        "CELAS2" => {
            let k = opt_f64(card, 1)?.unwrap_or(0.0);
            let g1_opt = opt_i64(card, 2)?.filter(|&v| v != 0);
            let c1 = parse_single_dof_opt(card.fields.get(3).map(|s| s.as_str()).unwrap_or(""), card)?;
            let g2_opt = opt_i64(card, 4)?.filter(|&v| v != 0);
            let c2 = parse_single_dof_opt(card.fields.get(5).map(|s| s.as_str()).unwrap_or(""), card)?;
            let ge = opt_f64(card, 6)?.unwrap_or(0.0);
            let s = opt_f64(card, 7)?.unwrap_or(0.0);
            let (g1, c1_eff, g2, c2_eff) = match (g1_opt, g2_opt) {
                (Some(a), b) => (a, c1, b, c2),
                (None, Some(b)) => (b, c2, None, None),
                (None, None) => {
                    return Err(DeckError::parse_error(
                        card.file.as_deref(),
                        card.line,
                        Some("CELAS2"),
                        format!("CELAS2 {eid} has neither G1 nor G2"),
                    ));
                }
            };
            Ok(RawCelas {
                eid,
                pid: None,
                inline_k: Some(k),
                g1,
                c1: c1_eff,
                g2,
                c2: c2_eff,
                ge,
                s,
                is_scalar_point: false,
                card_name: "CELAS2",
                file: card.file.clone(),
                line: card.line,
            })
        }
        "CELAS3" => {
            let pid = opt_i64(card, 1)?.unwrap_or(eid);
            let s1_opt = opt_i64(card, 2)?.filter(|&v| v != 0);
            let s2_opt = opt_i64(card, 3)?.filter(|&v| v != 0);
            let (s1, s2) = match (s1_opt, s2_opt) {
                (Some(a), b) => (a, b),
                (None, Some(b)) => (b, None),
                (None, None) => {
                    return Err(DeckError::parse_error(
                        card.file.as_deref(),
                        card.line,
                        Some("CELAS3"),
                        format!("CELAS3 {eid} has neither S1 nor S2"),
                    ));
                }
            };
            Ok(RawCelas {
                eid,
                pid: Some(pid),
                inline_k: None,
                g1: s1,
                c1: Some(DofKind::Tx),
                g2: s2,
                c2: Some(DofKind::Tx),
                ge: 0.0,
                s: 0.0,
                is_scalar_point: true,
                card_name: "CELAS3",
                file: card.file.clone(),
                line: card.line,
            })
        }
        "CELAS4" => {
            let k = opt_f64(card, 1)?.unwrap_or(0.0);
            let s1_opt = opt_i64(card, 2)?.filter(|&v| v != 0);
            let s2_opt = opt_i64(card, 3)?.filter(|&v| v != 0);
            let (s1, s2) = match (s1_opt, s2_opt) {
                (Some(a), b) => (a, b),
                (None, Some(b)) => (b, None),
                (None, None) => {
                    return Err(DeckError::parse_error(
                        card.file.as_deref(),
                        card.line,
                        Some("CELAS4"),
                        format!("CELAS4 {eid} has neither S1 nor S2"),
                    ));
                }
            };
            Ok(RawCelas {
                eid,
                pid: None,
                inline_k: Some(k),
                g1: s1,
                c1: Some(DofKind::Tx),
                g2: s2,
                c2: Some(DofKind::Tx),
                ge: 0.0,
                s: 0.0,
                is_scalar_point: true,
                card_name: "CELAS4",
                file: card.file.clone(),
                line: card.line,
            })
        }
        _ => unreachable!(),
    }
}

fn parse_pbush(card: &RawBulkCard) -> Result<Result<(i64, RawPbush), String>, DeckError> {
    let pid = req_i64(card, 0, "PID")?;
    let mut pb = RawPbush::default();

    // Line 1 has keyword at index 1 and 6 values at indices 2..8.
    // Continuation lines start at index 8, 16, 24, ... with keyword at chunk[0] and values at chunk[1..7].
    let mut row_specs: Vec<(&str, &[String])> = Vec::new();
    if let Some(kw1) = card.fields.get(1).map(|s| s.trim()) {
        if !kw1.is_empty() {
            let end = card.fields.len().min(8);
            row_specs.push((kw1, &card.fields[2..end]));
        }
    }
    let mut pos = 8usize;
    while pos < card.fields.len() {
        let end = (pos + 8).min(card.fields.len());
        let chunk = &card.fields[pos..end];
        if let Some(kw) = chunk.first().map(|s| s.trim()) {
            if !kw.is_empty() {
                let val_end = chunk.len().min(7);
                row_specs.push((kw, &chunk[1..val_end]));
            }
        }
        pos += 8;
    }

    for (kw_raw, vals) in row_specs {
        let kw = kw_raw.to_ascii_uppercase();
        match kw.as_str() {
            "K" => {
                for i in 0..6 {
                    let s = vals.get(i).map(|v| v.trim()).unwrap_or("");
                    if s.is_empty() {
                        continue;
                    }
                    if s.eq_ignore_ascii_case("RIGID") {
                        return Ok(Err(format!(
                            "PBUSH (PID={pid}) specifies K{}='RIGID' constraint mode (Fail-Closed)",
                            i + 1
                        )));
                    }
                    pb.k[i] = parse_nastran_f64(s).map_err(|e| {
                        DeckError::parse_error(card.file.as_deref(), card.line, Some("PBUSH"), e)
                    })?;
                }
            }
            "B" => {
                for i in 0..6 {
                    let s = vals.get(i).map(|v| v.trim()).unwrap_or("");
                    if !s.is_empty() {
                        pb.b[i] = parse_nastran_f64(s).map_err(|e| {
                            DeckError::parse_error(card.file.as_deref(), card.line, Some("PBUSH"), e)
                        })?;
                    }
                }
            }
            "GE" | "RCV" => {
                // Damping GE and stress/strain recovery RCV do not alter static SOL 101 stiffness.
            }
            "M" => {
                let s = vals.first().map(|v| v.trim()).unwrap_or("");
                if !s.is_empty() {
                    pb.mass = parse_nastran_f64(s).map_err(|e| {
                        DeckError::parse_error(card.file.as_deref(), card.line, Some("PBUSH"), e)
                    })?;
                }
            }
            other => {
                return Ok(Err(format!(
                    "PBUSH (PID={pid}) uses unsupported flag `{other}` (Fail-Closed)"
                )));
            }
        }
    }

    Ok(Ok((pid, pb)))
}

fn parse_cbush(card: &RawBulkCard) -> Result<RawCbush, DeckError> {
    let eid = req_i64(card, 0, "EID")?;
    let pid = opt_i64(card, 1)?.unwrap_or(eid);
    let ga = req_i64(card, 2, "GA")?;
    let gb = opt_i64(card, 3)?.filter(|&v| v != 0);

    let f4 = card.fields.get(4).map(|s| s.trim()).unwrap_or("");
    let f5 = card.fields.get(5).map(|s| s.trim()).unwrap_or("");
    let f6 = card.fields.get(6).map(|s| s.trim()).unwrap_or("");
    let orient = if f4.is_empty() && f5.is_empty() && f6.is_empty() {
        None
    } else if f5.is_empty() && f6.is_empty() && !looks_like_nastran_float(f4) {
        let g0 = parse_nastran_i64(f4).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some("CBUSH"), e)
        })?;
        Some(RawBeamOrient::Node(g0))
    } else {
        let x1 = opt_f64(card, 4)?.unwrap_or(0.0);
        let x2 = opt_f64(card, 5)?.unwrap_or(0.0);
        let x3 = opt_f64(card, 6)?.unwrap_or(0.0);
        Some(RawBeamOrient::Vec([x1, x2, x3]))
    };

    let cid = opt_i64(card, 7)?;
    let s = opt_f64(card, 8)?.unwrap_or(0.5);
    let ocid = opt_i64(card, 9)?.unwrap_or(-1);
    let s1 = opt_f64(card, 10)?.unwrap_or(0.0);
    let s2 = opt_f64(card, 11)?.unwrap_or(0.0);
    let s3 = opt_f64(card, 12)?.unwrap_or(0.0);

    Ok(RawCbush {
        eid,
        pid,
        ga,
        gb,
        orient,
        cid,
        s,
        ocid,
        s_vec: [s1, s2, s3],
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_conm2(card: &RawBulkCard) -> Result<RawConm2, DeckError> {
    let eid = req_i64(card, 0, "EID")?;
    let gid = req_i64(card, 1, "G")?;
    let cid = opt_i64(card, 2)?.unwrap_or(0);
    let mass = opt_f64(card, 3)?.unwrap_or(0.0);
    let x1 = opt_f64(card, 4)?.unwrap_or(0.0);
    let x2 = opt_f64(card, 5)?.unwrap_or(0.0);
    let x3 = opt_f64(card, 6)?.unwrap_or(0.0);
    // Continuation line (fields 8..14): I11, I21, I22, I31, I32, I33
    let i11 = opt_f64(card, 8)?.unwrap_or(0.0);
    let i21 = opt_f64(card, 9)?.unwrap_or(0.0);
    let i22 = opt_f64(card, 10)?.unwrap_or(0.0);
    let i31 = opt_f64(card, 11)?.unwrap_or(0.0);
    let i32 = opt_f64(card, 12)?.unwrap_or(0.0);
    let i33 = opt_f64(card, 13)?.unwrap_or(0.0);
    Ok(RawConm2 {
        eid,
        gid,
        cid,
        mass,
        x: [x1, x2, x3],
        i11,
        i21,
        i22,
        i31,
        i32,
        i33,
        file: card.file.clone(),
        line: card.line,
    })
}

fn parse_pmass(card: &RawBulkCard) -> Result<Vec<(i64, f64)>, DeckError> {
    let mut out = Vec::new();
    for base in [0usize, 2, 4, 6] {
        if let Some(pid) = opt_i64(card, base)? {
            let m = opt_f64(card, base + 1)?.unwrap_or(0.0);
            out.push((pid, m));
        }
    }
    Ok(out)
}

fn parse_cmass(card: &RawBulkCard) -> Result<RawCmass, DeckError> {
    let eid = req_i64(card, 0, "EID")?;
    match card.name.as_str() {
        "CMASS1" => {
            let pid = opt_i64(card, 1)?.unwrap_or(eid);
            let g1 = req_i64(card, 2, "G1")?;
            let c1 = parse_single_dof_opt(card.fields.get(3).map(|s| s.as_str()).unwrap_or(""), card)?;
            let g2 = opt_i64(card, 4)?.filter(|&v| v != 0);
            let c2 = parse_single_dof_opt(card.fields.get(5).map(|s| s.as_str()).unwrap_or(""), card)?;
            Ok(RawCmass {
                eid,
                pid: Some(pid),
                inline_m: None,
                g1,
                c1,
                g2,
                c2,
                is_scalar_point: false,
                card_name: "CMASS1",
                file: card.file.clone(),
                line: card.line,
            })
        }
        "CMASS2" => {
            let m = opt_f64(card, 1)?.unwrap_or(0.0);
            let g1 = req_i64(card, 2, "G1")?;
            let c1 = parse_single_dof_opt(card.fields.get(3).map(|s| s.as_str()).unwrap_or(""), card)?;
            let g2 = opt_i64(card, 4)?.filter(|&v| v != 0);
            let c2 = parse_single_dof_opt(card.fields.get(5).map(|s| s.as_str()).unwrap_or(""), card)?;
            Ok(RawCmass {
                eid,
                pid: None,
                inline_m: Some(m),
                g1,
                c1,
                g2,
                c2,
                is_scalar_point: false,
                card_name: "CMASS2",
                file: card.file.clone(),
                line: card.line,
            })
        }
        "CMASS3" => {
            let pid = opt_i64(card, 1)?.unwrap_or(eid);
            let s1 = req_i64(card, 2, "S1")?;
            let s2 = opt_i64(card, 3)?.filter(|&v| v != 0);
            Ok(RawCmass {
                eid,
                pid: Some(pid),
                inline_m: None,
                g1: s1,
                c1: Some(DofKind::Tx),
                g2: s2,
                c2: Some(DofKind::Tx),
                is_scalar_point: true,
                card_name: "CMASS3",
                file: card.file.clone(),
                line: card.line,
            })
        }
        "CMASS4" => {
            let m = opt_f64(card, 1)?.unwrap_or(0.0);
            let s1 = req_i64(card, 2, "S1")?;
            let s2 = opt_i64(card, 3)?.filter(|&v| v != 0);
            Ok(RawCmass {
                eid,
                pid: None,
                inline_m: Some(m),
                g1: s1,
                c1: Some(DofKind::Tx),
                g2: s2,
                c2: Some(DofKind::Tx),
                is_scalar_point: true,
                card_name: "CMASS4",
                file: card.file.clone(),
                line: card.line,
            })
        }
        _ => unreachable!(),
    }
}

fn parse_sload(card: &RawBulkCard) -> Result<Vec<RawSload>, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let mut out = Vec::new();
    for slot in [1usize, 3, 5] {
        if let Some(sp) = opt_i64(card, slot)? {
            let val = opt_f64(card, slot + 1)?.unwrap_or(0.0);
            out.push(RawSload {
                sid,
                spoint: sp,
                value: val,
                file: card.file.clone(),
                line: card.line,
            });
        }
    }
    Ok(out)
}

fn parse_eigen_norm(raw: Option<&str>, default_norm: EigenNormSpec) -> EigenNormSpec {
    match raw.map(|s| s.trim().to_ascii_uppercase()).as_deref() {
        Some("MAX") => EigenNormSpec::Max,
        Some("MASS") => EigenNormSpec::Mass,
        _ => default_norm,
    }
}

fn parse_eigrl(card: &RawBulkCard) -> Result<EigenMethodSpec, DeckError> {
    let sid_raw = req_i64(card, 0, "SID")?;
    let id = u32::try_from(sid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("EIGRL"),
            format!("EIGRL SID {sid_raw} must be positive"),
        )
    })?;
    let v1 = opt_f64(card, 1)?;
    let v2 = opt_f64(card, 2)?;
    let nd = opt_i64(card, 3)?.and_then(|n| if n > 0 { Some(n as usize) } else { None });
    let norm = parse_eigen_norm(card.fields.get(7).map(String::as_str), EigenNormSpec::Mass);
    Ok(EigenMethodSpec {
        id,
        v1,
        v2,
        nd,
        norm,
        is_buckling: false,
    })
}

fn parse_eigr(card: &RawBulkCard) -> Result<EigenMethodSpec, DeckError> {
    let sid_raw = req_i64(card, 0, "SID")?;
    let id = u32::try_from(sid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("EIGR"),
            format!("EIGR SID {sid_raw} must be positive"),
        )
    })?;
    // Field 2 (idx 1) is METHOD (GIV/MGIV/HOU/MHOU/INV/SINV/LAN/AGIV/AHOU)
    let v1 = opt_f64(card, 2)?;
    let v2 = opt_f64(card, 3)?;
    // Field 6 (idx 4) is NE (estimate), Field 7 (idx 5) is ND (desired roots)
    let nd = opt_i64(card, 5)?.and_then(|n| if n > 0 { Some(n as usize) } else { None });
    // Continuation field 2 (idx 8) is NORM
    let norm = parse_eigen_norm(card.fields.get(8).map(String::as_str), EigenNormSpec::Mass);
    Ok(EigenMethodSpec {
        id,
        v1,
        v2,
        nd,
        norm,
        is_buckling: false,
    })
}

fn parse_eigb(card: &RawBulkCard) -> Result<EigenMethodSpec, DeckError> {
    let sid_raw = req_i64(card, 0, "SID")?;
    let id = u32::try_from(sid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("EIGB"),
            format!("EIGB SID {sid_raw} must be positive"),
        )
    })?;
    // Field 2 (idx 1) is METHOD (INV/SINV/LAN)
    let v1 = opt_f64(card, 2)?;
    let v2 = opt_f64(card, 3)?;
    // Field 6 (idx 4) is NEP, Field 7 (idx 5) is NDP, Field 8 (idx 6) is NDN
    let nep = opt_i64(card, 4)?.unwrap_or(0);
    let ndp = opt_i64(card, 5)?.unwrap_or(0);
    let ndn = opt_i64(card, 6)?.unwrap_or(0);
    let nd = if ndp > 0 {
        Some(ndp as usize)
    } else if ndn > 0 {
        Some(ndn as usize)
    } else if nep > 0 {
        Some(nep as usize)
    } else {
        None
    };
    // Continuation field 2 (idx 8) is NORM (default MAX for buckling)
    let norm = parse_eigen_norm(card.fields.get(8).map(String::as_str), EigenNormSpec::Max);
    Ok(EigenMethodSpec {
        id,
        v1,
        v2,
        nd,
        norm,
        is_buckling: true,
    })
}

fn parse_rforce(card: &RawBulkCard) -> Result<RawRforce, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let gid = opt_i64(card, 1)?.unwrap_or(0);
    let cid = opt_i64(card, 2)?.unwrap_or(0);
    let a = opt_f64(card, 3)?.unwrap_or(0.0);
    let r1 = opt_f64(card, 4)?.unwrap_or(0.0);
    let r2 = opt_f64(card, 5)?.unwrap_or(0.0);
    let r3 = opt_f64(card, 6)?.unwrap_or(0.0);
    // Field 7 is METHOD (1 or 2); Field 8 (continuation field 1) is RACC.
    let racc = opt_f64(card, 8)?.unwrap_or(0.0);
    Ok(RawRforce {
        sid,
        gid,
        cid,
        a,
        r: [r1, r2, r3],
        racc,
        file: card.file.clone(),
        line: card.line,
    })
}

fn compute_face_outward_normal(
    cell_type: CellType,
    vtk_nodes: &[NodeId],
    face_idx: usize,
    coords: &[[f64; 3]],
) -> [f64; 3] {
    let face = cell_type.canonical_faces()[face_idx];
    if cell_type.dimension() == 3 {
        let p0 = coords[vtk_nodes[face[0]].0];
        let p1 = coords[vtk_nodes[face[1]].0];
        let p2 = coords[vtk_nodes[face[2]].0];
        normalize3(cross3(sub3(p1, p0), sub3(p2, p0))).unwrap_or([0.0, 0.0, 1.0])
    } else {
        // 2D edge outward normal in XY plane (CCW boundary -> outward normal = (dy, -dx, 0)).
        let p0 = coords[vtk_nodes[face[0]].0];
        let p1 = coords[vtk_nodes[face[1]].0];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        normalize3([dy, -dx, 0.0]).unwrap_or([0.0, 0.0, 1.0])
    }
}

fn parse_freq(card: &RawBulkCard) -> Result<(u32, FrequencySpec), DeckError> {
    let sid_raw = req_i64(card, 0, "SID")?;
    let sid = u32::try_from(sid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("FREQ"),
            format!("FREQ SID {sid_raw} must be positive"),
        )
    })?;
    let mut freqs = Vec::new();
    for raw in card.fields.iter().skip(1) {
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        let f = parse_nastran_f64(t).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some("FREQ"), e)
        })?;
        freqs.push(f);
    }
    Ok((sid, FrequencySpec::Explicit(freqs)))
}

fn parse_freq1(card: &RawBulkCard) -> Result<(u32, FrequencySpec), DeckError> {
    let sid_raw = req_i64(card, 0, "SID")?;
    let sid = u32::try_from(sid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("FREQ1"),
            format!("FREQ1 SID {sid_raw} must be positive"),
        )
    })?;
    let f1 = opt_f64(card, 1)?.unwrap_or(0.0);
    let df = opt_f64(card, 2)?.unwrap_or(0.0);
    let ndf_raw = opt_i64(card, 3)?.unwrap_or(1);
    let ndf = usize::try_from(ndf_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("FREQ1"),
            format!("FREQ1 NDF {ndf_raw} must be non-negative"),
        )
    })?;
    Ok((sid, FrequencySpec::Linear { f1, df, ndf }))
}

fn parse_freq2(card: &RawBulkCard) -> Result<(u32, FrequencySpec), DeckError> {
    let sid_raw = req_i64(card, 0, "SID")?;
    let sid = u32::try_from(sid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("FREQ2"),
            format!("FREQ2 SID {sid_raw} must be positive"),
        )
    })?;
    let f1 = opt_f64(card, 1)?.ok_or_else(|| {
        DeckError::parse_error(card.file.as_deref(), card.line, Some("FREQ2"), "missing F1")
    })?;
    let f2 = opt_f64(card, 2)?.ok_or_else(|| {
        DeckError::parse_error(card.file.as_deref(), card.line, Some("FREQ2"), "missing F2")
    })?;
    let ndf_raw = opt_i64(card, 3)?.unwrap_or(1);
    let ndf = usize::try_from(ndf_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("FREQ2"),
            format!("FREQ2 NDF {ndf_raw} must be non-negative"),
        )
    })?;
    Ok((sid, FrequencySpec::Logarithmic { f1, f2, ndf }))
}

fn parse_interp_mode(raw: Option<&str>) -> TableInterpMode {
    match raw.map(|s| s.trim().to_ascii_uppercase()).as_deref() {
        Some("LOG") => TableInterpMode::Log,
        _ => TableInterpMode::Linear,
    }
}

fn parse_table_xy_pairs(card: &RawBulkCard, start_idx: usize) -> Result<Vec<(f64, f64)>, DeckError> {
    let mut tokens: Vec<&str> = Vec::new();
    for f in card.fields.iter().skip(start_idx) {
        let t = f.trim();
        if t.is_empty() {
            continue;
        }
        if t.eq_ignore_ascii_case("ENDT") {
            break;
        }
        if t.eq_ignore_ascii_case("SKIP") {
            continue;
        }
        tokens.push(t);
    }
    if tokens.len() % 2 != 0 {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some(&card.name),
            format!("{} expects (x, y) pairs before ENDT, got {} tokens", card.name, tokens.len()),
        ));
    }
    let mut pts = Vec::with_capacity(tokens.len() / 2);
    for pair in tokens.chunks_exact(2) {
        let x = parse_nastran_f64(pair[0]).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some(&card.name), e)
        })?;
        let y = parse_nastran_f64(pair[1]).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some(&card.name), e)
        })?;
        pts.push((x, y));
    }
    Ok(pts)
}

fn parse_tabled1(card: &RawBulkCard) -> Result<TableD1, DeckError> {
    let tid_raw = req_i64(card, 0, "TID")?;
    let id = u32::try_from(tid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("TABLED1"),
            format!("TABLED1 TID {tid_raw} must be positive"),
        )
    })?;
    let x_axis = parse_interp_mode(card.fields.get(1).map(String::as_str));
    let y_axis = parse_interp_mode(card.fields.get(2).map(String::as_str));
    let points = parse_table_xy_pairs(card, 8)?;
    Ok(TableD1 {
        id,
        x_axis,
        y_axis,
        points,
    })
}

fn parse_tabdmp1(card: &RawBulkCard) -> Result<TabDmp1, DeckError> {
    let tid_raw = req_i64(card, 0, "TID")?;
    let id = u32::try_from(tid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("TABDMP1"),
            format!("TABDMP1 TID {tid_raw} must be positive"),
        )
    })?;
    let damping_type = match card
        .fields
        .get(1)
        .map(|s| s.trim().to_ascii_uppercase())
        .as_deref()
    {
        Some("CRIT") => ModalDampingType::Crit,
        Some("Q") => ModalDampingType::Q,
        Some("G") | Some("") | None => ModalDampingType::G,
        Some(other) => {
            return Err(DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some("TABDMP1"),
                format!("TABDMP1 {id} unsupported TYPE `{other}` (expected G, CRIT, or Q)"),
            ));
        }
    };
    let points = parse_table_xy_pairs(card, 8)?;
    Ok(TabDmp1 {
        id,
        damping_type,
        points,
    })
}

fn parse_darea(card: &RawBulkCard) -> Result<Vec<RawDarea>, DeckError> {
    let sid = req_i64(card, 0, "SID")?;
    let mut out = Vec::new();
    for base in [1usize, 4usize] {
        let Some(gid) = opt_i64(card, base)? else {
            continue;
        };
        let comp_raw = card
            .fields
            .get(base + 1)
            .map(|s| s.trim())
            .unwrap_or("");
        let dofs = if comp_raw.is_empty() || comp_raw == "0" {
            Vec::new()
        } else {
            parse_nastran_dofs(comp_raw, card)?
        };
        let scale = opt_f64(card, base + 2)?.unwrap_or(0.0);
        out.push(RawDarea {
            sid,
            gid,
            dofs,
            scale,
            file: card.file.clone(),
            line: card.line,
        });
    }
    Ok(out)
}

fn parse_table_id_or_const(
    card: &RawBulkCard,
    idx: usize,
    field_name: &str,
) -> Result<(Option<u32>, Option<f64>), DeckError> {
    let raw = card.fields.get(idx).map(|s| s.trim()).unwrap_or("");
    if raw.is_empty() {
        return Ok((None, None));
    }
    let looks_float = raw.contains('.')
        || raw.contains('e')
        || raw.contains('E')
        || raw.contains('d')
        || raw.contains('D')
        || raw[1..].contains('+')
        || raw[1..].contains('-');
    if looks_float {
        let v = parse_nastran_f64(raw).map_err(|e| {
            DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some(&card.name),
                format!("field {field_name}: {e}"),
            )
        })?;
        return Ok((None, Some(v)));
    }
    match parse_nastran_i64(raw) {
        Ok(0) => Ok((None, None)),
        Ok(id) if id > 0 => Ok((Some(id as u32), None)),
        Ok(id) => Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some(&card.name),
            format!("field {field_name}: invalid negative table ID {id}"),
        )),
        Err(_) => {
            let v = parse_nastran_f64(raw).map_err(|e| {
                DeckError::parse_error(
                    card.file.as_deref(),
                    card.line,
                    Some(&card.name),
                    format!("field {field_name}: {e}"),
                )
            })?;
            Ok((None, Some(v)))
        }
    }
}

fn parse_dynamic_load_type(card: &RawBulkCard, idx: usize) -> Result<DynamicLoadType, DeckError> {
    let raw = card
        .fields
        .get(idx)
        .map(|s| s.trim().to_ascii_uppercase())
        .unwrap_or_default();
    match raw.as_str() {
        "" | "0" | "L" | "LO" | "LOA" | "LOAD" | "FORCE" => Ok(DynamicLoadType::Load),
        "1" | "D" | "DI" | "DIS" | "DISP" => Ok(DynamicLoadType::Disp),
        "2" | "V" | "VE" | "VEL" | "VELO" => Ok(DynamicLoadType::Velo),
        "3" | "A" | "AC" | "ACC" | "ACCE" => Ok(DynamicLoadType::Acce),
        other => Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some(&card.name),
            format!("unsupported {} TYPE `{other}`", card.name),
        )),
    }
}

fn parse_rload1(card: &RawBulkCard) -> Result<Rload1, DeckError> {
    let sid_raw = req_i64(card, 0, "SID")?;
    let sid = u32::try_from(sid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("RLOAD1"),
            format!("RLOAD1 SID {sid_raw} must be positive"),
        )
    })?;
    let excite_raw = req_i64(card, 1, "EXCITEID")?;
    let excite_id = u32::try_from(excite_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("RLOAD1"),
            format!("RLOAD1 EXCITEID {excite_raw} must be positive"),
        )
    })?;
    let delay = opt_f64(card, 2)?.unwrap_or(0.0);
    let dphase = opt_f64(card, 3)?.unwrap_or(0.0);
    let (tc_table_id, tc_const) = parse_table_id_or_const(card, 4, "TC")?;
    let (td_table_id, td_const) = parse_table_id_or_const(card, 5, "TD")?;
    let load_type = parse_dynamic_load_type(card, 6)?;
    Ok(Rload1 {
        sid,
        excite_id,
        delay,
        dphase,
        tc_table_id,
        td_table_id,
        tc_const,
        td_const,
        load_type,
    })
}

fn parse_rload2(card: &RawBulkCard) -> Result<Rload2, DeckError> {
    let sid_raw = req_i64(card, 0, "SID")?;
    let sid = u32::try_from(sid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("RLOAD2"),
            format!("RLOAD2 SID {sid_raw} must be positive"),
        )
    })?;
    let excite_raw = req_i64(card, 1, "EXCITEID")?;
    let excite_id = u32::try_from(excite_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("RLOAD2"),
            format!("RLOAD2 EXCITEID {excite_raw} must be positive"),
        )
    })?;
    let delay = opt_f64(card, 2)?.unwrap_or(0.0);
    let dphase = opt_f64(card, 3)?.unwrap_or(0.0);
    let (tb_table_id, tb_const) = parse_table_id_or_const(card, 4, "TB")?;
    let (tp_table_id, tp_const) = parse_table_id_or_const(card, 5, "TP")?;
    let load_type = parse_dynamic_load_type(card, 6)?;
    Ok(Rload2 {
        sid,
        excite_id,
        delay,
        dphase,
        tb_table_id,
        tp_table_id,
        tb_const,
        tp_const,
        load_type,
    })
}

fn parse_dload_combo(card: &RawBulkCard) -> Result<DloadCombo, DeckError> {
    let sid_raw = req_i64(card, 0, "SID")?;
    let sid = u32::try_from(sid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("DLOAD"),
            format!("DLOAD SID {sid_raw} must be positive"),
        )
    })?;
    let scale = opt_f64(card, 1)?.unwrap_or(1.0);
    let non_empty: Vec<&str> = card
        .fields
        .get(2..)
        .unwrap_or(&[])
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if non_empty.len() % 2 != 0 {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("DLOAD"),
            format!("DLOAD {sid} expects (Si, Li) pairs"),
        ));
    }
    let mut terms = Vec::with_capacity(non_empty.len() / 2);
    for pair in non_empty.chunks_exact(2) {
        let si = parse_nastran_f64(pair[0]).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some("DLOAD"), e)
        })?;
        let li_raw = parse_nastran_i64(pair[1]).map_err(|e| {
            DeckError::parse_error(card.file.as_deref(), card.line, Some("DLOAD"), e)
        })?;
        let li = u32::try_from(li_raw).map_err(|_| {
            DeckError::parse_error(
                card.file.as_deref(),
                card.line,
                Some("DLOAD"),
                format!("DLOAD {sid} load ID {li_raw} must be positive"),
            )
        })?;
        terms.push((si, li));
    }
    Ok(DloadCombo { sid, scale, terms })
}

fn parse_lseq(card: &RawBulkCard) -> Result<LseqEntry, DeckError> {
    let sid_raw = req_i64(card, 0, "SID")?;
    let sid = u32::try_from(sid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("LSEQ"),
            format!("LSEQ SID {sid_raw} must be positive"),
        )
    })?;
    let excite_raw = req_i64(card, 1, "DAREA")?;
    let excite_id = u32::try_from(excite_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("LSEQ"),
            format!("LSEQ DAREA {excite_raw} must be positive"),
        )
    })?;
    let load_set_id = match opt_i64(card, 2)? {
        Some(v) if v > 0 => Some(v as u32),
        _ => None,
    };
    let temp_load_set_id = match opt_i64(card, 3)? {
        Some(v) if v > 0 => Some(v as u32),
        _ => None,
    };
    Ok(LseqEntry {
        sid,
        excite_id,
        load_set_id,
        temp_load_set_id,
    })
}

fn parse_tstep(card: &RawBulkCard) -> Result<TstepSpec, DeckError> {
    let sid_raw = req_i64(card, 0, "SID")?;
    let sid = u32::try_from(sid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("TSTEP"),
            format!("TSTEP SID {sid_raw} must be positive"),
        )
    })?;
    let mut segments = Vec::new();
    // Line 1: fields[1]=N1, fields[2]=DT1, fields[3]=NO1
    // Continuation lines k >= 1 start at index 8*k: fields[8*k+1]=Nk, fields[8*k+2]=DTk, fields[8*k+3]=NOk
    // (also allow free-field continuations starting at 8*k when field 8*k is non-empty).
    let mut base = 0usize;
    while base < card.fields.len() {
        let (n_idx, dt_idx, no_idx) = if base == 0 {
            (1, 2, 3)
        } else {
            let f0 = card.fields.get(base).map(|s| s.trim()).unwrap_or("");
            if f0.is_empty() {
                (base + 1, base + 2, base + 3)
            } else {
                (base, base + 1, base + 2)
            }
        };
        let n_opt = opt_i64(card, n_idx)?;
        let dt_opt = opt_f64(card, dt_idx)?;
        let no_opt = opt_i64(card, no_idx)?;
        if let (Some(n_raw), Some(dt)) = (n_opt, dt_opt) {
            if n_raw <= 0 || !dt.is_finite() || dt <= 0.0 {
                return Err(DeckError::parse_error(
                    card.file.as_deref(),
                    card.line,
                    Some("TSTEP"),
                    format!("TSTEP {sid} invalid segment (N={n_raw}, DT={dt})"),
                ));
            }
            let no_skip = match no_opt {
                Some(v) if v > 0 => v as usize,
                Some(v) => {
                    return Err(DeckError::parse_error(
                        card.file.as_deref(),
                        card.line,
                        Some("TSTEP"),
                        format!("TSTEP {sid} NO must be >= 1, got {v}"),
                    ));
                }
                None => 1,
            };
            segments.push((n_raw as usize, dt, no_skip));
        }
        base += 8;
    }
    if segments.is_empty() {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("TSTEP"),
            format!("TSTEP {sid} requires at least one (N, DT) segment"),
        ));
    }
    Ok(TstepSpec { sid, segments })
}

fn parse_tload1(card: &RawBulkCard) -> Result<Tload1, DeckError> {
    let sid_raw = req_i64(card, 0, "SID")?;
    let sid = u32::try_from(sid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("TLOAD1"),
            format!("TLOAD1 SID {sid_raw} must be positive"),
        )
    })?;
    let excite_raw = req_i64(card, 1, "EXCITEID")?;
    let excite_id = u32::try_from(excite_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("TLOAD1"),
            format!("TLOAD1 EXCITEID {excite_raw} must be positive"),
        )
    })?;
    let delay = opt_f64(card, 2)?.unwrap_or(0.0);
    let load_type = parse_dynamic_load_type(card, 3)?;
    let tid_raw = req_i64(card, 4, "TID")?;
    let tid = u32::try_from(tid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("TLOAD1"),
            format!("TLOAD1 TID {tid_raw} must be positive"),
        )
    })?;
    Ok(Tload1 {
        sid,
        excite_id,
        delay,
        load_type,
        tid,
    })
}

fn parse_tload2(card: &RawBulkCard) -> Result<Tload2, DeckError> {
    let sid_raw = req_i64(card, 0, "SID")?;
    let sid = u32::try_from(sid_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("TLOAD2"),
            format!("TLOAD2 SID {sid_raw} must be positive"),
        )
    })?;
    let excite_raw = req_i64(card, 1, "EXCITEID")?;
    let excite_id = u32::try_from(excite_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("TLOAD2"),
            format!("TLOAD2 EXCITEID {excite_raw} must be positive"),
        )
    })?;
    let delay = opt_f64(card, 2)?.unwrap_or(0.0);
    let load_type = parse_dynamic_load_type(card, 3)?;
    let t1 = opt_f64(card, 4)?.unwrap_or(0.0);
    let t2 = opt_f64(card, 5)?.unwrap_or(0.0);
    let freq = opt_f64(card, 6)?.unwrap_or(0.0);
    let phase = opt_f64(card, 7)?.unwrap_or(0.0);
    let c = opt_f64(card, 8)?.unwrap_or(0.0);
    let b = opt_f64(card, 9)?.unwrap_or(0.0);
    Ok(Tload2 {
        sid,
        excite_id,
        delay,
        load_type,
        t1,
        t2,
        freq,
        phase,
        c,
        b,
    })
}

fn parse_nlparm(card: &RawBulkCard) -> Result<NlparmSpec, DeckError> {
    let id_raw = req_i64(card, 0, "ID")?;
    let id = u32::try_from(id_raw).map_err(|_| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("NLPARM"),
            format!("NLPARM ID {id_raw} must be positive"),
        )
    })?;
    let ninc = opt_i64(card, 1)?
        .map(|v| v.max(1) as usize)
        .unwrap_or(10);
    let max_iter = opt_i64(card, 5)?
        .map(|v| v.max(1) as usize)
        .unwrap_or(25);
    let eps_u = opt_f64(card, 8)?.filter(|v| *v > 0.0).unwrap_or(1e-3);
    let eps_p = opt_f64(card, 9)?.filter(|v| *v > 0.0).unwrap_or(1e-3);
    let eps_w = opt_f64(card, 10)?.filter(|v| *v > 0.0).unwrap_or(1e-7);
    Ok(NlparmSpec {
        id,
        ninc,
        max_iter,
        eps_u,
        eps_p,
        eps_w,
    })
}

fn parse_mats1(card: &RawBulkCard) -> Result<Result<RawMats1, String>, DeckError> {
    let mid = req_i64(card, 0, "MID")?;
    let tid = opt_i64(card, 1)?.unwrap_or(0);
    if tid > 0 {
        return Ok(Err(format!(
            "MATS1 {mid} tabular TABLES1 stress-strain curve (TID={tid}) is unsupported (Fail-Closed)"
        )));
    }
    let ty = card
        .fields
        .get(2)
        .map(|s| s.trim().to_ascii_uppercase())
        .unwrap_or_default();
    if ty != "PLASTIC" {
        return Ok(Err(format!(
            "MATS1 {mid} TYPE=`{ty}` is unsupported (only TYPE=PLASTIC von Mises is supported, Fail-Closed)"
        )));
    }
    let h = opt_f64(card, 3)?.unwrap_or(0.0);
    if !h.is_finite() || h < 0.0 {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("MATS1"),
            format!("MATS1 {mid} hardening slope H must be >= 0, got {h}"),
        ));
    }
    let yf = opt_i64(card, 4)?.unwrap_or(1);
    if yf != 1 {
        return Ok(Err(format!(
            "MATS1 {mid} yield function YF={yf} is unsupported (only YF=1 von Mises is supported, Fail-Closed)"
        )));
    }
    let hr = opt_i64(card, 5)?.unwrap_or(1);
    if hr != 1 {
        return Ok(Err(format!(
            "MATS1 {mid} hardening rule HR={hr} is unsupported (only HR=1 isotropic hardening is supported, Fail-Closed)"
        )));
    }
    let limit1 = opt_f64(card, 6)?.ok_or_else(|| {
        DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("MATS1"),
            format!("MATS1 {mid} requires initial yield stress LIMIT1 > 0"),
        )
    })?;
    if !limit1.is_finite() || limit1 <= 0.0 {
        return Err(DeckError::parse_error(
            card.file.as_deref(),
            card.line,
            Some("MATS1"),
            format!("MATS1 {mid} LIMIT1 must be > 0, got {limit1}"),
        ));
    }
    Ok(Ok(RawMats1 {
        mid,
        h,
        limit1,
        file: card.file.clone(),
        line: card.line,
    }))
}
