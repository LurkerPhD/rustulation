//! Abaqus `.inp` importer mapping keywords into canonical `CaseIR` with
//! strict `*STEP` -> `SequentialStep` (`Inherit | Replace | Clear` for `OP=MOD`/`OP=NEW`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use fem_ir::{
    AnalysisSequence, BodyForce, CaseIR, CellType, ConstraintId, ConstraintRowKind, ConstraintSet,
    ConstraintTerm, ContactFormulation, ContactPairSpec, ContactSurfaceSpec,
    CouplingConstraintSpec, CouplingKind, CouplingWeightMethod, DofKind, EigenMethodSpec,
    EigenNormSpec, ElemId, ElementBlock, ExternalIdMap, FrameId, FrameKind, GroupId,
    IndependentLoadCase, Line2ElementAux, LinearConstraintRow, LoadSet, LocalFrame, MaterialId,
    MaterialSpec, MeshIR, ModelChangeKind, ModelChangeSpec, MortarContactPairSpec, NodalLoad,
    NodeId, PhysicalGroup, PreTensionSectionSpec, PropertyId, PropertySpec, SectionSpec,
    SequentialStep, Solid3DFormulation, SolutionType, StepInheritance, SurfaceTraction, TableD1,
    TableInterpMode, ThermalLoadSet, TieConstraintSpec, TieMasterSurface, Tload1, TstepSpec,
    DareaLoad, DynamicLoadType,
};

use crate::abaqus::parser::{parse_abaqus_blocks, split_csv_fields, AbaqusBlock, AbaqusDataLine};
use crate::error::DeckError;
use crate::nastran::rbe3::{expand_rbe3_to_mpc_rows, Rbe3Entry};
use crate::protocol::{DeckFormat, DeckImporter, ImportOptions};
use crate::quality::inspect_mesh_quality;
use crate::report::{ImportReport, ReportItem};
use crate::topology::{abaqus_to_vtk_perm, apply_permutation};

const ELASTIC_PLUGIN_ID: &str = "mat.elastic";
const J2_PLASTIC_PLUGIN_ID: &str = "material.j2_plastic";
const NEO_HOOKEAN_PLUGIN_ID: &str = "material.neo_hookean";

/// Abaqus `.inp` bidirectional importer (Tier 1).
#[derive(Debug, Default, Clone, Copy)]
pub struct AbaqusImporter;

impl DeckImporter for AbaqusImporter {
    fn format(&self) -> DeckFormat {
        DeckFormat::AbaqusInp
    }

    fn import_str(
        &self,
        input: &str,
        options: &ImportOptions,
    ) -> Result<(CaseIR, ImportReport), DeckError> {
        let blocks = parse_abaqus_blocks(input, None, options)?;
        build_abaqus_case_ir(blocks, None, options)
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
        let blocks = parse_abaqus_blocks(&content, Some(&path_str), &opts)?;
        build_abaqus_case_ir(blocks, Some(path_str), &opts)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Abaqus2DMode {
    PlaneStress,
    PlaneStrain,
    Shell,
    Solid3D,
    Beam1D,
    Rod1D,
}

#[derive(Debug, Clone)]
struct RawBeamSection {
    elset: String,
    material: String,
    area: f64,
    iy: f64,
    iz: f64,
    j: f64,
    n1: [f64; 3],
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawMpc {
    mpc_type: String,
    targets: Vec<String>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawTempSpec {
    target: String,
    temp: f64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum StepProcedure {
    Static,
    Frequency {
        nd: Option<usize>,
        v1_hz: Option<f64>,
        v2_hz: Option<f64>,
    },
    Buckle {
        nd: Option<usize>,
    },
    Dynamic {
        dt: f64,
        total_time: f64,
    },
}

#[derive(Debug, Clone)]
struct RawAbaqusElement {
    eid: i64,
    cell_type: CellType,
    mode: Abaqus2DMode,
    solid3d_formulation: Solid3DFormulation,
    nodes_ext: Vec<i64>,
    elset: Option<String>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawSolidSection {
    elset: String,
    material: String,
    thickness: f64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawTransform {
    nset: String,
    kind: FrameKind,
    a: [f64; 3],
    b: [f64; 3],
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawEquation {
    terms: Vec<(String, DofKind, f64)>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawBoundarySpec {
    target: String,
    dofs: Vec<DofKind>,
    value: f64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawCloadSpec {
    target: String,
    dof: DofKind,
    value: f64,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
enum RawDloadKind {
    Pressure {
        target: String,
        face_idx: usize,
        magnitude: f64,
    },
    SurfacePressure {
        surface: String,
        magnitude: f64,
    },
    Gravity {
        target: String,
        magnitude: f64,
        dir: [f64; 3],
    },
}

#[derive(Debug, Clone)]
struct RawDloadSpec {
    kind: RawDloadKind,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpMode {
    Mod,
    New,
}

#[derive(Debug, Clone)]
struct RawSurfaceInteraction {
    name: String,
    normal_penalty: Option<f64>,
    formulation: ContactFormulation,
    friction_coeff: f64,
    tangential_penalty: Option<f64>,
}

#[derive(Debug, Clone)]
struct RawContactPair {
    surface_to_surface: bool,
    slave_surface: String,
    master_surface: String,
    interaction: String,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawTieSpec {
    name: String,
    slave_surface: String,
    master_surface: String,
    position_tolerance: Option<f64>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawPreTensionSection {
    name: String,
    surface: Option<String>,
    element: Option<String>,
    ref_node_target: String,
    normal: Option<[f64; 3]>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawModelChange {
    step_id: u32,
    kind: ModelChangeKind,
    stress_free: bool,
    targets: Vec<String>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawCoupling {
    name: String,
    ref_node_target: String,
    surface: String,
    kind: Option<CouplingKind>,
    weight_method: CouplingWeightMethod,
    dof_ranges: Vec<(u8, u8)>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawDcoup3dElement {
    eid: i64,
    ref_node_ext: i64,
    elset: Option<String>,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawDistributingCoupling {
    elset: String,
    entries: Vec<(String, f64)>, // (node_id_or_nset, weight)
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawInitialStressSpec {
    target: String, // ELSET name or external element ID
    stress: fem_ir::Stress,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawStep {
    name: String,
    procedure: StepProcedure,
    boundary_ops: Vec<(OpMode, Vec<RawBoundarySpec>)>,
    cload_ops: Vec<(OpMode, Vec<RawCloadSpec>)>,
    dload_ops: Vec<(OpMode, Vec<RawDloadSpec>)>,
    temp_ops: Vec<(OpMode, Vec<RawTempSpec>)>,
}

fn build_abaqus_case_ir(
    blocks: Vec<AbaqusBlock>,
    source_path: Option<String>,
    options: &ImportOptions,
) -> Result<(CaseIR, ImportReport), DeckError> {
    let mut report = ImportReport::new(DeckFormat::AbaqusInp, source_path);
    let mut metadata: BTreeMap<String, String> = BTreeMap::new();
    let mut model_name = String::from("abaqus_model");

    // Model-level raw tables.
    let mut raw_nodes: BTreeMap<i64, [f64; 3]> = BTreeMap::new();
    let mut raw_elems: Vec<RawAbaqusElement> = Vec::new();
    let mut raw_nsets: BTreeMap<String, Vec<String>> = BTreeMap::new(); // canonical upper -> entries (ids or set names)
    let mut raw_nset_display: BTreeMap<String, String> = BTreeMap::new();
    let mut raw_elsets: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut raw_elset_display: BTreeMap<String, String> = BTreeMap::new();
    let mut raw_surfaces: BTreeMap<String, Vec<(String, usize)>> = BTreeMap::new();
    let mut raw_node_surfaces: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut raw_surface_display: BTreeMap<String, String> = BTreeMap::new();
    let mut raw_interactions: BTreeMap<String, RawSurfaceInteraction> = BTreeMap::new();
    let mut raw_contact_pairs: Vec<RawContactPair> = Vec::new();
    let mut raw_ties: Vec<RawTieSpec> = Vec::new();
    let mut raw_pretensions: Vec<RawPreTensionSection> = Vec::new();
    let mut raw_model_changes: Vec<RawModelChange> = Vec::new();
    let mut raw_couplings: Vec<RawCoupling> = Vec::new();
    let mut raw_dcoup3d_elems: Vec<RawDcoup3dElement> = Vec::new();
    let mut raw_dist_couplings: Vec<RawDistributingCoupling> = Vec::new();
    let mut raw_init_stresses: Vec<RawInitialStressSpec> = Vec::new();
    let mut current_coupling_idx: Option<usize> = None;
    let mut raw_materials: BTreeMap<String, (String, String, BTreeMap<String, f64>)> = BTreeMap::new();
    let mut raw_sections: Vec<RawSolidSection> = Vec::new();
    let mut raw_beam_sections: Vec<RawBeamSection> = Vec::new();
    let mut raw_transforms: Vec<RawTransform> = Vec::new();
    let mut raw_equations: Vec<RawEquation> = Vec::new();
    let mut raw_mpcs: Vec<RawMpc> = Vec::new();
    let mut base_boundaries: Vec<RawBoundarySpec> = Vec::new();
    let mut init_temps: Vec<RawTempSpec> = Vec::new();
    let mut raw_steps: Vec<RawStep> = Vec::new();
    let mut has_plastic_material = false;
    let mut has_hyperelastic_material = false;
    let mut has_nlgeom = false;
    let mut nlgeom_sources: Vec<(Option<String>, usize)> = Vec::new();

    let mut current_material: Option<String> = None;
    let mut current_interaction: Option<String> = None;
    let mut in_step = false;

    for block in &blocks {
        match block.keyword.as_str() {
            "*HEADING" => {
                if let Some(first) = block.data_lines.first() {
                    if !first.text.is_empty() {
                        model_name = first.text.clone();
                        metadata.insert("abaqus.heading".to_string(), first.text.clone());
                    }
                }
                report.record(
                    ReportItem::ignored_non_physical("*HEADING", "Model heading preserved in metadata")
                        .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*NODE" => {
                let nset_opt = block.param("NSET").map(str::to_string);
                let mut nset_ids = Vec::new();
                for dl in &block.data_lines {
                    let fields = split_csv_fields(&dl.text);
                    if fields.len() < 3 {
                        return Err(DeckError::parse_error(
                            dl.file.as_deref(),
                            dl.line,
                            Some("*NODE"),
                            format!("expected `id, x, y[, z]`, got `{}`", dl.text),
                        ));
                    }
                    let id = parse_i64(fields[0], dl, "*NODE")?;
                    let x = parse_f64(fields[1], dl, "*NODE")?;
                    let y = parse_f64(fields[2], dl, "*NODE")?;
                    let z = if fields.len() >= 4 && !fields[3].is_empty() {
                        parse_f64(fields[3], dl, "*NODE")?
                    } else {
                        0.0
                    };
                    raw_nodes.insert(id, [x, y, z]);
                    nset_ids.push(id.to_string());
                }
                if let Some(nset_name) = nset_opt {
                    let key = nset_name.to_ascii_uppercase();
                    raw_nset_display.entry(key.clone()).or_insert(nset_name);
                    raw_nsets.entry(key).or_default().extend(nset_ids);
                }
                report.record(
                    ReportItem::exact(
                        "*NODE",
                        Some(format!("{} node(s)", block.data_lines.len())),
                        "Node coordinates",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*ELEMENT" => {
                let type_str = block
                    .param("TYPE")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*ELEMENT"),
                            "*ELEMENT missing required TYPE=<elem_type>",
                        )
                    })?
                    .to_ascii_uppercase();
                if type_str == "DCOUP3D" {
                    let elset_opt = block.param("ELSET").map(str::to_string);
                    let mut count = 0usize;
                    for dl in &block.data_lines {
                        let fields = split_csv_fields(&dl.text);
                        if fields.len() >= 2 && !fields[0].is_empty() && !fields[1].is_empty() {
                            let eid = parse_i64(fields[0], dl, "*ELEMENT(DCOUP3D)")?;
                            let ref_node_ext = parse_i64(fields[1], dl, "*ELEMENT(DCOUP3D)")?;
                            raw_dcoup3d_elems.push(RawDcoup3dElement {
                                eid,
                                ref_node_ext,
                                elset: elset_opt.clone(),
                                file: dl.file.clone(),
                                line: dl.line,
                            });
                            count += 1;
                        }
                    }
                    report.record(
                        ReportItem::exact(
                            "*ELEMENT(DCOUP3D)",
                            Some(format!("{count}x DCOUP3D")),
                            "3D distributing coupling reference node element (DCOUP3D -> RBE3)",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let (cell_type, mode, solid3d_formulation, is_exact) =
                    match map_abaqus_element_type(&type_str) {
                        Some(v) => v,
                        None => {
                            report.record(
                                ReportItem::unsupported_physics(
                                    format!("*ELEMENT,TYPE={type_str}"),
                                    format!(
                                        "Unsupported Abaqus element type `{type_str}` (Fail-Closed)"
                                    ),
                                )
                                .with_source(block.file.clone(), Some(block.line)),
                            );
                            continue;
                        }
                    };
                let elset_opt = block.param("ELSET").map(str::to_string);
                let n_expected = 1 + cell_type.num_nodes();

                // Accumulate wrapped comma-separated integer tokens per element.
                let mut acc: Vec<i64> = Vec::new();
                let mut acc_start_line = block.line;
                let mut count = 0usize;
                for dl in &block.data_lines {
                    if acc.is_empty() {
                        acc_start_line = dl.line;
                    }
                    for tok in split_csv_fields(&dl.text) {
                        if tok.is_empty() {
                            continue;
                        }
                        acc.push(parse_i64(tok, dl, "*ELEMENT")?);
                    }
                    if acc.len() >= n_expected {
                        if acc.len() != n_expected {
                            return Err(DeckError::parse_error(
                                dl.file.as_deref(),
                                acc_start_line,
                                Some("*ELEMENT"),
                                format!(
                                    "Element type {type_str} expects {} nodes, got {}",
                                    cell_type.num_nodes(),
                                    acc.len() - 1
                                ),
                            ));
                        }
                        let eid = acc[0];
                        let nodes_ext = acc[1..].to_vec();
                        if let Some(ref es) = elset_opt {
                            let key = es.to_ascii_uppercase();
                            raw_elset_display.entry(key.clone()).or_insert_with(|| es.clone());
                            raw_elsets.entry(key).or_default().push(eid.to_string());
                        }
                        raw_elems.push(RawAbaqusElement {
                            eid,
                            cell_type,
                            mode,
                            solid3d_formulation,
                            nodes_ext,
                            elset: elset_opt.clone(),
                            file: dl.file.clone(),
                            line: acc_start_line,
                        });
                        acc.clear();
                        count += 1;
                    }
                }
                if !acc.is_empty() {
                    return Err(DeckError::parse_error(
                        block.file.as_deref(),
                        acc_start_line,
                        Some("*ELEMENT"),
                        format!("incomplete element connectivity for TYPE={type_str}"),
                    ));
                }
                let item = if is_exact {
                    ReportItem::exact(
                        format!("*ELEMENT({type_str})"),
                        Some(format!("{count}x {:?}", cell_type)),
                        format!("Abaqus {type_str} mapped to {:?}", cell_type),
                    )
                } else {
                    ReportItem::approximate(
                        format!("*ELEMENT({type_str})"),
                        Some(format!("{count}x {:?}", cell_type)),
                        format!("Reduced/variant Abaqus {type_str} mapped to canonical {:?}", cell_type),
                        "Variant integration/hourglass control normalized to canonical solid element topology",
                        "Integration order / hourglass stabilization may differ from Abaqus variant",
                    )
                };
                report.record(item.with_source(block.file.clone(), Some(block.line)));
            }
            "*TIE" => {
                let tie_name = block
                    .param("NAME")
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("TIE_{}", raw_ties.len() + 1));
                let pos_tol = if let Some(tol_str) = block.param("POSITION TOLERANCE") {
                    let norm = tol_str.trim().replace(['D', 'd'], "e");
                    let v = norm.parse::<f64>().map_err(|_| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*TIE"),
                            format!("invalid POSITION TOLERANCE=`{tol_str}`"),
                        )
                    })?;
                    Some(v)
                } else {
                    None
                };
                let mut added = 0usize;
                for dl in &block.data_lines {
                    let fields = split_csv_fields(&dl.text);
                    if fields.len() >= 2 && !fields[0].is_empty() && !fields[1].is_empty() {
                        raw_ties.push(RawTieSpec {
                            name: if added == 0 {
                                tie_name.clone()
                            } else {
                                format!("{tie_name}_{}", added + 1)
                            },
                            slave_surface: fields[0].to_string(),
                            master_surface: fields[1].to_string(),
                            position_tolerance: pos_tol,
                            file: dl.file.clone(),
                            line: dl.line,
                        });
                        added += 1;
                    }
                }
                report.record(
                    ReportItem::exact(
                        "*TIE",
                        Some(format!("{tie_name} ({added} pair(s))")),
                        "Surface-to-surface kinematic *TIE constraint",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*PRE-TENSION SECTION" => {
                let ref_node_target = block
                    .param("NODE")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*PRE-TENSION SECTION"),
                            "*PRE-TENSION SECTION missing NODE=<ref_node>",
                        )
                    })?
                    .to_string();
                let surface = block.param("SURFACE").map(str::to_string);
                let element = block.param("ELEMENT").map(str::to_string);
                let name = block
                    .param("NAME")
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("PRETENSION_{}", raw_pretensions.len() + 1));
                let mut normal = None;
                if let Some(dl) = block.data_lines.first() {
                    let fields = split_csv_fields(&dl.text);
                    if fields.len() >= 2 {
                        let nx = parse_f64(fields[0], dl, "*PRE-TENSION SECTION")?;
                        let ny = parse_f64(fields[1], dl, "*PRE-TENSION SECTION")?;
                        let nz = fields
                            .get(2)
                            .filter(|s| !s.is_empty())
                            .map(|s| parse_f64(s, dl, "*PRE-TENSION SECTION"))
                            .transpose()?
                            .unwrap_or(0.0);
                        normal = Some([nx, ny, nz]);
                    }
                }
                raw_pretensions.push(RawPreTensionSection {
                    name: name.clone(),
                    surface,
                    element,
                    ref_node_target,
                    normal,
                    file: block.file.clone(),
                    line: block.line,
                });
                report.record(
                    ReportItem::exact(
                        "*PRE-TENSION SECTION",
                        Some(name),
                        "Bolt pre-tension section constraint",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*MODEL CHANGE" => {
                let is_remove = block.has_flag("REMOVE");
                let is_add = block.has_flag("ADD") || block.param("ADD").is_some();
                if !is_remove && !is_add {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*MODEL CHANGE",
                            "*MODEL CHANGE requires REMOVE or ADD parameter",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let kind = if is_remove {
                    ModelChangeKind::Remove
                } else {
                    ModelChangeKind::Add
                };
                let stress_free = match block.param("ADD").map(|s| s.trim().to_ascii_uppercase()) {
                    Some(ref s) if s == "WITH STRAIN" => false,
                    _ => true,
                };
                let step_id = if in_step {
                    raw_steps.len().max(1) as u32
                } else {
                    1
                };
                let mut targets = Vec::new();
                for dl in &block.data_lines {
                    for tok in split_csv_fields(&dl.text) {
                        if !tok.is_empty() {
                            targets.push(tok.to_string());
                        }
                    }
                }
                raw_model_changes.push(RawModelChange {
                    step_id,
                    kind,
                    stress_free,
                    targets,
                    file: block.file.clone(),
                    line: block.line,
                });
                report.record(
                    ReportItem::exact(
                        "*MODEL CHANGE",
                        Some(format!(
                            "STEP {step_id} {}",
                            if is_remove { "REMOVE" } else { "ADD" }
                        )),
                        "Staged element birth/death *MODEL CHANGE",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*COUPLING" => {
                let name = block
                    .param("CONSTRAINT NAME")
                    .or_else(|| block.param("NAME"))
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("COUPLING_{}", raw_couplings.len() + 1));
                let ref_node_target = block
                    .param("REF NODE")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*COUPLING"),
                            "*COUPLING missing REF NODE=<node_or_nset>",
                        )
                    })?
                    .to_string();
                let surface = block
                    .param("SURFACE")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*COUPLING"),
                            "*COUPLING missing SURFACE=<name>",
                        )
                    })?
                    .to_string();
                let idx = raw_couplings.len();
                raw_couplings.push(RawCoupling {
                    name: name.clone(),
                    ref_node_target,
                    surface,
                    kind: None,
                    weight_method: CouplingWeightMethod::Uniform,
                    dof_ranges: Vec::new(),
                    file: block.file.clone(),
                    line: block.line,
                });
                current_coupling_idx = Some(idx);
                report.record(
                    ReportItem::exact(
                        "*COUPLING",
                        Some(name),
                        "Surface-to-reference-node *COUPLING constraint",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*KINEMATIC" => {
                let Some(idx) = current_coupling_idx else {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*KINEMATIC",
                            "*KINEMATIC without preceding *COUPLING",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                };
                let c = &mut raw_couplings[idx];
                c.kind = Some(CouplingKind::Kinematic);
                for dl in &block.data_lines {
                    let fields = split_csv_fields(&dl.text);
                    if let Some(f0) = fields.first().filter(|s| !s.is_empty()) {
                        let d1 = parse_i64(f0, dl, "*KINEMATIC")?.clamp(1, 6) as u8;
                        let d2 = fields
                            .get(1)
                            .filter(|s| !s.is_empty())
                            .map(|s| parse_i64(s, dl, "*KINEMATIC"))
                            .transpose()?
                            .map(|v| v.clamp(1, 6) as u8)
                            .unwrap_or(d1);
                        c.dof_ranges.push((d1, d2));
                    }
                }
                report.record(
                    ReportItem::exact(
                        "*KINEMATIC",
                        Some(c.name.clone()),
                        "Rigid kinematic coupling (RBE2)",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*DISTRIBUTING" => {
                let Some(idx) = current_coupling_idx else {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*DISTRIBUTING",
                            "*DISTRIBUTING without preceding *COUPLING",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                };
                let c = &mut raw_couplings[idx];
                c.kind = Some(CouplingKind::Distributing);
                c.weight_method = match block
                    .param("WEIGHTING METHOD")
                    .map(|s| s.trim().to_ascii_uppercase())
                    .as_deref()
                {
                    Some("LINEAR") => CouplingWeightMethod::Linear,
                    Some("QUADRATIC") => CouplingWeightMethod::Quadratic,
                    Some("CUBIC") => CouplingWeightMethod::Cubic,
                    _ => CouplingWeightMethod::Uniform,
                };
                for dl in &block.data_lines {
                    let fields = split_csv_fields(&dl.text);
                    if let Some(f0) = fields.first().filter(|s| !s.is_empty()) {
                        let d1 = parse_i64(f0, dl, "*DISTRIBUTING")?.clamp(1, 6) as u8;
                        let d2 = fields
                            .get(1)
                            .filter(|s| !s.is_empty())
                            .map(|s| parse_i64(s, dl, "*DISTRIBUTING"))
                            .transpose()?
                            .map(|v| v.clamp(1, 6) as u8)
                            .unwrap_or(d1);
                        c.dof_ranges.push((d1, d2));
                    }
                }
                report.record(
                    ReportItem::exact(
                        "*DISTRIBUTING",
                        Some(c.name.clone()),
                        "Weighted distributing coupling (RBE3)",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*DISTRIBUTING COUPLING" => {
                let elset = block
                    .param("ELSET")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*DISTRIBUTING COUPLING"),
                            "*DISTRIBUTING COUPLING missing ELSET=<dcoup3d_elset>",
                        )
                    })?
                    .to_string();
                let mut entries: Vec<(String, f64)> = Vec::new();
                for dl in &block.data_lines {
                    let fields = split_csv_fields(&dl.text);
                    if let Some(target) = fields.first().filter(|s| !s.is_empty()) {
                        let w = fields
                            .get(1)
                            .filter(|s| !s.is_empty())
                            .map(|s| parse_f64(s, dl, "*DISTRIBUTING COUPLING"))
                            .transpose()?
                            .unwrap_or(1.0);
                        entries.push((target.to_string(), w));
                    }
                }
                raw_dist_couplings.push(RawDistributingCoupling {
                    elset: elset.clone(),
                    entries,
                    file: block.file.clone(),
                    line: block.line,
                });
                report.record(
                    ReportItem::exact(
                        "*DISTRIBUTING COUPLING",
                        Some(elset),
                        "DCOUP3D weighted distributing coupling (RBE3)",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*SHELL SECTION" => {
                let elset = block
                    .param("ELSET")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*SHELL SECTION"),
                            "*SHELL SECTION missing ELSET=<name>",
                        )
                    })?
                    .to_string();
                let material = block
                    .param("MATERIAL")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*SHELL SECTION"),
                            "*SHELL SECTION missing MATERIAL=<name>",
                        )
                    })?
                    .to_string();
                let mut thickness = 1.0_f64;
                if let Some(dl) = block.data_lines.first() {
                    let fields = split_csv_fields(&dl.text);
                    if let Some(f0) = fields.first() {
                        if !f0.is_empty() {
                            thickness = parse_f64(f0, dl, "*SHELL SECTION")?;
                        }
                    }
                }
                raw_sections.push(RawSolidSection {
                    elset: elset.clone(),
                    material,
                    thickness,
                    file: block.file.clone(),
                    line: block.line,
                });
                report.record(
                    ReportItem::exact(
                        "*SHELL SECTION",
                        Some(elset),
                        format!("Shell section assignment (thickness={thickness})"),
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*NSET" => {
                let name = block
                    .param("NSET")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*NSET"),
                            "*NSET missing NSET=<name>",
                        )
                    })?
                    .to_string();
                let key = name.to_ascii_uppercase();
                raw_nset_display.entry(key.clone()).or_insert(name.clone());
                let entries = parse_set_entries(block, "*NSET")?;
                raw_nsets.entry(key).or_default().extend(entries);
                report.record(
                    ReportItem::exact("*NSET", Some(name), "Node set")
                        .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*ELSET" => {
                let name = block
                    .param("ELSET")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*ELSET"),
                            "*ELSET missing ELSET=<name>",
                        )
                    })?
                    .to_string();
                let key = name.to_ascii_uppercase();
                raw_elset_display.entry(key.clone()).or_insert(name.clone());
                let entries = parse_set_entries(block, "*ELSET")?;
                raw_elsets.entry(key).or_default().extend(entries);
                report.record(
                    ReportItem::exact("*ELSET", Some(name), "Element set")
                        .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*SURFACE" => {
                let name = block
                    .param("NAME")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*SURFACE"),
                            "*SURFACE missing NAME=<name>",
                        )
                    })?
                    .to_string();
                let key = name.to_ascii_uppercase();
                raw_surface_display.entry(key.clone()).or_insert(name.clone());
                let surf_type = block
                    .param("TYPE")
                    .unwrap_or("ELEMENT")
                    .to_ascii_uppercase();
                if surf_type == "ELEMENT" {
                    let mut pairs = Vec::new();
                    let mut unsupported_surf_label: Option<String> = None;
                    for dl in &block.data_lines {
                        let fields = split_csv_fields(&dl.text);
                        if fields.len() >= 2 {
                            let target = fields[0].to_string();
                            match parse_abaqus_face_label_opt(fields[1], dl, "*SURFACE")? {
                                Some(face_idx) => pairs.push((target, face_idx)),
                                None => {
                                    unsupported_surf_label = Some(fields[1].to_string());
                                }
                            }
                        }
                    }
                    if let Some(lbl) = unsupported_surf_label {
                        report.record(
                            ReportItem::unsupported_physics(
                                format!("*SURFACE({lbl})"),
                                format!("Unsupported *SURFACE face label `{lbl}` (Fail-Closed)"),
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    } else {
                        raw_surfaces.entry(key).or_default().extend(pairs);
                        report.record(
                            ReportItem::exact("*SURFACE", Some(name), "Element face surface")
                                .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                } else if surf_type == "NODE" {
                    let mut entries = Vec::new();
                    for dl in &block.data_lines {
                        let fields = split_csv_fields(&dl.text);
                        if let Some(first) = fields.first() {
                            if !first.is_empty() {
                                entries.push((*first).to_string());
                            }
                        }
                    }
                    raw_node_surfaces.entry(key).or_default().extend(entries);
                    report.record(
                        ReportItem::exact("*SURFACE", Some(name), "Node-based surface")
                            .with_source(block.file.clone(), Some(block.line)),
                    );
                } else {
                    report.record(
                        ReportItem::equivalent(
                            "*SURFACE",
                            Some(name),
                            format!("Surface TYPE={surf_type} recorded in metadata"),
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                }
            }
            "*SURFACE INTERACTION" => {
                let name = block
                    .param("NAME")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*SURFACE INTERACTION"),
                            "*SURFACE INTERACTION missing NAME=<name>",
                        )
                    })?
                    .to_string();
                let key = name.to_ascii_uppercase();
                raw_interactions
                    .entry(key.clone())
                    .or_insert_with(|| RawSurfaceInteraction {
                        name: name.clone(),
                        normal_penalty: None,
                        formulation: ContactFormulation::Penalty,
                        friction_coeff: 0.0,
                        tangential_penalty: None,
                    });
                current_interaction = Some(key);
                report.record(
                    ReportItem::exact(
                        "*SURFACE INTERACTION",
                        Some(name),
                        "Contact surface interaction definition",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*SURFACE BEHAVIOR" => {
                let Some(int_key) = current_interaction.clone() else {
                    return Err(DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*SURFACE BEHAVIOR"),
                        "*SURFACE BEHAVIOR appeared without preceding *SURFACE INTERACTION",
                    ));
                };
                if block.has_flag("NO SEPARATION") || block.has_flag("TIED") {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*SURFACE BEHAVIOR",
                            "*SURFACE BEHAVIOR with NO SEPARATION/TIED is unsupported (Fail-Closed)",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let po_law = block
                    .param("PRESSURE-OVERCLOSURE")
                    .map(|s| s.to_ascii_uppercase());
                match po_law.as_deref() {
                    Some("LINEAR") => {
                        let dl = block.data_lines.first().ok_or_else(|| {
                            DeckError::parse_error(
                                block.file.as_deref(),
                                block.line,
                                Some("*SURFACE BEHAVIOR"),
                                "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR requires stiffness K",
                            )
                        })?;
                        let fields = split_csv_fields(&dl.text);
                        let k = parse_f64(fields.first().copied().unwrap_or(""), dl, "*SURFACE BEHAVIOR")?;
                        if !k.is_finite() || k <= 0.0 {
                            report.record(
                                ReportItem::unsupported_physics(
                                    "*SURFACE BEHAVIOR(LINEAR)",
                                    format!("Invalid linear penalty stiffness K={k} (must be > 0, Fail-Closed)"),
                                )
                                .with_source(block.file.clone(), Some(block.line)),
                            );
                        } else {
                            let inter = raw_interactions.get_mut(&int_key).unwrap();
                            inter.normal_penalty = Some(k);
                            inter.formulation = ContactFormulation::Penalty;
                            report.record(
                                ReportItem::exact(
                                    "*SURFACE BEHAVIOR",
                                    Some(format!("Penalty(K={k:.3e})")),
                                    "Linear penalty pressure-overclosure contact law",
                                )
                                .with_source(block.file.clone(), Some(block.line)),
                            );
                        }
                    }
                    None | Some("HARD") => {
                        let inter = raw_interactions.get_mut(&int_key).unwrap();
                        inter.formulation = ContactFormulation::AugmentedLagrange;
                        report.record(
                            ReportItem::exact(
                                "*SURFACE BEHAVIOR",
                                Some("AugmentedLagrange(HARD)".to_string()),
                                "Hard contact enforced via Augmented-Lagrange Uzawa multipliers",
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                    Some(other_law) => {
                        report.record(
                            ReportItem::unsupported_physics(
                                format!("*SURFACE BEHAVIOR({other_law})"),
                                format!(
                                    "Unsupported *SURFACE BEHAVIOR PRESSURE-OVERCLOSURE={other_law} (Fail-Closed)"
                                ),
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                }
            }
            "*FRICTION" => {
                let Some(int_key) = current_interaction.clone() else {
                    return Err(DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*FRICTION"),
                        "*FRICTION appeared without preceding *SURFACE INTERACTION",
                    ));
                };
                if block.has_flag("ANISOTROPIC")
                    || block.has_flag("USER")
                    || block.has_flag("EXPONENTIAL DECAY")
                    || block.data_lines.len() > 1
                {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*FRICTION",
                            "Anisotropic/user/table-dependent *FRICTION is unsupported (Fail-Closed)",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                if let Some(dl) = block.data_lines.first() {
                    let fields = split_csv_fields(&dl.text);
                    let mu = parse_f64(fields.first().copied().unwrap_or("0.0"), dl, "*FRICTION")?;
                    let stick_slope = if let Some(f1) = fields.get(1) {
                        if !f1.is_empty() {
                            Some(parse_f64(f1, dl, "*FRICTION")?)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if !mu.is_finite() || mu < 0.0 || stick_slope.is_some_and(|s| !s.is_finite() || s <= 0.0) {
                        report.record(
                            ReportItem::unsupported_physics(
                                "*FRICTION",
                                format!("Invalid *FRICTION parameters (mu={mu}, stick_slope={stick_slope:?}, Fail-Closed)"),
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    } else {
                        let inter = raw_interactions.get_mut(&int_key).unwrap();
                        inter.friction_coeff = mu;
                        if let Some(st) = stick_slope {
                            inter.tangential_penalty = Some(st);
                        }
                        report.record(
                            ReportItem::exact(
                                "*FRICTION",
                                Some(format!("Coulomb(mu={mu})")),
                                "Isotropic Coulomb friction model",
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                }
            }
            "*CONTACT PAIR" => {
                // Fail-Closed cleanly on unsupported contact pair options
                let mut unsupported_opt: Option<String> = None;
                for key in block.params.keys() {
                    match key.as_str() {
                        "INTERACTION" | "TYPE" | "SMALL SLIDING" => {}
                        "TIED" | "ADJUST" | "EXTENSION ZONE" | "NO THICKNESS" | "TRACKING" => {
                            unsupported_opt = Some(key.clone());
                        }
                        other => {
                            unsupported_opt = Some(other.to_string());
                        }
                    }
                }
                if let Some(ty) = block.param("TYPE") {
                    let ty_u = ty.to_ascii_uppercase();
                    if ty_u != "NODE TO SURFACE" && ty_u != "SURFACE TO SURFACE" {
                        unsupported_opt = Some(format!("TYPE={ty_u}"));
                    }
                }
                if let Some(opt) = unsupported_opt {
                    report.record(
                        ReportItem::unsupported_physics(
                            format!("*CONTACT PAIR({opt})"),
                            format!("Unsupported *CONTACT PAIR option `{opt}` (Fail-Closed)"),
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let interaction = block
                    .param("INTERACTION")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*CONTACT PAIR"),
                            "*CONTACT PAIR missing INTERACTION=<name>",
                        )
                    })?
                    .to_string();
                let mut added = 0usize;
                for dl in &block.data_lines {
                    let fields = split_csv_fields(&dl.text);
                    if fields.len() >= 2 && !fields[0].is_empty() && !fields[1].is_empty() {
                        raw_contact_pairs.push(RawContactPair {
                            surface_to_surface: block.param("TYPE")
                                .is_some_and(|ty| ty.eq_ignore_ascii_case("SURFACE TO SURFACE")),
                            slave_surface: fields[0].to_string(),
                            master_surface: fields[1].to_string(),
                            interaction: interaction.clone(),
                            file: dl.file.clone(),
                            line: dl.line,
                        });
                        added += 1;
                    }
                }
                let target = Some(format!("{interaction} ({added} pair(s))"));
                let item = if block
                    .param("TYPE")
                    .is_some_and(|ty| ty.eq_ignore_ascii_case("SURFACE TO SURFACE"))
                {
                    ReportItem::approximate(
                        "*CONTACT PAIR",
                        target,
                        "Surface-to-surface pair mapped to node-to-surface contact",
                        "Nodal contact, using reference tributary areas for LINEAR pressure and positive lumping on quadratic solid faces",
                        "Interface traction distribution and displacement may differ",
                    )
                } else {
                    ReportItem::exact("*CONTACT PAIR", target, "Node-to-surface contact pair")
                };
                report.record(item.with_source(block.file.clone(), Some(block.line)));
            }
            "*MATERIAL" => {
                let name = block
                    .param("NAME")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*MATERIAL"),
                            "*MATERIAL missing NAME=<name>",
                        )
                    })?
                    .to_string();
                let key = name.to_ascii_uppercase();
                raw_materials
                    .entry(key.clone())
                    .or_insert_with(|| (name.clone(), ELASTIC_PLUGIN_ID.to_string(), BTreeMap::new()));
                current_material = Some(key);
                report.record(
                    ReportItem::exact("*MATERIAL", Some(name), "Material declaration")
                        .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*ELASTIC" => {
                let mat_key = current_material.clone().ok_or_else(|| {
                    DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*ELASTIC"),
                        "*ELASTIC appeared without preceding *MATERIAL",
                    )
                })?;
                if let Some(type_val) = block.param("TYPE") {
                    if !type_val.eq_ignore_ascii_case("ISOTROPIC") && !type_val.eq_ignore_ascii_case("ISO") {
                        report.record(
                            ReportItem::unsupported_physics(
                                format!("*ELASTIC,TYPE={type_val}"),
                                format!("Non-isotropic *ELASTIC TYPE={type_val} unsupported (Fail-Closed)"),
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                        continue;
                    }
                }
                if block.data_lines.len() > 1 {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*ELASTIC(TEMP_DEP)",
                            "Temperature-dependent multi-row *ELASTIC table unsupported (Fail-Closed)",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let dl = block.data_lines.first().ok_or_else(|| {
                    DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*ELASTIC"),
                        "*ELASTIC requires data line `E, nu`",
                    )
                })?;
                let fields = split_csv_fields(&dl.text);
                if fields.len() < 2 {
                    return Err(DeckError::parse_error(
                        dl.file.as_deref(),
                        dl.line,
                        Some("*ELASTIC"),
                        "*ELASTIC requires Young's modulus E and Poisson's ratio nu",
                    ));
                }
                let e = parse_f64(fields[0], dl, "*ELASTIC")?;
                let nu = parse_f64(fields[1], dl, "*ELASTIC")?;
                let (_, _, params) = raw_materials.get_mut(&mat_key).unwrap();
                params.insert("E".to_string(), e);
                params.insert("nu".to_string(), nu);
                params.insert("G".to_string(), e / (2.0 * (1.0 + nu)));
                report.record(
                    ReportItem::exact("*ELASTIC", Some(mat_key), "Isotropic linear elastic parameters")
                        .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*HYPERELASTIC" => {
                let mat_key = current_material.clone().ok_or_else(|| {
                    DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*HYPERELASTIC"),
                        "*HYPERELASTIC appeared without preceding *MATERIAL",
                    )
                })?;
                let is_neo_hooke = block.has_flag("NEO HOOKE") || block.has_flag("NEOHOOKE");
                let has_other_model = block.params.keys().any(|k| {
                    k != "NEO HOOKE" && k != "NEOHOOKE"
                });
                if !is_neo_hooke || has_other_model || block.data_lines.len() > 1 {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*HYPERELASTIC",
                            "Unsupported *HYPERELASTIC formulation or multi-row temperature table (only NEO HOOKE supported, Fail-Closed)",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let dl = block.data_lines.first().ok_or_else(|| {
                    DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*HYPERELASTIC"),
                        "*HYPERELASTIC, NEO HOOKE requires data line `C10, D1`",
                    )
                })?;
                let fields = split_csv_fields(&dl.text);
                if fields.len() < 2 {
                    return Err(DeckError::parse_error(
                        dl.file.as_deref(),
                        dl.line,
                        Some("*HYPERELASTIC"),
                        "*HYPERELASTIC, NEO HOOKE requires C10 and D1",
                    ));
                }
                let c10 = parse_f64(fields[0], dl, "*HYPERELASTIC")?;
                let d1 = parse_f64(fields[1], dl, "*HYPERELASTIC")?;
                if !c10.is_finite() || !d1.is_finite() || c10 <= 0.0 || d1 <= 0.0 {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*HYPERELASTIC,NEO HOOKE",
                            format!("Invalid compressible Neo-Hookean parameters C10={c10}, D1={d1} (require C10>0, D1>0, Fail-Closed)"),
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let mu = 2.0 * c10;
                let bulk = 2.0 / d1;
                let lambda = bulk - (2.0 / 3.0) * mu;
                if lambda + (2.0 / 3.0) * mu <= 0.0 {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*HYPERELASTIC,NEO HOOKE",
                            format!("Non-positive bulk modulus for C10={c10}, D1={d1} (Fail-Closed)"),
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let e_lin = mu * (3.0 * lambda + 2.0 * mu) / (lambda + mu);
                let nu_lin = lambda / (2.0 * (lambda + mu));
                let (_, plugin_id, params) = raw_materials.get_mut(&mat_key).unwrap();
                *plugin_id = NEO_HOOKEAN_PLUGIN_ID.to_string();
                params.insert("C10".to_string(), c10);
                params.insert("D1".to_string(), d1);
                params.insert("mu".to_string(), mu);
                params.insert("lambda".to_string(), lambda);
                params.insert("E".to_string(), e_lin);
                params.insert("nu".to_string(), nu_lin);
                has_hyperelastic_material = true;
                report.record(
                    ReportItem::exact(
                        "*HYPERELASTIC",
                        Some(format!("NeoHookean({mat_key}, C10={c10}, D1={d1})")),
                        "Compressible Neo-Hookean hyperelastic material",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*DENSITY" => {
                let mat_key = current_material.clone().ok_or_else(|| {
                    DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*DENSITY"),
                        "*DENSITY appeared without preceding *MATERIAL",
                    )
                })?;
                if let Some(dl) = block.data_lines.first() {
                    let fields = split_csv_fields(&dl.text);
                    if let Some(first) = fields.first() {
                        if !first.is_empty() {
                            let rho = parse_f64(first, dl, "*DENSITY")?;
                            raw_materials
                                .get_mut(&mat_key)
                                .unwrap()
                                .2
                                .insert("rho".to_string(), rho);
                        }
                    }
                }
                report.record(
                    ReportItem::exact("*DENSITY", Some(mat_key), "Material mass density")
                        .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*EXPANSION" => {
                let mat_key = current_material.clone().ok_or_else(|| {
                    DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*EXPANSION"),
                        "*EXPANSION appeared without preceding *MATERIAL",
                    )
                })?;
                if let Some(ty) = block.param("TYPE") {
                    if !ty.eq_ignore_ascii_case("ISO") && !ty.eq_ignore_ascii_case("ISOTROPIC") {
                        report.record(
                            ReportItem::unsupported_physics(
                                format!("*EXPANSION,TYPE={ty}"),
                                format!("Non-isotropic *EXPANSION TYPE={ty} unsupported (Fail-Closed)"),
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                        continue;
                    }
                }
                if block.data_lines.len() > 1 {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*EXPANSION(TEMP_DEP)",
                            "Temperature-dependent multi-row *EXPANSION table unsupported (Fail-Closed)",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let tref = if let Some(zero_str) = block.param("ZERO") {
                    let norm = zero_str.trim().replace(['D', 'd'], "e");
                    norm.parse::<f64>().map_err(|_| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*EXPANSION"),
                            format!("invalid ZERO=`{zero_str}`"),
                        )
                    })?
                } else {
                    0.0
                };
                if let Some(dl) = block.data_lines.first() {
                    let fields = split_csv_fields(&dl.text);
                    if let Some(f0) = fields.first() {
                        if !f0.is_empty() {
                            let alpha = parse_f64(f0, dl, "*EXPANSION")?;
                            let (_, _, params) = raw_materials.get_mut(&mat_key).unwrap();
                            params.insert("alpha".to_string(), alpha);
                            params.insert("tref".to_string(), tref);
                        }
                    }
                }
                report.record(
                    ReportItem::exact(
                        "*EXPANSION",
                        Some(mat_key),
                        "Isotropic thermal expansion coefficient",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*CONDUCTIVITY" => {
                let mat_key = current_material.clone().ok_or_else(|| {
                    DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*CONDUCTIVITY"),
                        "*CONDUCTIVITY appeared without preceding *MATERIAL",
                    )
                })?;
                if let Some(dl) = block.data_lines.first() {
                    let fields = split_csv_fields(&dl.text);
                    if let Some(f0) = fields.first() {
                        if !f0.is_empty() {
                            let k = parse_f64(f0, dl, "*CONDUCTIVITY")?;
                            let (_, _, params) = raw_materials.get_mut(&mat_key).unwrap();
                            params.insert("k".to_string(), k);
                        }
                    }
                }
                report.record(
                    ReportItem::exact(
                        "*CONDUCTIVITY",
                        Some(mat_key),
                        "Isotropic thermal conductivity",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*SPECIFIC HEAT" => {
                let mat_key = current_material.clone().ok_or_else(|| {
                    DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*SPECIFIC HEAT"),
                        "*SPECIFIC HEAT appeared without preceding *MATERIAL",
                    )
                })?;
                if let Some(dl) = block.data_lines.first() {
                    let fields = split_csv_fields(&dl.text);
                    if let Some(f0) = fields.first() {
                        if !f0.is_empty() {
                            let cp = parse_f64(f0, dl, "*SPECIFIC HEAT")?;
                            let (_, _, params) = raw_materials.get_mut(&mat_key).unwrap();
                            params.insert("cp".to_string(), cp);
                        }
                    }
                }
                report.record(
                    ReportItem::exact(
                        "*SPECIFIC HEAT",
                        Some(mat_key),
                        "Specific heat capacity",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*PLASTIC" => {
                let mat_key = current_material.clone().ok_or_else(|| {
                    DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*PLASTIC"),
                        "*PLASTIC appeared without preceding *MATERIAL",
                    )
                })?;
                if let Some(hard) = block.param("HARDENING") {
                    if !hard.eq_ignore_ascii_case("ISOTROPIC") {
                        report.record(
                            ReportItem::unsupported_physics(
                                format!("*PLASTIC,HARDENING={hard}"),
                                format!(
                                    "*PLASTIC HARDENING={hard} is unsupported (only ISOTROPIC von Mises supported, Fail-Closed)"
                                ),
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                        continue;
                    }
                }
                let mut pts: Vec<(f64, f64)> = Vec::new();
                let mut temp_dep = false;
                for dl in &block.data_lines {
                    let fields = split_csv_fields(&dl.text);
                    if fields.len() >= 2 && !fields[0].is_empty() && !fields[1].is_empty() {
                        let sy = parse_f64(fields[0], dl, "*PLASTIC")?;
                        let ep = parse_f64(fields[1], dl, "*PLASTIC")?;
                        if fields.len() >= 3 && !fields[2].is_empty() {
                            temp_dep = true;
                        }
                        pts.push((sy, ep));
                    }
                }
                if temp_dep || pts.is_empty() {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*PLASTIC",
                            "Temperature-dependent or empty *PLASTIC table unsupported (Fail-Closed)",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let sy0 = pts[0].0;
                let hardening_opt = if pts.len() == 1 {
                    Some(0.0)
                } else {
                    let (s1, e1) = pts[1];
                    let (s0, e0) = pts[0];
                    if e1 <= e0 {
                        None
                    } else {
                        let slope = (s1 - s0) / (e1 - e0);
                        let is_linear = pts.iter().all(|&(si, ei)| {
                            let pred = s0 + slope * (ei - e0);
                            (si - pred).abs() <= 1e-3 * s0.abs().max(1.0)
                        });
                        if is_linear && slope >= 0.0 {
                            Some(slope)
                        } else {
                            None
                        }
                    }
                };
                match hardening_opt {
                    Some(h) if sy0 > 0.0 => {
                        let (_, plugin_id, params) = raw_materials.get_mut(&mat_key).unwrap();
                        *plugin_id = J2_PLASTIC_PLUGIN_ID.to_string();
                        params.insert("sigma_y".to_string(), sy0);
                        params.insert("H".to_string(), h);
                        has_plastic_material = true;
                        report.record(
                            ReportItem::exact(
                                "*PLASTIC",
                                Some(mat_key),
                                "Associative von Mises (J2) linear isotropic hardening plasticity",
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                    _ => {
                        report.record(
                            ReportItem::unsupported_physics(
                                "*PLASTIC(NONLINEAR_HARDENING)",
                                "Piecewise-nonlinear or softening *PLASTIC curve unsupported (Fail-Closed)",
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                }
            }
            "*INITIAL CONDITIONS" => {
                let ty = block
                    .param("TYPE")
                    .unwrap_or("")
                    .to_ascii_uppercase();
                if ty == "TEMPERATURE" {
                    for dl in &block.data_lines {
                        let fields = split_csv_fields(&dl.text);
                        if fields.len() >= 2 && !fields[0].is_empty() && !fields[1].is_empty() {
                            let temp = parse_f64(fields[1], dl, "*INITIAL CONDITIONS")?;
                            init_temps.push(RawTempSpec {
                                target: fields[0].to_string(),
                                temp,
                                file: dl.file.clone(),
                                line: dl.line,
                            });
                        }
                    }
                    report.record(
                        ReportItem::exact(
                            "*INITIAL CONDITIONS,TYPE=TEMPERATURE",
                            None,
                            "Initial nodal reference temperature field",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                } else if ty == "STRESS" {
                    for dl in &block.data_lines {
                        let fields = split_csv_fields(&dl.text);
                        if fields.len() >= 2 && !fields[0].is_empty() {
                            let target = fields[0].to_string();
                            let vals: Vec<f64> = fields[1..]
                                .iter()
                                .filter(|s| !s.is_empty())
                                .map(|s| parse_f64(s, dl, "*INITIAL CONDITIONS,TYPE=STRESS"))
                                .collect::<Result<Vec<_>, _>>()?;
                            // Abaqus Voigt order: (s11, s22, s33, s12, s13, s23)
                            // continuum::Stress Voigt order: [sxx, syy, szz, txy, tyz, tzx]
                            let stress = match vals.len() {
                                1 => fem_ir::Stress([vals[0], 0.0, 0.0, 0.0, 0.0, 0.0]),
                                2 => fem_ir::Stress([vals[0], vals[1], 0.0, 0.0, 0.0, 0.0]),
                                3 => fem_ir::Stress([vals[0], vals[1], 0.0, vals[2], 0.0, 0.0]),
                                4 => fem_ir::Stress([vals[0], vals[1], vals[2], vals[3], 0.0, 0.0]),
                                5 => fem_ir::Stress([
                                    vals[0], vals[1], vals[2], vals[3], 0.0, vals[4],
                                ]),
                                _ => fem_ir::Stress([
                                    vals[0], vals[1], vals[2], vals[3], vals[5], vals[4],
                                ]),
                            };
                            raw_init_stresses.push(RawInitialStressSpec {
                                target,
                                stress,
                                file: dl.file.clone(),
                                line: dl.line,
                            });
                        }
                    }
                    report.record(
                        ReportItem::exact(
                            "*INITIAL CONDITIONS,TYPE=STRESS",
                            Some(format!("{} entr(y/ies)", raw_init_stresses.len())),
                            "Initial per-element residual stress tensor field",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                } else {
                    report.record(
                        ReportItem::unsupported_physics(
                            format!("*INITIAL CONDITIONS,TYPE={ty}"),
                            format!("Unsupported *INITIAL CONDITIONS TYPE={ty} (Fail-Closed)"),
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                }
            }
            "*BEAM SECTION" => {
                let elset = block
                    .param("ELSET")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*BEAM SECTION"),
                            "*BEAM SECTION missing ELSET=<name>",
                        )
                    })?
                    .to_string();
                let material = block
                    .param("MATERIAL")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*BEAM SECTION"),
                            "*BEAM SECTION missing MATERIAL=<name>",
                        )
                    })?
                    .to_string();
                let sec_type = block
                    .param("SECTION")
                    .unwrap_or("RECT")
                    .to_ascii_uppercase();
                match parse_abaqus_beam_section(block, &elset, &material, &sec_type)? {
                    Some(bs) => {
                        raw_beam_sections.push(bs);
                        report.record(
                            ReportItem::exact(
                                "*BEAM SECTION",
                                Some(elset),
                                format!("1D beam section (SECTION={sec_type})"),
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                    None => {
                        report.record(
                            ReportItem::unsupported_physics(
                                format!("*BEAM SECTION,SECTION={sec_type}"),
                                format!(
                                    "Unsupported *BEAM SECTION profile `{sec_type}` (Fail-Closed)"
                                ),
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                }
            }
            "*MPC" => {
                let mut unsupported_mpc: Option<String> = None;
                for dl in &block.data_lines {
                    let fields = split_csv_fields(&dl.text);
                    if fields.len() < 3 {
                        continue;
                    }
                    let mpc_type = fields[0].to_ascii_uppercase();
                    if matches!(mpc_type.as_str(), "PIN" | "TIE" | "BEAM" | "STRAIGHT" | "PLANE") {
                        let targets = fields[1..]
                            .iter()
                            .filter(|s| !s.is_empty())
                            .map(|s| (*s).to_string())
                            .collect();
                        raw_mpcs.push(RawMpc {
                            mpc_type,
                            targets,
                            file: dl.file.clone(),
                            line: dl.line,
                        });
                    } else {
                        unsupported_mpc = Some(mpc_type);
                    }
                }
                if let Some(mty) = unsupported_mpc {
                    report.record(
                        ReportItem::unsupported_physics(
                            format!("*MPC({mty})"),
                            format!("Unsupported *MPC type `{mty}` (Fail-Closed)"),
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                } else {
                    report.record(
                        ReportItem::exact("*MPC", None, "Linear/rigid multi-point constraint")
                            .with_source(block.file.clone(), Some(block.line)),
                    );
                }
            }
            "*SOLID SECTION" => {
                let elset = block
                    .param("ELSET")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*SOLID SECTION"),
                            "*SOLID SECTION missing ELSET=<name>",
                        )
                    })?
                    .to_string();
                let material = block
                    .param("MATERIAL")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*SOLID SECTION"),
                            "*SOLID SECTION missing MATERIAL=<name>",
                        )
                    })?
                    .to_string();
                let thickness = if let Some(dl) = block.data_lines.first() {
                    let fields = split_csv_fields(&dl.text);
                    if let Some(f0) = fields.first() {
                        if !f0.is_empty() {
                            parse_f64(f0, dl, "*SOLID SECTION")?
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    }
                } else {
                    1.0
                };
                raw_sections.push(RawSolidSection {
                    elset: elset.clone(),
                    material,
                    thickness,
                    file: block.file.clone(),
                    line: block.line,
                });
                report.record(
                    ReportItem::exact("*SOLID SECTION", Some(elset), "Solid section property")
                        .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*TRANSFORM" => {
                let nset = block
                    .param("NSET")
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*TRANSFORM"),
                            "*TRANSFORM missing NSET=<name>",
                        )
                    })?
                    .to_string();
                let kind = match block
                    .param("TYPE")
                    .unwrap_or("R")
                    .to_ascii_uppercase()
                    .as_str()
                {
                    "R" => FrameKind::Rectangular,
                    "C" => FrameKind::Cylindrical,
                    "S" => FrameKind::Spherical,
                    other => {
                        return Err(DeckError::parse_error(
                            block.file.as_deref(),
                            block.line,
                            Some("*TRANSFORM"),
                            format!("unknown *TRANSFORM TYPE={other}"),
                        ));
                    }
                };
                let dl = block.data_lines.first().ok_or_else(|| {
                    DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*TRANSFORM"),
                        "*TRANSFORM requires 6 coordinate components `ax,ay,az,bx,by,bz`",
                    )
                })?;
                let fields = split_csv_fields(&dl.text);
                if fields.len() < 6 {
                    return Err(DeckError::parse_error(
                        dl.file.as_deref(),
                        dl.line,
                        Some("*TRANSFORM"),
                        "*TRANSFORM expects 6 values `ax,ay,az,bx,by,bz`",
                    ));
                }
                let a = [
                    parse_f64(fields[0], dl, "*TRANSFORM")?,
                    parse_f64(fields[1], dl, "*TRANSFORM")?,
                    parse_f64(fields[2], dl, "*TRANSFORM")?,
                ];
                let b = [
                    parse_f64(fields[3], dl, "*TRANSFORM")?,
                    parse_f64(fields[4], dl, "*TRANSFORM")?,
                    parse_f64(fields[5], dl, "*TRANSFORM")?,
                ];
                raw_transforms.push(RawTransform {
                    nset: nset.clone(),
                    kind,
                    a,
                    b,
                    file: block.file.clone(),
                    line: block.line,
                });
                report.record(
                    ReportItem::exact("*TRANSFORM", Some(nset), "Nodal local coordinate frame")
                        .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*EQUATION" => {
                let eqs = parse_equations(block)?;
                raw_equations.extend(eqs);
                report.record(
                    ReportItem::exact("*EQUATION", None, "Linear multi-point constraint equation")
                        .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*BOUNDARY" => {
                // Finding I3: Fail-Closed on *BOUNDARY, FIXED (freezes previous-step deformed state).
                if block.has_flag("FIXED") {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*BOUNDARY,FIXED",
                            "*BOUNDARY, FIXED (freezing previous-step deformed displacement) is unsupported (Fail-Closed)",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                if block.param("AMPLITUDE").is_some() {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*AMPLITUDE",
                            "*BOUNDARY with AMPLITUDE is unsupported (Fail-Closed)",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let op = parse_op_mode(block)?;
                match parse_boundary_lines(block)? {
                    Ok(specs) => {
                        if in_step {
                            if let Some(step) = raw_steps.last_mut() {
                                step.boundary_ops.push((op, specs));
                            }
                        } else {
                            if op == OpMode::New {
                                base_boundaries.clear();
                            }
                            base_boundaries.extend(specs);
                        }
                        report.record(
                            ReportItem::exact(
                                "*BOUNDARY",
                                Some(format!("OP={op:?}")),
                                "Dirichlet boundary condition",
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                    Err(unsupported_dof) => {
                        report.record(
                            ReportItem::unsupported_physics(
                                format!("*BOUNDARY,DOF={unsupported_dof}"),
                                format!(
                                    "Non-structural *BOUNDARY DOF {unsupported_dof} (thermal/fluid/acoustic) is unsupported (Fail-Closed)"
                                ),
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                }
            }
            "*STEP" => {
                if in_step {
                    return Err(DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*STEP"),
                        "nested *STEP encountered before *END STEP",
                    ));
                }
                // Check bare flag `*STEP, NLGEOM` as well as `NLGEOM=YES` (allow only explicit `NLGEOM=NO`).
                let is_nlgeom = block.has_flag("NLGEOM")
                    && !block
                        .param("NLGEOM")
                        .is_some_and(|v| v.eq_ignore_ascii_case("NO"));
                if is_nlgeom {
                    has_nlgeom = true;
                    nlgeom_sources.push((block.file.clone(), block.line));
                }
                let step_name = block
                    .param("NAME")
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("STEP_{}", raw_steps.len() + 1));
                raw_steps.push(RawStep {
                    name: step_name.clone(),
                    procedure: StepProcedure::Static,
                    boundary_ops: Vec::new(),
                    cload_ops: Vec::new(),
                    dload_ops: Vec::new(),
                    temp_ops: Vec::new(),
                });
                in_step = true;
                report.record(
                    ReportItem::exact(
                        "*STEP",
                        Some(step_name),
                        "Abaqus *STEP mapped strictly to SequentialStep",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*STATIC" => {
                report.record(
                    ReportItem::exact("*STATIC", None, "Static analysis step procedure")
                        .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*DYNAMIC" => {
                let mut dt = 1.0e-3_f64;
                let mut total_time = 1.0_f64;
                if let Some(dl) = block.data_lines.first() {
                    let fields = split_csv_fields(&dl.text);
                    if let Some(f0) = fields.first().filter(|s| !s.is_empty()) {
                        dt = parse_f64(f0, dl, "*DYNAMIC")?;
                    }
                    if let Some(f1) = fields.get(1).filter(|s| !s.is_empty()) {
                        total_time = parse_f64(f1, dl, "*DYNAMIC")?;
                    } else {
                        total_time = dt;
                    }
                }
                if !dt.is_finite() || dt <= 0.0 || !total_time.is_finite() || total_time <= 0.0 {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*DYNAMIC",
                            format!("Invalid *DYNAMIC time step (dt={dt}, total_time={total_time}, Fail-Closed)"),
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                } else {
                    if let Some(step) = raw_steps.last_mut() {
                        step.procedure = StepProcedure::Dynamic { dt, total_time };
                    }
                    metadata.insert("abaqus.dynamic.dt".to_string(), format!("{dt:.6e}"));
                    metadata.insert(
                        "abaqus.dynamic.total_time".to_string(),
                        format!("{total_time:.6e}"),
                    );
                    report.record(
                        ReportItem::approximate(
                            "*DYNAMIC",
                            Some(format!("dt={dt:.3e}, T={total_time:.3e}")),
                            "Implicit dynamic step (*DYNAMIC) mapped to DirectTransient109 (linear) or quasi-static NonlinearStatic106 (when contact/NLGEOM active)",
                            "Constant time increment dt with step loading; inertial term omitted when combined with nonlinear contact/NLGEOM",
                            "Transient wave/inertia response may differ for nonlinear contact *DYNAMIC steps",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                }
            }
            "*FREQUENCY" => {
                let mut nd: Option<usize> = None;
                let mut v1_hz: Option<f64> = None;
                let mut v2_hz: Option<f64> = None;
                if let Some(dl) = block.data_lines.first() {
                    let fields = split_csv_fields(&dl.text);
                    if let Some(f0) = fields.first() {
                        if !f0.is_empty() {
                            let n = parse_i64(f0, dl, "*FREQUENCY")?;
                            if n > 0 {
                                nd = Some(n as usize);
                            }
                        }
                    }
                    if let Some(f1) = fields.get(1) {
                        if !f1.is_empty() {
                            v1_hz = Some(parse_f64(f1, dl, "*FREQUENCY")?);
                        }
                    }
                    if let Some(f2) = fields.get(2) {
                        if !f2.is_empty() {
                            v2_hz = Some(parse_f64(f2, dl, "*FREQUENCY")?);
                        }
                    }
                }
                if let Some(step) = raw_steps.last_mut() {
                    step.procedure = StepProcedure::Frequency { nd, v1_hz, v2_hz };
                }
                report.record(
                    ReportItem::exact(
                        "*FREQUENCY",
                        nd.map(|n| format!("SOL 103 ({n} modes)")),
                        "Real normal modes eigenvalue extraction (*FREQUENCY -> SOL 103)",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*BUCKLE" => {
                let mut nd: Option<usize> = None;
                if let Some(dl) = block.data_lines.first() {
                    let fields = split_csv_fields(&dl.text);
                    if let Some(f0) = fields.first() {
                        if !f0.is_empty() {
                            let n = parse_i64(f0, dl, "*BUCKLE")?;
                            if n > 0 {
                                nd = Some(n as usize);
                            }
                        }
                    }
                }
                if let Some(step) = raw_steps.last_mut() {
                    step.procedure = StepProcedure::Buckle { nd };
                }
                report.record(
                    ReportItem::exact(
                        "*BUCKLE",
                        nd.map(|n| format!("SOL 105 ({n} modes)")),
                        "Linear eigenvalue buckling analysis (*BUCKLE -> SOL 105)",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*TEMPERATURE" => {
                if block.param("AMPLITUDE").is_some() {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*AMPLITUDE",
                            "*TEMPERATURE with AMPLITUDE is unsupported (Fail-Closed)",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let op = parse_op_mode(block)?;
                let mut specs = Vec::new();
                for dl in &block.data_lines {
                    let fields = split_csv_fields(&dl.text);
                    if fields.len() >= 2 && !fields[0].is_empty() && !fields[1].is_empty() {
                        let temp = parse_f64(fields[1], dl, "*TEMPERATURE")?;
                        specs.push(RawTempSpec {
                            target: fields[0].to_string(),
                            temp,
                            file: dl.file.clone(),
                            line: dl.line,
                        });
                    }
                }
                if let Some(step) = raw_steps.last_mut() {
                    step.temp_ops.push((op, specs));
                }
                report.record(
                    ReportItem::exact(
                        "*TEMPERATURE",
                        Some(format!("OP={op:?}")),
                        "Prescribed nodal temperature load",
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*CLOAD" => {
                if block.param("AMPLITUDE").is_some() {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*AMPLITUDE",
                            "*CLOAD with AMPLITUDE is unsupported (Fail-Closed)",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let op = parse_op_mode(block)?;
                let specs = parse_cload_lines(block)?;
                if let Some(step) = raw_steps.last_mut() {
                    step.cload_ops.push((op, specs));
                } else {
                    return Err(DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*CLOAD"),
                        "*CLOAD must appear inside a *STEP",
                    ));
                }
                report.record(
                    ReportItem::exact("*CLOAD", Some(format!("OP={op:?}")), "Concentrated nodal load")
                        .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*DLOAD" => {
                if block.param("AMPLITUDE").is_some() {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*AMPLITUDE",
                            "*DLOAD with AMPLITUDE is unsupported (Fail-Closed)",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let op = parse_op_mode(block)?;
                match parse_dload_lines(block, false)? {
                    Ok(specs) => {
                        if let Some(step) = raw_steps.last_mut() {
                            step.dload_ops.push((op, specs));
                        } else {
                            return Err(DeckError::parse_error(
                                block.file.as_deref(),
                                block.line,
                                Some("*DLOAD"),
                                "*DLOAD must appear inside a *STEP",
                            ));
                        }
                        report.record(
                            ReportItem::exact(
                                "*DLOAD",
                                Some(format!("OP={op:?}")),
                                "Distributed element/body load",
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                    Err(unsupported_lbl) => {
                        report.record(
                            ReportItem::unsupported_physics(
                                format!("*DLOAD({unsupported_lbl})"),
                                format!(
                                    "Unsupported *DLOAD load type `{unsupported_lbl}` (Fail-Closed)"
                                ),
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                }
            }
            "*DSLOAD" => {
                if block.param("AMPLITUDE").is_some() {
                    report.record(
                        ReportItem::unsupported_physics(
                            "*AMPLITUDE",
                            "*DSLOAD with AMPLITUDE is unsupported (Fail-Closed)",
                        )
                        .with_source(block.file.clone(), Some(block.line)),
                    );
                    continue;
                }
                let op = parse_op_mode(block)?;
                match parse_dload_lines(block, true)? {
                    Ok(specs) => {
                        if let Some(step) = raw_steps.last_mut() {
                            step.dload_ops.push((op, specs));
                        } else {
                            return Err(DeckError::parse_error(
                                block.file.as_deref(),
                                block.line,
                                Some("*DSLOAD"),
                                "*DSLOAD must appear inside a *STEP",
                            ));
                        }
                        report.record(
                            ReportItem::exact(
                                "*DSLOAD",
                                Some(format!("OP={op:?}")),
                                "Distributed surface load",
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                    Err(unsupported_lbl) => {
                        report.record(
                            ReportItem::unsupported_physics(
                                format!("*DSLOAD({unsupported_lbl})"),
                                format!(
                                    "Unsupported *DSLOAD load type `{unsupported_lbl}` (Fail-Closed)"
                                ),
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                }
            }
            "*END STEP" => {
                if !in_step {
                    return Err(DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*END STEP"),
                        "*END STEP encountered without matching *STEP",
                    ));
                }
                in_step = false;
                report.record(
                    ReportItem::exact("*END STEP", None, "End of sequential step")
                        .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*PREPRINT"
            | "*OUTPUT"
            | "*NODE OUTPUT"
            | "*ELEMENT OUTPUT"
            | "*NODE PRINT"
            | "*EL PRINT"
            | "*NODE FILE"
            | "*EL FILE"
            | "*CONTACT FILE"
            | "*CONTACT PRINT"
            | "*RESTART"
            | "*MONITOR"
            | "*PRINT"
            | "*FILE FORMAT"
            | "*ENERGY OUTPUT"
            | "*HISTORY OUTPUT"
            | "*FIELD OUTPUT" => {
                report.record(
                    ReportItem::ignored_non_physical(
                        &block.keyword,
                        format!("Non-physical output/display keyword `{}` ignored", block.keyword),
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
            other => {
                report.record(
                    ReportItem::unsupported_physics(
                        other,
                        format!(
                            "Unsupported Abaqus keyword `{other}` (Fail-Closed: cannot prove physics-neutral)"
                        ),
                    )
                    .with_source(block.file.clone(), Some(block.line)),
                );
            }
        }
    }

    // Validate NLGEOM eligibility before Fail-Closed gate:
    // 3-pillar NLGEOM supports:
    // - Total Lagrangian 2D/3D solids (Tri3/Tri6/Quad4/Quad8/Tet4/Tet10/Hex8/Hex20/Wedge6/Wedge15/Pyramid5)
    // - EICR SO(3) Co-Rotational 3D beams (Line2) and shells (Tri3/Tri6/Quad4/Quad8)
    // - Elastic, SVK, Hyperelastic (Neo-Hookean/Mooney-Rivlin/Yeoh/Ogden), and multiplicative finite-strain J2 plasticity.
    let effective_nlgeom = has_nlgeom || has_hyperelastic_material;
    if has_nlgeom {
        let unsupported_elem = raw_elems.iter().find(|e| {
            !matches!(
                e.cell_type,
                CellType::Line2
                    | CellType::Tri3
                    | CellType::Tri6
                    | CellType::Quad4
                    | CellType::Quad8
                    | CellType::Tet4
                    | CellType::Tet10
                    | CellType::Hex8
                    | CellType::Hex20
                    | CellType::Wedge6
                    | CellType::Wedge15
                    | CellType::Pyramid5
            )
        });
        let unsupported_mat = raw_materials.values().find(|(_, pid, _)| {
            pid != ELASTIC_PLUGIN_ID
                && pid != NEO_HOOKEAN_PLUGIN_ID
                && pid != "material.svk"
                && pid != "mat.svk"
                && pid != "mat.j2_plastic"
                && pid != "mat.mooney_rivlin"
                && pid != "mat.yeoh"
                && pid != "mat.ogden"
        });
        let non_static_step = raw_steps
            .iter()
            .find(|s| !matches!(s.procedure, StepProcedure::Static));
        let (nl_file, nl_line) = nlgeom_sources
            .first()
            .cloned()
            .unwrap_or((None, 0));

        if let Some(e) = unsupported_elem {
            report.record(
                ReportItem::unsupported_physics(
                    "*STEP,NLGEOM",
                    format!(
                        "*STEP, NLGEOM with unsupported element type {:?} (Fail-Closed)",
                        e.cell_type
                    ),
                )
                .with_source(nl_file, Some(nl_line)),
            );
        } else if let Some((mname, mpid, _)) = unsupported_mat {
            report.record(
                ReportItem::unsupported_physics(
                    "*STEP,NLGEOM",
                    format!(
                        "*STEP, NLGEOM with material `{mname}` (`{mpid}`) is unsupported (Fail-Closed)"
                    ),
                )
                .with_source(nl_file, Some(nl_line)),
            );
        } else if non_static_step.is_some() {
            report.record(
                ReportItem::unsupported_physics(
                    "*STEP,NLGEOM",
                    "*STEP, NLGEOM is only supported for *STATIC nonlinear steps (Fail-Closed)",
                )
                .with_source(nl_file, Some(nl_line)),
            );
        } else if !raw_equations.is_empty() || !raw_mpcs.is_empty() {
            report.record(
                ReportItem::unsupported_physics(
                    "*STEP,NLGEOM",
                    "*STEP, NLGEOM with *EQUATION/*MPC linear coupling is unsupported in SOL 106 (Fail-Closed)",
                )
                .with_source(nl_file, Some(nl_line)),
            );
        } else {
            report.record(
                ReportItem::exact(
                    "*STEP,NLGEOM",
                    Some("CaseIR.nlgeom(true)".to_string()),
                    "Large-deformation NLGEOM (Total Lagrangian solids + SO(3) co-rotational shells/beams) enabled",
                )
                .with_source(nl_file, Some(nl_line)),
            );
        }
    }

    // Validate contact pair surface references before Fail-Closed gate
    for rcp in &raw_contact_pairs {
        let int_key = rcp.interaction.to_ascii_uppercase();
        if !raw_interactions.contains_key(&int_key) {
            report.record(
                ReportItem::unsupported_physics(
                    "*CONTACT PAIR",
                    format!(
                        "*CONTACT PAIR references undefined *SURFACE INTERACTION `{}` (Fail-Closed)",
                        rcp.interaction
                    ),
                )
                .with_source(rcp.file.clone(), Some(rcp.line)),
            );
        }
        let m_key = rcp.master_surface.to_ascii_uppercase();
        if !raw_surfaces.contains_key(&m_key) {
            report.record(
                ReportItem::unsupported_physics(
                    "*CONTACT PAIR",
                    format!(
                        "*CONTACT PAIR master surface `{}` is not a supported element-face *SURFACE (Fail-Closed)",
                        rcp.master_surface
                    ),
                )
                .with_source(rcp.file.clone(), Some(rcp.line)),
            );
        }
        let s_key = rcp.slave_surface.to_ascii_uppercase();
        if !raw_node_surfaces.contains_key(&s_key)
            && !raw_surfaces.contains_key(&s_key)
            && !raw_nsets.contains_key(&s_key)
        {
            report.record(
                ReportItem::unsupported_physics(
                    "*CONTACT PAIR",
                    format!(
                        "*CONTACT PAIR slave surface `{}` is undefined (Fail-Closed)",
                        rcp.slave_surface
                    ),
                )
                .with_source(rcp.file.clone(), Some(rcp.line)),
            );
        }
    }

    // --- Fail-Closed gate ---
    let unconfirmed = report.evaluate_unsupported_physics(&options.downgrade_confirmations);
    if !unconfirmed.is_empty() && options.fail_on_unsupported_physics {
        return Err(DeckError::unsupported_physics_blocked(unconfirmed));
    }

    // --- Resolve Nodes & ExternalIdMap ---
    let mut coords = Vec::with_capacity(raw_nodes.len());
    let mut external_ids = ExternalIdMap::default();
    for (&ext_id, &xyz) in &raw_nodes {
        let nid = NodeId(coords.len());
        coords.push(xyz);
        external_ids.node_int_to_ext.push(ext_id);
        external_ids.node_ext_to_int.insert(ext_id, nid);
    }

    // Resolve recursive NSETs -> Vec<NodeId>.
    let resolved_nsets = resolve_node_sets(&raw_nsets, &external_ids)?;

    // --- Resolve Materials ---
    let mut materials: BTreeMap<MaterialId, MaterialSpec> = BTreeMap::new();
    let mut mat_name_to_id: HashMap<String, MaterialId> = HashMap::new();
    for (idx, (upper_key, (display_name, plugin_id, params))) in raw_materials.into_iter().enumerate() {
        let mid = MaterialId((idx + 1) as u32);
        external_ids.mat_int_to_ext.insert(mid, (idx + 1) as i64);
        external_ids.mat_ext_to_int.insert((idx + 1) as i64, mid);
        mat_name_to_id.insert(upper_key, mid);
        materials.insert(
            mid,
            MaterialSpec {
                id: mid,
                name: display_name,
                model_plugin_id: plugin_id,
                params,
                aliases: Vec::new(),
            },
        );
    }

    // Build initial element external-ID order and resolve ELSETs -> Vec<i64> (external elem IDs).
    raw_elems.sort_by_key(|e| e.eid);
    let known_elem_eids: BTreeSet<i64> = raw_elems.iter().map(|e| e.eid).collect();
    let resolved_elsets_ext = resolve_elem_sets_ext(&raw_elsets, &known_elem_eids)?;

    // Map each external elem ID to its mode so *SOLID SECTION can determine SectionSpec accurately.
    let elem_mode_by_ext: HashMap<i64, Abaqus2DMode> =
        raw_elems.iter().map(|e| (e.eid, e.mode)).collect();

    // --- Resolve *SOLID SECTION & *BEAM SECTION -> PropertySpec + element-to-property assignment ---
    let mut properties: BTreeMap<PropertyId, PropertySpec> = BTreeMap::new();
    let mut elem_ext_to_prop: HashMap<i64, PropertyId> = HashMap::new();
    let mut elem_ext_to_beam_n1: HashMap<i64, [f64; 3]> = HashMap::new();
    let mut next_pid = 1u32;

    for sec in &raw_sections {
        let mat_key = sec.material.to_ascii_uppercase();
        let mid = *mat_name_to_id.get(&mat_key).ok_or_else(|| {
            DeckError::parse_error(
                sec.file.as_deref(),
                sec.line,
                Some("*SOLID SECTION"),
                format!("*SOLID SECTION references undefined material `{}`", sec.material),
            )
        })?;
        let es_key = sec.elset.to_ascii_uppercase();
        let elset_eids = resolved_elsets_ext.get(&es_key).ok_or_else(|| {
            DeckError::parse_error(
                sec.file.as_deref(),
                sec.line,
                Some("*SOLID SECTION"),
                format!("*SOLID SECTION references undefined ELSET `{}`", sec.elset),
            )
        })?;
        let inferred_mode = elset_eids
            .iter()
            .find_map(|eid| elem_mode_by_ext.get(eid).copied())
            .unwrap_or(Abaqus2DMode::Solid3D);
        // Finding I2: Respect explicit `*SOLID SECTION` thickness for CPE4/CPE8 plane-strain elements!
        let section = match inferred_mode {
            Abaqus2DMode::PlaneStress => SectionSpec::Solid2DPlaneStress {
                thickness: sec.thickness,
            },
            Abaqus2DMode::PlaneStrain => {
                if (sec.thickness - 1.0).abs() <= 1e-15 {
                    SectionSpec::Solid2DPlaneStrain
                } else {
                    SectionSpec::Solid2DPlaneStrainThick {
                        thickness: sec.thickness,
                    }
                }
            }
            Abaqus2DMode::Shell => SectionSpec::shell_mindlin(sec.thickness, mid),
            Abaqus2DMode::Solid3D => SectionSpec::Solid3D,
            Abaqus2DMode::Rod1D => SectionSpec::rod(sec.thickness, 0.0, 0.0, 0.0),
            Abaqus2DMode::Beam1D => SectionSpec::Solid3D,
        };
        let pid = PropertyId(next_pid);
        next_pid += 1;
        external_ids.prop_int_to_ext.insert(pid, pid.0 as i64);
        external_ids.prop_ext_to_int.insert(pid.0 as i64, pid);
        properties.insert(
            pid,
            PropertySpec {
                id: pid,
                name: sec.elset.clone(),
                material_id: mid,
                section,
                aliases: Vec::new(),
            },
        );
        for &eid in elset_eids {
            elem_ext_to_prop.insert(eid, pid);
        }
    }

    for bsec in &raw_beam_sections {
        let mat_key = bsec.material.to_ascii_uppercase();
        let mid = *mat_name_to_id.get(&mat_key).ok_or_else(|| {
            DeckError::parse_error(
                bsec.file.as_deref(),
                bsec.line,
                Some("*BEAM SECTION"),
                format!("*BEAM SECTION references undefined material `{}`", bsec.material),
            )
        })?;
        let es_key = bsec.elset.to_ascii_uppercase();
        let elset_eids = resolved_elsets_ext.get(&es_key).ok_or_else(|| {
            DeckError::parse_error(
                bsec.file.as_deref(),
                bsec.line,
                Some("*BEAM SECTION"),
                format!("*BEAM SECTION references undefined ELSET `{}`", bsec.elset),
            )
        })?;
        let pid = PropertyId(next_pid);
        next_pid += 1;
        external_ids.prop_int_to_ext.insert(pid, pid.0 as i64);
        external_ids.prop_ext_to_int.insert(pid.0 as i64, pid);
        properties.insert(
            pid,
            PropertySpec {
                id: pid,
                name: bsec.elset.clone(),
                material_id: mid,
                section: SectionSpec::beam(bsec.area, bsec.iy, bsec.iz, bsec.j, 0.0, None, None, 0.0),
                aliases: Vec::new(),
            },
        );
        for &eid in elset_eids {
            elem_ext_to_prop.insert(eid, pid);
            elem_ext_to_beam_n1.insert(eid, bsec.n1);
        }
    }

    // --- Resolve Elements into SoA ElementBlocks with VTK permutation ---
    let mut blocks_map: BTreeMap<(CellType, PropertyId), ElementBlock> = BTreeMap::new();
    let mut elem_lookup: HashMap<i64, (ElemId, CellType, Vec<NodeId>, PropertyId)> = HashMap::new();

    for el in &raw_elems {
        if external_ids.elem_ext_to_int.contains_key(&el.eid) {
            return Err(DeckError::parse_error(
                el.file.as_deref(),
                el.line,
                Some("*ELEMENT"),
                format!("duplicate element ID {}", el.eid),
            ));
        }
        let pid = *elem_ext_to_prop.get(&el.eid).ok_or_else(|| {
            DeckError::parse_error(
                el.file.as_deref(),
                el.line,
                Some("*ELEMENT"),
                format!(
                    "Element {} is not assigned to any *SOLID SECTION (elset={:?})",
                    el.eid, el.elset
                ),
            )
        })?;

        let mut raw_nids = Vec::with_capacity(el.nodes_ext.len());
        for &nid_ext in &el.nodes_ext {
            let nid = external_ids.internal_node_id(nid_ext).ok_or_else(|| {
                DeckError::parse_error(
                    el.file.as_deref(),
                    el.line,
                    Some("*ELEMENT"),
                    format!("Element {} references undefined node {}", el.eid, nid_ext),
                )
            })?;
            raw_nids.push(nid);
        }
        let perm = abaqus_to_vtk_perm(el.cell_type);
        let vtk_nodes = apply_permutation(&raw_nids, perm);

        let elem_id = ElemId(external_ids.elem_int_to_ext.len());
        external_ids.elem_int_to_ext.push(el.eid);
        external_ids.elem_ext_to_int.insert(el.eid, elem_id);

        let block = blocks_map
            .entry((el.cell_type, pid))
            .or_insert_with(|| {
                ElementBlock::new(el.cell_type, pid)
                    .with_solid3d_formulation(el.solid3d_formulation)
            });
        if el.cell_type == CellType::Line2 {
            let n1 = elem_ext_to_beam_n1
                .get(&el.eid)
                .copied()
                .unwrap_or([0.0, 0.0, -1.0]);
            // Ensure orientation vector is not parallel to element axis.
            let p0 = coords[vtk_nodes[0].0];
            let p1 = coords[vtk_nodes[1].0];
            let axis = normalize3(sub3(p1, p0)).unwrap_or([1.0, 0.0, 0.0]);
            let v_orient = if normalize3(cross3(axis, n1)).is_some() {
                n1
            } else if axis[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            block.push_line2_element(
                elem_id,
                [vtk_nodes[0], vtk_nodes[1]],
                Line2ElementAux {
                    v_orient,
                    ..Line2ElementAux::default()
                },
            )?;
        } else {
            block.push_element(elem_id, &vtk_nodes)?;
        }
        elem_lookup.insert(el.eid, (elem_id, el.cell_type, vtk_nodes, pid));
    }

    let blocks: Vec<ElementBlock> = blocks_map.into_values().collect();

    // --- Resolve *TRANSFORM -> LocalFrames & node_frames ---
    let mut frames: BTreeMap<FrameId, LocalFrame> = BTreeMap::new();
    frames.insert(FrameId(0), LocalFrame::global());
    let mut node_frames: BTreeMap<NodeId, FrameId> = BTreeMap::new();

    for (idx, tr) in raw_transforms.iter().enumerate() {
        let fid = FrameId((idx + 1) as u32);
        let frame = build_transform_frame(fid, tr)?;
        frames.insert(fid, frame);
        let target_nodes = resolve_node_target(&tr.nset, &resolved_nsets, &external_ids, tr.file.as_deref(), tr.line, "*TRANSFORM")?;
        for nid in target_nodes {
            node_frames.insert(nid, fid);
        }
    }

    // --- Build PhysicalGroups from *NSET, *ELSET, *SURFACE ---
    let mut groups: Vec<PhysicalGroup> = Vec::new();
    let mut next_gid = 1u32;
    for (upper_key, nodes) in &resolved_nsets {
        let display = raw_nset_display
            .get(upper_key)
            .cloned()
            .unwrap_or_else(|| upper_key.clone());
        groups.push(PhysicalGroup {
            id: GroupId(next_gid),
            name: display,
            aliases: Vec::new(),
            nodes: nodes.clone(),
            elements: Vec::new(),
        });
        next_gid += 1;
    }
    for (upper_key, eids_ext) in &resolved_elsets_ext {
        let display = raw_elset_display
            .get(upper_key)
            .cloned()
            .unwrap_or_else(|| upper_key.clone());
        let elems: Vec<ElemId> = eids_ext
            .iter()
            .filter_map(|e| external_ids.internal_elem_id(*e))
            .collect();
        groups.push(PhysicalGroup {
            id: GroupId(next_gid),
            name: display,
            aliases: Vec::new(),
            nodes: Vec::new(),
            elements: elems,
        });
        next_gid += 1;
    }
    for (upper_key, pairs) in &raw_surfaces {
        let display = raw_surface_display
            .get(upper_key)
            .cloned()
            .unwrap_or_else(|| upper_key.clone());
        let mut elems = Vec::new();
        for (target, _) in pairs {
            if let Ok(eid_ext) = target.parse::<i64>() {
                if let Some(eid) = external_ids.internal_elem_id(eid_ext) {
                    elems.push(eid);
                }
            } else if let Some(list) = resolved_elsets_ext.get(&target.to_ascii_uppercase()) {
                for &e in list {
                    if let Some(eid) = external_ids.internal_elem_id(e) {
                        elems.push(eid);
                    }
                }
            }
        }
        groups.push(PhysicalGroup {
            id: GroupId(next_gid),
            name: display,
            aliases: vec!["surface".to_string()],
            nodes: Vec::new(),
            elements: elems,
        });
        next_gid += 1;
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

    // --- Resolve *EQUATION rows (model-level MPCs active in all steps) ---
    let mut next_constraint_row_id = 1u32;
    let mut equation_rows: Vec<LinearConstraintRow> = Vec::new();
    for eq in &raw_equations {
        // Each term may target a single node ID or an NSET (if NSET, uses first node or parallel zip).
        let mut resolved_targets: Vec<Vec<NodeId>> = Vec::with_capacity(eq.terms.len());
        for (target, _, _) in &eq.terms {
            let nids = resolve_node_target(
                target,
                &resolved_nsets,
                &mesh.external_ids,
                eq.file.as_deref(),
                eq.line,
                "*EQUATION",
            )?;
            resolved_targets.push(nids);
        }
        let max_len = resolved_targets.iter().map(Vec::len).max().unwrap_or(0);
        for k in 0..max_len {
            let mut terms = Vec::with_capacity(eq.terms.len());
            for (t_idx, (_, dof, coeff)) in eq.terms.iter().enumerate() {
                let nlist = &resolved_targets[t_idx];
                let nid = if nlist.len() == 1 {
                    nlist[0]
                } else {
                    nlist[k.min(nlist.len() - 1)]
                };
                terms.push(ConstraintTerm {
                    node: nid,
                    dof: *dof,
                    coeff: *coeff,
                });
            }
            equation_rows.push(LinearConstraintRow {
                id: ConstraintId(next_constraint_row_id),
                kind: ConstraintRowKind::InternalMpc,
                terms,
                rhs: 0.0,
                label: Some("EQUATION".to_string()),
            });
            next_constraint_row_id += 1;
        }
    }

    // --- Resolve *MPC rows (PIN, TIE, BEAM, STRAIGHT, PLANE) ---
    let has_6dof_elems = properties.values().any(|p| p.section.is_beam() || p.section.is_shell());
    for mpc in &raw_mpcs {
        let mut nodes: Vec<NodeId> = Vec::new();
        for tgt in &mpc.targets {
            let resolved = resolve_node_target(
                tgt,
                &resolved_nsets,
                &mesh.external_ids,
                mpc.file.as_deref(),
                mpc.line,
                "*MPC",
            )?;
            nodes.extend(resolved);
        }
        match mpc.mpc_type.as_str() {
            "PIN" => {
                if nodes.len() >= 2 {
                    let (n1, n2) = (nodes[0], nodes[1]);
                    for dof in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
                        equation_rows.push(LinearConstraintRow {
                            id: ConstraintId(next_constraint_row_id),
                            kind: ConstraintRowKind::InternalMpc,
                            terms: vec![
                                ConstraintTerm { node: n1, dof, coeff: 1.0 },
                                ConstraintTerm { node: n2, dof, coeff: -1.0 },
                            ],
                            rhs: 0.0,
                            label: Some("MPC_PIN".to_string()),
                        });
                        next_constraint_row_id += 1;
                    }
                }
            }
            "TIE" => {
                if nodes.len() >= 2 {
                    let (n1, n2) = (nodes[0], nodes[1]);
                    let dofs: &[DofKind] = if has_6dof_elems {
                        &[DofKind::Tx, DofKind::Ty, DofKind::Tz, DofKind::Rx, DofKind::Ry, DofKind::Rz]
                    } else {
                        &[DofKind::Tx, DofKind::Ty, DofKind::Tz]
                    };
                    for &dof in dofs {
                        equation_rows.push(LinearConstraintRow {
                            id: ConstraintId(next_constraint_row_id),
                            kind: ConstraintRowKind::InternalMpc,
                            terms: vec![
                                ConstraintTerm { node: n1, dof, coeff: 1.0 },
                                ConstraintTerm { node: n2, dof, coeff: -1.0 },
                            ],
                            rhs: 0.0,
                            label: Some("MPC_TIE".to_string()),
                        });
                        next_constraint_row_id += 1;
                    }
                }
            }
            "BEAM" => {
                // Linearized inextensible rigid link along d = x_b - x_a: d · (u_b - u_a) = 0
                if nodes.len() >= 2 {
                    let (n1, n2) = (nodes[0], nodes[1]);
                    let d = sub3(mesh.coords[n2.0], mesh.coords[n1.0]);
                    if let Some(dir) = normalize3(d) {
                        let mut terms = Vec::with_capacity(6);
                        for (k, dof) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
                            if dir[k].abs() > 1e-15 {
                                terms.push(ConstraintTerm { node: n2, dof: *dof, coeff: dir[k] });
                                terms.push(ConstraintTerm { node: n1, dof: *dof, coeff: -dir[k] });
                            }
                        }
                        if !terms.is_empty() {
                            equation_rows.push(LinearConstraintRow {
                                id: ConstraintId(next_constraint_row_id),
                                kind: ConstraintRowKind::InternalMpc,
                                terms,
                                rhs: 0.0,
                                label: Some("MPC_BEAM".to_string()),
                            });
                            next_constraint_row_id += 1;
                        }
                    }
                }
            }
            "STRAIGHT" => {
                // Linearized collinearity: intermediate nodes stay on segment (n_first, n_last).
                if nodes.len() >= 3 {
                    let na = nodes[0];
                    let nb = *nodes.last().unwrap();
                    let pa = mesh.coords[na.0];
                    let pb = mesh.coords[nb.0];
                    let ab = sub3(pb, pa);
                    let len = (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]).sqrt();
                    if let Some(e1) = normalize3(ab) {
                        let trial = if e1[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                        let e2 = normalize3(cross3(e1, trial)).unwrap();
                        let e3 = cross3(e1, e2);
                        for &nk in &nodes[1..nodes.len() - 1] {
                            let pk = mesh.coords[nk.0];
                            let ak = sub3(pk, pa);
                            let s = (ak[0] * e1[0] + ak[1] * e1[1] + ak[2] * e1[2]) / len.max(1e-15);
                            for tvec in [e2, e3] {
                                let mut terms = Vec::new();
                                for (k, dof) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
                                    if tvec[k].abs() > 1e-15 {
                                        terms.push(ConstraintTerm { node: nk, dof: *dof, coeff: tvec[k] });
                                        terms.push(ConstraintTerm { node: na, dof: *dof, coeff: -(1.0 - s) * tvec[k] });
                                        terms.push(ConstraintTerm { node: nb, dof: *dof, coeff: -s * tvec[k] });
                                    }
                                }
                                if !terms.is_empty() {
                                    equation_rows.push(LinearConstraintRow {
                                        id: ConstraintId(next_constraint_row_id),
                                        kind: ConstraintRowKind::InternalMpc,
                                        terms,
                                        rhs: 0.0,
                                        label: Some("MPC_STRAIGHT".to_string()),
                                    });
                                    next_constraint_row_id += 1;
                                }
                            }
                        }
                    }
                }
            }
            "PLANE" => {
                // Linearized coplanarity: nodes[3..] remain on plane defined by nodes[0..3].
                if nodes.len() >= 4 {
                    let (n0, n1, n2) = (nodes[0], nodes[1], nodes[2]);
                    let p0 = mesh.coords[n0.0];
                    let p1 = mesh.coords[n1.0];
                    let p2 = mesh.coords[n2.0];
                    let v1 = sub3(p1, p0);
                    let v2 = sub3(p2, p0);
                    if let Some(normal) = normalize3(cross3(v1, v2)) {
                        let d11 = v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2];
                        let d12 = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
                        let d22 = v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2];
                        let det = d11 * d22 - d12 * d12;
                        if det.abs() > 1e-24 {
                            for &nk in &nodes[3..] {
                                let pk = sub3(mesh.coords[nk.0], p0);
                                let b1 = pk[0] * v1[0] + pk[1] * v1[1] + pk[2] * v1[2];
                                let b2 = pk[0] * v2[0] + pk[1] * v2[1] + pk[2] * v2[2];
                                let alpha = (d22 * b1 - d12 * b2) / det;
                                let beta = (d11 * b2 - d12 * b1) / det;
                                let gamma = 1.0 - alpha - beta;
                                let mut terms = Vec::new();
                                for (k, dof) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
                                    if normal[k].abs() > 1e-15 {
                                        terms.push(ConstraintTerm { node: nk, dof: *dof, coeff: normal[k] });
                                        terms.push(ConstraintTerm { node: n0, dof: *dof, coeff: -gamma * normal[k] });
                                        terms.push(ConstraintTerm { node: n1, dof: *dof, coeff: -alpha * normal[k] });
                                        terms.push(ConstraintTerm { node: n2, dof: *dof, coeff: -beta * normal[k] });
                                    }
                                }
                                if !terms.is_empty() {
                                    equation_rows.push(LinearConstraintRow {
                                        id: ConstraintId(next_constraint_row_id),
                                        kind: ConstraintRowKind::InternalMpc,
                                        terms,
                                        rhs: 0.0,
                                        label: Some("MPC_PLANE".to_string()),
                                    });
                                    next_constraint_row_id += 1;
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // --- Resolve *COUPLING (*KINEMATIC -> RBE2, *DISTRIBUTING -> RBE3) ---
    let mut coupling_specs: Vec<CouplingConstraintSpec> = Vec::with_capacity(raw_couplings.len());
    for (c_idx, rc) in raw_couplings.iter().enumerate() {
        let ref_node = if let Ok(ext_nid) = rc.ref_node_target.parse::<i64>() {
            mesh.external_ids.internal_node_id(ext_nid).ok_or_else(|| {
                DeckError::parse_error(
                    rc.file.as_deref(),
                    rc.line,
                    Some("*COUPLING"),
                    format!("*COUPLING `{}` references undefined REF NODE {ext_nid}", rc.name),
                )
            })?
        } else {
            let nset_key = rc.ref_node_target.to_ascii_uppercase();
            resolved_nsets
                .get(&nset_key)
                .and_then(|s| s.iter().next().copied())
                .ok_or_else(|| {
                    DeckError::parse_error(
                        rc.file.as_deref(),
                        rc.line,
                        Some("*COUPLING"),
                        format!(
                            "*COUPLING `{}` references undefined REF NODE NSET `{}`",
                            rc.name, rc.ref_node_target
                        ),
                    )
                })?
        };

        let s_key = rc.surface.to_ascii_uppercase();
        let mut surf_nodes_set: BTreeSet<NodeId> = BTreeSet::new();
        if let Some(entries) = raw_node_surfaces.get(&s_key) {
            for entry in entries {
                if let Ok(ext_nid) = entry.parse::<i64>() {
                    if let Some(nid) = mesh.external_ids.internal_node_id(ext_nid) {
                        surf_nodes_set.insert(nid);
                    }
                } else if let Some(ns) = resolved_nsets.get(&entry.to_ascii_uppercase()) {
                    surf_nodes_set.extend(ns.iter().copied());
                }
            }
        } else if let Some(face_pairs) = raw_surfaces.get(&s_key) {
            for (target, face_idx) in face_pairs {
                let target_eids: Vec<i64> = if let Ok(ext_eid) = target.parse::<i64>() {
                    vec![ext_eid]
                } else {
                    resolved_elsets_ext
                        .get(&target.to_ascii_uppercase())
                        .cloned()
                        .unwrap_or_default()
                };
                for ext_eid in target_eids {
                    if let Some(eid) = mesh.external_ids.internal_elem_id(ext_eid) {
                        for block in &mesh.blocks {
                            if let Some(pos) = block.elem_ids.iter().position(|&id| id == eid) {
                                let conn = block.nodes_of(pos);
                                if let Some(lf) = block.cell_type.canonical_faces().get(*face_idx) {
                                    for &loc in *lf {
                                        surf_nodes_set.insert(conn[loc]);
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
            }
        } else if let Some(ns) = resolved_nsets.get(&s_key) {
            surf_nodes_set.extend(ns.iter().copied());
        } else {
            return Err(DeckError::parse_error(
                rc.file.as_deref(),
                rc.line,
                Some("*COUPLING"),
                format!("*COUPLING `{}` references undefined SURFACE/NSET `{}`", rc.name, rc.surface),
            ));
        }
        surf_nodes_set.remove(&ref_node);
        let surface_nodes: Vec<NodeId> = surf_nodes_set.into_iter().collect();
        if surface_nodes.is_empty() {
            continue;
        }

        let max_mesh_dim = mesh
            .blocks
            .iter()
            .map(|b| b.cell_type.dimension())
            .max()
            .unwrap_or(3);
        let mut coupled_dofs: Vec<DofKind> = Vec::new();
        if rc.dof_ranges.is_empty() {
            if max_mesh_dim <= 2 {
                coupled_dofs.extend([DofKind::Tx, DofKind::Ty, DofKind::Rz]);
            } else {
                coupled_dofs.extend([
                    DofKind::Tx,
                    DofKind::Ty,
                    DofKind::Tz,
                    DofKind::Rx,
                    DofKind::Ry,
                    DofKind::Rz,
                ]);
            }
        } else {
            let mut seen = BTreeSet::new();
            for &(d1, d2) in &rc.dof_ranges {
                for code in d1.min(d2)..=d1.max(d2) {
                    let dk = match code {
                        1 => DofKind::Tx,
                        2 => DofKind::Ty,
                        3 => DofKind::Tz,
                        4 => DofKind::Rx,
                        5 => DofKind::Ry,
                        6 => DofKind::Rz,
                        _ => continue,
                    };
                    if seen.insert(dk) {
                        coupled_dofs.push(dk);
                    }
                }
            }
        }

        let kind = rc.kind.unwrap_or(CouplingKind::Kinematic);
        let weights = vec![1.0; surface_nodes.len()];

        match kind {
            CouplingKind::Kinematic => {
                // Exact RBE2 rigid kinematic coupling: u_s = u_ref + θ_ref × (x_s - x_ref)
                let p_ref = mesh.coords[ref_node.0];
                let has_rx = coupled_dofs.contains(&DofKind::Rx);
                let has_ry = coupled_dofs.contains(&DofKind::Ry);
                let has_rz = coupled_dofs.contains(&DofKind::Rz);
                for &sn in &surface_nodes {
                    let ps = mesh.coords[sn.0];
                    let r = [ps[0] - p_ref[0], ps[1] - p_ref[1], ps[2] - p_ref[2]];
                    if coupled_dofs.contains(&DofKind::Tx) {
                        let mut terms = vec![
                            ConstraintTerm { node: sn, dof: DofKind::Tx, coeff: 1.0 },
                            ConstraintTerm { node: ref_node, dof: DofKind::Tx, coeff: -1.0 },
                        ];
                        if has_ry && r[2].abs() > 1e-15 {
                            terms.push(ConstraintTerm { node: ref_node, dof: DofKind::Ry, coeff: -r[2] });
                        }
                        if has_rz && r[1].abs() > 1e-15 {
                            terms.push(ConstraintTerm { node: ref_node, dof: DofKind::Rz, coeff: r[1] });
                        }
                        equation_rows.push(LinearConstraintRow {
                            id: ConstraintId(next_constraint_row_id),
                            kind: ConstraintRowKind::InternalMpc,
                            terms,
                            rhs: 0.0,
                            label: Some(format!("COUPLING_KINEMATIC:{}", rc.name)),
                        });
                        next_constraint_row_id += 1;
                    }
                    if coupled_dofs.contains(&DofKind::Ty) {
                        let mut terms = vec![
                            ConstraintTerm { node: sn, dof: DofKind::Ty, coeff: 1.0 },
                            ConstraintTerm { node: ref_node, dof: DofKind::Ty, coeff: -1.0 },
                        ];
                        if has_rx && r[2].abs() > 1e-15 {
                            terms.push(ConstraintTerm { node: ref_node, dof: DofKind::Rx, coeff: r[2] });
                        }
                        if has_rz && r[0].abs() > 1e-15 {
                            terms.push(ConstraintTerm { node: ref_node, dof: DofKind::Rz, coeff: -r[0] });
                        }
                        equation_rows.push(LinearConstraintRow {
                            id: ConstraintId(next_constraint_row_id),
                            kind: ConstraintRowKind::InternalMpc,
                            terms,
                            rhs: 0.0,
                            label: Some(format!("COUPLING_KINEMATIC:{}", rc.name)),
                        });
                        next_constraint_row_id += 1;
                    }
                    if coupled_dofs.contains(&DofKind::Tz) && max_mesh_dim >= 3 {
                        let mut terms = vec![
                            ConstraintTerm { node: sn, dof: DofKind::Tz, coeff: 1.0 },
                            ConstraintTerm { node: ref_node, dof: DofKind::Tz, coeff: -1.0 },
                        ];
                        if has_rx && r[1].abs() > 1e-15 {
                            terms.push(ConstraintTerm { node: ref_node, dof: DofKind::Rx, coeff: -r[1] });
                        }
                        if has_ry && r[0].abs() > 1e-15 {
                            terms.push(ConstraintTerm { node: ref_node, dof: DofKind::Ry, coeff: r[0] });
                        }
                        equation_rows.push(LinearConstraintRow {
                            id: ConstraintId(next_constraint_row_id),
                            kind: ConstraintRowKind::InternalMpc,
                            terms,
                            rhs: 0.0,
                            label: Some(format!("COUPLING_KINEMATIC:{}", rc.name)),
                        });
                        next_constraint_row_id += 1;
                    }
                }
            }
            CouplingKind::Distributing => {
                // Exact RBE3 weighted distributing coupling via shared nastran::rbe3 machinery!
                let trans_dofs: &[DofKind] = if max_mesh_dim <= 2 {
                    &[DofKind::Tx, DofKind::Ty]
                } else {
                    &[DofKind::Tx, DofKind::Ty, DofKind::Tz]
                };
                let mut indep = Vec::with_capacity(surface_nodes.len() * trans_dofs.len());
                for (&sn, &w) in surface_nodes.iter().zip(weights.iter()) {
                    for &dk in trans_dofs {
                        indep.push(Rbe3Entry {
                            node: sn,
                            dof: dk,
                            weight: w,
                        });
                    }
                }
                let rbe3_rows = expand_rbe3_to_mpc_rows(
                    &mesh,
                    (c_idx + 1) as i64,
                    ref_node,
                    &coupled_dofs,
                    &indep,
                    &mut next_constraint_row_id,
                    rc.file.as_deref(),
                    rc.line,
                )?;
                equation_rows.extend(rbe3_rows);
            }
        }

        coupling_specs.push(CouplingConstraintSpec {
            name: rc.name.clone(),
            ref_node,
            surface_nodes,
            weights,
            kind,
            weight_method: rc.weight_method,
            dofs: coupled_dofs,
        });
    }

    // --- Resolve *ELEMENT, TYPE=DCOUP3D + *DISTRIBUTING COUPLING (exact RBE3) ---
    let dcoup_mesh_dim = mesh
        .blocks
        .iter()
        .map(|b| b.cell_type.dimension())
        .max()
        .unwrap_or(3);
    for (dc_idx, rdc) in raw_dist_couplings.iter().enumerate() {
        let key = rdc.elset.to_ascii_uppercase();
        let matching_dcoup: Vec<&RawDcoup3dElement> = if let Ok(ext_eid) = rdc.elset.parse::<i64>()
        {
            raw_dcoup3d_elems
                .iter()
                .filter(|d| d.eid == ext_eid)
                .collect()
        } else {
            let elset_eids = resolved_elsets_ext.get(&key);
            raw_dcoup3d_elems
                .iter()
                .filter(|d| {
                    d.elset
                        .as_deref()
                        .is_some_and(|e| e.eq_ignore_ascii_case(&rdc.elset))
                        || elset_eids.is_some_and(|ids| ids.contains(&d.eid))
                })
                .collect()
        };
        if matching_dcoup.is_empty() {
            return Err(DeckError::parse_error(
                rdc.file.as_deref(),
                rdc.line,
                Some("*DISTRIBUTING COUPLING"),
                format!(
                    "*DISTRIBUTING COUPLING references undefined DCOUP3D ELSET `{}`",
                    rdc.elset
                ),
            ));
        }

        let mut cloud_nodes: Vec<NodeId> = Vec::new();
        let mut cloud_weights: Vec<f64> = Vec::new();
        for (target, weight) in &rdc.entries {
            let resolved = resolve_node_target(
                target,
                &resolved_nsets,
                &mesh.external_ids,
                rdc.file.as_deref(),
                rdc.line,
                "*DISTRIBUTING COUPLING",
            )?;
            for nid in resolved {
                if !cloud_nodes.contains(&nid) {
                    cloud_nodes.push(nid);
                    cloud_weights.push(*weight);
                }
            }
        }
        if cloud_nodes.is_empty() {
            return Err(DeckError::parse_error(
                rdc.file.as_deref(),
                rdc.line,
                Some("*DISTRIBUTING COUPLING"),
                format!(
                    "*DISTRIBUTING COUPLING `{}` has no coupling nodes",
                    rdc.elset
                ),
            ));
        }

        let trans_dofs: &[DofKind] = if dcoup_mesh_dim <= 2 {
            &[DofKind::Tx, DofKind::Ty]
        } else {
            &[DofKind::Tx, DofKind::Ty, DofKind::Tz]
        };
        let coupled_dofs: Vec<DofKind> = if dcoup_mesh_dim <= 2 {
            vec![DofKind::Tx, DofKind::Ty, DofKind::Rz]
        } else {
            vec![
                DofKind::Tx,
                DofKind::Ty,
                DofKind::Tz,
                DofKind::Rx,
                DofKind::Ry,
                DofKind::Rz,
            ]
        };

        for dc in matching_dcoup {
            let ref_node = mesh
                .external_ids
                .internal_node_id(dc.ref_node_ext)
                .ok_or_else(|| {
                    DeckError::parse_error(
                        dc.file.as_deref(),
                        dc.line,
                        Some("*ELEMENT(DCOUP3D)"),
                        format!(
                            "DCOUP3D element {} references undefined node {}",
                            dc.eid, dc.ref_node_ext
                        ),
                    )
                })?;
            let mut indep = Vec::with_capacity(cloud_nodes.len() * trans_dofs.len());
            for (&sn, &w) in cloud_nodes.iter().zip(cloud_weights.iter()) {
                if sn == ref_node {
                    continue;
                }
                for &dk in trans_dofs {
                    indep.push(Rbe3Entry {
                        node: sn,
                        dof: dk,
                        weight: w,
                    });
                }
            }
            let rbe3_rows = expand_rbe3_to_mpc_rows(
                &mesh,
                dc.eid.max((coupling_specs.len() + dc_idx + 1) as i64),
                ref_node,
                &coupled_dofs,
                &indep,
                &mut next_constraint_row_id,
                rdc.file.as_deref(),
                rdc.line,
            )?;
            equation_rows.extend(rbe3_rows);
            coupling_specs.push(CouplingConstraintSpec {
                name: format!("DCOUP3D:{}:{}", rdc.elset, dc.eid),
                ref_node,
                surface_nodes: cloud_nodes.clone(),
                weights: cloud_weights.clone(),
                kind: CouplingKind::Distributing,
                weight_method: CouplingWeightMethod::Uniform,
                dofs: coupled_dofs.clone(),
            });
        }
    }

    // --- Resolve *INITIAL CONDITIONS, TYPE=STRESS ---
    let mut initial_stresses: BTreeMap<ElemId, fem_ir::Stress> = BTreeMap::new();
    for ris in &raw_init_stresses {
        if let Ok(ext_eid) = ris.target.parse::<i64>() {
            let eid = mesh
                .external_ids
                .internal_elem_id(ext_eid)
                .ok_or_else(|| {
                    DeckError::parse_error(
                        ris.file.as_deref(),
                        ris.line,
                        Some("*INITIAL CONDITIONS,TYPE=STRESS"),
                        format!(
                            "*INITIAL CONDITIONS,TYPE=STRESS references undefined element {ext_eid}"
                        ),
                    )
                })?;
            initial_stresses.insert(eid, ris.stress);
        } else {
            let key = ris.target.to_ascii_uppercase();
            let eids = resolved_elsets_ext.get(&key).ok_or_else(|| {
                DeckError::parse_error(
                    ris.file.as_deref(),
                    ris.line,
                    Some("*INITIAL CONDITIONS,TYPE=STRESS"),
                    format!(
                        "*INITIAL CONDITIONS,TYPE=STRESS references undefined ELSET `{}`",
                        ris.target
                    ),
                )
            })?;
            for &ext_eid in eids {
                if let Some(eid) = mesh.external_ids.internal_elem_id(ext_eid) {
                    initial_stresses.insert(eid, ris.stress);
                }
            }
        }
    }

    // --- Resolve Sequential Steps with OP=MOD (Inherit) vs OP=NEW (Replace / Clear) ---
    let mut active_bcs: BTreeMap<(NodeId, DofKind), f64> = BTreeMap::new();
    apply_boundaries(
        &mut active_bcs,
        &base_boundaries,
        &resolved_nsets,
        &mesh.external_ids,
    )?;

    let mut active_cloads: BTreeMap<(NodeId, DofKind), f64> = BTreeMap::new();
    let mut active_tractions: Vec<SurfaceTraction> = Vec::new();
    let mut active_body_forces: Vec<BodyForce> = Vec::new();
    let mut active_temps: BTreeMap<NodeId, f64> = BTreeMap::new();

    let mut constraint_sets: BTreeMap<u32, ConstraintSet> = BTreeMap::new();
    let mut load_sets: BTreeMap<u32, LoadSet> = BTreeMap::new();
    let mut thermal_load_sets: BTreeMap<u32, ThermalLoadSet> = BTreeMap::new();
    let mut eigen_methods: BTreeMap<u32, EigenMethodSpec> = BTreeMap::new();
    let mut seq_steps: Vec<SequentialStep> = Vec::new();
    let mut step_procedures: Vec<StepProcedure> = Vec::new();

    let mut next_cset_id = 1u32;
    let mut next_lset_id = 1u32;
    let mut next_tset_id = 1u32;
    let mut prev_cset_id: Option<u32> = None;
    let mut prev_lset_id: Option<u32> = None;
    let mut prev_tset_id: Option<u32> = None;

    // Resolve optional *INITIAL CONDITIONS, TYPE=TEMPERATURE into a ThermalLoadSet.
    let temp_init_set_id: Option<u32> = if init_temps.is_empty() {
        None
    } else {
        let mut init_map: BTreeMap<NodeId, f64> = BTreeMap::new();
        for ts in &init_temps {
            let nodes = resolve_node_target(
                &ts.target,
                &resolved_nsets,
                &mesh.external_ids,
                ts.file.as_deref(),
                ts.line,
                "*INITIAL CONDITIONS",
            )?;
            for nid in nodes {
                init_map.insert(nid, ts.temp);
            }
        }
        let tid = next_tset_id;
        next_tset_id += 1;
        thermal_load_sets.insert(
            tid,
            ThermalLoadSet {
                id: tid,
                name: "INIT_TEMP".to_string(),
                default_temp: None,
                nodal_temps: init_map,
                shell_temp_gradients: BTreeMap::new(),
            },
        );
        Some(tid)
    };

    // Synthesize a single default step if the deck defines geometry/BCs without *STEP.
    let steps_to_process = if raw_steps.is_empty() {
        vec![RawStep {
            name: "STEP_1".to_string(),
            procedure: StepProcedure::Static,
            boundary_ops: Vec::new(),
            cload_ops: Vec::new(),
            dload_ops: Vec::new(),
            temp_ops: Vec::new(),
        }]
    } else {
        raw_steps
    };

    for (step_idx, raw_step) in steps_to_process.iter().enumerate() {
        let step_id = (step_idx + 1) as u32;
        let parent_step_id = if step_idx == 0 {
            None
        } else {
            Some(step_idx as u32)
        };

        // --- Boundaries (OP=MOD vs OP=NEW) ---
        let (constraint_policy, constraint_set_id) = if raw_step.boundary_ops.is_empty() {
            if step_idx == 0 {
                // First step inherits model-level base BCs + equations.
                if active_bcs.is_empty() && equation_rows.is_empty() {
                    (StepInheritance::Inherit, None)
                } else {
                    let cid = next_cset_id;
                    next_cset_id += 1;
                    let cs = build_constraint_set(
                        cid,
                        format!("{}_BC", raw_step.name),
                        &active_bcs,
                        &equation_rows,
                        &mut next_constraint_row_id,
                    );
                    constraint_sets.insert(cid, cs);
                    prev_cset_id = Some(cid);
                    (StepInheritance::Replace, Some(cid))
                }
            } else {
                (StepInheritance::Inherit, prev_cset_id)
            }
        } else {
            let mut saw_new = false;
            for (op, specs) in &raw_step.boundary_ops {
                if *op == OpMode::New {
                    saw_new = true;
                    active_bcs.clear();
                }
                apply_boundaries(&mut active_bcs, specs, &resolved_nsets, &mesh.external_ids)?;
            }
            let policy = if saw_new && active_bcs.is_empty() {
                StepInheritance::Clear
            } else if saw_new {
                StepInheritance::Replace
            } else {
                StepInheritance::Inherit
            };
            let cid_opt = if active_bcs.is_empty() && equation_rows.is_empty() {
                None
            } else {
                let cid = next_cset_id;
                next_cset_id += 1;
                let cs = build_constraint_set(
                    cid,
                    format!("{}_BC", raw_step.name),
                    &active_bcs,
                    &equation_rows,
                    &mut next_constraint_row_id,
                );
                constraint_sets.insert(cid, cs);
                Some(cid)
            };
            prev_cset_id = cid_opt;
            (policy, cid_opt)
        };

        // --- Loads (*CLOAD / *DLOAD / *DSLOAD with OP=MOD vs OP=NEW) ---
        let has_load_ops = !raw_step.cload_ops.is_empty() || !raw_step.dload_ops.is_empty();
        let (load_policy, load_set_id) = if !has_load_ops {
            (StepInheritance::Inherit, prev_lset_id)
        } else {
            let mut saw_new = false;
            for (op, specs) in &raw_step.cload_ops {
                if *op == OpMode::New {
                    saw_new = true;
                    active_cloads.clear();
                }
                for cl in specs {
                    let nodes = resolve_node_target(
                        &cl.target,
                        &resolved_nsets,
                        &mesh.external_ids,
                        cl.file.as_deref(),
                        cl.line,
                        "*CLOAD",
                    )?;
                    for nid in nodes {
                        active_cloads.insert((nid, cl.dof), cl.value);
                    }
                }
            }
            for (op, specs) in &raw_step.dload_ops {
                if *op == OpMode::New {
                    saw_new = true;
                    active_tractions.clear();
                    active_body_forces.clear();
                }
                for dl in specs {
                    match &dl.kind {
                        RawDloadKind::Pressure {
                            target,
                            face_idx,
                            magnitude,
                        } => {
                            let eids = resolve_elem_target_ext(
                                target,
                                &resolved_elsets_ext,
                                &known_elem_eids,
                                dl.file.as_deref(),
                                dl.line,
                                "*DLOAD",
                            )?;
                            for eid_ext in eids {
                                if let Some((eid, ct, vtk_nodes, _)) = elem_lookup.get(&eid_ext) {
                                    let n_out = face_outward_normal(*ct, vtk_nodes, *face_idx, &mesh.coords);
                                    // Abaqus positive pressure acts inward (-n_out).
                                    active_tractions.push(SurfaceTraction {
                                        elem: *eid,
                                        face_idx: *face_idx,
                                        traction: [
                                            -magnitude * n_out[0],
                                            -magnitude * n_out[1],
                                            -magnitude * n_out[2],
                                        ],
                                    });
                                }
                            }
                        }
                        RawDloadKind::SurfacePressure { surface, magnitude } => {
                            let key = surface.to_ascii_uppercase();
                            let pairs = raw_surfaces.get(&key).ok_or_else(|| {
                                DeckError::parse_error(
                                    dl.file.as_deref(),
                                    dl.line,
                                    Some("*DSLOAD"),
                                    format!("*DSLOAD references undefined *SURFACE `{surface}`"),
                                )
                            })?;
                            for (target, face_idx) in pairs {
                                let eids = resolve_elem_target_ext(
                                    target,
                                    &resolved_elsets_ext,
                                    &known_elem_eids,
                                    dl.file.as_deref(),
                                    dl.line,
                                    "*DSLOAD",
                                )?;
                                for eid_ext in eids {
                                    if let Some((eid, ct, vtk_nodes, _)) = elem_lookup.get(&eid_ext) {
                                        let n_out = face_outward_normal(*ct, vtk_nodes, *face_idx, &mesh.coords);
                                        active_tractions.push(SurfaceTraction {
                                            elem: *eid,
                                            face_idx: *face_idx,
                                            traction: [
                                                -magnitude * n_out[0],
                                                -magnitude * n_out[1],
                                                -magnitude * n_out[2],
                                            ],
                                        });
                                    }
                                }
                            }
                        }
                        RawDloadKind::Gravity {
                            target,
                            magnitude,
                            dir,
                        } => {
                            let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
                            let unit = if norm > 1e-15 {
                                [dir[0] / norm, dir[1] / norm, dir[2] / norm]
                            } else {
                                [0.0, 0.0, 0.0]
                            };
                            let accel = [
                                magnitude * unit[0],
                                magnitude * unit[1],
                                magnitude * unit[2],
                            ];
                            let mut target_pids = BTreeSet::new();
                            if target.is_empty() {
                                target_pids.extend(properties.keys().copied());
                            } else {
                                let eids = resolve_elem_target_ext(
                                    target,
                                    &resolved_elsets_ext,
                                    &known_elem_eids,
                                    dl.file.as_deref(),
                                    dl.line,
                                    "*DLOAD",
                                )?;
                                for eid_ext in eids {
                                    if let Some(&(_, _, _, pid)) = elem_lookup.get(&eid_ext) {
                                        target_pids.insert(pid);
                                    }
                                }
                            }
                            for pid in target_pids {
                                let rho = properties
                                    .get(&pid)
                                    .and_then(|p| materials.get(&p.material_id))
                                    .and_then(|m| m.params.get("rho").copied())
                                    .unwrap_or(0.0);
                                active_body_forces.push(BodyForce {
                                    property_id: Some(pid),
                                    force_per_vol: [
                                        rho * accel[0],
                                        rho * accel[1],
                                        rho * accel[2],
                                    ],
                                });
                            }
                        }
                    }
                }
            }

            let is_empty = active_cloads.is_empty()
                && active_tractions.is_empty()
                && active_body_forces.is_empty();
            let policy = if saw_new && is_empty {
                StepInheritance::Clear
            } else if saw_new {
                StepInheritance::Replace
            } else {
                StepInheritance::Inherit
            };
            let lid_opt = if is_empty {
                None
            } else {
                let lid = next_lset_id;
                next_lset_id += 1;
                // Finding I4: In Abaqus/CalculiX, `*CLOAD` on a node with `*TRANSFORM` is given
                // in that node's local transformed frame (`e_r, e_theta, e_z` for TYPE=C, or local
                // `e1, e2, e3` for TYPE=R). Rotate to global Cartesian coordinates for `CaseIR`!
                let nodal_loads = build_global_cloads(&active_cloads, &mesh);
                load_sets.insert(
                    lid,
                    LoadSet {
                        id: lid,
                        name: format!("{}_LOAD", raw_step.name),
                        nodal_loads,
                        tractions: active_tractions.clone(),
                        varying_tractions: Vec::new(),
                        body_forces: active_body_forces.clone(),
                        line_loads: Vec::new(),
                        mass_gravity_accelerations: Vec::new(),
                        rotational_loads: Vec::new(),
                    },
                );
                Some(lid)
            };
            prev_lset_id = lid_opt;
            (policy, lid_opt)
        };

        // --- Thermal loads (*TEMPERATURE with OP=MOD vs OP=NEW) ---
        let temp_load_set_id = if raw_step.temp_ops.is_empty() {
            prev_tset_id
        } else {
            for (op, specs) in &raw_step.temp_ops {
                if *op == OpMode::New {
                    active_temps.clear();
                }
                for ts in specs {
                    let nodes = resolve_node_target(
                        &ts.target,
                        &resolved_nsets,
                        &mesh.external_ids,
                        ts.file.as_deref(),
                        ts.line,
                        "*TEMPERATURE",
                    )?;
                    for nid in nodes {
                        active_temps.insert(nid, ts.temp);
                    }
                }
            }
            let tid_opt = if active_temps.is_empty() {
                None
            } else {
                let tid = next_tset_id;
                next_tset_id += 1;
                thermal_load_sets.insert(
                    tid,
                    ThermalLoadSet {
                        id: tid,
                        name: format!("{}_TEMP", raw_step.name),
                        default_temp: None,
                        nodal_temps: active_temps.clone(),
                        shell_temp_gradients: BTreeMap::new(),
                    },
                );
                Some(tid)
            };
            prev_tset_id = tid_opt;
            tid_opt
        };

        step_procedures.push(raw_step.procedure);
        seq_steps.push(SequentialStep {
            id: step_id,
            name: raw_step.name.clone(),
            parent_step_id,
            load_policy,
            load_set_id,
            constraint_policy,
            constraint_set_id,
            temp_load_set_id,
            temp_init_set_id: if temp_load_set_id.is_some() {
                temp_init_set_id
            } else {
                None
            },
        });
    }

    // Determine effective SolutionType & AnalysisSequence for *FREQUENCY (SOL 103),
    // *BUCKLE (SOL 105), *DYNAMIC (SOL 109 / nonlinear SOL 106), *PLASTIC (SOL 106), or default *STATIC (SOL 101).
    let mut sol_type = SolutionType::Static101;
    let mut coupled_mass = false;
    let mut tsteps: BTreeMap<u32, TstepSpec> = BTreeMap::new();
    let mut table_d1s: BTreeMap<u32, TableD1> = BTreeMap::new();
    let mut darea_loads: Vec<DareaLoad> = Vec::new();
    let mut tload1s: Vec<Tload1> = Vec::new();
    let analysis = if let Some((idx, proc)) = step_procedures.iter().enumerate().find(|(_, p)| {
        matches!(
            p,
            StepProcedure::Frequency { .. }
                | StepProcedure::Buckle { .. }
                | StepProcedure::Dynamic { .. }
        )
    }) {
        let st = &seq_steps[idx];
        match *proc {
            StepProcedure::Dynamic { dt, total_time } => {
                if effective_nlgeom || has_plastic_material || !raw_contact_pairs.is_empty() {
                    sol_type = SolutionType::NonlinearStatic106;
                    AnalysisSequence::SequentialSteps(seq_steps)
                } else {
                    sol_type = SolutionType::DirectTransient109;
                    coupled_mass = true;
                    let n_steps = ((total_time / dt).round() as usize).max(1);
                    tsteps.insert(
                        1,
                        TstepSpec {
                            sid: 1,
                            segments: vec![(n_steps, dt, 1)],
                        },
                    );
                    table_d1s.insert(
                        1,
                        TableD1 {
                            id: 1,
                            x_axis: TableInterpMode::Linear,
                            y_axis: TableInterpMode::Linear,
                            points: vec![(0.0, 1.0), (total_time.max(dt) * 2.0, 1.0)],
                        },
                    );
                    if let Some(lid) = st.load_set_id {
                        if let Some(ls) = load_sets.get(&lid) {
                            for nl in &ls.nodal_loads {
                                darea_loads.push(DareaLoad {
                                    sid: 1,
                                    node_id: nl.node,
                                    dof: nl.dof,
                                    scale: nl.value,
                                });
                            }
                        }
                    }
                    tload1s.push(Tload1 {
                        sid: 1,
                        excite_id: 1,
                        delay: 0.0,
                        load_type: DynamicLoadType::Load,
                        tid: 1,
                    });
                    AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
                        id: 1,
                        name: st.name.clone(),
                        load_set_id: None,
                        constraint_set_id: st.constraint_set_id,
                        temp_load_set_id: None,
                        temp_init_set_id: None,
                        method_id: None,
                        statsub_id: None,
                        frequency_set_id: None,
                        dload_set_id: Some(1),
                        sdamping_set_id: None,
                        loadset_id: None,
                        tstep_set_id: Some(1),
                        nlparm_set_id: None,
                    }])
                }
            }
            StepProcedure::Frequency { nd, v1_hz, v2_hz } => {
                sol_type = SolutionType::NormalModes103;
                coupled_mass = true;
                eigen_methods.insert(
                    1,
                    EigenMethodSpec {
                        id: 1,
                        v1: v1_hz,
                        v2: v2_hz,
                        nd: nd.or(Some(10)),
                        norm: EigenNormSpec::Mass,
                        is_buckling: false,
                    },
                );
                AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
                    id: 1,
                    name: st.name.clone(),
                    load_set_id: None,
                    constraint_set_id: st.constraint_set_id,
                    temp_load_set_id: None,
                    temp_init_set_id: None,
                    method_id: Some(1),
                    statsub_id: None,
                    frequency_set_id: None,
                    dload_set_id: None,
                    sdamping_set_id: None,
                    loadset_id: None,
                    tstep_set_id: None,
                    nlparm_set_id: None,
                }])
            }
            StepProcedure::Buckle { nd } => {
                sol_type = SolutionType::LinearBuckling105;
                eigen_methods.insert(
                    1,
                    EigenMethodSpec {
                        id: 1,
                        v1: None,
                        v2: None,
                        nd: nd.or(Some(10)),
                        norm: EigenNormSpec::Max,
                        is_buckling: true,
                    },
                );
                AnalysisSequence::IndependentCases(vec![
                    IndependentLoadCase {
                        id: 1,
                        name: format!("{}_PRELOAD", st.name),
                        load_set_id: st.load_set_id,
                        constraint_set_id: st.constraint_set_id,
                        temp_load_set_id: st.temp_load_set_id,
                        temp_init_set_id: st.temp_init_set_id,
                        method_id: None,
                        statsub_id: None,
                        frequency_set_id: None,
                        dload_set_id: None,
                        sdamping_set_id: None,
                        loadset_id: None,
                        tstep_set_id: None,
                        nlparm_set_id: None,
                    },
                    IndependentLoadCase {
                        id: 2,
                        name: st.name.clone(),
                        load_set_id: None,
                        constraint_set_id: st.constraint_set_id,
                        temp_load_set_id: None,
                        temp_init_set_id: None,
                        method_id: Some(1),
                        statsub_id: Some(1),
                        frequency_set_id: None,
                        dload_set_id: None,
                        sdamping_set_id: None,
                        loadset_id: None,
                        tstep_set_id: None,
                        nlparm_set_id: None,
                    },
                ])
            }
            StepProcedure::Static => {
                if effective_nlgeom || has_plastic_material || !raw_contact_pairs.is_empty() {
                    sol_type = SolutionType::NonlinearStatic106;
                }
                AnalysisSequence::SequentialSteps(seq_steps)
            }
        }
    } else {
        if effective_nlgeom || has_plastic_material || !raw_contact_pairs.is_empty() {
            sol_type = SolutionType::NonlinearStatic106;
        }
        AnalysisSequence::SequentialSteps(seq_steps)
    };

    // --- Resolve *CONTACT PAIR -> Vec<ContactPairSpec> ---
    let max_e_mat = materials
        .values()
        .filter_map(|m| m.params.get("E").copied())
        .fold(0.0_f64, f64::max);
    let default_auto_penalty = if max_e_mat > 0.0 { 10.0 * max_e_mat } else { 1.0e6 };

    let mut contact_pairs: Vec<ContactPairSpec> = Vec::with_capacity(raw_contact_pairs.len());
    let mut mortar_contact_pairs: Vec<MortarContactPairSpec> = Vec::new();
    for (cp_idx, rcp) in raw_contact_pairs.iter().enumerate() {
        let int_key = rcp.interaction.to_ascii_uppercase();
        let Some(inter) = raw_interactions.get(&int_key) else {
            continue;
        };
        // Resolve slave nodes from node surface, element-face surface, or NSET
        let s_key = rcp.slave_surface.to_ascii_uppercase();
        let mut slave_set: BTreeSet<NodeId> = BTreeSet::new();
        let mut slave_faces_vec: Vec<(ElemId, usize)> = Vec::new();
        let mut areas = BTreeMap::<NodeId, f64>::new();
        let use_areas = rcp.surface_to_surface && inter.normal_penalty.is_some();
        let mut visited = BTreeSet::new();
        if let Some(entries) = raw_node_surfaces.get(&s_key) {
            for entry in entries {
                if let Ok(ext_nid) = entry.parse::<i64>() {
                    if let Some(nid) = mesh.external_ids.internal_node_id(ext_nid) {
                        slave_set.insert(nid);
                    }
                } else if let Some(ns) = resolved_nsets.get(&entry.to_ascii_uppercase()) {
                    slave_set.extend(ns.iter().copied());
                }
            }
        } else if let Some(face_pairs) = raw_surfaces.get(&s_key) {
            for (target, face_idx) in face_pairs {
                let target_eids: Vec<i64> = if let Ok(ext_eid) = target.parse::<i64>() {
                    vec![ext_eid]
                } else {
                    resolved_elsets_ext
                        .get(&target.to_ascii_uppercase())
                        .cloned()
                        .unwrap_or_default()
                };
                for ext_eid in target_eids {
                    if let Some(eid) = mesh.external_ids.internal_elem_id(ext_eid) {
                        slave_faces_vec.push((eid, *face_idx));
                        for block in &mesh.blocks {
                            if let Some(pos) = block.elem_ids.iter().position(|&id| id == eid) {
                                let conn = block.nodes_of(pos);
                                if let Some(local_face) = block.cell_type.canonical_faces().get(*face_idx) {
                                    for &loc in *local_face {
                                        slave_set.insert(conn[loc]);
                                    }
                                    if use_areas && visited.insert((eid, *face_idx)) {
                                        let coords: Vec<_> = local_face.iter()
                                            .map(|&loc| mesh.coords[conn[loc].0]).collect();
                                        let section = &properties[&block.property_id].section;
                                        let weights = crate::quality::contact_reference_areas(&coords, section)
                                            .ok_or_else(|| DeckError::unsupported_physics_blocked(vec![
                                                ReportItem::unsupported_physics("*CONTACT PAIR",
                                                    format!("Cannot integrate reference area of slave element {ext_eid}")),
                                            ]))?;
                                        for (&loc, weight) in local_face.iter().zip(weights) {
                                            *areas.entry(conn[loc]).or_default() += weight;
                                        }
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
            }
        } else if let Some(ns) = resolved_nsets.get(&s_key) {
            slave_set.extend(ns.iter().copied());
        }

        // Resolve master element faces
        let m_key = rcp.master_surface.to_ascii_uppercase();
        let mut master_faces: Vec<(ElemId, usize)> = Vec::new();
        if let Some(face_pairs) = raw_surfaces.get(&m_key) {
            for (target, face_idx) in face_pairs {
                let target_eids: Vec<i64> = if let Ok(ext_eid) = target.parse::<i64>() {
                    vec![ext_eid]
                } else {
                    resolved_elsets_ext
                        .get(&target.to_ascii_uppercase())
                        .cloned()
                        .unwrap_or_default()
                };
                for ext_eid in target_eids {
                    if let Some(eid) = mesh.external_ids.internal_elem_id(ext_eid) {
                        master_faces.push((eid, *face_idx));
                    }
                }
            }
        }

        if use_areas && areas.is_empty() {
            return Err(DeckError::unsupported_physics_blocked(vec![
                ReportItem::unsupported_physics("*CONTACT PAIR",
                    "Surface pressure requires a slave element surface with a known area"),
            ]));
        }
        let pair_name = format!("{}_{}", inter.name, cp_idx + 1);
        let penalty_val = inter.normal_penalty.unwrap_or(default_auto_penalty);
        if rcp.surface_to_surface && !slave_faces_vec.is_empty() && !master_faces.is_empty() {
            mortar_contact_pairs.push(MortarContactPairSpec {
                name: pair_name.clone(),
                slave_faces: slave_faces_vec,
                master_faces: master_faces.clone(),
                formulation: inter.formulation,
                normal_penalty: penalty_val,
                friction_coeff: inter.friction_coeff,
                tangential_penalty: inter.tangential_penalty,
                al_penetration_tol: 1e-9,
                al_max_augments: 25,
                position_tolerance: None,
            });
        }
        contact_pairs.push(ContactPairSpec {
            slave_areas: areas.into_values().collect(),
            name: pair_name,
            slave_nodes: slave_set.into_iter().collect(),
            master: ContactSurfaceSpec::ElementFaces { faces: master_faces },
            formulation: inter.formulation,
            normal_penalty: penalty_val,
            friction_coeff: inter.friction_coeff,
            tangential_penalty: inter.tangential_penalty,
            al_penetration_tol: 1e-9,
            al_max_augments: 25,
        });
    }

    // --- Resolve *TIE -> Vec<TieConstraintSpec> ---
    let mut tie_specs: Vec<TieConstraintSpec> = Vec::with_capacity(raw_ties.len());
    for rt in &raw_ties {
        let s_key = rt.slave_surface.to_ascii_uppercase();
        let mut slave_set: BTreeSet<NodeId> = BTreeSet::new();
        let mut slave_faces: Vec<(ElemId, usize)> = Vec::new();
        if let Some(entries) = raw_node_surfaces.get(&s_key) {
            for entry in entries {
                if let Ok(ext_nid) = entry.parse::<i64>() {
                    if let Some(nid) = mesh.external_ids.internal_node_id(ext_nid) {
                        slave_set.insert(nid);
                    }
                } else if let Some(ns) = resolved_nsets.get(&entry.to_ascii_uppercase()) {
                    slave_set.extend(ns.iter().copied());
                }
            }
        } else if let Some(face_pairs) = raw_surfaces.get(&s_key) {
            for (target, face_idx) in face_pairs {
                let target_eids: Vec<i64> = if let Ok(ext_eid) = target.parse::<i64>() {
                    vec![ext_eid]
                } else {
                    resolved_elsets_ext
                        .get(&target.to_ascii_uppercase())
                        .cloned()
                        .unwrap_or_default()
                };
                for ext_eid in target_eids {
                    if let Some(eid) = mesh.external_ids.internal_elem_id(ext_eid) {
                        slave_faces.push((eid, *face_idx));
                        for block in &mesh.blocks {
                            if let Some(pos) = block.elem_ids.iter().position(|&id| id == eid) {
                                let conn = block.nodes_of(pos);
                                if let Some(local_face) = block.cell_type.canonical_faces().get(*face_idx) {
                                    for &loc in *local_face {
                                        slave_set.insert(conn[loc]);
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
            }
        } else if let Some(ns) = resolved_nsets.get(&s_key) {
            slave_set.extend(ns.iter().copied());
        } else {
            return Err(DeckError::parse_error(
                rt.file.as_deref(),
                rt.line,
                Some("*TIE"),
                format!("*TIE `{}` references undefined slave surface/NSET `{}`", rt.name, rt.slave_surface),
            ));
        }

        let m_key = rt.master_surface.to_ascii_uppercase();
        let mut master_faces: Vec<(ElemId, usize)> = Vec::new();
        if let Some(face_pairs) = raw_surfaces.get(&m_key) {
            for (target, face_idx) in face_pairs {
                let target_eids: Vec<i64> = if let Ok(ext_eid) = target.parse::<i64>() {
                    vec![ext_eid]
                } else {
                    resolved_elsets_ext
                        .get(&target.to_ascii_uppercase())
                        .cloned()
                        .unwrap_or_default()
                };
                for ext_eid in target_eids {
                    if let Some(eid) = mesh.external_ids.internal_elem_id(ext_eid) {
                        master_faces.push((eid, *face_idx));
                    }
                }
            }
        } else {
            return Err(DeckError::parse_error(
                rt.file.as_deref(),
                rt.line,
                Some("*TIE"),
                format!("*TIE `{}` references undefined master element *SURFACE `{}`", rt.name, rt.master_surface),
            ));
        }

        tie_specs.push(TieConstraintSpec {
            name: rt.name.clone(),
            slave_nodes: slave_set.into_iter().collect(),
            slave_faces,
            master: TieMasterSurface::ElementFaces { faces: master_faces },
            position_tolerance: rt.position_tolerance,
            coupled_dofs: Vec::new(),
        });
    }

    // --- Resolve *PRE-TENSION SECTION -> Vec<PreTensionSectionSpec> ---
    let mut pretension_specs: Vec<PreTensionSectionSpec> =
        Vec::with_capacity(raw_pretensions.len());
    for rp in &raw_pretensions {
        let ref_node = if let Ok(ext_nid) = rp.ref_node_target.parse::<i64>() {
            mesh.external_ids.internal_node_id(ext_nid).ok_or_else(|| {
                DeckError::parse_error(
                    rp.file.as_deref(),
                    rp.line,
                    Some("*PRE-TENSION SECTION"),
                    format!(
                        "*PRE-TENSION SECTION `{}` references undefined NODE {ext_nid}",
                        rp.name
                    ),
                )
            })?
        } else {
            let nset_key = rp.ref_node_target.to_ascii_uppercase();
            resolved_nsets
                .get(&nset_key)
                .and_then(|s| s.iter().next().copied())
                .ok_or_else(|| {
                    DeckError::parse_error(
                        rp.file.as_deref(),
                        rp.line,
                        Some("*PRE-TENSION SECTION"),
                        format!(
                            "*PRE-TENSION SECTION `{}` references undefined NODE NSET `{}`",
                            rp.name, rp.ref_node_target
                        ),
                    )
                })?
        };
        let mut surface_faces: Vec<(ElemId, usize)> = Vec::new();
        let mut section_nodes_set: BTreeSet<NodeId> = BTreeSet::new();
        if let Some(ref surf_name) = rp.surface {
            let s_key = surf_name.to_ascii_uppercase();
            if let Some(face_pairs) = raw_surfaces.get(&s_key) {
                for (target, face_idx) in face_pairs {
                    let target_eids: Vec<i64> = if let Ok(ext_eid) = target.parse::<i64>() {
                        vec![ext_eid]
                    } else {
                        resolved_elsets_ext
                            .get(&target.to_ascii_uppercase())
                            .cloned()
                            .unwrap_or_default()
                    };
                    for ext_eid in target_eids {
                        if let Some(eid) = mesh.external_ids.internal_elem_id(ext_eid) {
                            surface_faces.push((eid, *face_idx));
                            for block in &mesh.blocks {
                                if let Some(pos) = block.elem_ids.iter().position(|&id| id == eid) {
                                    let conn = block.nodes_of(pos);
                                    if let Some(lf) =
                                        block.cell_type.canonical_faces().get(*face_idx)
                                    {
                                        for &loc in *lf {
                                            section_nodes_set.insert(conn[loc]);
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            } else if let Some(entries) = raw_node_surfaces.get(&s_key) {
                for entry in entries {
                    if let Ok(ext_nid) = entry.parse::<i64>() {
                        if let Some(nid) = mesh.external_ids.internal_node_id(ext_nid) {
                            section_nodes_set.insert(nid);
                        }
                    } else if let Some(ns) = resolved_nsets.get(&entry.to_ascii_uppercase()) {
                        section_nodes_set.extend(ns.iter().copied());
                    }
                }
            } else if let Some(ns) = resolved_nsets.get(&s_key) {
                section_nodes_set.extend(ns.iter().copied());
            } else {
                return Err(DeckError::parse_error(
                    rp.file.as_deref(),
                    rp.line,
                    Some("*PRE-TENSION SECTION"),
                    format!(
                        "*PRE-TENSION SECTION `{}` references undefined SURFACE `{surf_name}`",
                        rp.name
                    ),
                ));
            }
        } else if let Some(ref elem_target) = rp.element {
            let target_eids: Vec<i64> = if let Ok(ext_eid) = elem_target.parse::<i64>() {
                vec![ext_eid]
            } else {
                resolved_elsets_ext
                    .get(&elem_target.to_ascii_uppercase())
                    .cloned()
                    .unwrap_or_default()
            };
            for ext_eid in target_eids {
                if let Some(eid) = mesh.external_ids.internal_elem_id(ext_eid) {
                    for block in &mesh.blocks {
                        if let Some(pos) = block.elem_ids.iter().position(|&id| id == eid) {
                            section_nodes_set.extend(block.nodes_of(pos).iter().copied());
                            break;
                        }
                    }
                }
            }
        }
        let preload_force = load_sets.values().find_map(|ls| {
            ls.nodal_loads
                .iter()
                .find(|nl| nl.node == ref_node && nl.dof == DofKind::Tx)
                .map(|nl| nl.value)
        });
        let preload_displacement = constraint_sets.values().find_map(|cs| {
            cs.support_rows()
                .find(|r| {
                    r.terms.len() == 1
                        && r.terms[0].node == ref_node
                        && r.terms[0].dof == DofKind::Tx
                })
                .map(|r| r.rhs)
        });
        pretension_specs.push(PreTensionSectionSpec {
            name: rp.name.clone(),
            ref_node,
            normal: rp.normal.unwrap_or([0.0, 0.0, 1.0]),
            surface_faces,
            cut_node_pairs: Vec::new(),
            section_nodes: section_nodes_set.into_iter().collect(),
            preload_force,
            preload_displacement,
        });
    }

    // --- Resolve *MODEL CHANGE -> Vec<ModelChangeSpec> ---
    let mut model_change_specs: Vec<ModelChangeSpec> = Vec::with_capacity(raw_model_changes.len());
    for rmc in &raw_model_changes {
        let mut elem_ids: Vec<ElemId> = Vec::new();
        for tok in &rmc.targets {
            if let Ok(ext_eid) = tok.parse::<i64>() {
                if let Some(eid) = mesh.external_ids.internal_elem_id(ext_eid) {
                    elem_ids.push(eid);
                } else {
                    return Err(DeckError::parse_error(
                        rmc.file.as_deref(),
                        rmc.line,
                        Some("*MODEL CHANGE"),
                        format!("*MODEL CHANGE references undefined element {ext_eid}"),
                    ));
                }
            } else {
                let key = tok.to_ascii_uppercase();
                let Some(eids) = resolved_elsets_ext.get(&key) else {
                    return Err(DeckError::parse_error(
                        rmc.file.as_deref(),
                        rmc.line,
                        Some("*MODEL CHANGE"),
                        format!("*MODEL CHANGE references undefined ELSET `{tok}`"),
                    ));
                };
                for &ext_eid in eids {
                    if let Some(eid) = mesh.external_ids.internal_elem_id(ext_eid) {
                        elem_ids.push(eid);
                    }
                }
            }
        }
        model_change_specs.push(ModelChangeSpec {
            step_id: rmc.step_id,
            kind: rmc.kind,
            elem_ids,
            stress_free: rmc.stress_free,
        });
    }

    let auto_spc = if properties.values().any(|p| p.section.is_1d()) {
        Some(true)
    } else {
        None
    };

    let mut case = CaseIR {
        name: model_name,
        mesh: std::sync::Arc::new(mesh),
        materials,
        properties,
        load_sets,
        thermal_load_sets,
        constraint_sets,
        analysis,
        metadata,
        auto_spc,
        auto_spc_eps: None,
        springs: Vec::new(),
        bushings: Vec::new(),
        point_masses: Vec::new(),
        scalar_masses: Vec::new(),
        scalar_points: Vec::new(),
        wtmass: 1.0,
        sol_type,
        eigen_methods,
        coupled_mass,
        frequency_tables: BTreeMap::new(),
        table_d1s,
        darea_loads,
        rload1s: Vec::new(),
        rload2s: Vec::new(),
        dload_combos: BTreeMap::new(),
        lseqs: Vec::new(),
        tabdmp1s: BTreeMap::new(),
        param_g: 0.0,
        param_w3: 0.0,
        param_w4: 0.0,
        tsteps,
        tload1s,
        tload2s: Vec::new(),
        nlparms: BTreeMap::new(),
        nlgeom: effective_nlgeom,
        contact_pairs,
    };

    if !tie_specs.is_empty() {
        case.set_tie_specs(&tie_specs);
    }
    if !mortar_contact_pairs.is_empty() {
        case.set_mortar_contact_pairs(&mortar_contact_pairs);
    }
    if !pretension_specs.is_empty() {
        case.set_pretension_sections(&pretension_specs);
    }
    if !model_change_specs.is_empty() {
        case.set_model_changes(&model_change_specs);
    }
    if !coupling_specs.is_empty() {
        case.set_coupling_constraints(&coupling_specs);
    }
    if !initial_stresses.is_empty() {
        case.set_initial_stresses(&initial_stresses);
    }

    case.validate()?;

    if options.check_mesh_quality {
        report.mesh_quality = inspect_mesh_quality(&case.mesh);
    }

    if case.mesh.num_nodes() == 0 || case.mesh.num_elements() == 0 {
        report.mesh_quality.num_nodes = case.mesh.num_nodes();
        report.mesh_quality.num_elements = case.mesh.num_elements();
        report.mesh_quality.valid = false;
        if report.accepted_downgrades.is_empty() && options.fail_on_unsupported_physics {
            return Err(DeckError::InvalidModel(format!(
                "Deck contains an empty mesh (nodes={}, elements={}); at least 1 node and 1 element are required",
                case.mesh.num_nodes(),
                case.mesh.num_elements()
            )));
        }
        report.blocked_by_unsupported_physics = true;
        report.warnings.push(format!(
            "Empty mesh cannot be solved (nodes={}, elements={})",
            case.mesh.num_nodes(),
            case.mesh.num_elements()
        ));
    }

    Ok((case, report))
}

fn map_abaqus_element_type(ty: &str) -> Option<(CellType, Abaqus2DMode, Solid3DFormulation, bool)> {
    match ty {
        "CPS3" => Some((CellType::Tri3, Abaqus2DMode::PlaneStress, Solid3DFormulation::Standard, true)),
        "CPE3" => Some((CellType::Tri3, Abaqus2DMode::PlaneStrain, Solid3DFormulation::Standard, true)),
        "CPS6" | "CPS6M" => Some((CellType::Tri6, Abaqus2DMode::PlaneStress, Solid3DFormulation::Standard, true)),
        "CPE6" | "CPE6M" => Some((CellType::Tri6, Abaqus2DMode::PlaneStrain, Solid3DFormulation::Standard, true)),
        "S3" | "S3R" => Some((CellType::Tri3, Abaqus2DMode::Shell, Solid3DFormulation::Standard, true)),
        "STRI65" | "S6" => Some((CellType::Tri6, Abaqus2DMode::Shell, Solid3DFormulation::Standard, true)),
        "S4" | "S4R" => Some((CellType::Quad4, Abaqus2DMode::Shell, Solid3DFormulation::Standard, true)),
        "S8" | "S8R" | "S8R5" => Some((CellType::Quad8, Abaqus2DMode::Shell, Solid3DFormulation::Standard, true)),
        "CPS4" => Some((CellType::Quad4, Abaqus2DMode::PlaneStress, Solid3DFormulation::Standard, true)),
        "CPE4" => Some((CellType::Quad4, Abaqus2DMode::PlaneStrain, Solid3DFormulation::Standard, true)),
        "CPS4R" | "CPS4I" => Some((CellType::Quad4, Abaqus2DMode::PlaneStress, Solid3DFormulation::Standard, false)),
        "CPE4R" | "CPE4I" => Some((CellType::Quad4, Abaqus2DMode::PlaneStrain, Solid3DFormulation::Standard, false)),
        "CPS8" => Some((CellType::Quad8, Abaqus2DMode::PlaneStress, Solid3DFormulation::Standard, true)),
        "CPE8" => Some((CellType::Quad8, Abaqus2DMode::PlaneStrain, Solid3DFormulation::Standard, true)),
        "CPS8R" => Some((CellType::Quad8, Abaqus2DMode::PlaneStress, Solid3DFormulation::Standard, false)),
        "CPE8R" => Some((CellType::Quad8, Abaqus2DMode::PlaneStrain, Solid3DFormulation::Standard, false)),
        "C3D4" => Some((CellType::Tet4, Abaqus2DMode::Solid3D, Solid3DFormulation::Standard, true)),
        "C3D10" => Some((CellType::Tet10, Abaqus2DMode::Solid3D, Solid3DFormulation::Standard, true)),
        "C3D10M" => Some((CellType::Tet10, Abaqus2DMode::Solid3D, Solid3DFormulation::Standard, false)),
        "C3D8" => Some((CellType::Hex8, Abaqus2DMode::Solid3D, Solid3DFormulation::Standard, true)),
        "C3D8I" => Some((CellType::Hex8, Abaqus2DMode::Solid3D, Solid3DFormulation::IncompatibleBubble, true)),
        "C3D8R" => Some((CellType::Hex8, Abaqus2DMode::Solid3D, Solid3DFormulation::Standard, false)),
        "C3D20" => Some((CellType::Hex20, Abaqus2DMode::Solid3D, Solid3DFormulation::Standard, true)),
        "C3D20R" => Some((CellType::Hex20, Abaqus2DMode::Solid3D, Solid3DFormulation::Standard, false)),
        "C3D6" => Some((CellType::Wedge6, Abaqus2DMode::Solid3D, Solid3DFormulation::Standard, true)),
        "C3D15" => Some((CellType::Wedge15, Abaqus2DMode::Solid3D, Solid3DFormulation::Standard, true)),
        "C3D5" => Some((CellType::Pyramid5, Abaqus2DMode::Solid3D, Solid3DFormulation::Standard, true)),
        "B31" => Some((CellType::Line2, Abaqus2DMode::Beam1D, Solid3DFormulation::Standard, true)),
        "T3D2" => Some((CellType::Line2, Abaqus2DMode::Rod1D, Solid3DFormulation::Standard, true)),
        _ => None,
    }
}

fn parse_i64(tok: &str, dl: &AbaqusDataLine, kw: &str) -> Result<i64, DeckError> {
    tok.trim().parse::<i64>().map_err(|_| {
        DeckError::parse_error(
            dl.file.as_deref(),
            dl.line,
            Some(kw),
            format!("invalid integer `{tok}`"),
        )
    })
}

fn parse_f64(tok: &str, dl: &AbaqusDataLine, kw: &str) -> Result<f64, DeckError> {
    let norm = tok.trim().replace(['D', 'd'], "e");
    let v: f64 = norm.parse().map_err(|_| {
        DeckError::parse_error(
            dl.file.as_deref(),
            dl.line,
            Some(kw),
            format!("invalid float `{tok}`"),
        )
    })?;
    if !v.is_finite() {
        return Err(DeckError::parse_error(
            dl.file.as_deref(),
            dl.line,
            Some(kw),
            format!("non-finite float `{tok}`"),
        ));
    }
    Ok(v)
}

fn parse_dof_number(num: i64, dl: &AbaqusDataLine, kw: &str) -> Result<DofKind, DeckError> {
    match num {
        1 => Ok(DofKind::Tx),
        2 => Ok(DofKind::Ty),
        3 => Ok(DofKind::Tz),
        4 => Ok(DofKind::Rx),
        5 => Ok(DofKind::Ry),
        6 => Ok(DofKind::Rz),
        _ => Err(DeckError::parse_error(
            dl.file.as_deref(),
            dl.line,
            Some(kw),
            format!("invalid Abaqus DOF `{num}` (expected 1..6)"),
        )),
    }
}

fn parse_op_mode(block: &AbaqusBlock) -> Result<OpMode, DeckError> {
    match block.param("OP").map(|s| s.to_ascii_uppercase()).as_deref() {
        None | Some("MOD") => Ok(OpMode::Mod),
        Some("NEW") => Ok(OpMode::New),
        Some(other) => Err(DeckError::parse_error(
            block.file.as_deref(),
            block.line,
            Some(&block.keyword),
            format!("unknown OP={other} (expected MOD or NEW)"),
        )),
    }
}

fn parse_set_entries(block: &AbaqusBlock, kw: &str) -> Result<Vec<String>, DeckError> {
    let mut entries = Vec::new();
    if block.has_flag("GENERATE") {
        for dl in &block.data_lines {
            let fields = split_csv_fields(&dl.text);
            if fields.len() < 2 {
                return Err(DeckError::parse_error(
                    dl.file.as_deref(),
                    dl.line,
                    Some(kw),
                    "GENERATE requires `start, end[, step]`",
                ));
            }
            let start = parse_i64(fields[0], dl, kw)?;
            let end = parse_i64(fields[1], dl, kw)?;
            let step = if fields.len() >= 3 && !fields[2].is_empty() {
                parse_i64(fields[2], dl, kw)?
            } else {
                1
            };
            if step <= 0 || end < start {
                return Err(DeckError::parse_error(
                    dl.file.as_deref(),
                    dl.line,
                    Some(kw),
                    format!("invalid GENERATE range `{start}, {end}, {step}`"),
                ));
            }
            let mut cur = start;
            while cur <= end {
                entries.push(cur.to_string());
                cur += step;
            }
        }
    } else {
        for dl in &block.data_lines {
            for tok in split_csv_fields(&dl.text) {
                if !tok.is_empty() {
                    entries.push(tok.to_string());
                }
            }
        }
    }
    Ok(entries)
}

fn parse_abaqus_face_label_opt(
    tok: &str,
    dl: &AbaqusDataLine,
    kw: &str,
) -> Result<Option<usize>, DeckError> {
    let upper = tok.trim().to_ascii_uppercase();
    // Known non-solid-face Abaqus/CalculiX load/surface labels fail closed cleanly rather than parse error.
    if matches!(
        upper.as_str(),
        "CENT" | "NEWTON" | "ROTA" | "P" | "SNEG" | "SPOS" | "BX" | "BY" | "BZ" | "EDNOR"
    ) || upper.ends_with("NU")
        || upper.starts_with("TR")
        || upper.starts_with("BF")
        || upper.starts_with("S") && upper.len() > 2
        || upper.starts_with("P") && upper.len() > 2
    {
        return Ok(None);
    }
    let num_str = upper
        .strip_prefix('S')
        .or_else(|| upper.strip_prefix('P'))
        .ok_or_else(|| {
            DeckError::parse_error(
                dl.file.as_deref(),
                dl.line,
                Some(kw),
                format!("expected face/pressure label S1..S6 or P1..P6, got `{tok}`"),
            )
        })?;
    let idx: usize = num_str.parse().map_err(|_| {
        DeckError::parse_error(
            dl.file.as_deref(),
            dl.line,
            Some(kw),
            format!("invalid face number in `{tok}`"),
        )
    })?;
    if idx == 0 || idx > 6 {
        return Err(DeckError::parse_error(
            dl.file.as_deref(),
            dl.line,
            Some(kw),
            format!("face index out of range 1..6 in `{tok}`"),
        ));
    }
    Ok(Some(idx - 1))
}

fn parse_equations(block: &AbaqusBlock) -> Result<Vec<RawEquation>, DeckError> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < block.data_lines.len() {
        let header_dl = &block.data_lines[i];
        let n_terms = parse_i64(header_dl.text.trim().trim_end_matches(','), header_dl, "*EQUATION")?
            as usize;
        i += 1;
        let mut tokens: Vec<String> = Vec::new();
        while tokens.len() < n_terms * 3 && i < block.data_lines.len() {
            for tok in split_csv_fields(&block.data_lines[i].text) {
                if !tok.is_empty() {
                    tokens.push(tok.to_string());
                }
            }
            i += 1;
        }
        if tokens.len() < n_terms * 3 {
            return Err(DeckError::parse_error(
                header_dl.file.as_deref(),
                header_dl.line,
                Some("*EQUATION"),
                format!("*EQUATION declared {n_terms} terms but fewer tokens were supplied"),
            ));
        }
        let mut terms = Vec::with_capacity(n_terms);
        for chunk in tokens[..n_terms * 3].chunks_exact(3) {
            let target = chunk[0].clone();
            let dof_num = parse_i64(&chunk[1], header_dl, "*EQUATION")?;
            let dof = parse_dof_number(dof_num, header_dl, "*EQUATION")?;
            let coeff = parse_f64(&chunk[2], header_dl, "*EQUATION")?;
            terms.push((target, dof, coeff));
        }
        out.push(RawEquation {
            terms,
            file: header_dl.file.clone(),
            line: header_dl.line,
        });
    }
    Ok(out)
}

fn parse_boundary_lines(block: &AbaqusBlock) -> Result<Result<Vec<RawBoundarySpec>, i64>, DeckError> {
    let mut out = Vec::new();
    for dl in &block.data_lines {
        let fields = split_csv_fields(&dl.text);
        if fields.len() < 2 {
            continue;
        }
        let target = fields[0].to_string();
        let second_upper = fields[1].to_ascii_uppercase();
        let (dofs, value) = match second_upper.as_str() {
            "ENCASTRE" => (
                vec![
                    DofKind::Tx,
                    DofKind::Ty,
                    DofKind::Tz,
                    DofKind::Rx,
                    DofKind::Ry,
                    DofKind::Rz,
                ],
                0.0,
            ),
            "PINNED" => (vec![DofKind::Tx, DofKind::Ty, DofKind::Tz], 0.0),
            "XSYMM" => (vec![DofKind::Tx, DofKind::Ry, DofKind::Rz], 0.0),
            "YSYMM" => (vec![DofKind::Ty, DofKind::Rx, DofKind::Rz], 0.0),
            "ZSYMM" => (vec![DofKind::Tz, DofKind::Rx, DofKind::Ry], 0.0),
            "XASYMM" => (vec![DofKind::Ty, DofKind::Tz, DofKind::Rx], 0.0),
            "YASYMM" => (vec![DofKind::Tx, DofKind::Tz, DofKind::Ry], 0.0),
            "ZASYMM" => (vec![DofKind::Tx, DofKind::Ty, DofKind::Rz], 0.0),
            _ => {
                let first_dof = parse_i64(fields[1], dl, "*BOUNDARY")?;
                let last_dof = if fields.len() >= 3 && !fields[2].is_empty() {
                    parse_i64(fields[2], dl, "*BOUNDARY")?
                } else {
                    first_dof
                };
                if first_dof <= 0 || last_dof > 6 || last_dof < first_dof {
                    // Thermal/fluid/acoustic DOFs (e.g. 11, 8, 0) -> clean Fail-Closed UnsupportedPhysics!
                    return Ok(Err(if first_dof <= 0 { first_dof } else { last_dof }));
                }
                let value = if fields.len() >= 4 && !fields[3].is_empty() {
                    parse_f64(fields[3], dl, "*BOUNDARY")?
                } else {
                    0.0
                };
                let mut dlist = Vec::new();
                for d in first_dof..=last_dof {
                    dlist.push(parse_dof_number(d, dl, "*BOUNDARY")?);
                }
                (dlist, value)
            }
        };
        out.push(RawBoundarySpec {
            target,
            dofs,
            value,
            file: dl.file.clone(),
            line: dl.line,
        });
    }
    Ok(Ok(out))
}

fn parse_cload_lines(block: &AbaqusBlock) -> Result<Vec<RawCloadSpec>, DeckError> {
    let mut out = Vec::new();
    for dl in &block.data_lines {
        let fields = split_csv_fields(&dl.text);
        if fields.len() < 3 {
            return Err(DeckError::parse_error(
                dl.file.as_deref(),
                dl.line,
                Some("*CLOAD"),
                format!("*CLOAD expects `target, dof, value`, got `{}`", dl.text),
            ));
        }
        let target = fields[0].to_string();
        let dof_num = parse_i64(fields[1], dl, "*CLOAD")?;
        let dof = parse_dof_number(dof_num, dl, "*CLOAD")?;
        let value = parse_f64(fields[2], dl, "*CLOAD")?;
        out.push(RawCloadSpec {
            target,
            dof,
            value,
            file: dl.file.clone(),
            line: dl.line,
        });
    }
    Ok(out)
}

fn parse_dload_lines(
    block: &AbaqusBlock,
    is_dsload: bool,
) -> Result<Result<Vec<RawDloadSpec>, String>, DeckError> {
    let kw = if is_dsload { "*DSLOAD" } else { "*DLOAD" };
    let mut out = Vec::new();
    for dl in &block.data_lines {
        let fields = split_csv_fields(&dl.text);
        if fields.len() < 3 {
            return Err(DeckError::parse_error(
                dl.file.as_deref(),
                dl.line,
                Some(kw),
                format!("{kw} expects at least 3 fields, got `{}`", dl.text),
            ));
        }
        let target = fields[0].to_string();
        let label = fields[1].to_ascii_uppercase();
        if is_dsload {
            let magnitude = parse_f64(fields[2], dl, kw)?;
            out.push(RawDloadSpec {
                kind: RawDloadKind::SurfacePressure {
                    surface: target,
                    magnitude,
                },
                file: dl.file.clone(),
                line: dl.line,
            });
        } else if label == "GRAV" {
            let magnitude = parse_f64(fields[2], dl, kw)?;
            let nx = if fields.len() > 3 && !fields[3].is_empty() {
                parse_f64(fields[3], dl, kw)?
            } else {
                0.0
            };
            let ny = if fields.len() > 4 && !fields[4].is_empty() {
                parse_f64(fields[4], dl, kw)?
            } else {
                0.0
            };
            let nz = if fields.len() > 5 && !fields[5].is_empty() {
                parse_f64(fields[5], dl, kw)?
            } else {
                0.0
            };
            out.push(RawDloadSpec {
                kind: RawDloadKind::Gravity {
                    target,
                    magnitude,
                    dir: [nx, ny, nz],
                },
                file: dl.file.clone(),
                line: dl.line,
            });
        } else {
            let face_idx = match parse_abaqus_face_label_opt(&label, dl, kw)? {
                Some(idx) => idx,
                None => return Ok(Err(label)),
            };
            let magnitude = parse_f64(fields[2], dl, kw)?;
            out.push(RawDloadSpec {
                kind: RawDloadKind::Pressure {
                    target,
                    face_idx,
                    magnitude,
                },
                file: dl.file.clone(),
                line: dl.line,
            });
        }
    }
    Ok(Ok(out))
}

/// Converts `*CLOAD` entries (defined in each node's `*TRANSFORM` local frame if present)
/// into global Cartesian `NodalLoad` entries for `CaseIR`.
fn build_global_cloads(
    active_cloads: &BTreeMap<(NodeId, DofKind), f64>,
    mesh: &MeshIR,
) -> Vec<NodalLoad> {
    let mut by_node: BTreeMap<NodeId, ([f64; 3], [f64; 3])> = BTreeMap::new();
    let mut extras: Vec<NodalLoad> = Vec::new();

    for (&(node, dof), &val) in active_cloads {
        let entry = by_node.entry(node).or_insert(([0.0; 3], [0.0; 3]));
        match dof {
            DofKind::Tx => entry.0[0] += val,
            DofKind::Ty => entry.0[1] += val,
            DofKind::Tz => entry.0[2] += val,
            DofKind::Rx => entry.1[0] += val,
            DofKind::Ry => entry.1[1] += val,
            DofKind::Rz => entry.1[2] += val,
            other => extras.push(NodalLoad {
                node,
                dof: other,
                value: val,
            }),
        }
    }

    let mut out = extras;
    for (node, (f_loc, m_loc)) in by_node {
        let (f_glob, m_glob) = if let Some(&fid) = mesh.node_frames.get(&node) {
            if let Some(frame) = mesh.frames.get(&fid) {
                let pt = mesh.coords[node.0];
                (
                    frame.local_to_global_vec(pt, f_loc),
                    frame.local_to_global_vec(pt, m_loc),
                )
            } else {
                (f_loc, m_loc)
            }
        } else {
            (f_loc, m_loc)
        };
        for (dof, val) in [
            (DofKind::Tx, f_glob[0]),
            (DofKind::Ty, f_glob[1]),
            (DofKind::Tz, f_glob[2]),
            (DofKind::Rx, m_glob[0]),
            (DofKind::Ry, m_glob[1]),
            (DofKind::Rz, m_glob[2]),
        ] {
            if val != 0.0 {
                out.push(NodalLoad {
                    node,
                    dof,
                    value: val,
                });
            }
        }
    }
    out
}

fn parse_abaqus_beam_section(
    block: &AbaqusBlock,
    elset: &str,
    material: &str,
    sec_type: &str,
) -> Result<Option<RawBeamSection>, DeckError> {
    let dl0 = match block.data_lines.first() {
        Some(dl) => dl,
        None => return Ok(None),
    };
    let f0 = split_csv_fields(&dl0.text);
    let (area, iy, iz, j) = match sec_type {
        "RECT" => {
            if f0.len() < 2 {
                return Ok(None);
            }
            let a = parse_f64(f0[0], dl0, "*BEAM SECTION")?;
            let b = parse_f64(f0[1], dl0, "*BEAM SECTION")?;
            let area = a * b;
            let i1 = a * b.powi(3) / 12.0;
            let i2 = b * a.powi(3) / 12.0;
            let (long, short) = if a >= b { (a, b) } else { (b, a) };
            let r = short / long.max(1e-30);
            let j = long * short.powi(3) * (1.0 / 3.0 - 0.21 * r * (1.0 - r.powi(4) / 12.0));
            (area, i1, i2, j)
        }
        "CIRC" => {
            if f0.is_empty() || f0[0].is_empty() {
                return Ok(None);
            }
            let r = parse_f64(f0[0], dl0, "*BEAM SECTION")?;
            let pi = std::f64::consts::PI;
            let area = pi * r * r;
            let i = 0.25 * pi * r.powi(4);
            (area, i, i, 2.0 * i)
        }
        "PIPE" => {
            if f0.len() < 2 {
                return Ok(None);
            }
            let ro = parse_f64(f0[0], dl0, "*BEAM SECTION")?;
            let t = parse_f64(f0[1], dl0, "*BEAM SECTION")?;
            let ri = (ro - t).max(0.0);
            let pi = std::f64::consts::PI;
            let area = pi * (ro * ro - ri * ri);
            let i = 0.25 * pi * (ro.powi(4) - ri.powi(4));
            (area, i, i, 2.0 * i)
        }
        "BOX" => {
            if f0.len() < 6 {
                return Ok(None);
            }
            let a = parse_f64(f0[0], dl0, "*BEAM SECTION")?;
            let b = parse_f64(f0[1], dl0, "*BEAM SECTION")?;
            let t1 = parse_f64(f0[2], dl0, "*BEAM SECTION")?;
            let t2 = parse_f64(f0[3], dl0, "*BEAM SECTION")?;
            let t3 = parse_f64(f0[4], dl0, "*BEAM SECTION")?;
            let t4 = parse_f64(f0[5], dl0, "*BEAM SECTION")?;
            let ai = (a - t2 - t4).max(0.0);
            let bi = (b - t1 - t3).max(0.0);
            let area = (a * b - ai * bi).max(1e-30);
            let i1 = (a * b.powi(3) - ai * bi.powi(3)) / 12.0;
            let i2 = (b * a.powi(3) - bi * ai.powi(3)) / 12.0;
            let am = (a - 0.5 * (t2 + t4)).max(0.0) * (b - 0.5 * (t1 + t3)).max(0.0);
            let perim_t = (a - 0.5 * (t2 + t4)) / t1.max(1e-30)
                + (b - 0.5 * (t1 + t3)) / t2.max(1e-30)
                + (a - 0.5 * (t2 + t4)) / t3.max(1e-30)
                + (b - 0.5 * (t1 + t3)) / t4.max(1e-30);
            let j = if perim_t > 0.0 { 4.0 * am * am / perim_t } else { 0.0 };
            (area, i1.max(0.0), i2.max(0.0), j)
        }
        _ => return Ok(None),
    };
    let n1 = if let Some(dl1) = block.data_lines.get(1) {
        let f1 = split_csv_fields(&dl1.text);
        if f1.len() >= 3 {
            [
                parse_f64(f1[0], dl1, "*BEAM SECTION")?,
                parse_f64(f1[1], dl1, "*BEAM SECTION")?,
                parse_f64(f1[2], dl1, "*BEAM SECTION")?,
            ]
        } else {
            [0.0, 0.0, -1.0]
        }
    } else {
        [0.0, 0.0, -1.0]
    };
    Ok(Some(RawBeamSection {
        elset: elset.to_string(),
        material: material.to_string(),
        area,
        iy,
        iz,
        j,
        n1,
        file: block.file.clone(),
        line: block.line,
    }))
}

fn resolve_node_sets(
    raw: &BTreeMap<String, Vec<String>>,
    ext_ids: &ExternalIdMap,
) -> Result<BTreeMap<String, Vec<NodeId>>, DeckError> {
    let mut out = BTreeMap::new();
    for key in raw.keys() {
        let mut acc = BTreeSet::new();
        let mut visited = BTreeSet::new();
        expand_nset(key, raw, ext_ids, &mut visited, &mut acc)?;
        out.insert(key.clone(), acc.into_iter().collect());
    }
    Ok(out)
}

fn expand_nset(
    key: &str,
    raw: &BTreeMap<String, Vec<String>>,
    ext_ids: &ExternalIdMap,
    visited: &mut BTreeSet<String>,
    acc: &mut BTreeSet<NodeId>,
) -> Result<(), DeckError> {
    if !visited.insert(key.to_string()) {
        return Ok(());
    }
    if let Some(entries) = raw.get(key) {
        for tok in entries {
            if let Ok(id) = tok.parse::<i64>() {
                if let Some(nid) = ext_ids.internal_node_id(id) {
                    acc.insert(nid);
                } else {
                    return Err(DeckError::InvalidModel(format!(
                        "*NSET `{key}` references undefined node {id}"
                    )));
                }
            } else {
                let ref_key = tok.to_ascii_uppercase();
                expand_nset(&ref_key, raw, ext_ids, visited, acc)?;
            }
        }
    }
    Ok(())
}

fn resolve_elem_sets_ext(
    raw: &BTreeMap<String, Vec<String>>,
    known_eids: &BTreeSet<i64>,
) -> Result<BTreeMap<String, Vec<i64>>, DeckError> {
    let mut out = BTreeMap::new();
    for key in raw.keys() {
        let mut acc = BTreeSet::new();
        let mut visited = BTreeSet::new();
        expand_elset(key, raw, known_eids, &mut visited, &mut acc)?;
        out.insert(key.clone(), acc.into_iter().collect());
    }
    Ok(out)
}

fn expand_elset(
    key: &str,
    raw: &BTreeMap<String, Vec<String>>,
    known_eids: &BTreeSet<i64>,
    visited: &mut BTreeSet<String>,
    acc: &mut BTreeSet<i64>,
) -> Result<(), DeckError> {
    if !visited.insert(key.to_string()) {
        return Ok(());
    }
    if let Some(entries) = raw.get(key) {
        for tok in entries {
            if let Ok(id) = tok.parse::<i64>() {
                if known_eids.contains(&id) {
                    acc.insert(id);
                } else {
                    return Err(DeckError::InvalidModel(format!(
                        "*ELSET `{key}` references undefined element {id}"
                    )));
                }
            } else {
                let ref_key = tok.to_ascii_uppercase();
                expand_elset(&ref_key, raw, known_eids, visited, acc)?;
            }
        }
    }
    Ok(())
}

fn resolve_node_target(
    target: &str,
    nsets: &BTreeMap<String, Vec<NodeId>>,
    ext_ids: &ExternalIdMap,
    file: Option<&str>,
    line: usize,
    kw: &str,
) -> Result<Vec<NodeId>, DeckError> {
    if let Ok(id) = target.parse::<i64>() {
        let nid = ext_ids.internal_node_id(id).ok_or_else(|| {
            DeckError::parse_error(file, line, Some(kw), format!("undefined node {id}"))
        })?;
        return Ok(vec![nid]);
    }
    let key = target.to_ascii_uppercase();
    nsets.get(&key).cloned().ok_or_else(|| {
        DeckError::parse_error(file, line, Some(kw), format!("undefined NSET `{target}`"))
    })
}

fn resolve_elem_target_ext(
    target: &str,
    elsets: &BTreeMap<String, Vec<i64>>,
    known_eids: &BTreeSet<i64>,
    file: Option<&str>,
    line: usize,
    kw: &str,
) -> Result<Vec<i64>, DeckError> {
    if let Ok(id) = target.parse::<i64>() {
        if known_eids.contains(&id) {
            return Ok(vec![id]);
        }
        return Err(DeckError::parse_error(
            file,
            line,
            Some(kw),
            format!("undefined element {id}"),
        ));
    }
    let key = target.to_ascii_uppercase();
    elsets.get(&key).cloned().ok_or_else(|| {
        DeckError::parse_error(file, line, Some(kw), format!("undefined ELSET `{target}`"))
    })
}

fn apply_boundaries(
    active: &mut BTreeMap<(NodeId, DofKind), f64>,
    specs: &[RawBoundarySpec],
    nsets: &BTreeMap<String, Vec<NodeId>>,
    ext_ids: &ExternalIdMap,
) -> Result<(), DeckError> {
    for b in specs {
        let nodes = resolve_node_target(
            &b.target,
            nsets,
            ext_ids,
            b.file.as_deref(),
            b.line,
            "*BOUNDARY",
        )?;
        for nid in nodes {
            for &dof in &b.dofs {
                active.insert((nid, dof), b.value);
            }
        }
    }
    Ok(())
}

fn build_constraint_set(
    id: u32,
    name: String,
    active_bcs: &BTreeMap<(NodeId, DofKind), f64>,
    equation_rows: &[LinearConstraintRow],
    next_row_id: &mut u32,
) -> ConstraintSet {
    let mut cs = ConstraintSet::new(id, name);
    for (&(node, dof), &val) in active_bcs {
        cs.add_spc(ConstraintId(*next_row_id), node, dof, val);
        *next_row_id += 1;
    }
    for eq in equation_rows {
        let mut row = eq.clone();
        row.id = ConstraintId(*next_row_id);
        *next_row_id += 1;
        cs.rows.push(row);
    }
    cs
}

fn build_transform_frame(fid: FrameId, tr: &RawTransform) -> Result<LocalFrame, DeckError> {
    match tr.kind {
        FrameKind::Rectangular => {
            let e1 = normalize3(tr.a).ok_or_else(|| {
                DeckError::parse_error(
                    tr.file.as_deref(),
                    tr.line,
                    Some("*TRANSFORM"),
                    "degenerate local x-axis vector",
                )
            })?;
            let e3 = normalize3(cross3(e1, tr.b)).ok_or_else(|| {
                DeckError::parse_error(
                    tr.file.as_deref(),
                    tr.line,
                    Some("*TRANSFORM"),
                    "collinear *TRANSFORM axis vectors",
                )
            })?;
            let e2 = cross3(e3, e1);
            Ok(LocalFrame {
                id: fid,
                kind: FrameKind::Rectangular,
                origin: [0.0, 0.0, 0.0],
                axes: [e1, e2, e3],
            })
        }
        FrameKind::Cylindrical | FrameKind::Spherical => {
            let e3 = normalize3(sub3(tr.b, tr.a)).ok_or_else(|| {
                DeckError::parse_error(
                    tr.file.as_deref(),
                    tr.line,
                    Some("*TRANSFORM"),
                    "degenerate cylindrical/spherical axis",
                )
            })?;
            let trial = if e3[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let e2 = normalize3(cross3(e3, trial)).unwrap();
            let e1 = cross3(e2, e3);
            Ok(LocalFrame {
                id: fid,
                kind: tr.kind,
                origin: tr.a,
                axes: [e1, e2, e3],
            })
        }
    }
}

fn face_outward_normal(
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
        let p0 = coords[vtk_nodes[face[0]].0];
        let p1 = coords[vtk_nodes[face[1]].0];
        normalize3([p1[1] - p0[1], -(p1[0] - p0[0]), 0.0]).unwrap_or([0.0, 0.0, 1.0])
    }
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
