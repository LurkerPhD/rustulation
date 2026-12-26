//! Abaqus `.inp` importer mapping keywords into canonical `CaseIR` with
//! strict `*STEP` -> `SequentialStep` (`Inherit | Replace | Clear` for `OP=MOD`/`OP=NEW`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use kits::variational::{
    AnalysisSequence, BodyForce, CaseIR, CellType, ConstraintId, ConstraintRowKind, ConstraintSet,
    ConstraintTerm, DofKind, ElemId, ElementBlock, ExternalIdMap, FrameId, FrameKind, GroupId,
    LinearConstraintRow, LoadSet, LocalFrame, MaterialId, MaterialSpec, MeshIR, NodalLoad, NodeId,
    PhysicalGroup, PropertyId, PropertySpec, SectionSpec, SequentialStep, Solid3DFormulation,
    StepInheritance, SurfaceTraction,
};

use crate::abaqus::parser::{parse_abaqus_blocks, split_csv_fields, AbaqusBlock, AbaqusDataLine};
use crate::error::DeckError;
use crate::protocol::{DeckFormat, DeckImporter, ImportOptions};
use crate::quality::inspect_mesh_quality;
use crate::report::{ImportReport, ReportItem};
use crate::topology::{abaqus_to_vtk_perm, apply_permutation};

const ELASTIC_PLUGIN_ID: &str = "mat.elastic";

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
        let content = std::fs::read_to_string(path)?;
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
    Solid3D,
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
struct RawStep {
    name: String,
    boundary_ops: Vec<(OpMode, Vec<RawBoundarySpec>)>,
    cload_ops: Vec<(OpMode, Vec<RawCloadSpec>)>,
    dload_ops: Vec<(OpMode, Vec<RawDloadSpec>)>,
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
    let mut raw_surface_display: BTreeMap<String, String> = BTreeMap::new();
    let mut raw_materials: BTreeMap<String, (String, BTreeMap<String, f64>)> = BTreeMap::new();
    let mut raw_sections: Vec<RawSolidSection> = Vec::new();
    let mut raw_transforms: Vec<RawTransform> = Vec::new();
    let mut raw_equations: Vec<RawEquation> = Vec::new();
    let mut base_boundaries: Vec<RawBoundarySpec> = Vec::new();
    let mut raw_steps: Vec<RawStep> = Vec::new();

    let mut current_material: Option<String> = None;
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
                    for dl in &block.data_lines {
                        let fields = split_csv_fields(&dl.text);
                        if fields.len() >= 2 {
                            let target = fields[0].to_string();
                            let face_idx = parse_abaqus_face_label(fields[1], dl, "*SURFACE")?;
                            pairs.push((target, face_idx));
                        }
                    }
                    raw_surfaces.entry(key).or_default().extend(pairs);
                    report.record(
                        ReportItem::exact("*SURFACE", Some(name), "Element face surface")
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
                    .or_insert_with(|| (name.clone(), BTreeMap::new()));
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
                    if !type_val.eq_ignore_ascii_case("ISOTROPIC") {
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
                let (_, params) = raw_materials.get_mut(&mat_key).unwrap();
                params.insert("E".to_string(), e);
                params.insert("nu".to_string(), nu);
                params.insert("G".to_string(), e / (2.0 * (1.0 + nu)));
                report.record(
                    ReportItem::exact("*ELASTIC", Some(mat_key), "Isotropic linear elastic parameters")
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
                                .1
                                .insert("rho".to_string(), rho);
                        }
                    }
                }
                report.record(
                    ReportItem::exact("*DENSITY", Some(mat_key), "Material mass density")
                        .with_source(block.file.clone(), Some(block.line)),
                );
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
                let op = parse_op_mode(block)?;
                let specs = parse_boundary_lines(block)?;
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
            "*STEP" => {
                if in_step {
                    return Err(DeckError::parse_error(
                        block.file.as_deref(),
                        block.line,
                        Some("*STEP"),
                        "nested *STEP encountered before *END STEP",
                    ));
                }
                if let Some(nlgeom) = block.param("NLGEOM") {
                    if nlgeom.eq_ignore_ascii_case("YES") {
                        report.record(
                            ReportItem::unsupported_physics(
                                "*STEP,NLGEOM=YES",
                                "Geometric nonlinearity (NLGEOM=YES) is unsupported in v0.1 (Fail-Closed)",
                            )
                            .with_source(block.file.clone(), Some(block.line)),
                        );
                    }
                }
                let step_name = block
                    .param("NAME")
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("STEP_{}", raw_steps.len() + 1));
                raw_steps.push(RawStep {
                    name: step_name.clone(),
                    boundary_ops: Vec::new(),
                    cload_ops: Vec::new(),
                    dload_ops: Vec::new(),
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
            "*CLOAD" => {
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
                let op = parse_op_mode(block)?;
                let specs = parse_dload_lines(block, false)?;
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
                    ReportItem::exact("*DLOAD", Some(format!("OP={op:?}")), "Distributed element/body load")
                        .with_source(block.file.clone(), Some(block.line)),
                );
            }
            "*DSLOAD" => {
                let op = parse_op_mode(block)?;
                let specs = parse_dload_lines(block, true)?;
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
                    ReportItem::exact("*DSLOAD", Some(format!("OP={op:?}")), "Distributed surface load")
                        .with_source(block.file.clone(), Some(block.line)),
                );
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
    for (idx, (upper_key, (display_name, params))) in raw_materials.into_iter().enumerate() {
        let mid = MaterialId((idx + 1) as u32);
        external_ids.mat_int_to_ext.insert(mid, (idx + 1) as i64);
        external_ids.mat_ext_to_int.insert((idx + 1) as i64, mid);
        mat_name_to_id.insert(upper_key, mid);
        materials.insert(
            mid,
            MaterialSpec {
                id: mid,
                name: display_name,
                model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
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

    // --- Resolve *SOLID SECTION -> PropertySpec + element-to-property assignment ---
    let mut properties: BTreeMap<PropertyId, PropertySpec> = BTreeMap::new();
    let mut elem_ext_to_prop: HashMap<i64, PropertyId> = HashMap::new();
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
        let section = match inferred_mode {
            Abaqus2DMode::PlaneStress => SectionSpec::Solid2DPlaneStress {
                thickness: sec.thickness,
            },
            Abaqus2DMode::PlaneStrain => SectionSpec::Solid2DPlaneStrain,
            Abaqus2DMode::Solid3D => SectionSpec::Solid3D,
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
        block.push_element(elem_id, &vtk_nodes)?;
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

    let mut constraint_sets: BTreeMap<u32, ConstraintSet> = BTreeMap::new();
    let mut load_sets: BTreeMap<u32, LoadSet> = BTreeMap::new();
    let mut seq_steps: Vec<SequentialStep> = Vec::new();

    let mut next_cset_id = 1u32;
    let mut next_lset_id = 1u32;
    let mut prev_cset_id: Option<u32> = None;
    let mut prev_lset_id: Option<u32> = None;

    // Synthesize a single default step if the deck defines geometry/BCs without *STEP.
    let steps_to_process = if raw_steps.is_empty() {
        vec![RawStep {
            name: "STEP_1".to_string(),
            boundary_ops: Vec::new(),
            cload_ops: Vec::new(),
            dload_ops: Vec::new(),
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
                let nodal_loads = active_cloads
                    .iter()
                    .map(|(&(node, dof), &value)| NodalLoad { node, dof, value })
                    .collect();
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

        seq_steps.push(SequentialStep {
            id: step_id,
            name: raw_step.name.clone(),
            parent_step_id,
            load_policy,
            load_set_id,
            constraint_policy,
            constraint_set_id,
        });
    }

    let case = CaseIR {
        name: model_name,
        mesh: std::sync::Arc::new(mesh),
        materials,
        properties,
        load_sets,
        thermal_load_sets: BTreeMap::new(),
        constraint_sets,
        analysis: AnalysisSequence::SequentialSteps(seq_steps),
        metadata,
        auto_spc: None,
        auto_spc_eps: None,
        springs: Vec::new(),
        bushings: Vec::new(),
        point_masses: Vec::new(),
        scalar_masses: Vec::new(),
        scalar_points: Vec::new(),
        wtmass: 1.0,
        sol_type: kits::variational::SolutionType::Static101,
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
    };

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

fn parse_abaqus_face_label(tok: &str, dl: &AbaqusDataLine, kw: &str) -> Result<usize, DeckError> {
    let upper = tok.trim().to_ascii_uppercase();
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
    Ok(idx - 1)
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

fn parse_boundary_lines(block: &AbaqusBlock) -> Result<Vec<RawBoundarySpec>, DeckError> {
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
    Ok(out)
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

fn parse_dload_lines(block: &AbaqusBlock, is_dsload: bool) -> Result<Vec<RawDloadSpec>, DeckError> {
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
            let face_idx = parse_abaqus_face_label(&label, dl, kw)?;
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
    Ok(out)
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
