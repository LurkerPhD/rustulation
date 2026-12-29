//! Standard OpenFOAM case directory reader (`0/U`, `0/p`, `constant/transportProperties`,
//! `constant/polyMesh`, `system/fvSchemes`, `system/fvSolution`, `system/controlDict`).
//!
//! Parses standard OpenFOAM ASCII dictionary syntax (comments, `FoamFile` headers, nested
//! sub-dictionaries, dimensioned quantities `[0 2 -1 0 0 0 0]`, `uniform`/`nonuniform` fields,
//! scheme entries such as `div(phi,U) Gauss vanLeer;`) into strongly-typed Rust configs ready
//! to execute directly with [`crate::navier_stokes::solve_navier_stokes`].

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::discretize::{ConvectionScheme, GradientScheme};
use crate::fvm_error;
use crate::mesh::{strip_openfoam_comments_and_header, FvMesh};
use crate::navier_stokes::{
    solve_navier_stokes, NavierStokesResult, NavierStokesSpec, PressureBc,
    PressureVelocityAlgorithm, VelocityBc,
};
use crate::solver::FvmLinearSolverChoice;

// ============================================================================
// Generic OpenFOAM Dictionary AST & Recursive Descent Parser
// ============================================================================

/// Generic entry in an OpenFOAM ASCII dictionary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FoamEntry {
    /// Nested sub-dictionary `{ key value; ... }`.
    SubDict(BTreeMap<String, FoamEntry>),
    /// Semicolon-terminated token sequence (preserving vectors `(...)` and dimensions `[...]`).
    Tokens(Vec<String>),
}

impl FoamEntry {
    pub fn as_subdict(&self) -> Option<&BTreeMap<String, FoamEntry>> {
        match self {
            Self::SubDict(m) => Some(m),
            Self::Tokens(_) => None,
        }
    }

    pub fn as_tokens(&self) -> Option<&[String]> {
        match self {
            Self::Tokens(t) => Some(t),
            Self::SubDict(_) => None,
        }
    }
}

/// Tokenizes cleaned OpenFOAM dictionary text (after stripping comments and `FoamFile` header).
/// Keeps identifiers with parentheses like `div(phi,U)` intact when `(` immediately follows a
/// key word, while separating standalone `{`, `}`, `;`, `(`, `)`, `[`, `]`.
fn tokenize_foam_dict(clean: &str) -> Vec<String> {
    let bytes = clean.as_bytes();
    let len = bytes.len();
    let mut tokens = Vec::new();
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Quoted string (e.g. "div(phi,U)" or "p.*")
        if b == b'"' {
            i += 1;
            let start = i;
            while i < len && bytes[i] != b'"' {
                i += 1;
            }
            tokens.push(clean[start..i].to_string());
            if i < len {
                i += 1;
            }
            continue;
        }
        if matches!(b, b'{' | b'}' | b';' | b'(' | b')' | b'[' | b']') {
            tokens.push((b as char).to_string());
            i += 1;
            continue;
        }
        // Word token — if immediately followed by '(' with no space (e.g. `div(phi,U)` or
        // `laplacian(nu,U)` or `grad(p)`), consume balanced parentheses as part of the identifier!
        let start = i;
        while i < len
            && !bytes[i].is_ascii_whitespace()
            && !matches!(bytes[i], b'{' | b'}' | b';' | b'(' | b')' | b'[' | b']' | b'"')
        {
            i += 1;
        }
        if i < len && bytes[i] == b'(' {
            // Check if the prefix before '(' is an alphabetic/scheme word (like `div`, `grad`,
            // `laplacian`, `snGrad`, `ddt`, `interpolate`) rather than a list count like `3(`.
            let prefix = &clean[start..i];
            if prefix.chars().any(|c| c.is_ascii_alphabetic()) {
                let mut depth = 0usize;
                while i < len {
                    if bytes[i] == b'(' {
                        depth += 1;
                    } else if bytes[i] == b')' {
                        depth -= 1;
                        i += 1;
                        if depth == 0 {
                            break;
                        }
                        continue;
                    }
                    i += 1;
                }
            }
        }
        tokens.push(clean[start..i].to_string());
    }

    tokens
}

struct TokenCursor<'a> {
    tokens: &'a [String],
    pos: usize,
}

impl<'a> TokenCursor<'a> {
    fn new(tokens: &'a [String]) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> Option<&'a str> {
        self.tokens.get(self.pos).map(String::as_str)
    }

    fn next(&mut self) -> Option<&'a str> {
        let tok = self.tokens.get(self.pos).map(String::as_str)?;
        self.pos += 1;
        Some(tok)
    }
}

fn parse_dict_body(cur: &mut TokenCursor<'_>, expect_closing_brace: bool) -> KernelResult<BTreeMap<String, FoamEntry>> {
    let mut map = BTreeMap::new();
    while let Some(tok) = cur.peek() {
        if tok == "}" {
            if expect_closing_brace {
                cur.next();
                return Ok(map);
            } else {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    "Unexpected '}' at top level of OpenFOAM dictionary",
                ));
            }
        }
        if tok == ";" {
            cur.next();
            continue;
        }
        let key = cur.next().unwrap().to_string();
        match cur.peek() {
            Some("{") => {
                cur.next();
                let sub = parse_dict_body(cur, true)?;
                map.insert(key, FoamEntry::SubDict(sub));
            }
            Some(_) => {
                let mut vals = Vec::new();
                while let Some(v) = cur.next() {
                    if v == ";" {
                        break;
                    }
                    vals.push(v.to_string());
                }
                map.insert(key, FoamEntry::Tokens(vals));
            }
            None => {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Unexpected EOF after OpenFOAM dictionary key '{key}'"),
                ));
            }
        }
    }
    if expect_closing_brace {
        return Err(fvm_error(
            ErrorCode::INVALID_ARGUMENT,
            "Unclosed '{' in OpenFOAM dictionary",
        ));
    }
    Ok(map)
}

/// Parses an OpenFOAM ASCII dictionary file into a recursive [`BTreeMap<String, FoamEntry>`].
pub fn parse_foam_dict(raw: &str) -> KernelResult<BTreeMap<String, FoamEntry>> {
    let clean = strip_openfoam_comments_and_header(raw);
    let tokens = tokenize_foam_dict(&clean);
    let mut cur = TokenCursor::new(&tokens);
    parse_dict_body(&mut cur, false)
}

// ============================================================================
// Structured OpenFOAM Case Configuration Types
// ============================================================================

/// Initial internal field parsed from `0/U` or `0/p`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum OpenFoamInternalField<T> {
    Uniform(T),
    NonUniform(Vec<T>),
}

/// Parsed `0/U` velocity field dictionary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenFoamVectorField {
    pub dimensions: Option<[i32; 7]>,
    pub internal_field: OpenFoamInternalField<[f64; 3]>,
    pub boundary_field: BTreeMap<String, VelocityBc>,
}

/// Parsed `0/p` pressure field dictionary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenFoamScalarField {
    pub dimensions: Option<[i32; 7]>,
    pub internal_field: OpenFoamInternalField<f64>,
    pub boundary_field: BTreeMap<String, PressureBc>,
}

/// Parsed `constant/transportProperties` dictionary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransportProperties {
    pub transport_model: String,
    pub nu: f64,
    pub rho: f64,
    pub nu_dimensions: Option<[i32; 7]>,
}

/// Parsed `system/fvSchemes` dictionary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FvSchemes {
    pub ddt_scheme: String,
    pub grad_scheme: GradientScheme,
    pub div_phi_u: ConvectionScheme,
    pub laplacian_scheme: String,
    pub sn_grad_scheme: String,
    pub raw_div_schemes: BTreeMap<String, String>,
}

/// Parsed linear solver block inside `system/fvSolution`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FvLinearSolverEntry {
    pub solver: String,
    pub preconditioner: Option<String>,
    pub tolerance: f64,
    pub rel_tol: f64,
}

/// Parsed `system/fvSolution` dictionary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FvSolution {
    pub algorithm: PressureVelocityAlgorithm,
    pub u_solver: Option<FvLinearSolverEntry>,
    pub p_solver: Option<FvLinearSolverEntry>,
    pub alpha_u: f64,
    pub alpha_p: f64,
    pub n_piso_correctors: usize,
    pub n_non_orth_correctors: usize,
    pub p_ref_cell: usize,
    pub p_ref_value: f64,
    pub residual_u: f64,
    pub residual_p: f64,
}

/// Parsed `system/controlDict` dictionary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlDict {
    pub application: String,
    pub start_from: String,
    pub start_time: f64,
    pub stop_at: String,
    pub end_time: f64,
    pub delta_t: f64,
    pub write_interval: f64,
}

/// Complete OpenFOAM case loaded from a standard `0/`, `constant/`, `system/` directory tree.
#[derive(Debug, Clone)]
pub struct OpenFoamCase {
    pub mesh: FvMesh,
    pub u_field: OpenFoamVectorField,
    pub p_field: OpenFoamScalarField,
    pub transport: TransportProperties,
    pub fv_schemes: FvSchemes,
    pub fv_solution: FvSolution,
    pub control_dict: ControlDict,
}

// ============================================================================
// Token Parsing Helpers
// ============================================================================

fn parse_dimensions(tokens: &[String]) -> Option<[i32; 7]> {
    let start = tokens.iter().position(|t| t == "[")?;
    let end = tokens[start + 1..].iter().position(|t| t == "]")? + start + 1;
    let slice = &tokens[start + 1..end];
    if slice.len() != 7 {
        return None;
    }
    let mut dims = [0i32; 7];
    for (i, s) in slice.iter().enumerate() {
        dims[i] = s.parse::<i32>().ok()?;
    }
    Some(dims)
}

fn parse_f64_tok(tok: &str, ctx: &str) -> KernelResult<f64> {
    tok.parse::<f64>().map_err(|_| {
        fvm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("OpenFOAM {ctx}: invalid float token '{tok}'"),
        )
    })
}

fn parse_vec3_from_tokens(tokens: &[String], ctx: &str) -> KernelResult<[f64; 3]> {
    let lp = tokens.iter().position(|t| t == "(").ok_or_else(|| {
        fvm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("OpenFOAM {ctx}: expected '(' for vector, got {tokens:?}"),
        )
    })?;
    if lp + 4 >= tokens.len() || tokens[lp + 4] != ")" {
        return Err(fvm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("OpenFOAM {ctx}: malformed 3D vector in {tokens:?}"),
        ));
    }
    Ok([
        parse_f64_tok(&tokens[lp + 1], ctx)?,
        parse_f64_tok(&tokens[lp + 2], ctx)?,
        parse_f64_tok(&tokens[lp + 3], ctx)?,
    ])
}

fn parse_scalar_from_tokens(tokens: &[String], ctx: &str) -> KernelResult<f64> {
    // Handle `uniform 0.0` or `[0 2 -1 0 0 0 0] 0.01` or `nu [0 2 -1 ...] 0.01` or plain `0.01`
    let after_dims = if let Some(rb) = tokens.iter().position(|t| t == "]") {
        &tokens[rb + 1..]
    } else {
        tokens
    };
    for tok in after_dims {
        if tok == "uniform" {
            continue;
        }
        if let Ok(v) = tok.parse::<f64>() {
            return Ok(v);
        }
    }
    Err(fvm_error(
        ErrorCode::INVALID_ARGUMENT,
        format!("OpenFOAM {ctx}: could not find numeric scalar in {tokens:?}"),
    ))
}

fn parse_nonuniform_scalars(tokens: &[String], ctx: &str) -> KernelResult<Vec<f64>> {
    let lp = tokens.iter().position(|t| t == "(").ok_or_else(|| {
        fvm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("OpenFOAM {ctx}: expected '(' in nonuniform scalar list"),
        )
    })?;
    let rp = tokens[lp + 1..]
        .iter()
        .position(|t| t == ")")
        .map(|i| i + lp + 1)
        .ok_or_else(|| {
            fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("OpenFOAM {ctx}: unclosed '(' in nonuniform scalar list"),
            )
        })?;
    let mut vals = Vec::with_capacity(rp - lp - 1);
    for tok in &tokens[lp + 1..rp] {
        vals.push(parse_f64_tok(tok, ctx)?);
    }
    Ok(vals)
}

fn parse_nonuniform_vectors(tokens: &[String], ctx: &str) -> KernelResult<Vec<[f64; 3]>> {
    let lp = tokens.iter().position(|t| t == "(").ok_or_else(|| {
        fvm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("OpenFOAM {ctx}: expected '(' in nonuniform vector list"),
        )
    })?;
    let mut vals = Vec::new();
    let mut i = lp + 1;
    while i < tokens.len() {
        if tokens[i] == ")" {
            return Ok(vals);
        }
        if tokens[i] == "(" {
            if i + 4 >= tokens.len() || tokens[i + 4] != ")" {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("OpenFOAM {ctx}: malformed vector element in nonuniform list"),
                ));
            }
            vals.push([
                parse_f64_tok(&tokens[i + 1], ctx)?,
                parse_f64_tok(&tokens[i + 2], ctx)?,
                parse_f64_tok(&tokens[i + 3], ctx)?,
            ]);
            i += 5;
        } else {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("OpenFOAM {ctx}: unexpected token '{}' in nonuniform vector list", tokens[i]),
            ));
        }
    }
    Err(fvm_error(
        ErrorCode::INVALID_ARGUMENT,
        format!("OpenFOAM {ctx}: unclosed nonuniform vector list"),
    ))
}

// ============================================================================
// Individual OpenFOAM Dictionary Parsers
// ============================================================================

/// Parses an OpenFOAM `0/U` file into [`OpenFoamVectorField`].
pub fn parse_openfoam_u_field(raw: &str) -> KernelResult<OpenFoamVectorField> {
    let dict = parse_foam_dict(raw)?;
    let dimensions = dict
        .get("dimensions")
        .and_then(FoamEntry::as_tokens)
        .and_then(|t| parse_dimensions(t));

    let internal_field = match dict.get("internalField").and_then(FoamEntry::as_tokens) {
        Some(toks) if toks.first().map(String::as_str) == Some("nonuniform") => {
            OpenFoamInternalField::NonUniform(parse_nonuniform_vectors(toks, "0/U internalField")?)
        }
        Some(toks) => {
            OpenFoamInternalField::Uniform(parse_vec3_from_tokens(toks, "0/U internalField")?)
        }
        None => OpenFoamInternalField::Uniform([0.0, 0.0, 0.0]),
    };

    let mut boundary_field = BTreeMap::new();
    if let Some(bf) = dict.get("boundaryField").and_then(FoamEntry::as_subdict) {
        for (patch_name, entry) in bf {
            let sub = entry.as_subdict().ok_or_else(|| {
                fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("0/U boundaryField.{patch_name} must be a sub-dictionary"),
                )
            })?;
            let bc_type = sub
                .get("type")
                .and_then(FoamEntry::as_tokens)
                .and_then(|t| t.first())
                .map(String::as_str)
                .unwrap_or("zeroGradient");

            let bc = match bc_type {
                "fixedValue" => {
                    let val_toks = sub
                        .get("value")
                        .and_then(FoamEntry::as_tokens)
                        .ok_or_else(|| {
                            fvm_error(
                                ErrorCode::INVALID_ARGUMENT,
                                format!("0/U patch '{patch_name}' fixedValue missing 'value'"),
                            )
                        })?;
                    VelocityBc::FixedValue {
                        value: parse_vec3_from_tokens(val_toks, &format!("0/U.{patch_name}.value"))?,
                    }
                }
                "noSlip" => VelocityBc::NoSlip,
                "zeroGradient" | "inletOutlet" | "pressureInletOutletVelocity" => {
                    VelocityBc::ZeroGradient
                }
                "slip" | "symmetry" | "symmetryPlane" => VelocityBc::Slip,
                "empty" => VelocityBc::Empty,
                other => {
                    return Err(fvm_error(
                        ErrorCode::INVALID_ARGUMENT,
                        format!("Unsupported 0/U boundary condition type '{other}' on patch '{patch_name}'"),
                    ));
                }
            };
            boundary_field.insert(patch_name.clone(), bc);
        }
    }

    Ok(OpenFoamVectorField {
        dimensions,
        internal_field,
        boundary_field,
    })
}

/// Parses an OpenFOAM `0/p` file into [`OpenFoamScalarField`].
pub fn parse_openfoam_p_field(raw: &str) -> KernelResult<OpenFoamScalarField> {
    let dict = parse_foam_dict(raw)?;
    let dimensions = dict
        .get("dimensions")
        .and_then(FoamEntry::as_tokens)
        .and_then(|t| parse_dimensions(t));

    let internal_field = match dict.get("internalField").and_then(FoamEntry::as_tokens) {
        Some(toks) if toks.first().map(String::as_str) == Some("nonuniform") => {
            OpenFoamInternalField::NonUniform(parse_nonuniform_scalars(toks, "0/p internalField")?)
        }
        Some(toks) => {
            OpenFoamInternalField::Uniform(parse_scalar_from_tokens(toks, "0/p internalField")?)
        }
        None => OpenFoamInternalField::Uniform(0.0),
    };

    let mut boundary_field = BTreeMap::new();
    if let Some(bf) = dict.get("boundaryField").and_then(FoamEntry::as_subdict) {
        for (patch_name, entry) in bf {
            let sub = entry.as_subdict().ok_or_else(|| {
                fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("0/p boundaryField.{patch_name} must be a sub-dictionary"),
                )
            })?;
            let bc_type = sub
                .get("type")
                .and_then(FoamEntry::as_tokens)
                .and_then(|t| t.first())
                .map(String::as_str)
                .unwrap_or("zeroGradient");

            let bc = match bc_type {
                "fixedValue" | "totalPressure" => {
                    let val_toks = sub
                        .get("value")
                        .or_else(|| sub.get("p0"))
                        .and_then(FoamEntry::as_tokens)
                        .ok_or_else(|| {
                            fvm_error(
                                ErrorCode::INVALID_ARGUMENT,
                                format!("0/p patch '{patch_name}' fixedValue missing 'value'"),
                            )
                        })?;
                    PressureBc::FixedValue {
                        value: parse_scalar_from_tokens(val_toks, &format!("0/p.{patch_name}.value"))?,
                    }
                }
                "zeroGradient" | "fixedFluxPressure" | "slip" | "symmetry" | "symmetryPlane" => {
                    PressureBc::ZeroGradient
                }
                "empty" => PressureBc::Empty,
                other => {
                    return Err(fvm_error(
                        ErrorCode::INVALID_ARGUMENT,
                        format!("Unsupported 0/p boundary condition type '{other}' on patch '{patch_name}'"),
                    ));
                }
            };
            boundary_field.insert(patch_name.clone(), bc);
        }
    }

    Ok(OpenFoamScalarField {
        dimensions,
        internal_field,
        boundary_field,
    })
}

/// Parses an OpenFOAM `constant/transportProperties` file (supports both `nu [0 2 -1 0 0 0 0] 0.01;`
/// and `nu nu [0 2 -1 0 0 0 0] 0.01;` forms, plus optional `rho`).
pub fn parse_transport_properties(raw: &str) -> KernelResult<TransportProperties> {
    let dict = parse_foam_dict(raw)?;
    let transport_model = dict
        .get("transportModel")
        .and_then(FoamEntry::as_tokens)
        .and_then(|t| t.first())
        .cloned()
        .unwrap_or_else(|| "Newtonian".to_string());

    let nu_toks = dict
        .get("nu")
        .and_then(FoamEntry::as_tokens)
        .ok_or_else(|| {
            fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                "constant/transportProperties missing 'nu' entry",
            )
        })?;
    let nu = parse_scalar_from_tokens(nu_toks, "transportProperties.nu")?;
    let nu_dimensions = parse_dimensions(nu_toks);

    let rho = match dict.get("rho").and_then(FoamEntry::as_tokens) {
        Some(t) => parse_scalar_from_tokens(t, "transportProperties.rho")?,
        None => 1.0,
    };

    Ok(TransportProperties {
        transport_model,
        nu,
        rho,
        nu_dimensions,
    })
}

fn map_openfoam_convection_scheme(tokens: &[String]) -> ConvectionScheme {
    let joined = tokens.join(" ").to_ascii_lowercase();
    if joined.contains("superbee") {
        ConvectionScheme::Superbee
    } else if joined.contains("vanleer") || joined.contains("van_leer") {
        ConvectionScheme::VanLeer
    } else if joined.contains("minmod") {
        ConvectionScheme::Minmod
    } else if joined.contains("linearupwind") || joined.contains("linear_upwind") {
        ConvectionScheme::LinearUpwind
    } else if joined.contains("upwind") {
        ConvectionScheme::Upwind
    } else if joined.contains("limitedlinear") || joined.contains("linear") || joined.contains("central") {
        ConvectionScheme::Central
    } else {
        ConvectionScheme::Upwind
    }
}

/// Parses an OpenFOAM `system/fvSchemes` dictionary.
pub fn parse_fv_schemes(raw: &str) -> KernelResult<FvSchemes> {
    let dict = parse_foam_dict(raw)?;

    let first_entry_str = |sub_name: &str, preferred_key: &str, default: &str| -> String {
        dict.get(sub_name)
            .and_then(FoamEntry::as_subdict)
            .and_then(|sub| {
                sub.get(preferred_key)
                    .or_else(|| sub.get("default"))
                    .and_then(FoamEntry::as_tokens)
                    .map(|t| t.join(" "))
            })
            .unwrap_or_else(|| default.to_string())
    };

    let ddt_scheme = first_entry_str("ddtSchemes", "default", "steadyState");
    let grad_raw = first_entry_str("gradSchemes", "default", "Gauss linear");
    let grad_scheme = if grad_raw.to_ascii_lowercase().contains("leastsquares")
        || grad_raw.to_ascii_lowercase().contains("least_squares")
    {
        GradientScheme::LeastSquares
    } else {
        GradientScheme::GreenGauss
    };

    let mut raw_div_schemes = BTreeMap::new();
    let mut div_phi_u = ConvectionScheme::LinearUpwind;
    if let Some(div_sub) = dict.get("divSchemes").and_then(FoamEntry::as_subdict) {
        for (k, v) in div_sub {
            if let Some(toks) = v.as_tokens() {
                raw_div_schemes.insert(k.clone(), toks.join(" "));
            }
        }
        let u_toks = div_sub
            .get("div(phi,U)")
            .or_else(|| div_sub.get("bounded Gauss"))
            .or_else(|| div_sub.get("default"))
            .and_then(FoamEntry::as_tokens);
        if let Some(toks) = u_toks {
            div_phi_u = map_openfoam_convection_scheme(toks);
        }
    }

    let laplacian_scheme = first_entry_str("laplacianSchemes", "default", "Gauss linear corrected");
    let sn_grad_scheme = first_entry_str("snGradSchemes", "default", "corrected");

    Ok(FvSchemes {
        ddt_scheme,
        grad_scheme,
        div_phi_u,
        laplacian_scheme,
        sn_grad_scheme,
        raw_div_schemes,
    })
}

fn parse_solver_entry(sub: &BTreeMap<String, FoamEntry>) -> FvLinearSolverEntry {
    let solver = sub
        .get("solver")
        .and_then(FoamEntry::as_tokens)
        .and_then(|t| t.first())
        .cloned()
        .unwrap_or_else(|| "PCG".to_string());
    let preconditioner = sub
        .get("preconditioner")
        .and_then(FoamEntry::as_tokens)
        .and_then(|t| t.first())
        .cloned();
    let tolerance = sub
        .get("tolerance")
        .and_then(FoamEntry::as_tokens)
        .and_then(|t| parse_scalar_from_tokens(t, "tolerance").ok())
        .unwrap_or(1e-7);
    let rel_tol = sub
        .get("relTol")
        .and_then(FoamEntry::as_tokens)
        .and_then(|t| parse_scalar_from_tokens(t, "relTol").ok())
        .unwrap_or(0.0);
    FvLinearSolverEntry {
        solver,
        preconditioner,
        tolerance,
        rel_tol,
    }
}

/// Parses an OpenFOAM `system/fvSolution` dictionary.
pub fn parse_fv_solution(raw: &str) -> KernelResult<FvSolution> {
    let dict = parse_foam_dict(raw)?;

    let (u_solver, p_solver) = if let Some(solvers_sub) = dict.get("solvers").and_then(FoamEntry::as_subdict) {
        let u_s = solvers_sub
            .get("U")
            .and_then(FoamEntry::as_subdict)
            .map(parse_solver_entry);
        let p_s = solvers_sub
            .get("p")
            .and_then(FoamEntry::as_subdict)
            .map(parse_solver_entry);
        (u_s, p_s)
    } else {
        (None, None)
    };

    let has_piso = dict.contains_key("PISO");
    let has_simple = dict.contains_key("SIMPLE");
    let algorithm = if has_piso && !has_simple {
        PressureVelocityAlgorithm::Piso
    } else {
        PressureVelocityAlgorithm::Simple
    };

    let algo_sub = dict
        .get("PISO")
        .or_else(|| dict.get("SIMPLE"))
        .or_else(|| dict.get("PIMPLE"))
        .and_then(FoamEntry::as_subdict);

    let mut n_piso_correctors = 2usize;
    let mut n_non_orth_correctors = 0usize;
    let mut p_ref_cell = 0usize;
    let mut p_ref_value = 0.0_f64;
    let mut residual_u = 1e-6_f64;
    let mut residual_p = 1e-6_f64;

    if let Some(sub) = algo_sub {
        if let Some(toks) = sub.get("nCorrectors").and_then(FoamEntry::as_tokens) {
            if let Ok(v) = parse_scalar_from_tokens(toks, "nCorrectors") {
                n_piso_correctors = (v.round() as usize).max(1);
            }
        }
        if let Some(toks) = sub.get("nNonOrthogonalCorrectors").and_then(FoamEntry::as_tokens) {
            if let Ok(v) = parse_scalar_from_tokens(toks, "nNonOrthogonalCorrectors") {
                n_non_orth_correctors = v.round().max(0.0) as usize;
            }
        }
        if let Some(toks) = sub.get("pRefCell").and_then(FoamEntry::as_tokens) {
            if let Ok(v) = parse_scalar_from_tokens(toks, "pRefCell") {
                p_ref_cell = v.round().max(0.0) as usize;
            }
        }
        if let Some(toks) = sub.get("pRefValue").and_then(FoamEntry::as_tokens) {
            if let Ok(v) = parse_scalar_from_tokens(toks, "pRefValue") {
                p_ref_value = v;
            }
        }
        if let Some(rc) = sub.get("residualControl").and_then(FoamEntry::as_subdict) {
            if let Some(toks) = rc.get("U").and_then(FoamEntry::as_tokens) {
                if let Ok(v) = parse_scalar_from_tokens(toks, "residualControl.U") {
                    residual_u = v;
                }
            }
            if let Some(toks) = rc.get("p").and_then(FoamEntry::as_tokens) {
                if let Ok(v) = parse_scalar_from_tokens(toks, "residualControl.p") {
                    residual_p = v;
                }
            }
        }
    }

    let mut alpha_u = if algorithm == PressureVelocityAlgorithm::Piso { 1.0 } else { 0.7 };
    let mut alpha_p = if algorithm == PressureVelocityAlgorithm::Piso { 1.0 } else { 0.3 };

    if let Some(rf) = dict.get("relaxationFactors").and_then(FoamEntry::as_subdict) {
        if let Some(fields) = rf.get("fields").and_then(FoamEntry::as_subdict) {
            if let Some(toks) = fields.get("p").and_then(FoamEntry::as_tokens) {
                if let Ok(v) = parse_scalar_from_tokens(toks, "relaxationFactors.fields.p") {
                    alpha_p = v;
                }
            }
        } else if let Some(toks) = rf.get("p").and_then(FoamEntry::as_tokens) {
            if let Ok(v) = parse_scalar_from_tokens(toks, "relaxationFactors.p") {
                alpha_p = v;
            }
        }
        if let Some(eqs) = rf.get("equations").and_then(FoamEntry::as_subdict) {
            if let Some(toks) = eqs.get("U").and_then(FoamEntry::as_tokens) {
                if let Ok(v) = parse_scalar_from_tokens(toks, "relaxationFactors.equations.U") {
                    alpha_u = v;
                }
            }
        } else if let Some(toks) = rf.get("U").and_then(FoamEntry::as_tokens) {
            if let Ok(v) = parse_scalar_from_tokens(toks, "relaxationFactors.U") {
                alpha_u = v;
            }
        }
    }

    Ok(FvSolution {
        algorithm,
        u_solver,
        p_solver,
        alpha_u,
        alpha_p,
        n_piso_correctors,
        n_non_orth_correctors,
        p_ref_cell,
        p_ref_value,
        residual_u,
        residual_p,
    })
}

/// Parses an OpenFOAM `system/controlDict` dictionary.
pub fn parse_control_dict(raw: &str) -> KernelResult<ControlDict> {
    let dict = parse_foam_dict(raw)?;
    let get_str = |k: &str, default: &str| -> String {
        dict.get(k)
            .and_then(FoamEntry::as_tokens)
            .and_then(|t| t.first())
            .cloned()
            .unwrap_or_else(|| default.to_string())
    };
    let get_f64 = |k: &str, default: f64| -> KernelResult<f64> {
        match dict.get(k).and_then(FoamEntry::as_tokens) {
            Some(t) => parse_scalar_from_tokens(t, &format!("controlDict.{k}")),
            None => Ok(default),
        }
    };

    Ok(ControlDict {
        application: get_str("application", "simpleFoam"),
        start_from: get_str("startFrom", "startTime"),
        start_time: get_f64("startTime", 0.0)?,
        stop_at: get_str("stopAt", "endTime"),
        end_time: get_f64("endTime", 100.0)?,
        delta_t: get_f64("deltaT", 1.0)?,
        write_interval: get_f64("writeInterval", 10.0)?,
    })
}

impl OpenFoamCase {
    /// Reads a complete OpenFOAM case directory containing:
    /// - `constant/polyMesh/{points,faces,owner,neighbour,boundary}`
    /// - `constant/transportProperties`
    /// - `0/U` and `0/p`
    /// - `system/fvSchemes`, `system/fvSolution`, and `system/controlDict`
    pub fn from_dir(case_dir: &Path) -> KernelResult<Self> {
        let read_file = |rel: &str| -> KernelResult<String> {
            let full = case_dir.join(rel);
            fs::read_to_string(&full).map_err(|e| {
                fvm_error(
                    "FVM_IO_ERROR",
                    format!("Failed to read OpenFOAM case file '{}': {e}", full.display()),
                )
            })
        };

        let mesh = FvMesh::from_openfoam_polymesh(&case_dir.join("constant").join("polyMesh"))?;
        let u_field = parse_openfoam_u_field(&read_file("0/U")?)?;
        let p_field = parse_openfoam_p_field(&read_file("0/p")?)?;
        let transport = parse_transport_properties(&read_file("constant/transportProperties")?)?;
        let fv_schemes = parse_fv_schemes(&read_file("system/fvSchemes")?)?;
        let fv_solution = parse_fv_solution(&read_file("system/fvSolution")?)?;
        let control_dict = parse_control_dict(&read_file("system/controlDict")?)?;

        Ok(Self {
            mesh,
            u_field,
            p_field,
            transport,
            fv_schemes,
            fv_solution,
            control_dict,
        })
    }

    /// Converts this parsed OpenFOAM case into a ready-to-run [`NavierStokesSpec`].
    pub fn to_navier_stokes_spec(&self) -> NavierStokesSpec {
        let app = self.control_dict.application.to_ascii_lowercase();
        let algorithm = if app.contains("ico") || app.contains("piso") {
            PressureVelocityAlgorithm::Piso
        } else if app.contains("simple") {
            PressureVelocityAlgorithm::Simple
        } else {
            self.fv_solution.algorithm
        };

        let n_cells = self.mesh.num_cells();
        let initial_velocity = match &self.u_field.internal_field {
            OpenFoamInternalField::Uniform(v) => vec![*v; n_cells],
            OpenFoamInternalField::NonUniform(vs) => vs.clone(),
        };
        let initial_pressure = match &self.p_field.internal_field {
            OpenFoamInternalField::Uniform(v) => vec![*v; n_cells],
            OpenFoamInternalField::NonUniform(vs) => vs.clone(),
        };

        let total_time = (self.control_dict.end_time - self.control_dict.start_time).max(0.0);
        let steps_raw = if self.control_dict.delta_t > 0.0 {
            (total_time / self.control_dict.delta_t).round().max(1.0) as usize
        } else {
            100
        };

        let mut spec = match algorithm {
            PressureVelocityAlgorithm::Simple => NavierStokesSpec::steady_simple(self.transport.nu),
            PressureVelocityAlgorithm::Piso => NavierStokesSpec::transient_piso(
                self.transport.nu,
                self.control_dict.delta_t,
                steps_raw,
            ),
        };

        spec.rho = self.transport.rho;
        spec.scheme = self.fv_schemes.div_phi_u;
        spec.grad_scheme = self.fv_schemes.grad_scheme;
        spec.velocity_bcs = self.u_field.boundary_field.clone();
        spec.pressure_bcs = self.p_field.boundary_field.clone();
        spec.initial_velocity = initial_velocity;
        spec.initial_pressure = initial_pressure;
        spec.alpha_u = self.fv_solution.alpha_u;
        spec.alpha_p = self.fv_solution.alpha_p;
        spec.p_ref_cell = self.fv_solution.p_ref_cell;
        spec.p_ref_value = self.fv_solution.p_ref_value;
        spec.n_piso_correctors = self.fv_solution.n_piso_correctors;
        spec.n_non_orth_correctors = self.fv_solution.n_non_orth_correctors;
        spec.tolerance = self.fv_solution.residual_u.min(self.fv_solution.residual_p);
        if algorithm == PressureVelocityAlgorithm::Simple {
            spec.max_iterations = steps_raw;
        }
        spec
    }

    /// Executes the parsed OpenFOAM case using the specified linear solver backend.
    pub fn solve(&self, solver_choice: &FvmLinearSolverChoice) -> KernelResult<NavierStokesResult> {
        let spec = self.to_navier_stokes_spec();
        solve_navier_stokes(&self.mesh, &spec, solver_choice)
    }
}
