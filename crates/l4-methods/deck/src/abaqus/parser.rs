//! Streaming tokenizer for Abaqus `.inp` decks with `*INCLUDE` expansion,
//! comment stripping (`**`), keyword/parameter parsing, and data line capture.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::error::DeckError;
use crate::protocol::ImportOptions;

/// Single data line under an Abaqus keyword block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbaqusDataLine {
    pub text: String,
    pub file: Option<String>,
    pub line: usize,
}

/// Tokenized Abaqus keyword block (`*KEYWORD, PARAM=VAL` + following data lines).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbaqusBlock {
    /// Canonical upper-case keyword name including leading `*` (e.g., `"*NODE"`, `"*SOLID SECTION"`).
    pub keyword: String,
    /// Upper-case parameter keys mapped to optional trimmed values (flag params have `None`).
    pub params: BTreeMap<String, Option<String>>,
    pub data_lines: Vec<AbaqusDataLine>,
    pub file: Option<String>,
    pub line: usize,
}

impl AbaqusBlock {
    pub fn param(&self, key: &str) -> Option<&str> {
        self.params
            .get(&key.to_ascii_uppercase())
            .and_then(|v| v.as_deref())
    }

    pub fn has_flag(&self, key: &str) -> bool {
        self.params.contains_key(&key.to_ascii_uppercase())
    }
}

#[derive(Debug, Clone)]
struct SourceLine {
    text: String,
    file: Option<String>,
    line: usize,
}

/// Parses an Abaqus `.inp` string into ordered keyword blocks (expanding `*INCLUDE`).
pub fn parse_abaqus_blocks(
    input: &str,
    source_name: Option<&str>,
    options: &ImportOptions,
) -> Result<Vec<AbaqusBlock>, DeckError> {
    let mut expanded = Vec::new();
    let mut include_stack: Vec<PathBuf> = Vec::new();
    if let Some(name) = source_name {
        if let Ok(canon) = std::fs::canonicalize(name) {
            include_stack.push(canon);
        }
    }

    expand_abaqus_lines(
        input,
        source_name,
        options.base_dir.as_deref(),
        0,
        options.max_include_depth,
        &mut include_stack,
        &mut expanded,
    )?;

    let mut blocks: Vec<AbaqusBlock> = Vec::new();

    for sl in expanded {
        let trimmed = sl.text.trim();
        if trimmed.is_empty() || trimmed.starts_with("**") {
            continue;
        }
        if trimmed.starts_with('*') {
            let (keyword, params) = parse_keyword_header(trimmed);
            blocks.push(AbaqusBlock {
                keyword,
                params,
                data_lines: Vec::new(),
                file: sl.file,
                line: sl.line,
            });
        } else {
            let current = blocks.last_mut().ok_or_else(|| {
                DeckError::parse_error(
                    sl.file.as_deref(),
                    sl.line,
                    None,
                    format!("Abaqus data line appeared before any *KEYWORD: `{trimmed}`"),
                )
            })?;
            current.data_lines.push(AbaqusDataLine {
                text: trimmed.to_string(),
                file: sl.file,
                line: sl.line,
            });
        }
    }

    Ok(blocks)
}

fn expand_abaqus_lines(
    input: &str,
    source_name: Option<&str>,
    current_dir: Option<&Path>,
    depth: usize,
    max_depth: usize,
    include_stack: &mut Vec<PathBuf>,
    out: &mut Vec<SourceLine>,
) -> Result<(), DeckError> {
    for (idx, raw) in input.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw.trim();
        if trimmed.starts_with('*') && !trimmed.starts_with("**") {
            let (kw, params) = parse_keyword_header(trimmed);
            if kw == "*INCLUDE" {
                let inc_path_str = params
                    .get("INPUT")
                    .and_then(|v| v.clone())
                    .ok_or_else(|| {
                        DeckError::parse_error(
                            source_name,
                            line_no,
                            Some("*INCLUDE"),
                            "*INCLUDE missing INPUT=<path> parameter",
                        )
                    })?;
                if depth >= max_depth {
                    return Err(DeckError::include_error(
                        source_name,
                        line_no,
                        inc_path_str,
                        format!("maximum *INCLUDE nesting depth ({max_depth}) exceeded"),
                    ));
                }
                let p = PathBuf::from(&inc_path_str);
                let resolved = if p.is_absolute() {
                    p
                } else if let Some(dir) = current_dir {
                    dir.join(p)
                } else {
                    p
                };
                let canon = std::fs::canonicalize(&resolved).map_err(|e| {
                    DeckError::include_error(
                        source_name,
                        line_no,
                        &inc_path_str,
                        format!("cannot open `{}`: {e}", resolved.display()),
                    )
                })?;
                if include_stack.contains(&canon) {
                    return Err(DeckError::include_error(
                        source_name,
                        line_no,
                        &inc_path_str,
                        "circular *INCLUDE cycle detected",
                    ));
                }
                let content = crate::protocol::read_deck_text(&canon).map_err(|e| {
                    DeckError::include_error(
                        source_name,
                        line_no,
                        &inc_path_str,
                        format!("failed to read `{}`: {e}", canon.display()),
                    )
                })?;
                include_stack.push(canon.clone());
                let child_name = canon.display().to_string();
                expand_abaqus_lines(
                    &content,
                    Some(&child_name),
                    canon.parent(),
                    depth + 1,
                    max_depth,
                    include_stack,
                    out,
                )?;
                include_stack.pop();
                continue;
            }
        }
        out.push(SourceLine {
            text: raw.to_string(),
            file: source_name.map(str::to_string),
            line: line_no,
        });
    }
    Ok(())
}

fn parse_keyword_header(line: &str) -> (String, BTreeMap<String, Option<String>>) {
    let mut parts = line.split(',');
    let raw_kw = parts.next().unwrap_or("").trim();
    // Collapse multiple internal spaces in multi-word keywords (e.g. `*SOLID  SECTION`).
    let kw = format!(
        "*{}",
        raw_kw
            .trim_start_matches('*')
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_uppercase()
    );
    let mut params = BTreeMap::new();
    for part in parts {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((k, v)) = p.split_once('=') {
            let key = k.trim().to_ascii_uppercase();
            let val = v.trim().trim_matches('"').trim_matches('\'').to_string();
            params.insert(key, Some(val));
        } else {
            params.insert(p.to_ascii_uppercase(), None);
        }
    }
    (kw, params)
}

/// Splits a comma-separated Abaqus data line into trimmed fields.
pub fn split_csv_fields(line: &str) -> Vec<&str> {
    line.split(',').map(str::trim).collect()
}
