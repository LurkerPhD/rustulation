//! Stage 1 NASTRAN `.bdf`/`.dat` streaming lexer:
//! - Recursive `INCLUDE` expansion with cycle and depth protection
//! - Executive Control / Case Control / Bulk Data section splitting
//! - Immediate hard error (`UnsupportedAlterCard`) on `ALTER`
//! - Free-field (comma), Small-field (8-char fixed), Large-field (`*` 16-char fixed)
//! - Exponent-less NASTRAN floats (`1.25-5`, `2.1+5`, `-3.0-4`, `1.2D-3`)
//! - Continuation assembly (blank, `+tag`, `*tag`, free-field leading `,`)
//! - `$ HMNAME` and `$ ANSA_NAME` semantic comment extraction

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::error::DeckError;
use crate::protocol::ImportOptions;

/// Extracted semantic name from `$ HMNAME` or `$ ANSA_NAME` comment directives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticName {
    pub source_tag: String,
    pub entity_kind: String,
    pub external_id: i64,
    pub name: String,
    pub file: Option<String>,
    pub line: usize,
}

/// Raw tokenized bulk-data card with normalized data fields (`fields[0]` is field 2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawBulkCard {
    pub name: String,
    pub fields: Vec<String>,
    pub file: Option<String>,
    pub line: usize,
}

/// Raw Case Control directive line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawCaseLine {
    pub text: String,
    pub file: Option<String>,
    pub line: usize,
}

/// Parsed Executive Control metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExecutiveControl {
    pub sol: Option<String>,
    pub raw_lines: Vec<RawCaseLine>,
}

/// Complete Stage 1 parsed token stream for a NASTRAN deck.
#[derive(Debug, Clone, Default)]
pub struct ParsedNastranDeck {
    pub executive: ExecutiveControl,
    pub case_control: Vec<RawCaseLine>,
    pub bulk_cards: Vec<RawBulkCard>,
    pub semantic_names: Vec<SemanticName>,
}

#[derive(Debug, Clone)]
struct SourceLine {
    text: String,
    file: Option<String>,
    line: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    Executive,
    CaseControl,
    BulkData,
}

/// Parses a NASTRAN real number supporting exponent-less scientific notation
/// (e.g., `1.25-5`, `2.1+5`, `-3.0-4`, `.5-2`, `1.2D-5`) and Fortran/NASTRAN
/// embedded whitespace around signs or exponent markers (e.g., `10.4  +6`,
/// `1.6  E7`, `12.5 E-6`, `- 1.0`, `1.0 + 3`).
pub fn parse_nastran_f64(raw: &str) -> Result<f64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty float field".to_string());
    }

    // Collapse internal whitespace only where adjacent to a sign (`+`, `-`) or
    // exponent indicator (`E`, `e`, `D`, `d`), so Fortran-style fixed-width
    // floats like `10.4  +6`, `1.6  E7`, `12.5 E-6`, `- 1.0`, and `1.0 + 3`
    // parse cleanly while genuinely separate numbers like `1 2` still fail.
    let collapsed = collapse_nastran_float_whitespace(s);

    // Normalize Fortran 'D'/'d' exponent marker to 'e'.
    let normalized: String = collapsed
        .chars()
        .map(|c| if c == 'D' || c == 'd' { 'e' } else { c })
        .collect();

    let candidate = if normalized.contains('e') || normalized.contains('E') {
        normalized
    } else {
        // Scan after any leading sign for an embedded '+' or '-' representing an omitted 'e'.
        let bytes = normalized.as_bytes();
        let start = if bytes[0] == b'+' || bytes[0] == b'-' {
            1
        } else {
            0
        };
        let mut split_idx = None;
        let mut saw_digit_or_dot = false;
        for (i, &b) in bytes.iter().enumerate().skip(start) {
            if b.is_ascii_digit() || b == b'.' {
                saw_digit_or_dot = true;
            } else if (b == b'+' || b == b'-') && saw_digit_or_dot {
                split_idx = Some(i);
                break;
            }
        }
        if let Some(idx) = split_idx {
            let mut out = String::with_capacity(normalized.len() + 1);
            out.push_str(&normalized[..idx]);
            out.push('e');
            out.push_str(&normalized[idx..]);
            out
        } else {
            normalized
        }
    };

    let val: f64 = candidate
        .parse()
        .map_err(|_| format!("invalid NASTRAN float `{raw}`"))?;
    if !val.is_finite() {
        return Err(format!("non-finite NASTRAN float `{raw}`"));
    }
    Ok(val)
}

/// Parses an integer field (accepting NASTRAN whitespace padding).
pub fn parse_nastran_i64(raw: &str) -> Result<i64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty integer field".to_string());
    }
    s.parse::<i64>()
        .map_err(|_| format!("invalid NASTRAN integer `{raw}`"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveFormat {
    Small,
    Large,
    Free,
}

/// Executes Stage 1 streaming lexing on a NASTRAN deck string (with recursive `INCLUDE` resolution).
pub fn lex_nastran(
    input: &str,
    source_name: Option<&str>,
    options: &ImportOptions,
) -> Result<ParsedNastranDeck, DeckError> {
    let mut expanded = Vec::new();
    let mut include_stack: Vec<PathBuf> = Vec::new();
    if let Some(name) = source_name {
        if let Ok(canon) = std::fs::canonicalize(name) {
            include_stack.push(canon);
        }
    }

    expand_lines(
        input,
        source_name,
        options.base_dir.as_deref(),
        0,
        options.max_include_depth,
        &mut include_stack,
        &mut expanded,
    )?;

    let mut deck = ParsedNastranDeck::default();
    let mut section = detect_initial_section(&expanded);

    // State for assembling bulk-data continuations:
    // `(card_idx, active_format, next_tag, ended_with_comma)`.
    let mut active_card: Option<(usize, ActiveFormat, Option<String>, bool)> = None;
    let mut pending_by_tag: BTreeMap<String, (usize, ActiveFormat)> = BTreeMap::new();

    for sl in expanded {
        let raw_line = sl.text.trim_end_matches(&['\r', '\n'][..]);
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Comment line: extract $ HMNAME / $ ANSA_NAME before skipping.
        if trimmed.starts_with('$') {
            if let Some(sem) = parse_semantic_comment(trimmed, sl.file.clone(), sl.line) {
                deck.semantic_names.push(sem);
            }
            continue;
        }

        // Strip inline `$` comments for parsing.
        let code = strip_inline_comment(raw_line);
        let code_trimmed = code.trim();
        if code_trimmed.is_empty() {
            continue;
        }
        let upper = code_trimmed.to_ascii_uppercase();

        match section {
            Section::Executive => {
                // Dedicated hard error on DMAP ALTER cards — NEVER silently ignored!
                if is_alter_directive(&upper) {
                    return Err(DeckError::unsupported_alter(
                        sl.file.as_deref(),
                        sl.line,
                        trimmed,
                    ));
                }
                if upper == "CEND" || upper.starts_with("CEND ") || upper.starts_with("CEND,") {
                    section = Section::CaseControl;
                    continue;
                }
                if is_begin_bulk(&upper) {
                    section = Section::BulkData;
                    continue;
                }
                if let Some(sol) = parse_sol_line(&upper) {
                    deck.executive.sol = Some(sol);
                }
                deck.executive.raw_lines.push(RawCaseLine {
                    text: code_trimmed.to_string(),
                    file: sl.file,
                    line: sl.line,
                });
            }
            Section::CaseControl => {
                if is_alter_directive(&upper) {
                    return Err(DeckError::unsupported_alter(
                        sl.file.as_deref(),
                        sl.line,
                        trimmed,
                    ));
                }
                if is_begin_bulk(&upper) {
                    section = Section::BulkData;
                    continue;
                }
                deck.case_control.push(RawCaseLine {
                    text: code_trimmed.to_string(),
                    file: sl.file,
                    line: sl.line,
                });
            }
            Section::BulkData => {
                if upper == "ENDDATA" || upper.starts_with("ENDDATA ") {
                    break;
                }
                // Guard against ALTER even if placed after BEGIN BULK in malformed decks.
                if is_alter_directive(&upper) {
                    return Err(DeckError::unsupported_alter(
                        sl.file.as_deref(),
                        sl.line,
                        trimmed,
                    ));
                }

                // NASTRAN standard 8-column tab expansion prior to fixed-width column slicing.
                let code_expanded = expand_tabs_8(code);
                let code = code_expanded.as_ref();

                let is_free = code.contains(',');
                if is_free {
                    let ended_with_comma = code_trimmed.ends_with(',');
                    let tokens = split_free_fields(code);
                    let first = tokens.first().map(|s| s.as_str()).unwrap_or("");
                    let first_norm = normalize_cont_tag(first);
                    let first_is_cont = first.is_empty()
                        || first.starts_with('+')
                        || first.starts_with('*')
                        || (!first_norm.is_empty() && pending_by_tag.contains_key(&first_norm));

                    // Handle trailing-comma free-field continuations without a leading comma or
                    // `+tag` (e.g., `BSURF, 1, 1050, ...,\n1054, 1002, ...`): NASTRAN bulk card
                    // names always begin with an ASCII letter, whereas bare continuation lines
                    // begin with a numeric/non-alphabetic token.
                    let prev_ended_with_comma = active_card
                        .as_ref()
                        .map(|&(_, _, _, ewc)| ewc)
                        .unwrap_or(false);
                    let first_starts_alpha = first
                        .chars()
                        .next()
                        .map(|c| c.is_ascii_alphabetic())
                        .unwrap_or(false);
                    let is_bare_trailing_comma_cont =
                        !first_is_cont && prev_ended_with_comma && !first_starts_alpha;

                    if is_bare_trailing_comma_cont {
                        let (card_idx, fmt, _, _) =
                            active_card.as_ref().expect("prev_ended_with_comma implies active_card");
                        let (card_idx, fmt) = (*card_idx, *fmt);
                        // Drop trailing empty token caused by the previous line's trailing comma
                        // so numeric continuation items flow contiguously.
                        if deck.bulk_cards[card_idx]
                            .fields
                            .last()
                            .map(|s| s.is_empty())
                            .unwrap_or(false)
                        {
                            deck.bulk_cards[card_idx].fields.pop();
                        }
                        let mut cont_fields = tokens;
                        if ended_with_comma
                            && cont_fields.last().map(|s| s.is_empty()).unwrap_or(false)
                        {
                            cont_fields.pop();
                        }
                        deck.bulk_cards[card_idx].fields.append(&mut cont_fields);
                        active_card = Some((card_idx, fmt, None, ended_with_comma));
                    } else if first_is_cont {
                        let target = if !first_norm.is_empty() {
                            pending_by_tag
                                .remove(&first_norm)
                                .or_else(|| active_card.as_ref().map(|&(idx, fmt, _, _)| (idx, fmt)))
                        } else {
                            active_card.as_ref().map(|&(idx, fmt, _, _)| (idx, fmt))
                        };

                        let (card_idx, fmt) = target.ok_or_else(|| {
                            DeckError::parse_error(
                                sl.file.as_deref(),
                                sl.line,
                                None,
                                format!("orphan free-field continuation line: `{trimmed}`"),
                            )
                        })?;

                        let (mut cont_fields, next_tag) = extract_free_continuation(&tokens);
                        // Ensure previous line was padded to 8 fields (or 4 for large) before appending.
                        pad_card_fields(&mut deck.bulk_cards[card_idx].fields, fmt);
                        deck.bulk_cards[card_idx].fields.append(&mut cont_fields);
                        if let Some(ref tag) = next_tag {
                            let norm = normalize_cont_tag(tag);
                            if !norm.is_empty() {
                                pending_by_tag.insert(norm, (card_idx, fmt));
                            }
                        }
                        active_card = Some((card_idx, fmt, next_tag, ended_with_comma));
                    } else {
                        let raw_name = first.trim().to_ascii_uppercase();
                        let (card_name, fmt) = if let Some(stripped) = raw_name.strip_suffix('*') {
                            (stripped.to_string(), ActiveFormat::Large)
                        } else {
                            (raw_name, ActiveFormat::Free)
                        };
                        let (fields, next_tag) = extract_free_continuation(&tokens);
                        let card_idx = deck.bulk_cards.len();
                        deck.bulk_cards.push(RawBulkCard {
                            name: card_name,
                            fields,
                            file: sl.file,
                            line: sl.line,
                        });
                        if let Some(ref tag) = next_tag {
                            let norm = normalize_cont_tag(tag);
                            if !norm.is_empty() {
                                pending_by_tag.insert(norm, (card_idx, fmt));
                            }
                        }
                        active_card = Some((card_idx, fmt, next_tag, ended_with_comma));
                    }
                } else {
                    // Fixed-field (Small 8-char or Large 16-char), or final single-token bare
                    // continuation after a trailing-comma free-field line.
                    let field1 = slice_cols(code, 0, 8).trim().to_string();
                    let field1_upper = field1.to_ascii_uppercase();
                    let field1_norm = normalize_cont_tag(&field1);
                    let is_cont = field1.is_empty()
                        || field1.starts_with('+')
                        || field1.starts_with('*')
                        || (!field1_norm.is_empty() && pending_by_tag.contains_key(&field1_norm));
                    let prev_ended_with_comma = active_card
                        .as_ref()
                        .map(|&(_, _, _, ewc)| ewc)
                        .unwrap_or(false);
                    let field1_starts_alpha = field1
                        .chars()
                        .next()
                        .map(|c| c.is_ascii_alphabetic())
                        .unwrap_or(false);

                    if !is_cont && prev_ended_with_comma && !field1_starts_alpha {
                        let (card_idx, fmt, _, _) =
                            active_card.as_ref().expect("prev_ended_with_comma implies active_card");
                        let (card_idx, fmt) = (*card_idx, *fmt);
                        if deck.bulk_cards[card_idx]
                            .fields
                            .last()
                            .map(|s| s.is_empty())
                            .unwrap_or(false)
                        {
                            deck.bulk_cards[card_idx].fields.pop();
                        }
                        deck.bulk_cards[card_idx]
                            .fields
                            .push(code_trimmed.to_string());
                        active_card = Some((card_idx, fmt, None, false));
                    } else if is_cont {
                        let target = if !field1_norm.is_empty() {
                            pending_by_tag
                                .remove(&field1_norm)
                                .or_else(|| active_card.as_ref().map(|&(idx, fmt, _, _)| (idx, fmt)))
                        } else {
                            active_card.as_ref().map(|&(idx, fmt, _, _)| (idx, fmt))
                        };

                        let (card_idx, active_fmt) = target.ok_or_else(|| {
                            DeckError::parse_error(
                                sl.file.as_deref(),
                                sl.line,
                                None,
                                format!("orphan fixed-field continuation line: `{trimmed}`"),
                            )
                        })?;

                        // In NASTRAN fixed-field syntax, a Large-field continuation starts with `*`,
                        // whereas a blank field 1 starts a Small-field (8-char) continuation unless
                        // completing the second half of an unfinished 4-field Large-field pair.
                        let line_is_large = field1.starts_with('*')
                            || (field1.is_empty()
                                && active_fmt == ActiveFormat::Large
                                && deck.bulk_cards[card_idx].fields.len() % 8 != 0);
                        let line_fmt = if line_is_large {
                            ActiveFormat::Large
                        } else {
                            ActiveFormat::Small
                        };
                        let (mut cont_fields, next_tag) = slice_fixed_fields(code, line_is_large);
                        deck.bulk_cards[card_idx].fields.append(&mut cont_fields);
                        if let Some(ref tag) = next_tag {
                            let norm = normalize_cont_tag(tag);
                            if !norm.is_empty() {
                                pending_by_tag.insert(norm, (card_idx, line_fmt));
                            }
                        }
                        active_card = Some((card_idx, line_fmt, next_tag, false));
                    } else {
                        let (card_name, is_large) =
                            if let Some(stripped) = field1_upper.strip_suffix('*') {
                                (stripped.to_string(), true)
                            } else {
                                (field1_upper, false)
                            };
                        let fmt = if is_large {
                            ActiveFormat::Large
                        } else {
                            ActiveFormat::Small
                        };
                        let (fields, next_tag) = slice_fixed_fields(code, is_large);
                        let card_idx = deck.bulk_cards.len();
                        deck.bulk_cards.push(RawBulkCard {
                            name: card_name,
                            fields,
                            file: sl.file,
                            line: sl.line,
                        });
                        if let Some(ref tag) = next_tag {
                            let norm = normalize_cont_tag(tag);
                            if !norm.is_empty() {
                                pending_by_tag.insert(norm, (card_idx, fmt));
                            }
                        }
                        active_card = Some((card_idx, fmt, next_tag, false));
                    }
                }
            }
        }
    }

    Ok(deck)
}

fn expand_lines(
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
        if let Some(inc_path_str) = parse_include_directive(trimmed) {
            if depth >= max_depth {
                return Err(DeckError::include_error(
                    source_name,
                    line_no,
                    inc_path_str,
                    format!("maximum INCLUDE nesting depth ({max_depth}) exceeded"),
                ));
            }
            let resolved = resolve_include_path(&inc_path_str, current_dir);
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
                    "circular INCLUDE cycle detected",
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
            expand_lines(
                &content,
                Some(&child_name),
                canon.parent(),
                depth + 1,
                max_depth,
                include_stack,
                out,
            )?;
            include_stack.pop();
        } else {
            out.push(SourceLine {
                text: raw.to_string(),
                file: source_name.map(str::to_string),
                line: line_no,
            });
        }
    }
    Ok(())
}

fn parse_include_directive(trimmed: &str) -> Option<String> {
    if trimmed.starts_with('$') {
        return None;
    }
    let upper = trimmed.to_ascii_uppercase();
    let rest = if let Some(r) = upper.strip_prefix("INCLUDE") {
        let first_after = r.chars().next()?;
        if !first_after.is_whitespace() && first_after != '\'' && first_after != '"' {
            return None;
        }
        &trimmed["INCLUDE".len()..]
    } else {
        return None;
    };

    let rest = strip_inline_comment(rest).trim();
    if rest.is_empty() {
        return None;
    }
    let unquoted = if (rest.starts_with('\'') && rest.ends_with('\''))
        || (rest.starts_with('"') && rest.ends_with('"'))
    {
        &rest[1..rest.len() - 1]
    } else {
        rest
    };
    Some(unquoted.trim().to_string())
}

fn resolve_include_path(inc: &str, current_dir: Option<&Path>) -> PathBuf {
    let join_candidate = |s: &str| {
        let p = PathBuf::from(s);
        if p.is_absolute() {
            p
        } else if let Some(dir) = current_dir {
            dir.join(p)
        } else {
            p
        }
    };
    let direct = join_candidate(inc);
    if !direct.exists() && inc.contains('\\') {
        let slash_norm = inc.replace('\\', "/");
        let alt = join_candidate(&slash_norm);
        if alt.exists() {
            return alt;
        }
    }
    direct
}

fn detect_initial_section(lines: &[SourceLine]) -> Section {
    let mut has_cend = false;
    let mut has_begin_bulk = false;
    let mut first_code_upper: Option<String> = None;

    for sl in lines {
        let trimmed = sl.text.trim();
        if trimmed.is_empty() || trimmed.starts_with('$') {
            continue;
        }
        let upper = strip_inline_comment(trimmed).trim().to_ascii_uppercase();
        if upper.is_empty() {
            continue;
        }
        if first_code_upper.is_none() {
            first_code_upper = Some(upper.clone());
        }
        if upper == "CEND" || upper.starts_with("CEND ") || upper.starts_with("CEND,") {
            has_cend = true;
            break;
        }
        if is_begin_bulk(&upper) {
            has_begin_bulk = true;
            break;
        }
    }

    if has_cend {
        return Section::Executive;
    }
    if let Some(first) = first_code_upper {
        if first.starts_with("SOL ")
            || first.starts_with("SOL,")
            || is_alter_directive(&first)
            || first.starts_with("ID ")
            || first.starts_with("TIME ")
            || first.starts_with("DIAG ")
        {
            return Section::Executive;
        }
    }
    if has_begin_bulk {
        return Section::CaseControl;
    }
    Section::BulkData
}

fn is_alter_directive(upper: &str) -> bool {
    let tok = upper
        .split(|c: char| c.is_whitespace() || c == ',' || c == '=')
        .next()
        .unwrap_or("");
    tok == "ALTER"
}

fn is_begin_bulk(upper: &str) -> bool {
    let compact: String = upper.split_whitespace().collect::<Vec<_>>().join(" ");
    compact == "BEGIN BULK" || compact.starts_with("BEGIN BULK ")
}

fn parse_sol_line(upper: &str) -> Option<String> {
    let rest = upper.strip_prefix("SOL")?;
    let next = rest.chars().next()?;
    if !next.is_whitespace() && next != ',' && next != '=' {
        return None;
    }
    let val = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ',' || c == '=');
    let tok = val
        .split(|c: char| c.is_whitespace() || c == ',')
        .next()?
        .trim();
    if tok.is_empty() {
        None
    } else {
        Some(tok.to_string())
    }
}

fn strip_inline_comment(line: &str) -> &str {
    match line.find('$') {
        Some(idx) => &line[..idx],
        None => line,
    }
}

/// Expands ASCII tab characters (`\t`) to spaces advancing to the next multiple-of-8
/// column, matching the NASTRAN small-field tab stop convention.
fn expand_tabs_8(line: &str) -> std::borrow::Cow<'_, str> {
    if !line.contains('\t') {
        return std::borrow::Cow::Borrowed(line);
    }
    let mut out = String::with_capacity(line.len() + 16);
    let mut col = 0usize;
    for ch in line.chars() {
        if ch == '\t' {
            let spaces = 8 - (col % 8);
            for _ in 0..spaces {
                out.push(' ');
            }
            col += spaces;
        } else {
            out.push(ch);
            col += 1;
        }
    }
    std::borrow::Cow::Owned(out)
}

fn is_float_sign_or_exp(c: char) -> bool {
    matches!(c, '+' | '-' | 'e' | 'E' | 'd' | 'D')
}

fn collapse_nastran_float_whitespace(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.chars().any(char::is_whitespace) {
        return std::borrow::Cow::Borrowed(s);
    }
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_whitespace() {
            let ws_start = i;
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            let prev_ok = ws_start > 0 && is_float_sign_or_exp(chars[ws_start - 1]);
            let next_ok = i < chars.len() && is_float_sign_or_exp(chars[i]);
            if !prev_ok && !next_ok {
                for &c in &chars[ws_start..i] {
                    out.push(c);
                }
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    std::borrow::Cow::Owned(out)
}

fn slice_cols(line: &str, start: usize, end: usize) -> String {
    line.chars()
        .skip(start)
        .take(end.saturating_sub(start))
        .collect()
}

fn normalize_cont_tag(tag: &str) -> String {
    tag.trim()
        .trim_start_matches(['+', '*'])
        .to_ascii_uppercase()
}

fn slice_fixed_fields(line: &str, is_large: bool) -> (Vec<String>, Option<String>) {
    let mut fields = Vec::new();
    if is_large {
        for i in 0..4 {
            let start = 8 + i * 16;
            fields.push(slice_cols(line, start, start + 16).trim().to_string());
        }
    } else {
        for i in 0..8 {
            let start = 8 + i * 8;
            fields.push(slice_cols(line, start, start + 8).trim().to_string());
        }
    }
    let tag_raw = slice_cols(line, 72, 80).trim().to_string();
    let next_tag = if tag_raw.is_empty() {
        None
    } else {
        Some(tag_raw)
    };
    (fields, next_tag)
}

fn split_free_fields(line: &str) -> Vec<String> {
    line.split(',').map(|s| s.trim().to_string()).collect()
}

fn extract_free_continuation(tokens: &[String]) -> (Vec<String>, Option<String>) {
    let data = if tokens.len() > 1 {
        &tokens[1..]
    } else {
        &[]
    };
    // In free-field format, field 10 (index 8 in `data`) is the continuation tag if present.
    if data.len() >= 9 {
        let tag = data[8].trim().to_string();
        let next_tag = if tag.is_empty() { None } else { Some(tag) };
        (data[..8].to_vec(), next_tag)
    } else {
        // Also detect explicit trailing continuation marker like `+CONT` at end of line when
        // it starts with '+' and is non-numeric.
        if let Some(last) = data.last() {
            if last.starts_with('+') && parse_nastran_f64(last).is_err() {
                return (data[..data.len() - 1].to_vec(), Some(last.clone()));
            }
        }
        (data.to_vec(), None)
    }
}

fn pad_card_fields(fields: &mut Vec<String>, fmt: ActiveFormat) {
    let stride = match fmt {
        ActiveFormat::Large => 4,
        ActiveFormat::Small | ActiveFormat::Free => 8,
    };
    let rem = fields.len() % stride;
    if rem != 0 {
        fields.resize(fields.len() + (stride - rem), String::new());
    }
}

/// Parses `$ HMNAME <KIND> <ID> "<NAME>"` and `$ ANSA_NAME;<ID>;<KIND>;<NAME>;` comments.
fn parse_semantic_comment(
    trimmed: &str,
    file: Option<String>,
    line: usize,
) -> Option<SemanticName> {
    let body = trimmed.trim_start_matches('$').trim();
    let upper = body.to_ascii_uppercase();

    // HyperMesh: `$HMNAME COMP 1 "Bracket"` or `$ HMNAME MAT 2 "Steel"`
    if upper.starts_with("HMNAME") {
        let rest = body["HMNAME".len()..].trim();
        let mut parts = rest.splitn(2, char::is_whitespace);
        let kind = parts.next()?.trim().to_ascii_uppercase();
        let rem = parts.next()?.trim();

        // Extract leading integer ID (may be immediately followed by quoted name without space).
        let id_end = rem
            .find(|c: char| !c.is_ascii_digit() && c != '-')
            .unwrap_or(rem.len());
        let id_str = rem[..id_end].trim();
        let external_id = id_str.parse::<i64>().ok()?;
        let name_part = rem[id_end..].trim();
        let name = name_part
            .trim_matches('"')
            .trim_matches('\'')
            .trim()
            .to_string();
        if name.is_empty() {
            return None;
        }
        return Some(SemanticName {
            source_tag: "HMNAME".to_string(),
            entity_kind: kind,
            external_id,
            name,
            file,
            line,
        });
    }

    // ANSA: `$ANSA_NAME;<ID>;<CARD>;<NAME>;` or `$ANSA_NAME_COMMENT;...`
    if upper.starts_with("ANSA_NAME") {
        let parts: Vec<&str> = body.split(';').map(str::trim).collect();
        if parts.len() >= 4 {
            let external_id = parts[1].parse::<i64>().ok()?;
            let kind = parts[2].to_ascii_uppercase();
            let name = parts[3].trim_matches('"').trim().to_string();
            if !name.is_empty() {
                return Some(SemanticName {
                    source_tag: "ANSA_NAME".to_string(),
                    entity_kind: kind,
                    external_id,
                    name,
                    file,
                    line,
                });
            }
        }
    }

    None
}
