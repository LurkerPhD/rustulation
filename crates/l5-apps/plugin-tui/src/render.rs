//! Ratatui frame renderer and optional `crossterm` terminal session wrapper.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Stdout};

use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols;
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Axis, Block, Borders, Cell, Chart, Dataset, Gauge, GraphType, List, ListItem, Paragraph, Row,
    Table, Wrap,
};
use ratatui::{Frame, Terminal};

use crate::state::{BranchNode, EquilibriumStatus, TuiState};

/// Renders the complete Rustulation live telemetry dashboard into a `ratatui::Frame`.
///
/// Works identically with live `CrosstermBackend` and headless `TestBackend`.
pub fn render_frame(frame: &mut Frame<'_>, state: &TuiState) {
    let area = frame.area();
    if area.width < 10 || area.height < 6 {
        let compact = Paragraph::new(format!("Rustulation ({} events)", state.events_received));
        frame.render_widget(compact, area);
        return;
    }

    let root_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(3),
            Constraint::Percentage(45),
            Constraint::Min(5),
        ])
        .split(area);

    render_header(frame, root_chunks[0], state);
    render_progress(frame, root_chunks[1], state);

    let mid_chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
        .split(root_chunks[2]);
    render_residual_chart(frame, mid_chunks[0], state);
    render_branch_tree(frame, mid_chunks[1], state);

    let bot_chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(root_chunks[3]);
    render_pass_timings(frame, bot_chunks[0], state);
    render_diagnostics_and_metrics(frame, bot_chunks[1], state);
}

fn render_header(frame: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let (eq_badge, eq_style, eq_detail) = match state.equilibrium {
        EquilibriumStatus::Pass {
            force_error,
            moment_error,
        } => (
            "EQUILIBRIUM: PASS",
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
            format_eq_errors(force_error, moment_error),
        ),
        EquilibriumStatus::Fail {
            force_error,
            moment_error,
        } => (
            "EQUILIBRIUM: FAIL",
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
            format_eq_errors(force_error, moment_error),
        ),
        EquilibriumStatus::Unknown => (
            "EQUILIBRIUM: PENDING",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
            String::new(),
        ),
    };

    let mut spans = vec![
        Span::styled(
            format!(" {} ", state.title),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!("| Events: {} | ", state.events_received)),
        Span::styled(eq_badge, eq_style),
    ];
    if !eq_detail.is_empty() {
        spans.push(Span::raw(format!(" ({eq_detail})")));
    }

    let header = Paragraph::new(Line::from(spans)).block(
        Block::default()
            .borders(Borders::ALL)
            .title("Status"),
    );
    frame.render_widget(header, area);
}

fn format_eq_errors(fe: Option<f64>, me: Option<f64>) -> String {
    match (fe, me) {
        (Some(f), Some(m)) => format!("e_F={f:.2e}, e_M={m:.2e}"),
        (Some(f), None) => format!("e_F={f:.2e}"),
        (None, Some(m)) => format!("e_M={m:.2e}"),
        (None, None) => String::new(),
    }
}

fn render_progress(frame: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let ratio = state.progress.ratio();
    let stage = if state.progress.stage.is_empty() {
        "Idle"
    } else {
        state.progress.stage.as_str()
    };
    let count_str = match state.progress.total {
        Some(total) => format!("{}/{} ({:.0}%)", state.progress.current, total, ratio * 100.0),
        None => format!("{}", state.progress.current),
    };
    let label = match &state.progress.message {
        Some(msg) => format!("{stage} [{count_str}] — {msg}"),
        None => format!("{stage} [{count_str}]"),
    };

    let gauge = Gauge::default()
        .block(Block::default().borders(Borders::ALL).title("Progress"))
        .gauge_style(Style::default().fg(Color::Cyan))
        .ratio(ratio)
        .label(label);
    frame.render_widget(gauge, area);
}

fn render_residual_chart(frame: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title("Log10 Residual History");
    if state.residual_history.is_empty() {
        let empty = Paragraph::new("No residual metrics recorded yet.").block(block);
        frame.render_widget(empty, area);
        return;
    }

    let x_min = state
        .residual_history
        .first()
        .map(|(x, _)| *x)
        .unwrap_or(0.0);
    let x_max = state
        .residual_history
        .last()
        .map(|(x, _)| *x)
        .unwrap_or(1.0)
        .max(x_min + 1.0);

    let mut y_min = state
        .residual_history
        .iter()
        .map(|(_, y)| *y)
        .fold(f64::INFINITY, f64::min)
        .floor();
    let mut y_max = state
        .residual_history
        .iter()
        .map(|(_, y)| *y)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    if (y_max - y_min).abs() < 1.0 {
        y_min -= 1.0;
        y_max += 1.0;
    }

    let latest = state
        .raw_residuals
        .last()
        .map(|r| format!("res={r:.2e}"))
        .unwrap_or_else(|| "residual".to_string());

    let dataset = Dataset::default()
        .name(latest)
        .marker(symbols::Marker::Braille)
        .graph_type(GraphType::Line)
        .style(Style::default().fg(Color::Cyan))
        .data(&state.residual_history);

    let y_mid = 0.5 * (y_min + y_max);
    let chart = Chart::new(vec![dataset])
        .block(block)
        .x_axis(
            Axis::default()
                .title("Iter")
                .bounds([x_min, x_max])
                .labels(vec![
                    Line::from(format!("{x_min:.0}")),
                    Line::from(format!("{x_max:.0}")),
                ]),
        )
        .y_axis(
            Axis::default()
                .title("log10")
                .bounds([y_min, y_max])
                .labels(vec![
                    Line::from(format!("{y_min:.0}")),
                    Line::from(format!("{y_mid:.0}")),
                    Line::from(format!("{y_max:.0}")),
                ]),
        );

    frame.render_widget(chart, area);
}

fn render_branch_tree(frame: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title("Snapshot Branch Tree");

    if state.branches.is_empty() {
        let empty = Paragraph::new("No branches recorded.").block(block);
        frame.render_widget(empty, area);
        return;
    }

    let mut children: BTreeMap<Option<String>, Vec<&BranchNode>> = BTreeMap::new();
    for node in state.branches.values() {
        let parent_key = node
            .parent_id
            .as_ref()
            .filter(|pid| state.branches.contains_key(*pid))
            .cloned();
        children.entry(parent_key).or_default().push(node);
    }

    let mut items: Vec<ListItem<'_>> = Vec::new();
    let mut visited: BTreeSet<String> = BTreeSet::new();

    fn push_subtree<'a>(
        parent: &Option<String>,
        depth: usize,
        children: &BTreeMap<Option<String>, Vec<&'a BranchNode>>,
        visited: &mut BTreeSet<String>,
        items: &mut Vec<ListItem<'a>>,
    ) {
        if let Some(nodes) = children.get(parent) {
            for b in nodes {
                if !visited.insert(b.branch_id.clone()) {
                    continue;
                }
                let prefix = if depth == 0 {
                    "* ".to_string()
                } else {
                    format!("{}|- ", "  ".repeat(depth))
                };
                let status_style = match b.status.to_ascii_lowercase().as_str() {
                    "converged" | "done" | "ok" => Style::default().fg(Color::Green),
                    "failed" | "error" | "diverged" => Style::default().fg(Color::Red),
                    _ => Style::default().fg(Color::Yellow),
                };
                items.push(ListItem::new(Line::from(vec![
                    Span::raw(prefix),
                    Span::styled(
                        b.branch_id.clone(),
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(" ["),
                    Span::styled(b.status.clone(), status_style),
                    Span::raw("]"),
                ])));
                push_subtree(&Some(b.branch_id.clone()), depth + 1, children, visited, items);
            }
        }
    }

    push_subtree(&None, 0, &children, &mut visited, &mut items);
    for b in state.branches.values() {
        if visited.insert(b.branch_id.clone()) {
            items.push(ListItem::new(format!("* {} [{}]", b.branch_id, b.status)));
        }
    }

    let list = List::new(items).block(block);
    frame.render_widget(list, area);
}

fn render_pass_timings(frame: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title("Pass Timings");

    if state.pass_timings.is_empty() {
        let empty = Paragraph::new("No pass timings recorded.").block(block);
        frame.render_widget(empty, area);
        return;
    }

    let mut timings: Vec<_> = state.pass_timings.values().collect();
    timings.sort_by(|a, b| b.total_ms.total_cmp(&a.total_ms));

    let rows: Vec<Row<'_>> = timings
        .into_iter()
        .map(|t| {
            Row::new(vec![
                Cell::from(t.name.clone()),
                Cell::from(t.calls.to_string()),
                Cell::from(format!("{:.2}", t.total_ms)),
                Cell::from(format!("{:.2}", t.max_ms)),
            ])
        })
        .collect();

    let header = Row::new(vec!["Pass", "Calls", "Total ms", "Max ms"]).style(
        Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD),
    );
    let table = Table::new(
        rows,
        [
            Constraint::Percentage(46),
            Constraint::Percentage(14),
            Constraint::Percentage(20),
            Constraint::Percentage(20),
        ],
    )
    .header(header)
    .block(block);

    frame.render_widget(table, area);
}

fn render_diagnostics_and_metrics(frame: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title("Diagnostics & Metrics");

    if !state.diagnostics.is_empty() {
        let items: Vec<ListItem<'_>> = state
            .diagnostics
            .iter()
            .rev()
            .map(|d| {
                let mut lines = vec![Line::from(vec![
                    Span::styled(
                        format!("[{}::{}] ", d.domain, d.code),
                        Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(d.message.clone()),
                ])];
                for s in &d.suggestions {
                    lines.push(Line::from(Span::styled(
                        format!("  hint: {s}"),
                        Style::default().fg(Color::Yellow),
                    )));
                }
                ListItem::new(lines)
            })
            .collect();
        let list = List::new(items).block(block);
        frame.render_widget(list, area);
        return;
    }

    if state.metrics.is_empty() {
        let empty = Paragraph::new("0 active diagnostics.")
            .wrap(Wrap { trim: true })
            .block(block);
        frame.render_widget(empty, area);
        return;
    }

    let items: Vec<ListItem<'_>> = state
        .metrics
        .values()
        .map(|m| {
            let unit = m.unit.as_deref().unwrap_or("");
            ListItem::new(format!(
                "{}: {:.4e} {unit} (min={:.2e}, max={:.2e})",
                m.name, m.last_value, m.min_value, m.max_value
            ))
        })
        .collect();
    let list = List::new(items).block(block);
    frame.render_widget(list, area);
}

/// Optional live TTY session wrapping `crossterm` raw mode and `CrosstermBackend`.
///
/// Automatically restores terminal state on drop. Never required for headless/CI execution.
pub struct LiveTuiTerminal {
    terminal: Terminal<CrosstermBackend<Stdout>>,
}

impl LiveTuiTerminal {
    pub fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen)?;
        let backend = CrosstermBackend::new(stdout);
        let terminal = Terminal::new(backend)?;
        Ok(Self { terminal })
    }

    pub fn draw(&mut self, state: &TuiState) -> io::Result<()> {
        self.terminal.draw(|frame| render_frame(frame, state))?;
        Ok(())
    }
}

impl Drop for LiveTuiTerminal {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen);
        let _ = self.terminal.show_cursor();
    }
}
