//! Local SQLite session, interaction, telemetry event, snapshot, mutation, and evaluation
//! persistence (`io.sqlite_store`), quarantined behind Cargo feature `sqlite` using bundled
//! SQLite (WAL mode, foreign keys ON, FTS5 full-text search over interactions).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use kernel::telemetry::{DiagnosticError, Event, EventKind, EventSink, KernelResult};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{fs_err, sqlite_err};

/// Plugin identifier for the SQLite session & event persistence store.
pub const IO_SQLITE_STORE_ID: &str = "io.sqlite_store";

/// Persisted session metadata row (`sessions`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRecord {
    pub session_id: String,
    pub created_at: String,
    pub model_name: String,
    pub metadata_json: String,
}

/// Persisted session interaction row (`interactions`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InteractionRecord {
    pub id: i64,
    pub session_id: String,
    pub seq: i64,
    pub timestamp: String,
    pub actor: String,
    pub kind: String,
    pub summary: String,
    pub payload_json: String,
    pub snapshot_id: Option<String>,
}

/// Persisted telemetry event row (`events`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventRecord {
    pub id: i64,
    pub session_id: String,
    pub seq: i64,
    pub timestamp: String,
    pub kind: String,
    pub severity: String,
    pub node_id: Option<String>,
    pub payload_json: String,
}

/// Persisted snapshot node row (`snapshots`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotRecord {
    pub snapshot_id: String,
    pub session_id: String,
    pub parent_id: Option<String>,
    pub created_at: String,
    pub message: String,
    pub version_chain_json: String,
    pub pinned: bool,
    pub metrics_json: String,
}

/// Persisted model mutation row (`mutations`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutationRecord {
    pub id: i64,
    pub session_id: String,
    pub timestamp: String,
    pub target: String,
    pub mutation_json: String,
    pub preview_json: String,
    pub before_snapshot_id: Option<String>,
    pub after_snapshot_id: Option<String>,
}

/// Persisted target evaluation row (`evaluations`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluationRecord {
    pub id: i64,
    pub session_id: String,
    pub snapshot_id: Option<String>,
    pub target_name: String,
    pub passed: bool,
    pub rmse: Option<f64>,
    pub max_rel_err: Option<f64>,
    pub report_json: String,
}

/// Hardware-specific solver telemetry row used by `solver.auto` for self-calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverBenchmarkRecord {
    pub id: i64,
    pub timestamp: String,
    pub matrix_class: String,
    pub dim: usize,
    pub nnz: usize,
    pub graph_dim: f64,
    pub diag_spread: f64,
    pub solver_id: String,
    pub precond_id: Option<String>,
    pub wall_ms: f64,
    pub peak_rss_kb: Option<u64>,
    pub iterations: Option<usize>,
    pub backward_error: Option<f64>,
    pub succeeded: bool,
}

/// Data-driven local hardware solver recommendation derived from historical SQLite runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverCalibrationRecommendation {
    pub solver_id: String,
    pub precond_id: Option<String>,
    pub sample_count: usize,
    pub success_rate: f64,
    pub avg_wall_ms: f64,
}

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    model_name TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    actor TEXT NOT NULL,
    kind TEXT NOT NULL,
    summary TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    snapshot_id TEXT
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    kind TEXT NOT NULL,
    severity TEXT NOT NULL,
    node_id TEXT,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    parent_id TEXT,
    created_at TEXT NOT NULL,
    message TEXT NOT NULL,
    version_chain_json TEXT NOT NULL,
    pinned INTEGER NOT NULL,
    metrics_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS mutations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    timestamp TEXT NOT NULL,
    target TEXT NOT NULL,
    mutation_json TEXT NOT NULL,
    preview_json TEXT NOT NULL,
    before_snapshot_id TEXT,
    after_snapshot_id TEXT
);

CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    snapshot_id TEXT,
    target_name TEXT NOT NULL,
    passed INTEGER NOT NULL,
    rmse REAL,
    max_rel_err REAL,
    report_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS solver_benchmarks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    matrix_class TEXT NOT NULL,
    dim INTEGER NOT NULL,
    nnz INTEGER NOT NULL,
    graph_dim REAL NOT NULL,
    diag_spread REAL NOT NULL,
    solver_id TEXT NOT NULL,
    precond_id TEXT,
    wall_ms REAL NOT NULL,
    peak_rss_kb INTEGER,
    iterations INTEGER,
    backward_error REAL,
    succeeded INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_solver_benchmarks_lookup
    ON solver_benchmarks(matrix_class, dim, succeeded);

CREATE INDEX IF NOT EXISTS idx_interactions_session_seq ON interactions(session_id, seq);
CREATE INDEX IF NOT EXISTS idx_interactions_session_kind ON interactions(session_id, kind);
CREATE INDEX IF NOT EXISTS idx_events_session_seq ON events(session_id, seq);
CREATE INDEX IF NOT EXISTS idx_events_session_kind ON events(session_id, kind);
CREATE INDEX IF NOT EXISTS idx_snapshots_session_created ON snapshots(session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_mutations_session_id ON mutations(session_id, id);
CREATE INDEX IF NOT EXISTS idx_evaluations_session_id ON evaluations(session_id, id);

CREATE VIRTUAL TABLE IF NOT EXISTS interactions_fts USING fts5(
    summary,
    payload_json,
    content='interactions',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS interactions_ai AFTER INSERT ON interactions BEGIN
    INSERT INTO interactions_fts(rowid, summary, payload_json)
    VALUES (new.id, new.summary, new.payload_json);
END;

CREATE TRIGGER IF NOT EXISTS interactions_ad AFTER DELETE ON interactions BEGIN
    INSERT INTO interactions_fts(interactions_fts, rowid, summary, payload_json)
    VALUES ('delete', old.id, old.summary, old.payload_json);
END;

CREATE TRIGGER IF NOT EXISTS interactions_au AFTER UPDATE ON interactions BEGIN
    INSERT INTO interactions_fts(interactions_fts, rowid, summary, payload_json)
    VALUES ('delete', old.id, old.summary, old.payload_json);
    INSERT INTO interactions_fts(rowid, summary, payload_json)
    VALUES (new.id, new.summary, new.payload_json);
END;
"#;

/// Thread-safe local SQLite store for sessions, interactions (with FTS5 search),
/// structured telemetry events, snapshots, mutations, and target evaluations.
#[derive(Clone)]
pub struct SqliteSessionStore {
    conn: Arc<Mutex<Connection>>,
    path: Option<PathBuf>,
}

impl std::fmt::Debug for SqliteSessionStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteSessionStore")
            .field("path", &self.path)
            .finish()
    }
}

/// Snapshot, mutation and interaction writes bound to one SQLite connection.
pub struct SessionWriter<'a>(&'a Connection);

impl SessionWriter<'_> {
    #[allow(clippy::too_many_arguments)]
    pub fn record_interaction(
        &self,
        session_id: &str,
        actor: &str,
        kind: &str,
        summary: &str,
        payload: &Value,
        snapshot_id: Option<&str>,
    ) -> KernelResult<i64> {
        let timestamp = now_rfc3339_utc();
        let payload_json = serialize_json(payload)?;
        let conn = self.0;
        let next_seq: i64 = conn
            .query_row(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM interactions WHERE session_id = ?1",
                params![session_id],
                |row| row.get(0),
            )
            .map_err(|e| {
                sqlite_err(format!(
                    "Failed to compute next interaction seq for '{session_id}': {e}"
                ))
            })?;

        conn.execute(
            "INSERT INTO interactions (session_id, seq, timestamp, actor, kind, summary, payload_json, snapshot_id)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                session_id,
                next_seq,
                timestamp,
                actor,
                kind,
                summary,
                payload_json,
                snapshot_id
            ],
        )
        .map_err(|e| {
            sqlite_err(format!(
                "Failed to record interaction for session '{session_id}': {e}"
            ))
        })?;
        Ok(conn.last_insert_rowid())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_snapshot(
        &self,
        session_id: &str,
        snapshot_id: &str,
        parent_id: Option<&str>,
        message: &str,
        version_chain: &Value,
        pinned: bool,
        metrics: &Value,
    ) -> KernelResult<()> {
        let created_at = now_rfc3339_utc();
        let version_chain_json = serialize_json(version_chain)?;
        let metrics_json = serialize_json(metrics)?;
        let pinned_i64 = if pinned { 1i64 } else { 0i64 };

        let conn = self.0;
        conn.execute(
            "INSERT INTO snapshots (snapshot_id, session_id, parent_id, created_at, message, version_chain_json, pinned, metrics_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(snapshot_id) DO UPDATE SET
                 parent_id = excluded.parent_id,
                 message = excluded.message,
                 version_chain_json = excluded.version_chain_json,
                 pinned = excluded.pinned,
                 metrics_json = excluded.metrics_json",
            params![
                snapshot_id,
                session_id,
                parent_id,
                created_at,
                message,
                version_chain_json,
                pinned_i64,
                metrics_json
            ],
        )
        .map_err(|e| {
            sqlite_err(format!(
                "Failed to record snapshot '{snapshot_id}' for session '{session_id}': {e}"
            ))
        })?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_mutation(
        &self,
        session_id: &str,
        target: &str,
        mutation: &Value,
        preview: &Value,
        before_snapshot_id: Option<&str>,
        after_snapshot_id: Option<&str>,
    ) -> KernelResult<i64> {
        let timestamp = now_rfc3339_utc();
        let mutation_json = serialize_json(mutation)?;
        let preview_json = serialize_json(preview)?;

        let conn = self.0;
        conn.execute(
            "INSERT INTO mutations (session_id, timestamp, target, mutation_json, preview_json, before_snapshot_id, after_snapshot_id)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                session_id,
                timestamp,
                target,
                mutation_json,
                preview_json,
                before_snapshot_id,
                after_snapshot_id
            ],
        )
        .map_err(|e| {
            sqlite_err(format!(
                "Failed to record mutation for session '{session_id}': {e}"
            ))
        })?;
        Ok(conn.last_insert_rowid())
    }

}

impl SqliteSessionStore {
    /// A failed callback or commit rolls back every row, including FTS triggers.
    pub fn transaction<T>(&self, write: impl FnOnce(&SessionWriter<'_>) -> KernelResult<T>) -> KernelResult<T> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction().map_err(|e| sqlite_err(format!("Begin transaction: {e}")))?;
        let value = write(&SessionWriter(&tx))?;
        tx.commit().map_err(|e| sqlite_err(format!("Commit transaction: {e}")))?;
        Ok(value)
    }


    /// Opens or creates a SQLite database at `path`, enables WAL mode and foreign keys,
    /// and ensures all schema tables, indexes, triggers, and FTS5 virtual table exist.
    pub fn open(path: impl AsRef<Path>) -> KernelResult<Self> {
        let path_buf = path.as_ref().to_path_buf();
        if let Some(parent) = path_buf.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| fs_err(parent.display().to_string(), e))?;
            }
        }
        let conn = Connection::open(&path_buf).map_err(|e| {
            sqlite_err(format!(
                "Failed to open SQLite database '{}': {e}",
                path_buf.display()
            ))
        })?;
        initialize_connection(&conn, true)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            path: Some(path_buf),
        })
    }

    /// Opens an isolated in-memory SQLite store (foreign keys ON, FTS5 enabled).
    pub fn open_in_memory() -> KernelResult<Self> {
        let conn = Connection::open_in_memory()
            .map_err(|e| sqlite_err(format!("Failed to open in-memory SQLite database: {e}")))?;
        initialize_connection(&conn, false)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            path: None,
        })
    }

    /// Returns the backing file path, or `None` for an in-memory database.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Returns the active SQLite `journal_mode` pragma value (e.g. `"wal"` for file-backed DBs).
    pub fn journal_mode(&self) -> KernelResult<String> {
        let conn = self.lock_conn()?;
        conn.query_row("PRAGMA journal_mode;", [], |row| row.get::<_, String>(0))
            .map_err(|e| sqlite_err(format!("Failed to query PRAGMA journal_mode: {e}")))
    }

    /// Returns whether `PRAGMA foreign_keys` is currently enabled (`true`).
    pub fn foreign_keys_enabled(&self) -> KernelResult<bool> {
        let conn = self.lock_conn()?;
        let val: i64 = conn
            .query_row("PRAGMA foreign_keys;", [], |row| row.get(0))
            .map_err(|e| sqlite_err(format!("Failed to query PRAGMA foreign_keys: {e}")))?;
        Ok(val != 0)
    }

    /// Creates a `SqliteEventSink` bound to `session_id` backed by this store.
    pub fn event_sink(&self, session_id: impl Into<String>) -> KernelResult<SqliteEventSink> {
        SqliteEventSink::new(self.clone(), session_id)
    }

    /// Records (or updates) a session row in `sessions`.
    pub fn record_session(
        &self,
        session_id: &str,
        model_name: &str,
        metadata: &Value,
    ) -> KernelResult<()> {
        let created_at = now_rfc3339_utc();
        let metadata_json = serialize_json(metadata)?;
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO sessions (session_id, created_at, model_name, metadata_json)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(session_id) DO UPDATE SET
                 model_name = excluded.model_name,
                 metadata_json = excluded.metadata_json",
            params![session_id, created_at, model_name, metadata_json],
        )
        .map_err(|e| sqlite_err(format!("Failed to record session '{session_id}': {e}")))?;
        Ok(())
    }

    /// Ensures a session row exists (inserting a minimal placeholder only if absent).
    pub fn ensure_session_exists(&self, session_id: &str, model_name: &str) -> KernelResult<()> {
        let created_at = now_rfc3339_utc();
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, created_at, model_name, metadata_json)
             VALUES (?1, ?2, ?3, '{}')",
            params![session_id, created_at, model_name],
        )
        .map_err(|e| sqlite_err(format!("Failed to ensure session '{session_id}': {e}")))?;
        Ok(())
    }

    /// Records a session interaction (auto-assigning monotonic `seq` per session and indexing
    /// `(summary, payload_json)` into `interactions_fts`), returning the row `id`.
    pub fn record_interaction(
        &self,
        session_id: &str,
        actor: &str,
        kind: &str,
        summary: &str,
        payload: &Value,
        snapshot_id: Option<&str>,
    ) -> KernelResult<i64> {
        let conn = self.lock_conn()?;
        SessionWriter(&conn).record_interaction(
            session_id, actor, kind, summary, payload, snapshot_id,
        )
    }

    /// Records a structured kernel telemetry `Event` into `events`, returning the row `id`.
    pub fn record_event(&self, session_id: &str, event: &Event) -> KernelResult<i64> {
        let timestamp = epoch_ms_to_rfc3339_utc(event.timestamp_ms);
        let (kind, severity, node_id) = classify_event(event);
        let payload_json = serde_json::to_string(event)
            .map_err(|e| sqlite_err(format!("Failed to serialize telemetry Event: {e}")))?;
        let seq = i64::try_from(event.seq).unwrap_or(i64::MAX);

        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO events (session_id, seq, timestamp, kind, severity, node_id, payload_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                session_id,
                seq,
                timestamp,
                kind,
                severity,
                node_id,
                payload_json
            ],
        )
        .map_err(|e| {
            sqlite_err(format!(
                "Failed to record telemetry event for session '{session_id}': {e}"
            ))
        })?;
        Ok(conn.last_insert_rowid())
    }

    /// Records or updates a snapshot metadata row in `snapshots`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_snapshot(
        &self,
        session_id: &str,
        snapshot_id: &str,
        parent_id: Option<&str>,
        message: &str,
        version_chain: &Value,
        pinned: bool,
        metrics: &Value,
    ) -> KernelResult<()> {
        let conn = self.lock_conn()?;
        SessionWriter(&conn).record_snapshot(
            session_id, snapshot_id, parent_id, message, version_chain, pinned, metrics,
        )
    }

    /// Records a model mutation and its dry-run preview diff in `mutations`, returning row `id`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_mutation(
        &self,
        session_id: &str,
        target: &str,
        mutation: &Value,
        preview: &Value,
        before_snapshot_id: Option<&str>,
        after_snapshot_id: Option<&str>,
    ) -> KernelResult<i64> {
        let conn = self.lock_conn()?;
        SessionWriter(&conn).record_mutation(
            session_id, target, mutation, preview, before_snapshot_id, after_snapshot_id,
        )
    }

    /// Records a target evaluation result in `evaluations`, returning row `id`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_evaluation(
        &self,
        session_id: &str,
        snapshot_id: Option<&str>,
        target_name: &str,
        passed: bool,
        rmse: Option<f64>,
        max_rel_err: Option<f64>,
        report: &Value,
    ) -> KernelResult<i64> {
        let passed_i64 = if passed { 1i64 } else { 0i64 };
        let report_json = serialize_json(report)?;

        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO evaluations (session_id, snapshot_id, target_name, passed, rmse, max_rel_err, report_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                session_id,
                snapshot_id,
                target_name,
                passed_i64,
                rmse,
                max_rel_err,
                report_json
            ],
        )
        .map_err(|e| {
            sqlite_err(format!(
                "Failed to record evaluation '{target_name}' for session '{session_id}': {e}"
            ))
        })?;
        Ok(conn.last_insert_rowid())
    }

    /// Lists all recorded sessions ordered by `created_at` ascending.
    pub fn list_sessions(&self) -> KernelResult<Vec<SessionRecord>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT session_id, created_at, model_name, metadata_json
                 FROM sessions
                 ORDER BY created_at ASC, session_id ASC",
            )
            .map_err(|e| sqlite_err(format!("Failed to prepare list_sessions query: {e}")))?;

        let rows = stmt
            .query_map([], |row| {
                Ok(SessionRecord {
                    session_id: row.get(0)?,
                    created_at: row.get(1)?,
                    model_name: row.get(2)?,
                    metadata_json: row.get(3)?,
                })
            })
            .map_err(|e| sqlite_err(format!("Failed to execute list_sessions query: {e}")))?;

        collect_rows(rows, "list_sessions")
    }

    /// Queries interactions for `session_id`, optionally filtered by `kind`.
    pub fn query_interactions(
        &self,
        session_id: &str,
        kind_filter: Option<&str>,
    ) -> KernelResult<Vec<InteractionRecord>> {
        let conn = self.lock_conn()?;
        match kind_filter {
            Some(kind) => {
                let mut stmt = conn
                    .prepare(
                        "SELECT id, session_id, seq, timestamp, actor, kind, summary, payload_json, snapshot_id
                         FROM interactions
                         WHERE session_id = ?1 AND kind = ?2
                         ORDER BY seq ASC, id ASC",
                    )
                    .map_err(|e| {
                        sqlite_err(format!("Failed to prepare query_interactions(filtered): {e}"))
                    })?;
                let rows = stmt
                    .query_map(params![session_id, kind], map_interaction_row)
                    .map_err(|e| {
                        sqlite_err(format!("Failed to execute query_interactions(filtered): {e}"))
                    })?;
                collect_rows(rows, "query_interactions")
            }
            None => {
                let mut stmt = conn
                    .prepare(
                        "SELECT id, session_id, seq, timestamp, actor, kind, summary, payload_json, snapshot_id
                         FROM interactions
                         WHERE session_id = ?1
                         ORDER BY seq ASC, id ASC",
                    )
                    .map_err(|e| {
                        sqlite_err(format!("Failed to prepare query_interactions: {e}"))
                    })?;
                let rows = stmt
                    .query_map(params![session_id], map_interaction_row)
                    .map_err(|e| {
                        sqlite_err(format!("Failed to execute query_interactions: {e}"))
                    })?;
                collect_rows(rows, "query_interactions")
            }
        }
    }

    /// Queries telemetry events for `session_id`, optionally filtered by `kind`.
    pub fn query_events(
        &self,
        session_id: &str,
        kind_filter: Option<&str>,
    ) -> KernelResult<Vec<EventRecord>> {
        let conn = self.lock_conn()?;
        match kind_filter {
            Some(kind) => {
                let mut stmt = conn
                    .prepare(
                        "SELECT id, session_id, seq, timestamp, kind, severity, node_id, payload_json
                         FROM events
                         WHERE session_id = ?1 AND kind = ?2
                         ORDER BY seq ASC, id ASC",
                    )
                    .map_err(|e| {
                        sqlite_err(format!("Failed to prepare query_events(filtered): {e}"))
                    })?;
                let rows = stmt
                    .query_map(params![session_id, kind], map_event_row)
                    .map_err(|e| {
                        sqlite_err(format!("Failed to execute query_events(filtered): {e}"))
                    })?;
                collect_rows(rows, "query_events")
            }
            None => {
                let mut stmt = conn
                    .prepare(
                        "SELECT id, session_id, seq, timestamp, kind, severity, node_id, payload_json
                         FROM events
                         WHERE session_id = ?1
                         ORDER BY seq ASC, id ASC",
                    )
                    .map_err(|e| sqlite_err(format!("Failed to prepare query_events: {e}")))?;
                let rows = stmt
                    .query_map(params![session_id], map_event_row)
                    .map_err(|e| sqlite_err(format!("Failed to execute query_events: {e}")))?;
                collect_rows(rows, "query_events")
            }
        }
    }

    /// Queries all recorded snapshots for `session_id`.
    pub fn query_snapshots(&self, session_id: &str) -> KernelResult<Vec<SnapshotRecord>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT snapshot_id, session_id, parent_id, created_at, message, version_chain_json, pinned, metrics_json
                 FROM snapshots
                 WHERE session_id = ?1
                 ORDER BY created_at ASC, snapshot_id ASC",
            )
            .map_err(|e| sqlite_err(format!("Failed to prepare query_snapshots: {e}")))?;
        let rows = stmt
            .query_map(params![session_id], |row| {
                let pinned_int: i64 = row.get(6)?;
                Ok(SnapshotRecord {
                    snapshot_id: row.get(0)?,
                    session_id: row.get(1)?,
                    parent_id: row.get(2)?,
                    created_at: row.get(3)?,
                    message: row.get(4)?,
                    version_chain_json: row.get(5)?,
                    pinned: pinned_int != 0,
                    metrics_json: row.get(7)?,
                })
            })
            .map_err(|e| sqlite_err(format!("Failed to execute query_snapshots: {e}")))?;
        collect_rows(rows, "query_snapshots")
    }

    /// Queries all recorded mutations for `session_id`.
    pub fn query_mutations(&self, session_id: &str) -> KernelResult<Vec<MutationRecord>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT id, session_id, timestamp, target, mutation_json, preview_json, before_snapshot_id, after_snapshot_id
                 FROM mutations
                 WHERE session_id = ?1
                 ORDER BY id ASC",
            )
            .map_err(|e| sqlite_err(format!("Failed to prepare query_mutations: {e}")))?;
        let rows = stmt
            .query_map(params![session_id], |row| {
                Ok(MutationRecord {
                    id: row.get(0)?,
                    session_id: row.get(1)?,
                    timestamp: row.get(2)?,
                    target: row.get(3)?,
                    mutation_json: row.get(4)?,
                    preview_json: row.get(5)?,
                    before_snapshot_id: row.get(6)?,
                    after_snapshot_id: row.get(7)?,
                })
            })
            .map_err(|e| sqlite_err(format!("Failed to execute query_mutations: {e}")))?;
        collect_rows(rows, "query_mutations")
    }

    /// Queries all recorded target evaluations for `session_id`.
    pub fn query_evaluations(&self, session_id: &str) -> KernelResult<Vec<EvaluationRecord>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT id, session_id, snapshot_id, target_name, passed, rmse, max_rel_err, report_json
                 FROM evaluations
                 WHERE session_id = ?1
                 ORDER BY id ASC",
            )
            .map_err(|e| sqlite_err(format!("Failed to prepare query_evaluations: {e}")))?;
        let rows = stmt
            .query_map(params![session_id], |row| {
                let passed_int: i64 = row.get(4)?;
                Ok(EvaluationRecord {
                    id: row.get(0)?,
                    session_id: row.get(1)?,
                    snapshot_id: row.get(2)?,
                    target_name: row.get(3)?,
                    passed: passed_int != 0,
                    rmse: row.get(5)?,
                    max_rel_err: row.get(6)?,
                    report_json: row.get(7)?,
                })
            })
            .map_err(|e| sqlite_err(format!("Failed to execute query_evaluations: {e}")))?;
        collect_rows(rows, "query_evaluations")
    }

    /// Full-text FTS5 keyword search across `interactions(summary, payload_json)` across all sessions,
    /// ordered by BM25 relevance then interaction `id`.
    pub fn search_interactions(&self, query: &str) -> KernelResult<Vec<InteractionRecord>> {
        self.search_interactions_inner(None, query)
    }

    /// Full-text FTS5 keyword search restricted to a single `session_id`.
    pub fn search_interactions_for_session(
        &self,
        session_id: &str,
        query: &str,
    ) -> KernelResult<Vec<InteractionRecord>> {
        self.search_interactions_inner(Some(session_id), query)
    }

    fn search_interactions_inner(
        &self,
        session_id: Option<&str>,
        query: &str,
    ) -> KernelResult<Vec<InteractionRecord>> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.lock_conn()?;
        match run_fts5_search(&conn, session_id, trimmed) {
            Ok(results) => Ok(results),
            Err(first_err) => {
                // Retry with safely quoted literal phrase if raw FTS5 syntax failed
                // (e.g., queries containing punctuation like `E=2000` or hyphens).
                let escaped = format!("\"{}\"", trimmed.replace('"', "\"\""));
                run_fts5_search(&conn, session_id, &escaped).map_err(|_| {
                    sqlite_err(format!(
                        "FTS5 search failed for query '{trimmed}': {first_err}"
                    ))
                })
            }
        }
    }

    /// Records a solver benchmark telemetry row for local hardware self-calibration.
    #[allow(clippy::too_many_arguments)]
    pub fn record_solver_benchmark(
        &self,
        matrix_class: &str,
        dim: usize,
        nnz: usize,
        graph_dim: f64,
        diag_spread: f64,
        solver_id: &str,
        precond_id: Option<&str>,
        wall_ms: f64,
        peak_rss_kb: Option<u64>,
        iterations: Option<usize>,
        backward_error: Option<f64>,
        succeeded: bool,
    ) -> KernelResult<i64> {
        let conn = self.lock_conn()?;
        let ts = now_rfc3339_utc();
        conn.execute(
            "INSERT INTO solver_benchmarks (
                timestamp, matrix_class, dim, nnz, graph_dim, diag_spread,
                solver_id, precond_id, wall_ms, peak_rss_kb, iterations, backward_error, succeeded
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                ts,
                matrix_class,
                dim as i64,
                nnz as i64,
                graph_dim,
                diag_spread,
                solver_id,
                precond_id,
                wall_ms,
                peak_rss_kb.map(|v| v as i64),
                iterations.map(|v| v as i64),
                backward_error,
                if succeeded { 1i64 } else { 0i64 },
            ],
        )
        .map_err(|e| sqlite_err(format!("Failed to record solver benchmark: {e}")))?;
        Ok(conn.last_insert_rowid())
    }

    /// Queries recorded solver telemetry within a similar scale band `[dim/4, dim*4]` and same
    /// `matrix_class`, returning the fastest reliable (`success_rate >= 0.8`) backend on this host.
    pub fn recommend_calibrated_solver(
        &self,
        matrix_class: &str,
        dim: usize,
        graph_dim: f64,
    ) -> KernelResult<Option<SolverCalibrationRecommendation>> {
        let conn = self.lock_conn()?;
        let dim_lo = (dim / 4).max(1) as i64;
        let dim_hi = dim.saturating_mul(4).max(16) as i64;
        let g_lo = graph_dim - 0.8;
        let g_hi = graph_dim + 0.8;
        let mut stmt = conn
            .prepare(
                "SELECT solver_id, precond_id,
                        COUNT(*) AS total_cnt,
                        SUM(succeeded) AS ok_cnt,
                        AVG(CASE WHEN succeeded = 1 THEN wall_ms END) AS avg_ok_ms
                 FROM solver_benchmarks
                 WHERE matrix_class = ?1
                   AND dim BETWEEN ?2 AND ?3
                   AND graph_dim BETWEEN ?4 AND ?5
                 GROUP BY solver_id, precond_id
                 HAVING ok_cnt > 0 AND (CAST(ok_cnt AS REAL) / CAST(total_cnt AS REAL)) >= 0.8
                 ORDER BY avg_ok_ms ASC
                 LIMIT 1",
            )
            .map_err(|e| sqlite_err(format!("Failed to prepare calibration query: {e}")))?;
        let row = stmt
            .query_row(params![matrix_class, dim_lo, dim_hi, g_lo, g_hi], |r| {
                let total_cnt: i64 = r.get(2)?;
                let ok_cnt: i64 = r.get(3)?;
                let avg_ms: f64 = r.get(4)?;
                Ok(SolverCalibrationRecommendation {
                    solver_id: r.get(0)?,
                    precond_id: r.get(1)?,
                    sample_count: total_cnt as usize,
                    success_rate: ok_cnt as f64 / total_cnt.max(1) as f64,
                    avg_wall_ms: avg_ms,
                })
            })
            .optional()
            .map_err(|e| sqlite_err(format!("Failed to query solver calibration: {e}")))?;
        Ok(row)
    }

    /// Runs a passive WAL checkpoint to flush WAL frames into the main database file.
    pub fn flush(&self) -> KernelResult<()> {
        let conn = self.lock_conn()?;
        let _: Option<(i64, i64, i64)> = conn
            .query_row("PRAGMA wal_checkpoint(PASSIVE);", [], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })
            .optional()
            .map_err(|e| sqlite_err(format!("Failed to checkpoint SQLite WAL: {e}")))?;
        Ok(())
    }

    fn lock_conn(&self) -> KernelResult<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| sqlite_err("SQLite connection mutex poisoned"))
    }
}

/// Thread-safe `kernel::telemetry::EventSink` persisting structured telemetry `Event`s into
/// a `SqliteSessionStore`.
pub struct SqliteEventSink {
    store: SqliteSessionStore,
    session_id: String,
    last_error: Mutex<Option<DiagnosticError>>,
}

impl std::fmt::Debug for SqliteEventSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteEventSink")
            .field("session_id", &self.session_id)
            .field("store", &self.store)
            .finish()
    }
}

impl SqliteEventSink {
    /// Creates a `SqliteEventSink` targeting `session_id` on `store`, ensuring the parent
    /// session row exists so foreign-key enforcement always succeeds.
    pub fn new(store: SqliteSessionStore, session_id: impl Into<String>) -> KernelResult<Self> {
        let sid = session_id.into();
        store.ensure_session_exists(&sid, "unknown")?;
        Ok(Self {
            store,
            session_id: sid,
            last_error: Mutex::new(None),
        })
    }

    /// Returns the target `session_id`.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Returns a reference to the underlying `SqliteSessionStore`.
    pub fn store(&self) -> &SqliteSessionStore {
        &self.store
    }
}

impl EventSink for SqliteEventSink {
    fn emit(&self, event: Event) {
        if let Err(err) = self.store.record_event(&self.session_id, &event) {
            if let Ok(mut guard) = self.last_error.lock() {
                *guard = Some(err);
            }
        }
    }

    fn flush(&self) -> KernelResult<()> {
        if let Ok(mut guard) = self.last_error.lock() {
            if let Some(err) = guard.take() {
                return Err(err);
            }
        }
        self.store.flush()
    }
}

fn initialize_connection(conn: &Connection, enable_wal: bool) -> KernelResult<()> {
    conn.execute_batch("PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000;")
        .map_err(|e| sqlite_err(format!("Failed to configure SQLite pragmas: {e}")))?;
    if enable_wal {
        let _: String = conn
            .query_row("PRAGMA journal_mode = WAL;", [], |row| row.get(0))
            .map_err(|e| sqlite_err(format!("Failed to enable SQLite WAL mode: {e}")))?;
        conn.execute_batch("PRAGMA synchronous = NORMAL;")
            .map_err(|e| sqlite_err(format!("Failed to set PRAGMA synchronous: {e}")))?;
    }
    conn.execute_batch(SCHEMA_SQL)
        .map_err(|e| sqlite_err(format!("Failed to initialize SQLite schema: {e}")))?;
    Ok(())
}

fn run_fts5_search(
    conn: &Connection,
    session_id: Option<&str>,
    match_expr: &str,
) -> Result<Vec<InteractionRecord>, rusqlite::Error> {
    match session_id {
        Some(sid) => {
            let mut stmt = conn.prepare(
                "SELECT i.id, i.session_id, i.seq, i.timestamp, i.actor, i.kind, i.summary, i.payload_json, i.snapshot_id
                 FROM interactions_fts f
                 JOIN interactions i ON i.id = f.rowid
                 WHERE interactions_fts MATCH ?1 AND i.session_id = ?2
                 ORDER BY bm25(interactions_fts) ASC, i.id ASC",
            )?;
            let rows = stmt.query_map(params![match_expr, sid], map_interaction_row)?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        }
        None => {
            let mut stmt = conn.prepare(
                "SELECT i.id, i.session_id, i.seq, i.timestamp, i.actor, i.kind, i.summary, i.payload_json, i.snapshot_id
                 FROM interactions_fts f
                 JOIN interactions i ON i.id = f.rowid
                 WHERE interactions_fts MATCH ?1
                 ORDER BY bm25(interactions_fts) ASC, i.id ASC",
            )?;
            let rows = stmt.query_map(params![match_expr], map_interaction_row)?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        }
    }
}

fn map_interaction_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<InteractionRecord> {
    Ok(InteractionRecord {
        id: row.get(0)?,
        session_id: row.get(1)?,
        seq: row.get(2)?,
        timestamp: row.get(3)?,
        actor: row.get(4)?,
        kind: row.get(5)?,
        summary: row.get(6)?,
        payload_json: row.get(7)?,
        snapshot_id: row.get(8)?,
    })
}

fn map_event_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<EventRecord> {
    Ok(EventRecord {
        id: row.get(0)?,
        session_id: row.get(1)?,
        seq: row.get(2)?,
        timestamp: row.get(3)?,
        kind: row.get(4)?,
        severity: row.get(5)?,
        node_id: row.get(6)?,
        payload_json: row.get(7)?,
    })
}

fn collect_rows<T>(
    rows: rusqlite::MappedRows<'_, impl FnMut(&rusqlite::Row<'_>) -> rusqlite::Result<T>>,
    op: &str,
) -> KernelResult<Vec<T>> {
    let mut out = Vec::new();
    for item in rows {
        out.push(item.map_err(|e| sqlite_err(format!("Failed to decode row in {op}: {e}")))?);
    }
    Ok(out)
}

fn classify_event(event: &Event) -> (String, String, Option<String>) {
    match &event.kind {
        EventKind::Progress { stage, .. } => {
            ("progress".to_string(), "info".to_string(), Some(stage.clone()))
        }
        EventKind::Metric { .. } => (
            "metric".to_string(),
            "info".to_string(),
            non_empty_opt(&event.source),
        ),
        EventKind::Timing { name, .. } => {
            ("timing".to_string(), "info".to_string(), Some(name.clone()))
        }
        EventKind::Branch { branch_id, .. } => (
            "branch".to_string(),
            "info".to_string(),
            Some(branch_id.clone()),
        ),
        EventKind::Failure { .. } => (
            "failure".to_string(),
            "error".to_string(),
            non_empty_opt(&event.source),
        ),
        EventKind::Custom { kind, payload } => {
            let severity = payload
                .get("severity")
                .and_then(|v| v.as_str())
                .unwrap_or("info")
                .to_string();
            let node_id = payload
                .get("node_id")
                .and_then(|v| v.as_str())
                .map(ToString::to_string)
                .or_else(|| non_empty_opt(&event.source));
            (kind.clone(), severity, node_id)
        }
    }
}

fn non_empty_opt(s: &str) -> Option<String> {
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

fn serialize_json(value: &Value) -> KernelResult<String> {
    serde_json::to_string(value)
        .map_err(|e| sqlite_err(format!("Failed to serialize JSON payload: {e}")))
}

fn now_rfc3339_utc() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    epoch_ms_to_rfc3339_utc(ms)
}

fn epoch_ms_to_rfc3339_utc(epoch_ms: u64) -> String {
    let secs = (epoch_ms / 1000) as i64;
    let millis = epoch_ms % 1000;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;

    // Howard Hinnant's civil-from-days algorithm (UTC proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::json;

    static SQLITE_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_db_path(tag: &str) -> PathBuf {
        let id = SQLITE_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "rustulation_sqlite_{tag}_{}_{id}.db",
            std::process::id()
        ))
    }

    #[test]
    fn snapshot_and_interaction_rollback_together() {
        let store = SqliteSessionStore::open_in_memory().unwrap();
        store.record_session("s", "model", &json!({})).unwrap();
        let result = store.transaction(|tx| {
            tx.record_snapshot("s", "snap", None, "first", &json!({}), false, &json!({}))?;
            tx.record_interaction("missing", "agent", "note", "fail", &json!({}), None)
        });
        assert!(result.is_err());
        assert!(store.query_snapshots("s").unwrap().is_empty());
    }

    #[test]
    fn sqlite_store_wal_fk_crud_fts5_and_event_sink() {
        let db_path = temp_db_path("crud_fts5");
        let _ = fs::remove_file(&db_path);

        let store = SqliteSessionStore::open(&db_path).expect("open sqlite store");
        assert_eq!(store.journal_mode().unwrap().to_ascii_lowercase(), "wal");
        assert!(store.foreign_keys_enabled().unwrap());

        store
            .record_session("sess_alpha", "cantilever_beam", &json!({"units": "mm-N-MPa"}))
            .unwrap();
        let sessions = store.list_sessions().unwrap();
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].session_id, "sess_alpha");
        assert_eq!(sessions[0].model_name, "cantilever_beam");

        // Foreign key enforcement must reject interactions for unknown session_id.
        let fk_err = store.record_interaction(
            "missing_session",
            "user",
            "note",
            "should fail fk",
            &json!({}),
            None,
        );
        assert!(fk_err.is_err());

        store
            .record_snapshot(
                "sess_alpha",
                "sess_alpha:snap_1",
                None,
                "initial base model",
                &json!({"mesh": 1, "material": 1}),
                true,
                &json!({"max_displacement": 0.01}),
            )
            .unwrap();
        store
            .record_snapshot(
                "sess_alpha",
                "sess_alpha:snap_2",
                Some("sess_alpha:snap_1"),
                "double Young modulus",
                &json!({"mesh": 1, "material": 2}),
                false,
                &json!({"max_displacement": 0.005}),
            )
            .unwrap();

        let snaps = store.query_snapshots("sess_alpha").unwrap();
        assert_eq!(snaps.len(), 2);
        assert!(snaps[0].pinned);
        assert_eq!(snaps[1].parent_id.as_deref(), Some("sess_alpha:snap_1"));

        store
            .record_mutation(
                "sess_alpha",
                "Steel_A36",
                &json!({"op": "update_material_param", "param": "E", "value": 2000.0}),
                &json!({"valid": true, "diffs": [{"field": "E", "before": 1000.0, "after": 2000.0}]}),
                Some("sess_alpha:snap_1"),
                Some("sess_alpha:snap_2"),
            )
            .unwrap();
        let muts = store.query_mutations("sess_alpha").unwrap();
        assert_eq!(muts.len(), 1);
        assert_eq!(muts[0].target, "Steel_A36");
        assert_eq!(muts[0].after_snapshot_id.as_deref(), Some("sess_alpha:snap_2"));

        store
            .record_evaluation(
                "sess_alpha",
                Some("sess_alpha:snap_2"),
                "uniaxial_exact",
                true,
                Some(1.2e-12),
                Some(3.4e-11),
                &json!({"target_name": "uniaxial_exact", "passed": true}),
            )
            .unwrap();
        let evals = store.query_evaluations("sess_alpha").unwrap();
        assert_eq!(evals.len(), 1);
        assert!(evals[0].passed);
        assert_eq!(evals[0].target_name, "uniaxial_exact");

        // Record interactions & verify seq ordering, kind filtering, and FTS5 search.
        store
            .record_interaction(
                "sess_alpha",
                "engineer",
                "hypothesis",
                "Increase Young modulus on primary rib",
                &json!({"material": "Steel_A36", "rationale": "reduce tip deflection"}),
                Some("sess_alpha:snap_2"),
            )
            .unwrap();
        store
            .record_interaction(
                "sess_alpha",
                "agent",
                "observation",
                "Equilibrium residual converged cleanly",
                &json!({"force_error": 1.0e-14}),
                Some("sess_alpha:snap_2"),
            )
            .unwrap();

        let all_ints = store.query_interactions("sess_alpha", None).unwrap();
        assert_eq!(all_ints.len(), 2);
        assert_eq!(all_ints[0].seq, 1);
        assert_eq!(all_ints[1].seq, 2);

        let only_obs = store
            .query_interactions("sess_alpha", Some("observation"))
            .unwrap();
        assert_eq!(only_obs.len(), 1);
        assert_eq!(only_obs[0].actor, "agent");

        // FTS5 search matches both summary text and payload_json text!
        let hits_summary = store.search_interactions("modulus").unwrap();
        assert_eq!(hits_summary.len(), 1);
        assert_eq!(hits_summary[0].kind, "hypothesis");

        let hits_payload = store.search_interactions("deflection").unwrap();
        assert_eq!(hits_payload.len(), 1);
        assert_eq!(hits_payload[0].actor, "engineer");

        // Punctuation query fallback works without FTS5 syntax error.
        let hits_punct = store.search_interactions("Steel_A36").unwrap();
        assert_eq!(hits_punct.len(), 1);

        // EventSink persistence & kind filtering.
        let sink = store.event_sink("sess_alpha").unwrap();
        sink.emit(Event {
            seq: 1,
            timestamp_ms: 1_700_000_000_000,
            source: "solver.sol101".to_string(),
            kind: EventKind::Timing {
                name: "solve_subcase_1".to_string(),
                duration_ms: 3.5,
            },
        });
        sink.emit(Event {
            seq: 2,
            timestamp_ms: 1_700_000_000_125,
            source: "solver.sol101".to_string(),
            kind: EventKind::Metric {
                name: "equilibrium.force_error".to_string(),
                value: 1e-13,
                unit: Some("1".to_string()),
                tags: BTreeMap::new(),
            },
        });
        sink.flush().unwrap();

        let all_events = store.query_events("sess_alpha", None).unwrap();
        assert_eq!(all_events.len(), 2);
        let timing_events = store.query_events("sess_alpha", Some("timing")).unwrap();
        assert_eq!(timing_events.len(), 1);
        assert_eq!(timing_events[0].node_id.as_deref(), Some("solve_subcase_1"));

        // Reopen database from disk to verify full durability across reload.
        drop(sink);
        drop(store);
        let reopened = SqliteSessionStore::open(&db_path).unwrap();
        assert_eq!(reopened.list_sessions().unwrap().len(), 1);
        assert_eq!(reopened.search_interactions("modulus").unwrap().len(), 1);
        assert_eq!(reopened.query_events("sess_alpha", None).unwrap().len(), 2);

        let _ = fs::remove_file(&db_path);
        let _ = fs::remove_file(db_path.with_extension("db-wal"));
        let _ = fs::remove_file(db_path.with_extension("db-shm"));
    }

    #[test]
    fn solver_benchmarks_calibrate_fastest_reliable_backend() {
        let store = SqliteSessionStore::open_in_memory().unwrap();
        // Record slower direct runs and faster PCG+AMG runs on 100k 3D SPD class.
        for ms in [1200.0, 1100.0] {
            store
                .record_solver_benchmark(
                    "symmetric_positive_candidate",
                    100_000,
                    2_500_000,
                    2.9,
                    1e3,
                    "solver.faer_llt",
                    None,
                    ms,
                    Some(2_000_000),
                    None,
                    Some(1e-15),
                    true,
                )
                .unwrap();
        }
        for ms in [320.0, 340.0] {
            store
                .record_solver_benchmark(
                    "symmetric_positive_candidate",
                    120_000,
                    3_000_000,
                    3.0,
                    1e3,
                    "solver.pcg",
                    Some("precond.amg"),
                    ms,
                    Some(400_000),
                    Some(18),
                    Some(1e-11),
                    true,
                )
                .unwrap();
        }
        // Unreliable fast backend (only 50% success rate) must be ignored!
        store
            .record_solver_benchmark(
                "symmetric_positive_candidate",
                110_000,
                2_800_000,
                2.95,
                1e3,
                "solver.pcg",
                Some("precond.jacobi"),
                50.0,
                Some(200_000),
                Some(2000),
                None,
                false,
            )
            .unwrap();
        store
            .record_solver_benchmark(
                "symmetric_positive_candidate",
                110_000,
                2_800_000,
                2.95,
                1e3,
                "solver.pcg",
                Some("precond.jacobi"),
                60.0,
                Some(200_000),
                Some(20),
                Some(1e-10),
                true,
            )
            .unwrap();

        let rec = store
            .recommend_calibrated_solver("symmetric_positive_candidate", 110_000, 3.0)
            .unwrap()
            .expect("should return calibrated recommendation");
        assert_eq!(rec.solver_id, "solver.pcg");
        assert_eq!(rec.precond_id.as_deref(), Some("precond.amg"));
        assert_eq!(rec.sample_count, 2);
        assert!((rec.success_rate - 1.0).abs() < 1e-12);
    }
}
