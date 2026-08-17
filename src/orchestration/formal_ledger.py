"""SQLite-backed ledger for the detached Phase 2 formal model matrix.

The generic persistent-run contract keeps small preparation tasks human-readable
by storing their units in ``status.json``.  The formal matrix has 67,000 units,
so rewriting a multi-tens-of-megabytes JSON document after every fold would make
the run I/O-bound and fragile.  This module keeps the same state semantics in a
transactional SQLite ledger and emits a small atomic status snapshot for humans.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import socket
import sqlite3
import tempfile
import zlib
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class FormalLedgerError(RuntimeError):
    """Raised when a formal-ledger transition is invalid."""


TERMINAL_STATES = {"COMPLETED", "FAILED", "CANCELLED"}
UNIT_STATES = {"PENDING", "RUNNING", "COMPLETED", "FAILED"}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _safe_inside(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise FormalLedgerError(f"formal run path must stay inside project root: {resolved}") from exc
    return resolved


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _open_connection(run_dir: Path) -> sqlite3.Connection:
    database = _safe_inside(run_dir / "ledger.sqlite3", run_dir)
    connection = sqlite3.connect(database, timeout=60.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout=60000")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    return connection


@contextmanager
def _connect(run_dir: Path):
    connection = _open_connection(run_dir)
    try:
        yield connection
    finally:
        connection.close()


def _schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS run (
            run_id TEXT PRIMARY KEY,
            format TEXT NOT NULL,
            kind TEXT NOT NULL,
            state TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT,
            pid INTEGER,
            host TEXT NOT NULL,
            command_json TEXT NOT NULL,
            resume_count INTEGER NOT NULL DEFAULT 0,
            heartbeat_at TEXT,
            current_unit TEXT,
            last_error TEXT,
            metadata_json TEXT NOT NULL,
            pending_count INTEGER NOT NULL,
            running_count INTEGER NOT NULL,
            completed_count INTEGER NOT NULL,
            failed_count INTEGER NOT NULL,
            total_count INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS unit (
            unit_id TEXT PRIMARY KEY,
            plan_index INTEGER NOT NULL UNIQUE,
            dataset TEXT NOT NULL,
            model TEXT NOT NULL,
            seed INTEGER NOT NULL,
            scheme TEXT NOT NULL,
            fold_id TEXT NOT NULL,
            payload BLOB NOT NULL,
            state TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            started_at TEXT,
            completed_at TEXT,
            artifact TEXT,
            artifact_sha256 TEXT,
            last_error TEXT,
            progress_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS error_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            at TEXT NOT NULL,
            unit_id TEXT,
            error TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_unit_claim ON unit(state, attempts, plan_index);
        CREATE INDEX IF NOT EXISTS idx_unit_dataset ON unit(dataset, model, scheme);
        """
    )


def _summary(connection: sqlite3.Connection) -> dict[str, int]:
    row = _run_row(connection)
    return {
        "pending": int(row["pending_count"]),
        "running": int(row["running_count"]),
        "completed": int(row["completed_count"]),
        "failed": int(row["failed_count"]),
        "total": int(row["total_count"]),
    }


def _run_row(connection: sqlite3.Connection) -> sqlite3.Row:
    row = connection.execute("SELECT * FROM run LIMIT 1").fetchone()
    if row is None:
        raise FormalLedgerError("formal ledger has no run row")
    return row


def _snapshot(run_dir: Path, connection: sqlite3.Connection) -> dict[str, Any]:
    row = _run_row(connection)
    metadata = json.loads(str(row["metadata_json"]))
    active_units = [
        {
            "unit_id": str(item["unit_id"]),
            "dataset": str(item["dataset"]),
            "model": str(item["model"]),
            "seed": int(item["seed"]),
            "scheme": str(item["scheme"]),
            "fold_id": str(item["fold_id"]),
            "started_at": item["started_at"],
            "attempts": int(item["attempts"]),
        }
        for item in connection.execute(
            "SELECT unit_id,dataset,model,seed,scheme,fold_id,started_at,attempts "
            "FROM unit WHERE state='RUNNING' ORDER BY plan_index"
        ).fetchall()
    ]
    recent_errors = [
        {"at": item["at"], "unit_id": item["unit_id"], "error": item["error"]}
        for item in connection.execute(
            "SELECT at,unit_id,error FROM error_history ORDER BY id DESC LIMIT 10"
        ).fetchall()
    ]
    payload: dict[str, Any] = {
        "format": str(row["format"]),
        "run_id": str(row["run_id"]),
        "kind": str(row["kind"]),
        "state": str(row["state"]),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
        "started_at": row["started_at"],
        "completed_at": row["completed_at"],
        "pid": row["pid"],
        "host": str(row["host"]),
        "command": json.loads(str(row["command_json"])),
        "resume_count": int(row["resume_count"]),
        "heartbeat_at": row["heartbeat_at"],
        "current_unit": row["current_unit"],
        "active_units": active_units,
        "last_error": row["last_error"],
        "error_history_count": int(
            connection.execute("SELECT COUNT(*) FROM error_history").fetchone()[0]
        ),
        "recent_errors": recent_errors,
        "metadata": metadata,
        "unit_store": "ledger.sqlite3",
        "summary": _summary(connection),
    }
    _atomic_json(run_dir / "status.json", payload)
    return payload


def _pack(unit: Mapping[str, Any]) -> bytes:
    rendered = json.dumps(unit, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return zlib.compress(rendered, level=6)


def _unpack(blob: bytes) -> dict[str, Any]:
    payload = json.loads(zlib.decompress(blob).decode("utf-8"))
    if not isinstance(payload, dict):
        raise FormalLedgerError("unit payload must be an object")
    return payload


def initialize_formal_run(
    project_root: Path,
    run_dir: Path,
    *,
    run_id: str,
    kind: str,
    command: Sequence[str],
    units: Iterable[Mapping[str, Any]],
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a compact SQLite ledger and a compressed, inspectable plan."""

    target = _safe_inside(run_dir, project_root)
    if target.exists():
        raise FileExistsError(f"formal run directory already exists: {target}")
    target.mkdir(parents=True)
    for name in ("checkpoints", "logs", "artifacts"):
        (target / name).mkdir()
    database = target / "ledger.sqlite3"
    now = utc_now()
    metadata_payload = dict(metadata or {})
    metadata_payload["unit_store"] = "ledger.sqlite3"
    metadata_payload["plan_path"] = str((target / "plan.jsonl.gz").relative_to(project_root))
    connection = sqlite3.connect(database, timeout=60.0)
    connection.row_factory = sqlite3.Row
    try:
        _schema(connection)
        connection.execute(
            "INSERT INTO run VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                run_id,
                "yield-skill-formal-ledger-v1",
                kind,
                "CREATED",
                now,
                now,
                None,
                None,
                None,
                socket.gethostname(),
                json.dumps(list(command), ensure_ascii=False),
                0,
                None,
                None,
                None,
                json.dumps(metadata_payload, ensure_ascii=False),
                0,
                0,
                0,
                0,
                0,
            ),
        )
        plan_tmp = target / ".plan.jsonl.gz.tmp"
        plan_digest = hashlib.sha256()
        count = 0
        seen: set[str] = set()
        with gzip.open(plan_tmp, "wt", encoding="utf-8", newline="\n") as plan_stream:
            batch: list[tuple[Any, ...]] = []
            for index, raw in enumerate(units):
                unit = dict(raw)
                unit_id = str(unit.get("unit_id") or "").strip()
                if not unit_id or unit_id in seen:
                    raise FormalLedgerError(f"unit_id must be unique and non-empty: {unit_id!r}")
                seen.add(unit_id)
                canonical = json.dumps(unit, ensure_ascii=False, separators=(",", ":")) + "\n"
                plan_stream.write(canonical)
                plan_digest.update(canonical.encode("utf-8"))
                fold = unit.get("fold") or {}
                progress = {"completed": 0, "total": None, "fraction": None, "stage": None, "message": None, "updated_at": None}
                batch.append((unit_id, index, str(unit["dataset"]), str(unit["model"]), int(unit["seed"]), str(unit["scheme"]), str(fold["fold_id"]), _pack(unit), "PENDING", 0, None, None, None, None, None, json.dumps(progress)))
                count += 1
                if len(batch) >= 500:
                    connection.executemany("INSERT INTO unit VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", batch)
                    batch.clear()
            if batch:
                connection.executemany("INSERT INTO unit VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", batch)
        os.replace(plan_tmp, target / "plan.jsonl.gz")
        metadata_payload.update({"planned_unit_count": count, "plan_sha256": plan_digest.hexdigest().upper(), "plan_compressed_sha256": sha256_file(target / "plan.jsonl.gz")})
        connection.execute(
            "UPDATE run SET metadata_json=?, pending_count=?, total_count=?, updated_at=?",
            (json.dumps(metadata_payload, ensure_ascii=False), count, count, utc_now()),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        with suppress(OSError, UnboundLocalError):
            plan_tmp.unlink()
        connection.close()
        raise
    else:
        connection.close()
    with _connect(target) as snapshot_connection:
        return _snapshot(target, snapshot_connection)


def load_formal_status(run_dir: Path, *, include_units: bool = False) -> dict[str, Any]:
    with _connect(run_dir) as connection:
        payload = _snapshot(run_dir, connection)
        if include_units:
            payload["units"] = [
                _row_to_unit(row)
                for row in connection.execute("SELECT * FROM unit ORDER BY plan_index").fetchall()
            ]
        return payload


def _row_to_unit(row: sqlite3.Row) -> dict[str, Any]:
    unit = _unpack(bytes(row["payload"]))
    unit.update(
        {
            "state": str(row["state"]),
            "plan_index": int(row["plan_index"]),
            "attempts": int(row["attempts"]),
            "started_at": row["started_at"],
            "completed_at": row["completed_at"],
            "artifact": row["artifact"],
            "artifact_sha256": row["artifact_sha256"],
            "last_error": row["last_error"],
            "progress": json.loads(str(row["progress_json"])),
        }
    )
    return unit


def get_formal_unit(run_dir: Path, unit_id: str | None = None, plan_index: int | None = None) -> dict[str, Any]:
    if (unit_id is None) == (plan_index is None):
        raise ValueError("provide exactly one of unit_id or plan_index")
    with _connect(run_dir) as connection:
        if unit_id is not None:
            row = connection.execute("SELECT * FROM unit WHERE unit_id=?", (unit_id,)).fetchone()
        else:
            row = connection.execute("SELECT * FROM unit WHERE plan_index=?", (int(plan_index),)).fetchone()
        if row is None:
            raise FormalLedgerError("formal unit not found")
        return _row_to_unit(row)


def claim_formal_unit(run_dir: Path, *, max_attempts: int | None = None) -> dict[str, Any] | None:
    with _connect(run_dir) as connection:
        connection.execute("BEGIN IMMEDIATE")
        if _run_row(connection)["state"] != "RUNNING":
            connection.rollback()
            raise FormalLedgerError("cannot claim work unless the run is RUNNING")
        query = "SELECT * FROM unit WHERE state='PENDING'"
        parameters: list[Any] = []
        if max_attempts is not None:
            query += " AND attempts < ?"
            parameters.append(int(max_attempts))
        query += " ORDER BY plan_index LIMIT 1"
        row = connection.execute(query, parameters).fetchone()
        if row is None:
            connection.commit()
            return None
        now = utc_now()
        connection.execute("UPDATE unit SET state='RUNNING', attempts=attempts+1, started_at=?, completed_at=NULL, last_error=NULL, progress_json=? WHERE unit_id=?", (now, json.dumps({"completed": 0, "total": None, "fraction": None, "stage": "starting", "message": None, "updated_at": now}), row["unit_id"]))
        connection.execute(
            "UPDATE run SET current_unit=?, heartbeat_at=?, updated_at=?, "
            "pending_count=pending_count-CASE WHEN ?='PENDING' THEN 1 ELSE 0 END, "
            "failed_count=failed_count-CASE WHEN ?='FAILED' THEN 1 ELSE 0 END, "
            "running_count=running_count+1",
            (row["unit_id"], now, now, row["state"], row["state"]),
        )
        claimed = connection.execute(
            "SELECT * FROM unit WHERE unit_id=?", (row["unit_id"],)
        ).fetchone()
        connection.commit()
        if claimed is None:
            raise FormalLedgerError("claimed formal unit disappeared")
        return _row_to_unit(claimed)


def set_formal_state(run_dir: Path, state: str, *, pid: int | None = None, resumed: bool = False, formal_started: bool | None = None) -> dict[str, Any]:
    if state not in {"CREATED", "STARTING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"}:
        raise FormalLedgerError(f"unknown run state: {state}")
    with _connect(run_dir) as connection:
        row = _run_row(connection)
        if row["state"] in TERMINAL_STATES and state not in {"STARTING", "RUNNING"}:
            raise FormalLedgerError(f"run is already terminal: {row['state']}")
        now = utc_now()
        started = row["started_at"] or (now if state == "RUNNING" else None)
        completed = now if state in TERMINAL_STATES else None
        if state == "STARTING":
            current_pid = int(pid) if pid is not None else None
        elif state == "RUNNING":
            current_pid = int(pid if pid is not None else os.getpid())
        else:
            current_pid = None
        resume_count = int(row["resume_count"]) + (1 if resumed and state == "RUNNING" else 0)
        connection.execute("UPDATE run SET state=?, started_at=?, completed_at=?, pid=?, heartbeat_at=?, current_unit=?, resume_count=?, updated_at=? WHERE run_id=?", (state, started, completed, current_pid, now, None if state in TERMINAL_STATES else row["current_unit"], resume_count, now, row["run_id"]))
        if formal_started is not None:
            metadata = json.loads(str(row["metadata_json"]))
            metadata["formal_model_matrix_started"] = bool(formal_started)
            connection.execute("UPDATE run SET metadata_json=? WHERE run_id=?", (json.dumps(metadata, ensure_ascii=False), row["run_id"]))
        connection.commit()
        return _snapshot(run_dir, connection)


def heartbeat_formal(run_dir: Path, *, current_unit: str | None = None) -> dict[str, Any]:
    with _connect(run_dir) as connection:
        now = utc_now()
        connection.execute("UPDATE run SET heartbeat_at=?, current_unit=COALESCE(?, current_unit), updated_at=? WHERE state='RUNNING'", (now, current_unit, now))
        connection.commit()
        return _snapshot(run_dir, connection)


def complete_formal_unit(run_dir: Path, unit_id: str, *, artifact: str, artifact_sha256: str) -> dict[str, Any]:
    with _connect(run_dir) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT state FROM unit WHERE unit_id=?", (unit_id,)).fetchone()
        if row is None or row["state"] != "RUNNING":
            connection.rollback()
            raise FormalLedgerError(f"unit is not RUNNING: {unit_id}")
        now = utc_now()
        connection.execute("UPDATE unit SET state='COMPLETED', completed_at=?, artifact=?, artifact_sha256=?, last_error=NULL, progress_json=? WHERE unit_id=?", (now, artifact, artifact_sha256, json.dumps({"completed": 1, "total": 1, "fraction": 1.0, "stage": "completed", "message": None, "updated_at": now}), unit_id))
        connection.execute(
            "UPDATE run SET heartbeat_at=?, "
            "current_unit=(SELECT unit_id FROM unit WHERE state='RUNNING' ORDER BY plan_index LIMIT 1), "
            "updated_at=?, "
            "running_count=running_count-1, completed_count=completed_count+1",
            (now, now),
        )
        connection.commit()
        return _snapshot(run_dir, connection)


def fail_formal_unit(run_dir: Path, unit_id: str, error: BaseException | str) -> dict[str, Any]:
    rendered = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
    with _connect(run_dir) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT state FROM unit WHERE unit_id=?", (unit_id,)).fetchone()
        if row is None or row["state"] != "RUNNING":
            connection.rollback()
            raise FormalLedgerError(f"unit is not RUNNING: {unit_id}")
        now = utc_now()
        connection.execute("UPDATE unit SET state='FAILED', completed_at=?, last_error=?, progress_json=? WHERE unit_id=?", (now, rendered[:4000], json.dumps({"completed": 0, "total": 1, "fraction": 0.0, "stage": "failed", "message": rendered[:1000], "updated_at": now}), unit_id))
        connection.execute("INSERT INTO error_history(at, unit_id, error) VALUES (?,?,?)", (now, unit_id, rendered[:4000]))
        connection.execute(
            "UPDATE run SET heartbeat_at=?, "
            "current_unit=(SELECT unit_id FROM unit WHERE state='RUNNING' ORDER BY plan_index LIMIT 1), "
            "updated_at=?, "
            "running_count=running_count-1, failed_count=failed_count+1",
            (now, now),
        )
        connection.commit()
        return _snapshot(run_dir, connection)


def recover_formal_units(run_dir: Path) -> dict[str, Any]:
    with _connect(run_dir) as connection:
        now = utc_now()
        cursor = connection.execute("UPDATE unit SET state='PENDING', started_at=NULL, last_error='recovered_from_interrupted_process', progress_json=? WHERE state='RUNNING'", (json.dumps({"completed": 0, "total": None, "fraction": None, "stage": "recovered", "message": "recovered_from_interrupted_process", "updated_at": now}),))
        recovered = int(cursor.rowcount)
        connection.execute(
            "UPDATE run SET current_unit=NULL, heartbeat_at=?, updated_at=?, "
            "pending_count=pending_count+?, running_count=running_count-?",
            (now, now, recovered, recovered),
        )
        connection.commit()
        payload = _snapshot(run_dir, connection)
        payload["recovered_units"] = recovered
        return payload


def requeue_failed_formal_units(
    run_dir: Path,
    *,
    max_attempts: int,
) -> dict[str, Any]:
    """Make failed folds eligible for exactly one new explicit resume session."""

    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    with _connect(run_dir) as connection:
        now = utc_now()
        progress = json.dumps(
            {
                "completed": 0,
                "total": None,
                "fraction": None,
                "stage": "resume_queued",
                "message": None,
                "updated_at": now,
            }
        )
        cursor = connection.execute(
            "UPDATE unit SET state='PENDING', started_at=NULL, completed_at=NULL, "
            "last_error=NULL, progress_json=? "
            "WHERE state='FAILED' AND attempts < ?",
            (progress, int(max_attempts)),
        )
        requeued = int(cursor.rowcount)
        connection.execute(
            "UPDATE run SET pending_count=pending_count+?, failed_count=failed_count-?, "
            "heartbeat_at=?, updated_at=?",
            (requeued, requeued, now, now),
        )
        connection.commit()
        payload = _snapshot(run_dir, connection)
        payload["requeued_failed_units"] = requeued
        payload["attempt_limit"] = int(max_attempts)
        return payload


def verify_formal_artifacts(project_root: Path, run_dir: Path, *, repair: bool = False) -> dict[str, Any]:
    with _connect(run_dir) as connection:
        rows = connection.execute("SELECT unit_id, state, artifact, artifact_sha256 FROM unit WHERE state='COMPLETED'").fetchall()
        invalid: list[dict[str, Any]] = []
        for row in rows:
            reasons: list[str] = []
            artifact = str(row["artifact"] or "")
            path = (
                _safe_inside(
                    (project_root / artifact).resolve()
                    if not Path(artifact).is_absolute()
                    else Path(artifact),
                    project_root,
                )
                if artifact
                else None
            )
            if path is None or not path.is_file():
                reasons.append("artifact_missing")
            elif sha256_file(path) != str(row["artifact_sha256"] or "").upper():
                reasons.append("artifact_checksum_mismatch")
            if reasons:
                invalid.append({"unit_id": row["unit_id"], "reasons": reasons})
                if repair:
                    if path is not None and path.is_file():
                        try:
                            _safe_inside(path, run_dir / "artifacts")
                        except FormalLedgerError:
                            reasons.append("artifact_outside_run")
                        else:
                            quarantine = run_dir / "artifacts" / "quarantine"
                            quarantine.mkdir(parents=True, exist_ok=True)
                            target = quarantine / f"{path.name}.{int(datetime.now(UTC).timestamp())}.invalid"
                            os.replace(path, target)
                    connection.execute("UPDATE unit SET state='PENDING', started_at=NULL, completed_at=NULL, artifact=NULL, artifact_sha256=NULL, last_error=? WHERE unit_id=?", ("artifact_revalidation_failed:" + ",".join(reasons), row["unit_id"]))
        if repair and invalid:
            repaired = len(invalid)
            connection.execute(
                "UPDATE run SET completed_count=completed_count-?, "
                "pending_count=pending_count+?, updated_at=?",
                (repaired, repaired, utc_now()),
            )
            connection.commit()
        payload = _snapshot(run_dir, connection)
        payload.update({"status": "PASS" if not invalid else "FAIL", "checked_completed_units": len(rows), "invalid_count": len(invalid), "invalid": invalid, "repaired": bool(repair and invalid)})
        return payload


def fail_formal_run(run_dir: Path, error: BaseException | str) -> dict[str, Any]:
    """Persist a process-level failure and make in-flight units retryable."""

    rendered = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
    with _connect(run_dir) as connection:
        connection.execute("BEGIN IMMEDIATE")
        now = utc_now()
        running = int(
            connection.execute("SELECT COUNT(*) FROM unit WHERE state='RUNNING'").fetchone()[0]
        )
        progress = json.dumps(
            {
                "completed": 0,
                "total": 1,
                "fraction": 0.0,
                "stage": "process_failed",
                "message": rendered[:1000],
                "updated_at": now,
            }
        )
        connection.execute(
            "UPDATE unit SET state='FAILED', completed_at=?, last_error=?, progress_json=? "
            "WHERE state='RUNNING'",
            (now, rendered[:4000], progress),
        )
        connection.execute(
            "INSERT INTO error_history(at, unit_id, error) VALUES (?,?,?)",
            (now, None, rendered[:4000]),
        )
        connection.execute(
            "UPDATE run SET state='FAILED', completed_at=?, pid=NULL, heartbeat_at=?, "
            "current_unit=NULL, last_error=?, updated_at=?, running_count=0, "
            "failed_count=failed_count+?",
            (now, now, rendered[:4000], now, running),
        )
        connection.commit()
        return _snapshot(run_dir, connection)


def set_formal_starting_pid(run_dir: Path, pid: int) -> dict[str, Any]:
    """Record the detached PID without overwriting a worker that is already RUNNING."""

    with _connect(run_dir) as connection:
        connection.execute(
            "UPDATE run SET pid=?, heartbeat_at=?, updated_at=? WHERE state='STARTING'",
            (int(pid), utc_now(), utc_now()),
        )
        connection.commit()
        return _snapshot(run_dir, connection)


def iter_formal_units(run_dir: Path, *, state: str = "COMPLETED") -> Iterable[dict[str, Any]]:
    connection = _open_connection(run_dir)
    try:
        cursor = connection.execute(
            "SELECT * FROM unit WHERE state=? ORDER BY plan_index", (state,)
        )
        for row in cursor:
            yield _row_to_unit(row)
    finally:
        connection.close()


def compact_formal_ledger(run_dir: Path) -> dict[str, Any]:
    """Repack an idle ledger after bulk planning or completed-run maintenance."""

    status = load_formal_status(run_dir)
    if status["state"] in {"STARTING", "RUNNING"}:
        raise FormalLedgerError("cannot compact a live formal run")
    with _connect(run_dir) as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connection.execute("VACUUM")
        connection.commit()
        payload = _snapshot(run_dir, connection)
    payload["ledger_bytes"] = (run_dir / "ledger.sqlite3").stat().st_size
    return payload


def audit_formal_ledger(run_dir: Path) -> dict[str, Any]:
    """Compare O(1) run counters with authoritative unit rows."""

    with _connect(run_dir) as connection:
        row = _run_row(connection)
        actual = {state.lower(): 0 for state in UNIT_STATES}
        for item in connection.execute(
            "SELECT state, COUNT(*) AS n FROM unit GROUP BY state"
        ).fetchall():
            actual[str(item["state"]).lower()] = int(item["n"])
        actual["total"] = sum(actual.values())
        counters = {
            "pending": int(row["pending_count"]),
            "running": int(row["running_count"]),
            "completed": int(row["completed_count"]),
            "failed": int(row["failed_count"]),
            "total": int(row["total_count"]),
        }
        duplicate_ids = int(
            connection.execute(
                "SELECT COUNT(*) FROM (SELECT unit_id FROM unit GROUP BY unit_id HAVING COUNT(*) != 1)"
            ).fetchone()[0]
        )
        duplicate_indices = int(
            connection.execute(
                "SELECT COUNT(*) FROM (SELECT plan_index FROM unit GROUP BY plan_index HAVING COUNT(*) != 1)"
            ).fetchone()[0]
        )
        integrity = str(connection.execute("PRAGMA integrity_check").fetchone()[0])
    return {
        "status": "PASS"
        if counters == actual
        and not duplicate_ids
        and not duplicate_indices
        and integrity == "ok"
        else "FAIL",
        "counters": counters,
        "actual": actual,
        "duplicate_unit_ids": duplicate_ids,
        "duplicate_plan_indices": duplicate_indices,
        "sqlite_integrity_check": integrity,
    }
