"""Persistent inspection metadata using SQLite; raw uploaded images are not saved."""
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone
import sqlite3
import csv
import io

FIELDS = ("id", "timestamp", "filename", "decision", "score", "threshold", "latency_ms")

@contextmanager
def connect(path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    db = sqlite3.connect(path)

    try:
        with db:
            yield db
    finally:
        db.close()

def initialize(path: str | Path):
    with connect(path) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL, filename TEXT NOT NULL,
            decision TEXT NOT NULL CHECK(decision IN ('NORMAL','ANOMALY')),
            score REAL NOT NULL, threshold REAL NOT NULL, latency_ms REAL NOT NULL
        )""")

def record(path, filename, result):
    initialize(path)
    with connect(path) as db:
        db.execute("""INSERT INTO inspections
            (timestamp, filename, decision, score, threshold, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             filename, result["decision"], float(result["score"]),
             float(result["threshold"]), float(result["latency_ms"])))
        return db.execute("SELECT last_insert_rowid()").fetchone()[0]

def history(path, limit=1000):
    initialize(path)
    with connect(path) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM inspections ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

def export_csv(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=FIELDS)
    writer.writeheader()
    for row in rows:
        safe = dict(row)
        name = str(safe["filename"])
        if name.lstrip().startswith(("=", "+", "-", "@")) or name.startswith(("\t", "\r", "\n")):
            safe["filename"] = "'" + name
        writer.writerow(safe)
    return output.getvalue()
