"""
SQLite data layer for the FaceAttend attendance system.

Tables:
- students:   one row per registered person
- attendance: one row per check-in per day (enforced by a unique index on
              (label_id, date) so duplicates cannot happen even under concurrency)
"""

import sqlite3
from datetime import datetime, date
from config import DB_PATH


def get_connection(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path=DB_PATH):
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS students (
            label_id      INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_no       TEXT UNIQUE NOT NULL,
            name          TEXT NOT NULL,
            registered_on TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            label_id    INTEGER NOT NULL,
            date        TEXT NOT NULL,
            time        TEXT NOT NULL,
            confidence  REAL,
            engine      TEXT NOT NULL DEFAULT 'sface',
            FOREIGN KEY (label_id) REFERENCES students(label_id) ON DELETE CASCADE
        )
    """)

    # Migrate existing databases created before `engine` column existed
    cur.execute("PRAGMA table_info(attendance)")
    columns = {row[1] for row in cur.fetchall()}
    if "engine" not in columns:
        cur.execute("ALTER TABLE attendance ADD COLUMN engine TEXT NOT NULL DEFAULT 'lbph'")

    # Enforce one check-in per student per calendar date at the schema level
    cur.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_attendance_unique_day
        ON attendance(label_id, date)
    """)

    conn.commit()
    conn.close()


def add_student(roll_no, name, db_path=DB_PATH):
    """Insert a new student and return their integer label_id."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO students (roll_no, name, registered_on) VALUES (?, ?, ?)",
        (roll_no.strip(), name.strip(), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    label_id = cur.lastrowid
    conn.close()
    return label_id


def update_student(label_id, roll_no, name, db_path=DB_PATH):
    """Update a student's roll number and name."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "UPDATE students SET roll_no = ?, name = ? WHERE label_id = ?",
        (roll_no.strip(), name.strip(), label_id),
    )
    updated = cur.rowcount > 0
    conn.commit()
    conn.close()
    return updated


def delete_student(label_id, db_path=DB_PATH):
    """Delete a student and their attendance records."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute("DELETE FROM attendance WHERE label_id = ?", (label_id,))
    cur.execute("DELETE FROM students WHERE label_id = ?", (label_id,))
    deleted = cur.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def get_all_students(db_path=DB_PATH):
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute("SELECT label_id, roll_no, name, registered_on FROM students ORDER BY name")
    rows = cur.fetchall()
    conn.close()
    return rows


def get_student_by_label(label_id, db_path=DB_PATH):
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute("SELECT label_id, roll_no, name FROM students WHERE label_id = ?", (label_id,))
    row = cur.fetchone()
    conn.close()
    return row


def get_student_by_roll(roll_no, db_path=DB_PATH):
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute("SELECT label_id, roll_no, name FROM students WHERE roll_no = ?", (roll_no.strip(),))
    row = cur.fetchone()
    conn.close()
    return row


def already_marked_today(label_id, db_path=DB_PATH):
    today = date.today().strftime("%Y-%m-%d")
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT 1 FROM attendance WHERE label_id = ? AND date = ? LIMIT 1",
        (label_id, today),
    )
    row = cur.fetchone()
    conn.close()
    return row is not None


def mark_attendance(label_id, confidence, engine="sface", db_path=DB_PATH):
    """Insert an attendance record once per student per day. Returns True if newly marked."""
    now = datetime.now()
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT OR IGNORE INTO attendance (label_id, date, time, confidence, engine)
        VALUES (?, ?, ?, ?, ?)
        """,
        (label_id, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), float(confidence), engine),
    )
    inserted = cur.rowcount > 0
    conn.commit()
    conn.close()
    return inserted


def get_attendance_for_date(target_date, db_path=DB_PATH):
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT s.label_id, s.roll_no, s.name, a.date, a.time, a.confidence, a.engine
        FROM attendance a JOIN students s ON a.label_id = s.label_id
        WHERE a.date = ?
        ORDER BY a.time
        """,
        (target_date,),
    )
    rows = cur.fetchall()
    conn.close()
    return rows


def get_all_attendance(db_path=DB_PATH):
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT s.label_id, s.roll_no, s.name, a.date, a.time, a.confidence, a.engine
        FROM attendance a JOIN students s ON a.label_id = s.label_id
        ORDER BY a.date DESC, a.time DESC
        """
    )
    rows = cur.fetchall()
    conn.close()
    return rows


def get_daily_attendance_counts(limit_days=14, db_path=DB_PATH):
    """Return chronological (date, count) pairs for recent attendance sessions."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT date, COUNT(*) as present_count
        FROM attendance
        GROUP BY date
        ORDER BY date DESC
        LIMIT ?
        """,
        (limit_days,),
    )
    rows = cur.fetchall()
    conn.close()
    return list(reversed(rows))


def get_attendance_for_student(label_id, db_path=DB_PATH):
    """Return (date, time, confidence, engine) history for one student, newest first."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT date, time, confidence, engine
        FROM attendance
        WHERE label_id = ?
        ORDER BY date DESC, time DESC
        """,
        (label_id,),
    )
    rows = cur.fetchall()
    conn.close()
    return rows
