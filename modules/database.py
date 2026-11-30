"""
AgriGenius - Prediction History Database Module (SQLite)
=======================================================
Stores diagnosis logs, confidence scores, leaf validation status,
and timestamps for auditability and agricultural tracking.
"""

import sqlite3
import os
from datetime import datetime
from typing import List, Dict, Any, Optional

DB_PATH = "data/prediction_history.db"


def init_db(db_path: str = DB_PATH):
    """Initializes the SQLite database with proper schema."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            image_name TEXT,
            crop TEXT NOT NULL,
            disease TEXT NOT NULL,
            confidence REAL NOT NULL,
            is_leaf INTEGER NOT NULL,
            status TEXT NOT NULL,
            warning_flag TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_prediction(image_name: str, crop: str, disease: str, confidence: float,
                    is_leaf: bool, status: str, warning_flag: str = "",
                    db_path: str = DB_PATH) -> int:
    """Inserts a new diagnosis record into SQLite."""
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("""
        INSERT INTO predictions (timestamp, image_name, crop, disease, confidence, is_leaf, status, warning_flag)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (now_str, image_name, crop, disease, confidence, 1 if is_leaf else 0, status, warning_flag))
    record_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return record_id


def get_prediction_history(limit: int = 50, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Retrieves recent prediction history ordered newest first."""
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, timestamp, image_name, crop, disease, confidence, is_leaf, status, warning_flag
        FROM predictions
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def clear_prediction_history(db_path: str = DB_PATH):
    """Clears all records from prediction history table."""
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM predictions")
    cursor.execute("DELETE FROM sqlite_sequence WHERE name='predictions'")
    conn.commit()
    conn.close()
