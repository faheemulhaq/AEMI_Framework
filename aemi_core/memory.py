import json
import sqlite3
from pathlib import Path
from typing import List, Dict, Any, Optional

DB_PATH = "data/logs/aemi_memory.db"


# =========================================================
# ROW HELPERS
# =========================================================
def _interaction_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    emotions_raw = row["emotions"]
    try:
        emotions = json.loads(emotions_raw) if emotions_raw else {}
    except json.JSONDecodeError:
        emotions = {}

    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "user_text": row["user_text"],
        "emotions": emotions,
        "valence": row["valence"],
        "arousal": row["arousal"],
        "trend": row["trend"],
        "intent": row["intent"],
        "readiness": row["readiness"],
        "action": row["action"],
        "response": row["response"],
        "timestamp": row["timestamp"],
    }


def _ltm_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "memory_type": row["memory_type"],
        "memory_key": row["memory_key"],
        "memory_value": row["memory_value"],
        "confidence": row["confidence"],
        "source": row["source"],
        "timestamp": row["timestamp"],
    }


# =========================================================
# INIT DATABASE
# =========================================================
def init_db(db_path: str = DB_PATH) -> sqlite3.Connection:
    Path("data/logs").mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # -------------------------------
    # INTERACTIONS TABLE
    # -------------------------------
    cur.execute("""
    CREATE TABLE IF NOT EXISTS interactions(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL DEFAULT 'default_user',
        user_text TEXT NOT NULL,
        emotions TEXT,
        valence REAL,
        arousal REAL,
        trend REAL,
        intent TEXT,
        readiness REAL,
        action TEXT,
        response TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # -------------------------------
    # LONG TERM MEMORY
    # -------------------------------
    cur.execute("""
    CREATE TABLE IF NOT EXISTS long_term_memory(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL,
        memory_type TEXT NOT NULL,
        memory_key TEXT NOT NULL,
        memory_value TEXT NOT NULL,
        confidence REAL DEFAULT 0.8,
        source TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # -------------------------------
    # BEHAVIOR MEMORY
    # -------------------------------
    cur.execute("""
    CREATE TABLE IF NOT EXISTS behavior_memory (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT,
        valence REAL,
        arousal REAL,
        intent TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # -------------------------------
    # MIGRATION SAFETY
    # -------------------------------
    cur.execute("PRAGMA table_info(interactions)")
    interaction_cols = [row["name"] for row in cur.fetchall()]
    if "user_id" not in interaction_cols:
        cur.execute("ALTER TABLE interactions ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default_user'")

    # -------------------------------
    # INDEXES
    # -------------------------------
    cur.execute("CREATE INDEX IF NOT EXISTS idx_interactions_user_id ON interactions(user_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_interactions_timestamp ON interactions(timestamp)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_ltm_user_id ON long_term_memory(user_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_ltm_key ON long_term_memory(memory_key)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_behavior_user_id ON behavior_memory(user_id)")

    conn.commit()
    return conn


# =========================================================
# LOG INTERACTION
# =========================================================
def log_interaction(conn: sqlite3.Connection, data: Dict[str, Any]) -> None:
    cur = conn.cursor()

    cur.execute("""
    INSERT INTO interactions(
        user_id,
        user_text,
        emotions,
        valence,
        arousal,
        trend,
        intent,
        readiness,
        action,
        response
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data["user_id"],
        data["text"],
        json.dumps(data.get("emotions", {})),
        data.get("valence"),
        data.get("arousal"),
        data.get("trend"),
        data.get("intent"),
        data.get("readiness"),
        data.get("action"),
        data.get("response")
    ))

    conn.commit()


# =========================================================
# LONG TERM MEMORY STORE
# =========================================================
def store_long_term_memory(
    conn: sqlite3.Connection,
    user_id: str,
    memory_type: str,
    memory_key: str,
    memory_value: str,
    confidence: float = 0.8,
    source: Optional[str] = None
) -> None:
    cur = conn.cursor()

    cur.execute("""
    INSERT INTO long_term_memory(
        user_id,
        memory_type,
        memory_key,
        memory_value,
        confidence,
        source
    )
    VALUES (?, ?, ?, ?, ?, ?)
    """, (
        user_id,
        memory_type,
        memory_key,
        memory_value,
        confidence,
        source
    ))

    conn.commit()


# =========================================================
# SAVE USER PROFILE
# =========================================================
def save_user_profile(
    conn: sqlite3.Connection,
    user_id: str,
    profile: Dict[str, Any]
) -> None:
    for key, value in profile.items():
        store_long_term_memory(
            conn,
            user_id=user_id,
            memory_type="user_profile",
            memory_key=key,
            memory_value=str(value),
            confidence=0.95,
            source="onboarding"
        )


# =========================================================
# LOAD USER PROFILE
# =========================================================
def load_user_profile(
    conn: sqlite3.Connection,
    user_id: str
) -> Dict[str, str]:
    cur = conn.cursor()

    cur.execute("""
    SELECT memory_key, memory_value
    FROM long_term_memory
    WHERE user_id = ? AND memory_type = 'user_profile'
    ORDER BY timestamp DESC, id DESC
    """, (user_id,))

    rows = cur.fetchall()

    profile: Dict[str, str] = {}
    for row in rows:
        # keep latest value per key
        if row["memory_key"] not in profile:
            profile[row["memory_key"]] = row["memory_value"]

    return profile


# =========================================================
# SAVE BEHAVIOR MEMORY
# =========================================================
def save_behavior_memory(
    conn: sqlite3.Connection,
    user_id: str,
    valence: float,
    arousal: float,
    intent: str
) -> None:
    cur = conn.cursor()

    cur.execute("""
    INSERT INTO behavior_memory (user_id, valence, arousal, intent)
    VALUES (?, ?, ?, ?)
    """, (user_id, valence, arousal, intent))

    conn.commit()


# =========================================================
# GET USER PSYCHOLOGY
# =========================================================
def get_user_psychology(
    conn: sqlite3.Connection,
    user_id: str,
    limit: int = 50
) -> Dict[str, Any]:
    cur = conn.cursor()

    cur.execute("""
    SELECT valence, arousal, intent
    FROM behavior_memory
    WHERE user_id = ?
    ORDER BY timestamp DESC, id DESC
    LIMIT ?
    """, (user_id, limit))

    rows = cur.fetchall()

    if not rows:
        return {}

    valences = [r["valence"] for r in rows if r["valence"] is not None]
    arousals = [r["arousal"] for r in rows if r["arousal"] is not None]
    intents = [r["intent"] for r in rows if r["intent"]]

    avg_valence = sum(valences) / len(valences) if valences else 0.0
    avg_arousal = sum(arousals) / len(arousals) if arousals else 0.0
    dominant_intent = max(set(intents), key=intents.count) if intents else "general_support"

    return {
        "avg_valence": avg_valence,
        "avg_arousal": avg_arousal,
        "dominant_intent": dominant_intent,
        "interaction_count": len(rows)
    }


# =========================================================
# GET RECENT INTERACTIONS
# =========================================================
def get_recent_interactions(
    conn: sqlite3.Connection,
    user_id: str,
    limit: int = 5
) -> List[Dict[str, Any]]:
    cur = conn.cursor()

    cur.execute("""
    SELECT *
    FROM interactions
    WHERE user_id = ?
    ORDER BY id DESC
    LIMIT ?
    """, (user_id, limit))

    rows = cur.fetchall()
    return [_interaction_row_to_dict(row) for row in rows]


# =========================================================
# SEARCH INTERACTIONS
# =========================================================
def search_interactions(
    conn: sqlite3.Connection,
    user_id: str,
    keyword: str,
    limit: int = 5
) -> List[Dict[str, Any]]:
    cur = conn.cursor()

    cur.execute("""
    SELECT *
    FROM interactions
    WHERE user_id = ?
    AND (
        user_text LIKE ?
        OR response LIKE ?
        OR intent LIKE ?
        OR action LIKE ?
    )
    ORDER BY id DESC
    LIMIT ?
    """, (
        user_id,
        f"%{keyword}%",
        f"%{keyword}%",
        f"%{keyword}%",
        f"%{keyword}%",
        limit
    ))

    rows = cur.fetchall()
    return [_interaction_row_to_dict(row) for row in rows]


# =========================================================
# GET LAST INTERACTION
# =========================================================
def get_last_interaction(
    conn: sqlite3.Connection,
    user_id: str
) -> Optional[Dict[str, Any]]:
    results = get_recent_interactions(conn, user_id=user_id, limit=1)
    return results[0] if results else None


# =========================================================
# GET LONG TERM MEMORY
# =========================================================
def get_long_term_memory(
    conn: sqlite3.Connection,
    user_id: str,
    memory_key: Optional[str] = None,
    memory_type: Optional[str] = None,
    limit: int = 5
) -> List[Dict[str, Any]]:
    cur = conn.cursor()

    query = """
        SELECT *
        FROM long_term_memory
        WHERE user_id = ?
    """
    params: List[Any] = [user_id]

    if memory_key:
        query += " AND memory_key LIKE ?"
        params.append(f"%{memory_key}%")

    if memory_type:
        query += " AND memory_type = ?"
        params.append(memory_type)

    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    cur.execute(query, tuple(params))
    rows = cur.fetchall()
    return [dict(row) for row in rows]