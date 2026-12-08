import json
import os
import sqlite3
from typing import Any, Dict, List, Optional

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gamesense.db")

GAMES_META = [
    {
        "id": "wuwa",
        "name": "Wuthering Waves",
        "short_name": "WuWa",
        "accent_color": "#00F0FF",
        "weapon_label": "Weapon",
        "gear_label": "Echo Sets",
        "element_label": "Attribute",
        "description": "Resonator database, Tower of Adversity tier list, Echo builds, and rotation guides.",
    },
    {
        "id": "zzz",
        "name": "Zenless Zone Zero",
        "short_name": "ZZZ",
        "accent_color": "#FFE600",
        "weapon_label": "W-Engine",
        "gear_label": "Drive Discs",
        "element_label": "Attribute",
        "description": "Agent database, Shiyu Defense & Deadly Assault tier list, W-Engine & Drive Disc builds.",
    },
    {
        "id": "hsr",
        "name": "Honkai: Star Rail",
        "short_name": "HSR",
        "accent_color": "#A855F7",
        "weapon_label": "Light Cone",
        "gear_label": "Relics & Ornaments",
        "element_label": "Element",
        "description": "Trailblazer character wiki, Memory of Chaos / Pure Fiction / Apocalyptic Shadow builds.",
    },
    {
        "id": "gi",
        "name": "Genshin Impact",
        "short_name": "Genshin",
        "accent_color": "#38BDF8",
        "weapon_label": "Weapon",
        "gear_label": "Artifacts",
        "element_label": "Element",
        "description": "Complete Teyvat roster, Spiral Abyss & Imaginarium Theater builds, and team synergies.",
    },
]


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS games (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                short_name TEXT NOT NULL,
                accent_color TEXT NOT NULL,
                weapon_label TEXT NOT NULL,
                gear_label TEXT NOT NULL,
                element_label TEXT NOT NULL,
                description TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS characters (
                id TEXT PRIMARY KEY,
                game_id TEXT NOT NULL,
                name TEXT NOT NULL,
                tier TEXT DEFAULT 'T1',
                rarity INTEGER DEFAULT 5,
                element TEXT DEFAULT '',
                weapon_type TEXT DEFAULT '',
                role TEXT DEFAULT '',
                avatar_url TEXT DEFAULT '',
                stats_json TEXT DEFAULT '{}',
                skills_json TEXT DEFAULT '[]',
                build_json TEXT DEFAULT '{}',
                teams_json TEXT DEFAULT '[]',
                FOREIGN KEY (game_id) REFERENCES games(id)
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_characters_game_id ON characters(game_id)"
        )
        for g in GAMES_META:
            cur.execute(
                """
                INSERT INTO games (id, name, short_name, accent_color, weapon_label, gear_label, element_label, description)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    short_name=excluded.short_name,
                    accent_color=excluded.accent_color,
                    weapon_label=excluded.weapon_label,
                    gear_label=excluded.gear_label,
                    element_label=excluded.element_label,
                    description=excluded.description
                """,
                (
                    g["id"],
                    g["name"],
                    g["short_name"],
                    g["accent_color"],
                    g["weapon_label"],
                    g["gear_label"],
                    g["element_label"],
                    g["description"],
                ),
            )
        conn.commit()
    finally:
        conn.close()


def _safe_json(val: Optional[str], default: Any) -> Any:
    if not val:
        return default
    try:
        return json.loads(val)
    except Exception:
        return default


def row_to_char_dict(row: sqlite3.Row, include_details: bool = True) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "id": row["id"],
        "game_id": row["game_id"],
        "name": row["name"],
        "tier": row["tier"] or "T1",
        "rarity": row["rarity"] or 5,
        "element": row["element"] or "",
        "weapon_type": row["weapon_type"] or "",
        "role": row["role"] or "",
        "avatar_url": row["avatar_url"] or "",
    }
    if include_details:
        data["stats"] = _safe_json(row["stats_json"], {})
        data["skills"] = _safe_json(row["skills_json"], [])
        data["build"] = _safe_json(row["build_json"], {})
        data["teams"] = _safe_json(row["teams_json"], [])
    return data


def get_games(conn: Optional[sqlite3.Connection] = None) -> List[Dict[str, Any]]:
    close_conn = conn is None
    if conn is None:
        conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT g.*, COUNT(c.id) AS character_count
            FROM games g
            LEFT JOIN characters c ON g.id = c.game_id
            GROUP BY g.id
            ORDER BY CASE g.id
                WHEN 'wuwa' THEN 1
                WHEN 'zzz' THEN 2
                WHEN 'hsr' THEN 3
                WHEN 'gi' THEN 4
                ELSE 5
            END
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        if close_conn:
            conn.close()


def get_characters(
    game_id: Optional[str] = None,
    include_details: bool = False,
    conn: Optional[sqlite3.Connection] = None,
) -> List[Dict[str, Any]]:
    close_conn = conn is None
    if conn is None:
        conn = get_connection()
    try:
        if game_id:
            rows = conn.execute(
                """
                SELECT * FROM characters
                WHERE game_id = ?
                ORDER BY
                    CASE tier
                        WHEN 'T0' THEN 1
                        WHEN 'T0.5' THEN 2
                        WHEN 'T1' THEN 3
                        WHEN 'T1.5' THEN 4
                        WHEN 'T2' THEN 5
                        WHEN 'T3' THEN 6
                        ELSE 7
                    END,
                    rarity DESC,
                    name ASC
                """,
                (game_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM characters ORDER BY game_id, rarity DESC, name ASC"
            ).fetchall()
        return [row_to_char_dict(r, include_details=include_details) for r in rows]
    finally:
        if close_conn:
            conn.close()


def get_character(
    char_id: str, conn: Optional[sqlite3.Connection] = None
) -> Optional[Dict[str, Any]]:
    close_conn = conn is None
    if conn is None:
        conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM characters WHERE id = ?", (char_id,)
        ).fetchone()
        if not row:
            return None
        return row_to_char_dict(row, include_details=True)
    finally:
        if close_conn:
            conn.close()


def upsert_character(char_data: Dict[str, Any], conn: Optional[sqlite3.Connection] = None) -> None:
    close_conn = conn is None
    if conn is None:
        conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO characters (
                id, game_id, name, tier, rarity, element, weapon_type, role,
                avatar_url, stats_json, skills_json, build_json, teams_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                game_id=excluded.game_id,
                name=excluded.name,
                tier=excluded.tier,
                rarity=excluded.rarity,
                element=excluded.element,
                weapon_type=excluded.weapon_type,
                role=excluded.role,
                avatar_url=CASE WHEN excluded.avatar_url != '' THEN excluded.avatar_url ELSE characters.avatar_url END,
                stats_json=excluded.stats_json,
                skills_json=excluded.skills_json,
                build_json=excluded.build_json,
                teams_json=excluded.teams_json
            """,
            (
                char_data["id"],
                char_data["game_id"],
                char_data["name"],
                char_data.get("tier", "T1"),
                int(char_data.get("rarity", 5)),
                char_data.get("element", ""),
                char_data.get("weapon_type", ""),
                char_data.get("role", ""),
                char_data.get("avatar_url", ""),
                json.dumps(char_data.get("stats", {}), ensure_ascii=False),
                json.dumps(char_data.get("skills", []), ensure_ascii=False),
                json.dumps(char_data.get("build", {}), ensure_ascii=False),
                json.dumps(char_data.get("teams", []), ensure_ascii=False),
            ),
        )
        if close_conn:
            conn.commit()
    finally:
        if close_conn:
            conn.close()
