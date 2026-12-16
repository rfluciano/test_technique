import json
import sqlite3
from contextlib import closing
from pathlib import Path

BUSINESS_DB_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "business.sqlite"
)

DEMO_CLIENTS = (
    ("Entreprise Exemple Alpha", "Conseil", "Antananarivo", "actif"),
    ("Entreprise Exemple Bêta", "Commerce", "Toamasina", "actif"),
    ("Entreprise Exemple Gamma", "Transport", "Mahajanga", "inactif"),
    ("Entreprise Exemple Delta", "Agriculture", "Fianarantsoa", "actif"),
)

MAX_RESULTS = 50


def initialize_database(database_path: Path = BUSINESS_DB_PATH) -> None:
    """Crée la base de démonstration et y ajoute des clients fictifs."""

    database_path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS clients (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                sector TEXT NOT NULL,
                city TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('actif', 'inactif'))
            )
            """
        )
        connection.executemany(
            """
            INSERT OR IGNORE INTO clients (name, sector, city, status)
            VALUES (?, ?, ?, ?)
            """,
            DEMO_CLIENTS,
        )
        connection.commit()


def _validate_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("La limite doit être un nombre entier.")

    if not 1 <= limit <= MAX_RESULTS:
        raise ValueError(
            f"La limite doit être comprise entre 1 et {MAX_RESULTS}."
        )


def _validate_query(query: str) -> str:
    if not isinstance(query, str):
        raise TypeError("Le terme de recherche doit être du texte.")

    normalized_query = query.strip()

    if not normalized_query:
        raise ValueError("Le terme de recherche ne peut pas être vide.")

    if len(normalized_query) > 100:
        raise ValueError("Le terme de recherche ne peut pas dépasser 100 caractères.")

    return normalized_query


def _serialize_rows(rows: list[sqlite3.Row]) -> str:
    return json.dumps(
        [dict(row) for row in rows],
        ensure_ascii=False,
        indent=2,
    )


def list_clients(
    limit: int = 10,
    *,
    database_path: Path = BUSINESS_DB_PATH,
) -> str:
    """Renvoie une liste limitée de clients enregistrés."""

    _validate_limit(limit)

    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        rows = connection.execute(
            """
            SELECT id, name, sector, city, status
            FROM clients
            ORDER BY id
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return _serialize_rows(rows)


def search_clients(
    query: str,
    limit: int = 10,
    *,
    database_path: Path = BUSINESS_DB_PATH,
) -> str:
    """Recherche les clients par nom, secteur ou ville."""

    normalized_query = _validate_query(query)
    _validate_limit(limit)

    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        rows = connection.execute(
            """
            SELECT id, name, sector, city, status
            FROM clients
            WHERE instr(lower(name), lower(?)) > 0
                OR instr(lower(sector), lower(?)) > 0
                OR instr(lower(city), lower(?)) > 0
            ORDER BY id
            LIMIT ?
            """,
            (
                normalized_query,
                normalized_query,
                normalized_query,
                limit,
            ),
        ).fetchall()

    return _serialize_rows(rows)
