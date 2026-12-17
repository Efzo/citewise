"""A small, ordered SQL migration runner.

Each file in ``citewise/db/migrations`` runs once, in name order, inside its own
transaction, and is recorded in ``schema_migrations``. Plain SQL keeps the schema
readable for reviewers and portable to Neon or Supabase without extra tooling.
"""

from importlib import resources

from citewise.db.connection import connect

_LOCK_ID = 7_263_001  # arbitrary, keeps two concurrent runners from racing


def migration_files() -> list[tuple[str, str]]:
    """Return (name, sql) pairs in the order they must run."""
    folder = resources.files("citewise.db") / "migrations"
    files = sorted(
        (entry for entry in folder.iterdir() if entry.name.endswith(".sql")),
        key=lambda entry: entry.name,
    )
    return [(entry.name, entry.read_text(encoding="utf-8")) for entry in files]


def apply_migrations(database_url: str) -> list[str]:
    """Apply pending migrations and return the names of the ones that ran."""
    applied: list[str] = []
    with connect(database_url, register_vector_type=False) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (_LOCK_ID,))
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    name text PRIMARY KEY,
                    applied_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            done = {row["name"] for row in conn.execute("SELECT name FROM schema_migrations")}
            for name, sql in migration_files():
                if name in done:
                    continue
                with conn.transaction():
                    conn.execute(sql)
                    conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (name,))
                applied.append(name)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (_LOCK_ID,))
    return applied
