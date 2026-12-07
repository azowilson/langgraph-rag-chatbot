"""Engine/session setup and the database-level guard on unanswered questions."""

from functools import lru_cache

from sqlalchemy import DDL, Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from chatbot.config import get_settings
from chatbot.db.models import Base, UnansweredQuestion

_GUARD_MSG = "unanswered question must reference an unflagged company_question message"

_SQLITE_GUARD = DDL(
    f"""
CREATE TRIGGER IF NOT EXISTS unanswered_only_clean
BEFORE INSERT ON unanswered_questions
BEGIN
    SELECT RAISE(ABORT, '{_GUARD_MSG}')
    WHERE NOT EXISTS (
        SELECT 1 FROM messages m
        WHERE m.id = NEW.message_id AND m.flagged = 0 AND m.category = 'company_question'
    );
END
"""
)

_PG_GUARD_FN = DDL(
    f"""
CREATE OR REPLACE FUNCTION unanswered_only_clean() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM messages m
        WHERE m.id = NEW.message_id AND m.flagged = false AND m.category = 'company_question'
    ) THEN
        RAISE EXCEPTION '{_GUARD_MSG}';
    END IF;
    RETURN NEW;
END
$$ LANGUAGE plpgsql
"""
)
_PG_GUARD_TRIGGER = DDL(
    """
CREATE OR REPLACE TRIGGER unanswered_only_clean
BEFORE INSERT ON unanswered_questions
FOR EACH ROW EXECUTE FUNCTION unanswered_only_clean()
"""
)

_table = UnansweredQuestion.__table__
event.listen(_table, "after_create", _SQLITE_GUARD.execute_if(dialect="sqlite"))
event.listen(_table, "after_create", _PG_GUARD_FN.execute_if(dialect="postgresql"))
event.listen(_table, "after_create", _PG_GUARD_TRIGGER.execute_if(dialect="postgresql"))


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        path = url.split("///", 1)[-1]
        if path and path != ":memory:":
            from pathlib import Path

            Path(path).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(url, connect_args={"check_same_thread": False})

        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _):  # enforce foreign keys in SQLite
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

        return engine
    return create_engine(url, pool_pre_ping=True)


def init_db(engine: Engine) -> None:
    """Create tables (and the guard trigger). Alembic migrations arrive with Phase E."""
    Base.metadata.create_all(engine)


@lru_cache
def get_sessionmaker() -> sessionmaker[Session]:
    engine = make_engine(get_settings().database_url)
    init_db(engine)
    return sessionmaker(engine, expire_on_commit=False)
