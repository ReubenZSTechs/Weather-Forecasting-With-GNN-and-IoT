"""Connection to the PostgreSQL database."""
from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import get_settings
from backend.app.db.models import Base


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    # pool_pre_ping replaces connections that broke, for example after a database restart
    return create_engine(get_settings().database_url, pool_pre_ping=True)


def create_tables():
    """Create the tables that do not exist yet."""
    Base.metadata.create_all(get_engine())


def open_session() -> Session:
    """A session for code outside the API. Use it as `with open_session() as session:`."""
    return sessionmaker(get_engine(), expire_on_commit=False)()


def get_session() -> Iterator[Session]:
    """A session for one API request."""
    with open_session() as session:
        yield session
