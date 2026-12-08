import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from database import init_db, make_engine, make_session_factory  # noqa: E402
from memory_engine import MemoryEngine  # noqa: E402
from retrieval_engine import RetrievalEngine  # noqa: E402

TODAY = date(2026, 6, 1)


@pytest.fixture
def session():
    e = make_engine(None)
    init_db(e)
    s = make_session_factory(e)()
    yield s
    s.close()


@pytest.fixture
def eng(session):
    return MemoryEngine(session, today=TODAY)


@pytest.fixture
def ret(session):
    return RetrievalEngine(session, today=TODAY)
