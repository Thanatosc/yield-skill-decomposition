from pathlib import Path

import pytest


def pytest_sessionstart(session: pytest.Session) -> None:
    root = Path(session.config.rootpath)
    (root / ".tmp").mkdir(exist_ok=True)
