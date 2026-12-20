import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def demo_bundle(tmp_path_factory):
    """Synthetic bundle built from scratch, so tests never depend on real data."""
    from tools.make_demo_artifacts import main as make

    work = tmp_path_factory.mktemp("demo")
    out = work / "artifacts"
    make(["--work", str(work), "--out", str(out)])
    return {"dir": out, "sample_csv": work / "sample_flows.csv"}


@pytest.fixture(scope="session")
def client(demo_bundle):
    os.environ["FLNIDS_ARTIFACTS"] = str(demo_bundle["dir"])
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c
