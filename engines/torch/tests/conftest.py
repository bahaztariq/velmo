import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_tmp = Path(os.environ.setdefault("KERNIQ_TEST_TMP", "/tmp/kerniq-torch-tests"))
_tmp.mkdir(parents=True, exist_ok=True)
os.environ["KERNIQ_DATABASE_URL"] = os.environ.get("KERNIQ_TEST_DATABASE_URL", f"sqlite+aiosqlite:///{_tmp}/test.db")
os.environ["KERNIQ_DATA_DIR"] = str(_tmp / "home")
os.environ["KERNIQ_REDIS_URL"] = "redis://127.0.0.1:1/0"  # nothing listens: events are skipped
os.environ.setdefault("KERNIQ_SECRET_KEY", "test")


@pytest.fixture(scope="session")
def db():
    from kerniq_api.models import Base
    from kerniq_api.runtime import _maker

    engine = _maker().kw["bind"]
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    return engine


@pytest.fixture(scope="session")
def project(db):
    from kerniq_api.models import Project, ProjectCategory, User, Workspace
    from kerniq_api.runtime import session

    with session() as s:
        u = User(email="t@example.com", name="T", password_hash="x")
        s.add(u)
        s.flush()
        w = Workspace(name="W", created_by=u.id)
        s.add(w)
        s.flush()
        p = Project(workspace_id=w.id, name="P", category=ProjectCategory.classic_ml, created_by=u.id)
        s.add(p)
        s.commit()
        return {"user": u.id, "project": p.id}


def make_dataset(project, df, name="data"):
    from kerniq_api.models import Dataset, DatasetFormat, DatasetVersion
    from kerniq_api.runtime import session

    if isinstance(df, Path):  # an image zip
        path, fmt = df, DatasetFormat.images
    else:
        path, fmt = _tmp / f"{name}-{uuid.uuid4().hex[:6]}.csv", DatasetFormat.csv
        df.to_csv(path, index=False)
    with session() as s:
        d = Dataset(project_id=project["project"], name=name, format=fmt, created_by=project["user"])
        s.add(d)
        s.flush()
        s.add(DatasetVersion(dataset_id=d.id, version=1, original_filename=path.name, storage_path=str(path),
                             size_bytes=path.stat().st_size, sha256="0" * 64, created_by=project["user"]))
        s.commit()
        return d.id


def make_experiment(project, dataset_id, task, algorithm, framework="pytorch", **config):
    from kerniq_api.models import Experiment, Framework
    from kerniq_api.runtime import session

    with session() as s:
        e = Experiment(project_id=project["project"], name=f"{algorithm} run", framework=Framework(framework), task=task,
                       algorithm=algorithm, dataset_id=dataset_id, dataset_version=1,
                       config={"task": task, "algorithm": algorithm, **config}, created_by=project["user"])
        s.add(e)
        s.commit()
        return str(e.id)


def load_experiment(exp_id):
    from kerniq_api.models import Experiment
    from kerniq_api.runtime import session

    with session() as s:
        return s.get(Experiment, uuid.UUID(exp_id))


@pytest.fixture
def churn():
    rng = np.random.default_rng(0)
    n = 400
    age = rng.integers(18, 80, n).astype(float)
    age[rng.choice(n, 20, replace=False)] = np.nan
    plan = rng.choice(["basic", "pro", "team"], n)
    usage = rng.gamma(2.0, 3.0, n)
    churn = np.where((usage < 4) & (plan == "basic"), "yes", "no")
    flip = rng.choice(n, 20, replace=False)
    churn[flip] = np.where(churn[flip] == "yes", "no", "yes")
    return pd.DataFrame({"age": age, "plan": plan, "usage": usage, "churn": churn})


@pytest.fixture
def houses():
    rng = np.random.default_rng(1)
    n = 300
    size = rng.uniform(40, 250, n)
    rooms = rng.integers(1, 7, n)
    city = rng.choice(["north", "south"], n)
    price = 1500 * size + 8000 * rooms + np.where(city == "north", 30000, 0) + rng.normal(0, 5000, n)
    return pd.DataFrame({"size": size, "rooms": rooms, "city": city, "price": price})


@pytest.fixture(scope="session")
def stripes_zip():
    """Two classes of 16x16 images: horizontal and vertical stripes, with noise."""
    import io
    import zipfile

    from PIL import Image

    rng = np.random.default_rng(0)
    path = _tmp / "stripes.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for cls in ("horizontal", "vertical"):
            for i in range(60):
                a = np.zeros((16, 16), np.float32)
                k = rng.integers(0, 2)
                if cls == "horizontal":
                    a[k::2, :] = 1
                else:
                    a[:, k::2] = 1
                a = np.clip(a + rng.normal(0, 0.25, a.shape), 0, 1)
                buf = io.BytesIO()
                Image.fromarray((a * 255).astype(np.uint8)).convert("RGB").save(buf, "PNG")
                zf.writestr(f"shapes/{cls}/{i}.png", buf.getvalue())
    return path
