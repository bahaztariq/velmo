"""Code Studio runs execute here, in the classic engine's environment."""

import os

import pandas as pd

from conftest import load_experiment, make_dataset


def run_script(project, code, datasets=(), **cfg):
    from kerniq_api.models import Experiment, Framework
    from kerniq_api.runtime import run_training, session
    from kerniq_api.scriptrun import execute

    with session() as s:
        e = Experiment(project_id=project["project"], name="script", framework=Framework.python, task="script", algorithm="classic",
                       config={"code": code, "environment": "classic", "datasets": [str(d) for d in datasets], **cfg},
                       created_by=project["user"])
        s.add(e)
        s.commit()
        eid = str(e.id)
    run_training(eid, "t", execute)
    return load_experiment(eid)


def artifacts(exp_id):
    from kerniq_api.models import Artifact
    from kerniq_api.runtime import session

    with session() as s:
        return {a.meta.get("name"): a.path for a in s.query(Artifact).filter(Artifact.experiment_id == exp_id)}


def test_script_reads_data_logs_metrics_and_saves_files(project):
    from kerniq_api.models import ExperimentMetric, RunStatus
    from kerniq_api.runtime import session

    ds = make_dataset(project, pd.DataFrame({"x": range(10), "y": [i * 2 for i in range(10)]}), name="numbers")
    code = """
import kerniq
df = kerniq.load_dataset()
print("rows", len(df))
for i in range(3):
    kerniq.log_metric("loss", 1 / (i + 1), step=i)
df.describe().to_csv(kerniq.output_path("summary.csv"))
"""
    exp = run_script(project, code, [ds])
    assert exp.status == RunStatus.completed, exp.error
    assert exp.metrics["exit_code"] == 0 and exp.results["outputs"] == ["summary.csv"]
    files = artifacts(exp.id)
    assert "rows 10" in open(files["run.log"]).read()
    assert "mean" in open(files["summary.csv"]).read()
    with session() as s:
        assert [m.value for m in s.query(ExperimentMetric).filter(ExperimentMetric.experiment_id == exp.id)] == [1.0, 0.5, 1 / 3]


def test_errors_fail_the_run_with_the_traceback(project):
    from kerniq_api.models import RunStatus

    exp = run_script(project, "print('start')\nraise ValueError('bad input')\n")
    assert exp.status == RunStatus.failed
    assert "exit code 1" in exp.error and "ValueError: bad input" in exp.error


def test_secrets_are_not_passed_to_scripts(project):
    from kerniq_api.models import RunStatus

    os.environ["KERNIQ_SECRET_KEY"] = "do-not-leak"
    exp = run_script(project, "import os, json\nprint(json.dumps(sorted(k for k in os.environ if 'KERNIQ' in k or 'DATABASE' in k)))\n")
    assert exp.status == RunStatus.completed
    log = open(artifacts(exp.id)["run.log"]).read()
    assert "do-not-leak" not in log and "KERNIQ_SECRET_KEY" not in log and "KERNIQ_DATABASE_URL" not in log


def test_time_limit(project):
    from kerniq_api.models import RunStatus

    exp = run_script(project, "import time\nprint('waiting', flush=True)\ntime.sleep(30)\n", timeout_s=2)
    assert exp.status == RunStatus.failed and "time limit" in exp.error


def test_memory_limit(project):
    from kerniq_api.models import RunStatus

    exp = run_script(project, "x = bytearray(3 * 1024 ** 3)\nprint(len(x))\n", memory_gb=1)
    assert exp.status == RunStatus.failed and "memory" in exp.error.lower(), exp.error


def test_extra_packages_install_once_and_are_importable(project, monkeypatch, tmp_path):
    """The installer is faked here (no network in tests); it drops a module into the target folder."""
    import subprocess

    from kerniq_api import scriptrun

    calls = []
    real_run = subprocess.run

    def fake_uv(cmd, **kw):
        if cmd[:3] != ["uv", "pip", "install"]:
            return real_run(cmd, **kw)
        calls.append(cmd)
        assert "--only-binary" in cmd and ":all:" in cmd and "DATABASE" not in " ".join(kw["env"])
        target = cmd[cmd.index("--target") + 1]
        (tmp_path / "x").mkdir(exist_ok=True)
        __import__("pathlib").Path(target, "tinypkg.py").write_text("VALUE = 41\n")
        return subprocess.CompletedProcess(cmd, 0, "Installed 1 package\n", "")

    monkeypatch.setattr(scriptrun.subprocess, "run", fake_uv)
    from kerniq_api.config import get_settings

    __import__("shutil").rmtree(get_settings().data_dir / "data" / "cache" / "pip", ignore_errors=True)
    code = "import tinypkg\nprint('value', tinypkg.VALUE + 1)\n"
    for _ in range(2):
        exp = run_script(project, code, packages=["tinypkg==1.0"])
        assert exp.status.value == "completed", exp.error
    assert len(calls) == 1  # the second run reuses the cached folder


def test_package_names_are_checked():
    import pytest

    from kerniq_api.scriptrun import check_requirement

    assert check_requirement(" scikit-image>=0.24, <0.26 ") == "scikit-image>=0.24, <0.26"
    assert check_requirement("requests[socks]==2.32.3")
    for bad in ("--index-url=http://evil", "git+https://x/y.git", "../local", "pkg; os_name=='nt'", "a b"):
        with pytest.raises(ValueError):
            check_requirement(bad)
