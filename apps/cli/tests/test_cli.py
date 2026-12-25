from typer.testing import CliRunner

from velmo_cli.main import app

runner = CliRunner()


def test_version():
    res = runner.invoke(app, ["--version"])
    assert res.exit_code == 0
    assert "velmo 0.1.0" in res.output


def test_launch_fails_cleanly_without_app_files(tmp_path, monkeypatch):
    monkeypatch.setenv("VELMO_HOME", str(tmp_path))
    monkeypatch.setattr("velmo_cli.docker.docker_available", lambda: (True, "29.0"))
    res = runner.invoke(app, ["launch", "studio", "-p", "8988"])
    assert res.exit_code == 1
    assert "Application files not found" in res.output


def test_uninstall_requires_confirmation(tmp_path, monkeypatch):
    monkeypatch.setenv("VELMO_HOME", str(tmp_path))
    (tmp_path / "keep.txt").write_text("data")
    res = runner.invoke(app, ["uninstall", "--purge"], input="n\n")
    assert res.exit_code == 1
    assert (tmp_path / "keep.txt").exists()


def test_status_shows_gpu_worker_variant(capsys):
    from velmo_cli import main
    from velmo_cli.docker import Service

    names = ["postgres", "redis", "api", "worker-classic", "worker-quick", "worker-torch-gpu", "worker-keras-gpu", "worker-finetune-gpu", "frontend"]
    assert main._print_services([Service(n, "running", "") for n in names]) is True
    out = capsys.readouterr().out
    assert "PyTorch Worker (GPU)" in out and "Keras Worker (GPU)" in out and "Fine-tuning Worker (GPU)" in out
    assert main._print_services([Service(n, "running", "") for n in names if "keras" not in n]) is False


def test_workers_being_built_do_not_count_as_failures(capsys):
    from velmo_cli import main
    from velmo_cli.docker import Service

    core = [Service(n, "running", "") for n in ["postgres", "redis", "api", "worker-classic", "worker-quick", "frontend"]]
    assert main._print_services(core, {"worker-torch", "worker-keras", "worker-finetune"}) is True
    assert "Building in background" in capsys.readouterr().out
    assert main._print_services(core) is False


def test_heavy_workers_follow_the_profile(tmp_path):
    from velmo_cli import main
    from velmo_cli.docker import Compose

    f = tmp_path / "c.yml"
    assert main._heavy(Compose(f, f, env={"COMPOSE_PROFILES": "cpu"})) == ["worker-torch", "worker-keras", "worker-finetune"]
    assert main._heavy(Compose(f, f, env={"COMPOSE_PROFILES": "gpu"}))[0] == "worker-torch-gpu"


def test_start_heavy_builds_only_missing_images(tmp_path, monkeypatch):
    from velmo_cli import main
    from velmo_cli.docker import Compose

    monkeypatch.setenv("VELMO_HOME", str(tmp_path))
    monkeypatch.setattr("velmo_cli.docker.image_exists", lambda tag: tag == "velmo/worker-keras:main")
    calls = {}

    class C(Compose):
        def up_only(self, *s, timeout=120):
            calls["up"] = list(s)

        def build_in_background(self, build, start, log, pid_file):
            calls["build"] = list(build)
            return 1

    c = C(tmp_path / "c.yml", tmp_path / "e", env={"COMPOSE_PROFILES": "cpu"})
    images = {"worker-torch": "velmo/worker-torch:main", "worker-keras": "velmo/worker-keras:main",
              "worker-finetune": "velmo/worker-finetune:main"}
    assert main._start_heavy(c, images) == {"worker-torch", "worker-finetune"}
    assert calls == {"up": ["worker-keras"], "build": ["worker-torch", "worker-finetune"]}
