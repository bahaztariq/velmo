from typer.testing import CliRunner

from kerniq_cli.main import app

runner = CliRunner()


def test_version():
    res = runner.invoke(app, ["--version"])
    assert res.exit_code == 0
    assert "kerniq 0.1.0" in res.output


def test_launch_fails_cleanly_without_app_files(tmp_path, monkeypatch):
    monkeypatch.setenv("KERNIQ_HOME", str(tmp_path))
    monkeypatch.setattr("kerniq_cli.docker.docker_available", lambda: (True, "29.0"))
    res = runner.invoke(app, ["launch", "studio", "-p", "8988"])
    assert res.exit_code == 1
    assert "Application files not found" in res.output


def test_uninstall_requires_confirmation(tmp_path, monkeypatch):
    monkeypatch.setenv("KERNIQ_HOME", str(tmp_path))
    (tmp_path / "keep.txt").write_text("data")
    res = runner.invoke(app, ["uninstall", "--purge"], input="n\n")
    assert res.exit_code == 1
    assert (tmp_path / "keep.txt").exists()
