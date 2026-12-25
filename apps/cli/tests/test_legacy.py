"""Updating an install made when Velmo was called Kerniq."""

import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from velmo_cli import config, docker, paths
from velmo_cli.main import app

OLD_ENV = ("KERNIQ_BIND=0.0.0.0\nKERNIQ_DB_PASSWORD=the-old-database-password\nKERNIQ_HOME={home}\nKERNIQ_PORT=9001\n"
           "KERNIQ_SECRET_KEY=the-old-secret-key-0123456789\nKERNIQ_VERSION=main\nCUSTOM=1\n")


@pytest.fixture
def user_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for k in ("VELMO_HOME", "KERNIQ_HOME", "VELMO_APP_DIR", "KERNIQ_APP_DIR"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


def old_install(home: Path) -> Path:
    (home / "config").mkdir(parents=True)
    (home / "config" / "kerniq.env").write_text(OLD_ENV.format(home=home))
    return home


def test_new_installs_use_dot_velmo(user_home):
    assert paths.velmo_home() == user_home / ".velmo"


def test_an_existing_install_keeps_its_folder(user_home):
    old_install(user_home / ".kerniq")
    assert paths.velmo_home() == user_home / ".kerniq"


def test_a_velmo_install_wins_over_a_leftover_kerniq_folder(user_home):
    old_install(user_home / ".kerniq")
    (user_home / ".velmo" / "config").mkdir(parents=True)
    (user_home / ".velmo" / "config" / "velmo.env").write_text("VELMO_PORT=1\n")
    assert paths.velmo_home() == user_home / ".velmo"


def test_custom_home_from_the_old_variable(user_home, monkeypatch):
    monkeypatch.setenv("KERNIQ_HOME", "/srv/ml")
    assert paths.velmo_home() == Path("/srv/ml")
    monkeypatch.setenv("VELMO_HOME", "/srv/velmo")
    assert paths.velmo_home() == Path("/srv/velmo")


def test_migrate_keeps_every_setting_and_the_old_file(tmp_path):
    home = old_install(tmp_path)
    path = home / "config" / "velmo.env"
    assert config.migrate(path) is True
    values = config.load(path)
    assert values == {"VELMO_BIND": "0.0.0.0", "VELMO_DB_PASSWORD": "the-old-database-password", "VELMO_HOME": str(home), "VELMO_PORT": "9001",
                      "VELMO_SECRET_KEY": "the-old-secret-key-0123456789", "VELMO_VERSION": "main", "CUSTOM": "1"}
    assert path.stat().st_mode & 0o777 == 0o600
    assert (home / "config" / "kerniq.env").read_text() == OLD_ENV.format(home=home)  # for going back
    assert config.migrate(path) is False


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    """A docker that logs its calls. `old` lists containers of the kerniq project until they are taken down."""
    bin_, log, old = tmp_path / "bin", tmp_path / "calls", tmp_path / "old"
    bin_.mkdir()
    exe = bin_ / "docker"
    exe.write_text(f"""#!/bin/sh
echo "$@" >> {log}
case "$*" in
  *"--filter label=com.docker.compose.project=kerniq"*) cat {old} 2>/dev/null ;;
  "compose -p kerniq down"*) [ -e {tmp_path}/stuck ] && {{ echo "cannot stop" >&2; exit 1; }}; rm -f {old} ;;
esac
exit 0
""")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    return log, old


def compose(tmp_path):
    return docker.Compose(tmp_path / "docker-compose.yml", tmp_path / "velmo.env")


def test_starting_anything_first_takes_down_the_kerniq_containers(tmp_path, fake_docker):
    log, old = fake_docker
    old.write_text("abc123\n")
    compose(tmp_path).up_only("postgres")
    calls = log.read_text().splitlines()
    down = next(i for i, c in enumerate(calls) if c.startswith("compose -p kerniq down"))
    up = next(i for i, c in enumerate(calls) if " up -d " in c)
    assert down < up  # two PostgreSQL servers on one data folder would corrupt it
    assert "--volumes" not in calls[down]


def test_nothing_starts_if_the_kerniq_containers_cannot_be_stopped(tmp_path, fake_docker):
    log, old = fake_docker
    old.write_text("abc123\n")
    (tmp_path / "stuck").touch()
    with pytest.raises(docker.DockerError, match="cannot stop"):
        compose(tmp_path).up_only("postgres")
    assert " up -d " not in log.read_text()


def test_no_teardown_without_old_containers(tmp_path, fake_docker):
    log, _ = fake_docker
    compose(tmp_path).up_only("postgres")
    assert "kerniq down" not in log.read_text()


def test_uninstall_also_removes_the_kerniq_containers(user_home, fake_docker):
    log, old = fake_docker
    home = old_install(user_home / ".kerniq")
    (home / "app").mkdir()
    (home / "app" / "docker-compose.yml").write_text("services: {}\n")
    old.write_text("abc123\n")
    assert CliRunner().invoke(app, ["uninstall", "--yes"]).exit_code == 0
    assert "compose -p kerniq down" in log.read_text()
    assert (home / "config" / "kerniq.env").exists()
