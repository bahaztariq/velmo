import stat

import pytest

from velmo_cli import config


def test_init_generates_secrets_and_defaults(tmp_path):
    values, changed = config.init(tmp_path / "velmo.env", tmp_path)
    assert changed
    assert values["VELMO_PORT"] == "8988"
    assert values["VELMO_BIND"] == "127.0.0.1"
    assert len(values["VELMO_DB_PASSWORD"]) >= 16
    config.validate(values)


def test_init_never_overwrites_existing_values(tmp_path):
    path = tmp_path / "velmo.env"
    path.write_text("VELMO_PORT=9000\nVELMO_DB_PASSWORD=keep-this-password-123\n")
    values, _ = config.init(path, tmp_path)
    assert values["VELMO_PORT"] == "9000"
    assert values["VELMO_DB_PASSWORD"] == "keep-this-password-123"


def test_save_round_trips_with_private_permissions(tmp_path):
    path = tmp_path / "config" / "velmo.env"
    config.save(path, {"A": "1", "B": "two"})
    assert config.load(path) == {"A": "1", "B": "two"}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("port", ["0", "70000", "abc"])
def test_validate_rejects_bad_ports(port):
    with pytest.raises(config.ConfigError):
        config.validate({"VELMO_PORT": port, "VELMO_DB_PASSWORD": "x" * 20,
                         "VELMO_SECRET_KEY": "y" * 20})
