import stat

import pytest

from kerniq_cli import config


def test_init_generates_secrets_and_defaults(tmp_path):
    values, changed = config.init(tmp_path / "kerniq.env", tmp_path)
    assert changed
    assert values["KERNIQ_PORT"] == "8988"
    assert values["KERNIQ_BIND"] == "127.0.0.1"
    assert len(values["KERNIQ_DB_PASSWORD"]) >= 16
    config.validate(values)


def test_init_never_overwrites_existing_values(tmp_path):
    path = tmp_path / "kerniq.env"
    path.write_text("KERNIQ_PORT=9000\nKERNIQ_DB_PASSWORD=keep-this-password-123\n")
    values, _ = config.init(path, tmp_path)
    assert values["KERNIQ_PORT"] == "9000"
    assert values["KERNIQ_DB_PASSWORD"] == "keep-this-password-123"


def test_save_round_trips_with_private_permissions(tmp_path):
    path = tmp_path / "config" / "kerniq.env"
    config.save(path, {"A": "1", "B": "two"})
    assert config.load(path) == {"A": "1", "B": "two"}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("port", ["0", "70000", "abc"])
def test_validate_rejects_bad_ports(port):
    with pytest.raises(config.ConfigError):
        config.validate({"KERNIQ_PORT": port, "KERNIQ_DB_PASSWORD": "x" * 20,
                         "KERNIQ_SECRET_KEY": "y" * 20})
