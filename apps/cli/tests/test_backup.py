import tarfile

import pytest

from kerniq_cli import backup


def _home(tmp_path):
    home = tmp_path / "home"
    (home / "data" / "projects" / "p1").mkdir(parents=True)
    (home / "data" / "projects" / "p1" / "train.csv").write_text("a,b\n1,2\n")
    (home / "data" / "postgres").mkdir()
    (home / "data" / "postgres" / "PG_VERSION").write_text("17")
    (home / "data" / "cache" / "imports").mkdir(parents=True)
    (home / "data" / "cache" / "imports" / "big.parquet").write_text("x")
    (home / "artifacts" / "exp1").mkdir(parents=True)
    (home / "artifacts" / "exp1" / "model.joblib").write_bytes(b"\x00model")
    return home


def test_backup_skips_live_database_and_caches(tmp_path):
    home = _home(tmp_path)
    dump = tmp_path / "db.dump"
    dump.write_bytes(b"PGDMP")
    out = tmp_path / "b.tar.gz"
    m = backup.create(home, dump, "s3cret", out, "0.1.0")
    with tarfile.open(out) as tar:
        names = tar.getnames()
    assert "files/data/projects/p1/train.csv" in names and "files/artifacts/exp1/model.joblib" in names
    assert not any("postgres" in n or "cache" in n for n in names)
    assert m["counts"] == {"data": 1, "models": 0, "artifacts": 1}
    assert oct(out.stat().st_mode)[-3:] == "600"
    assert backup.read_manifest(out)["kerniq"] == "0.1.0"


def test_restore_moves_old_files_aside_and_unpacks(tmp_path):
    home = _home(tmp_path)
    dump = tmp_path / "db.dump"
    dump.write_bytes(b"PGDMP")
    out = tmp_path / "b.tar.gz"
    backup.create(home, dump, "s3cret", out, "0.1.0")
    (home / "data" / "projects" / "p1" / "train.csv").write_text("changed")
    (home / "data" / "projects" / "new.csv").write_text("made after the backup")
    got_dump, key, moved = backup.extract(out, home, tmp_path / "work")
    assert key == "s3cret" and got_dump.read_bytes() == b"PGDMP"
    assert (home / "data" / "projects" / "p1" / "train.csv").read_text() == "a,b\n1,2\n"
    assert not (home / "data" / "projects" / "new.csv").exists()
    assert (moved / "data" / "projects" / "new.csv").exists()
    assert (home / "data" / "postgres" / "PG_VERSION").exists()  # the live database folder is left alone


def test_restore_refuses_unsafe_paths(tmp_path):
    bad = tmp_path / "bad.tar.gz"
    evil = tmp_path / "evil.txt"
    evil.write_text("x")
    with tarfile.open(bad, "w:gz") as tar:
        tar.add(evil, arcname="../../etc/evil.txt")
        tar.add(evil, arcname="manifest.json")
    with pytest.raises(ValueError, match="Unsafe"):
        backup.extract(bad, tmp_path / "home", tmp_path / "work")


def test_not_a_backup(tmp_path):
    p = tmp_path / "x.tar.gz"
    with tarfile.open(p, "w:gz"):
        pass
    with pytest.raises(ValueError, match="isn't a KERNIQ backup"):
        backup.read_manifest(p)
