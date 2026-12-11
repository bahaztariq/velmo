"""SQL imports run on this worker: read-only queries, written as parquet, with a row limit."""

import sqlite3

import pandas as pd
import pytest

from kerniq_api import fetchers


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "shop.db"
    con = sqlite3.connect(path)
    con.execute("create table orders (id integer, total real, region text)")
    con.executemany("insert into orders values (?, ?, ?)", [(i, i * 1.5, "north" if i % 2 else "south") for i in range(120)])
    con.commit()
    con.close()
    return f"sqlite:///{path}"


def test_read_sql_writes_parquet(db, tmp_path):
    out = fetchers.read_sql(db, "SELECT region, count(*) AS n FROM orders GROUP BY region", tmp_path / "q.parquet", 1000)
    df = pd.read_parquet(out["path"])
    assert sorted(df.region) == ["north", "south"] and df.n.sum() == 120 and not out["truncated"]


def test_read_sql_row_limit_across_chunks(db, tmp_path):
    out = fetchers.read_sql(db, "select * from orders", tmp_path / "q.parquet", 50, chunk=20)
    assert out == {"path": str(tmp_path / "q.parquet"), "rows": 50, "truncated": True}
    assert len(pd.read_parquet(out["path"])) == 50


def test_read_sql_refuses_writes(db, tmp_path):
    with pytest.raises(ValueError):
        fetchers.read_sql(db, "delete from orders", tmp_path / "q.parquet", 10)


def test_driver_names():
    assert fetchers.sqlalchemy_url("postgresql://u:p@h/db").startswith("postgresql+psycopg://")
    assert fetchers.sqlalchemy_url("mysql://u:p@h/db").startswith("mysql+pymysql://")
    with pytest.raises(ValueError):
        fetchers.sqlalchemy_url("oracle://h/db")
