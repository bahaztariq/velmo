"""Reading from SQL databases and S3-compatible storage. These run on the classic worker, never in the API:
the database drivers and boto3 live in the worker image, and a slow query can't stall the web server.

The worker writes one file into the shared imports cache and returns its path; the API then profiles it
and stores it as a dataset version, the same as an upload."""

from __future__ import annotations

import re
from pathlib import Path

from kerniq_api.jobs import celery_app

READ_ONLY = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
WRITE_WORDS = re.compile(r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|merge|call|copy)\b", re.IGNORECASE)
SQL_SCHEMES = ("postgresql", "postgres", "mysql", "mariadb", "sqlite", "mssql")


def check_query(query: str) -> None:
    if not READ_ONLY.match(query or ""):
        raise ValueError("The query must start with SELECT or WITH")
    if WRITE_WORDS.search(re.sub(r"'[^']*'", "''", query)):
        raise ValueError("The query may only read data; it contains a word that changes data")


def sqlalchemy_url(url: str) -> str:
    """Pick a driver that ships in the worker image."""
    scheme = url.split("://", 1)[0].lower()
    if scheme.split("+")[0] not in SQL_SCHEMES:
        raise ValueError(f"Database type must be one of: {', '.join(SQL_SCHEMES)}")
    if "+" in scheme:
        return url
    rest = url.split("://", 1)[1]
    return {"postgresql": "postgresql+psycopg", "postgres": "postgresql+psycopg", "mysql": "mysql+pymysql",
            "mariadb": "mysql+pymysql", "mssql": "mssql+pymssql", "sqlite": "sqlite"}[scheme] + "://" + rest


def read_sql(url: str, query: str, dest: Path, max_rows: int, chunk: int = 50_000) -> dict:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from sqlalchemy import create_engine, text

    check_query(query)
    engine = create_engine(sqlalchemy_url(url), pool_pre_ping=True)
    rows, writer = 0, None
    try:
        with engine.connect() as conn:
            if engine.dialect.name == "postgresql":  # belt and braces on top of the query check
                conn.exec_driver_sql("SET TRANSACTION READ ONLY")
            for part in pd.read_sql_query(text(query), conn, chunksize=chunk):
                part = part.head(max_rows - rows)
                table = pa.Table.from_pandas(part, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(dest, table.schema)
                writer.write_table(table.cast(writer.schema, safe=False))
                rows += len(part)
                if rows >= max_rows:
                    break
    finally:
        if writer:
            writer.close()
        engine.dispose()
    if writer is None:
        pd.DataFrame().to_parquet(dest)
    return {"path": str(dest), "rows": rows, "truncated": rows >= max_rows}


def read_s3(bucket: str, key: str, dest: Path, access_key: str = "", secret_key: str = "", endpoint: str = "",
            region: str = "", max_bytes: int = 0) -> dict:
    import boto3
    from botocore.config import Config

    kw = {"config": Config(retries={"max_attempts": 3})}
    if endpoint:
        kw["endpoint_url"] = endpoint
    if region:
        kw["region_name"] = region
    if access_key:
        kw["aws_access_key_id"], kw["aws_secret_access_key"] = access_key, secret_key
    s3 = boto3.client("s3", **kw)
    head = s3.head_object(Bucket=bucket, Key=key)
    if max_bytes and head["ContentLength"] > max_bytes:
        raise ValueError("The file is larger than the upload limit (KERNIQ_MAX_UPLOAD_GB)")
    s3.download_file(bucket, key, str(dest))
    return {"path": str(dest), "bytes": dest.stat().st_size}


@celery_app.task(name="kerniq.fetch")
def fetch(kind: str, params: dict, dest: str) -> dict:
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    if kind == "sql":
        return read_sql(params["url"], params["query"], out, int(params.get("max_rows") or 5_000_000))
    if kind == "s3":
        return read_s3(params["bucket"], params["key"], out, params.get("access_key", ""), params.get("secret_key", ""),
                       params.get("endpoint", ""), params.get("region", ""), int(params.get("max_bytes") or 0))
    raise ValueError(f"Unknown source {kind}")
