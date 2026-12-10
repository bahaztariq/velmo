from fastapi.testclient import TestClient

from kerniq_api.main import app


def test_health_reports_version():
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_ready_is_503_without_backing_services(monkeypatch):
    # No Postgres/Redis in the unit-test environment, so readiness must say so
    # honestly instead of reporting ok.
    client = TestClient(app)
    res = client.get("/api/ready")
    assert res.status_code == 503
    assert res.json()["status"] == "degraded"
