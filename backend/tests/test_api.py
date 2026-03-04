from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_forward() -> None:
    res = client.post("/forward", json={"text": "hello transformer world"})
    assert res.status_code == 200
    payload = res.json()
    assert "tokens" in payload
    assert "sampling" in payload
