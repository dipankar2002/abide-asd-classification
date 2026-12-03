from fastapi.testclient import TestClient

from api.app.main import app

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200

    payload = response.json()
    assert payload["status"] == "ok"
    assert isinstance(payload["model_file_present"], bool)


def test_predict_rejects_unsupported_file_type() -> None:
    response = client.post(
        "/predict",
        files={
            "file": (
                "notes.pdf",
                b"not a supported time-series file",
                "application/pdf",
            ),
        },
    )

    assert response.status_code == 415
    assert "Use a .1D, .txt, or .csv" in response.json()["detail"]