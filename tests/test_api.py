from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_summarize_endpoint_success(monkeypatch) -> None:
    def fake_generate_summary(**kwargs):
        assert kwargs["text"] == "patient history"
        return "synthetic summary"

    monkeypatch.setattr("api.main.generate_summary", fake_generate_summary)

    response = client.post(
        "/summarize",
        json={
            "text": "patient history",
            "temperature": 0.3,
            "top_p": 0.95,
            "max_tokens": 128,
            "model_name": "mistral",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "summary": "synthetic summary",
        "model_name": "mistral",
    }


def test_summarize_endpoint_handles_value_error(monkeypatch) -> None:
    def fake_generate_summary(**kwargs):
        raise ValueError("invalid input")

    monkeypatch.setattr("api.main.generate_summary", fake_generate_summary)

    response = client.post("/summarize", json={"text": "patient history"})

    assert response.status_code == 400
    assert response.json() == {"detail": "invalid input"}
