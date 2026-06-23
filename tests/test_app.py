"""API integration tests."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root_serves_ui() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "دستیار دانش شرکت" in response.text


def test_session_and_chat_flow() -> None:
    session_response = client.post(
        "/session",
        json={
            "first_name": "Ali",
            "last_name": "Rezaei",
            "phone": "09120000000",
            "email": "ali@example.com",
        },
    )
    assert session_response.status_code == 200
    session_id = session_response.json()["session_id"]

    chat_response = client.post(
        "/chat",
        json={"session_id": session_id, "message": "خدمات فروش چیست؟"},
    )
    assert chat_response.status_code == 200
    body = chat_response.json()
    assert body["session_id"] == session_id
    assert body["reply"]
    assert "context_used" in body
