from fastapi.testclient import TestClient

from app.main import app
from carevoice.rag import RAGAnswer


client = TestClient(app)


def test_health_does_not_require_api_key(monkeypatch) -> None:
    monkeypatch.delenv("CAREVOICE_API_KEY", raising=False)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_openapi_docs_are_available() -> None:
    response = client.get("/docs")

    assert response.status_code == 200


def test_ask_requires_api_key(monkeypatch) -> None:
    monkeypatch.setenv("CAREVOICE_API_KEY", "test-key")

    response = client.post("/ask", json={"question": "How do I clean it?"})

    assert response.status_code == 401
    assert "X-API-Key" in response.json()["detail"]


def test_ask_rejects_wrong_api_key(monkeypatch) -> None:
    monkeypatch.setenv("CAREVOICE_API_KEY", "test-key")

    response = client.post(
        "/ask",
        headers={"X-API-Key": "wrong-key"},
        json={"question": "How do I clean it?"},
    )

    assert response.status_code == 401


def test_ask_returns_grounded_answer(monkeypatch) -> None:
    monkeypatch.setenv("CAREVOICE_API_KEY", "test-key")

    def fake_answer_question(question: str, **kwargs) -> RAGAnswer:
        assert question == "How do I clean it?"
        assert kwargs["limit"] == 5
        assert kwargs["score_threshold"] == 0.35
        return RAGAnswer(
            "Use a dry cloth [guide.pdf, page 3].",
            (("guide.pdf", 3),),
            False,
            None,
        )

    monkeypatch.setattr("app.main.answer_question", fake_answer_question)

    response = client.post(
        "/ask",
        headers={"X-API-Key": "test-key"},
        json={"question": "How do I clean it?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Use a dry cloth [guide.pdf, page 3].",
        "citations": [{"source": "guide.pdf", "page": 3}],
        "refused": False,
        "reason": None,
    }
