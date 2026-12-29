import json
import sqlite3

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


def test_ask_streams_validated_answer_and_citations(monkeypatch) -> None:
    monkeypatch.setenv("CAREVOICE_API_KEY", "test-key")
    answer_text = "Use a dry cloth [guide.pdf, page 3]."
    monkeypatch.setattr(
        "app.main.answer_question",
        lambda *_args, **_kwargs: RAGAnswer(
            answer_text, (("guide.pdf", 3),), False
        ),
    )

    response = client.post(
        "/ask",
        headers={
            "X-API-Key": "test-key",
            "Accept": "text/event-stream",
        },
        json={"question": "How do I clean it?"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    event_name = None
    for line in response.text.splitlines():
        if line.startswith("event: "):
            event_name = line.removeprefix("event: ")
        elif line.startswith("data: "):
            events.append((event_name, json.loads(line.removeprefix("data: "))))

    assert events[0] == (
        "status",
        {"message": "Searching manuals and validating citations"},
    )
    assert "".join(
        payload["text"] for name, payload in events if name == "delta"
    ) == answer_text
    assert ("citations", [{"source": "guide.pdf", "page": 3}]) in events
    assert ("done", {"refused": False, "reason": None}) in events


def test_ask_stream_surfaces_rag_errors(monkeypatch) -> None:
    monkeypatch.setenv("CAREVOICE_API_KEY", "test-key")

    def missing_evidence(*_args, **_kwargs):
        raise FileNotFoundError

    monkeypatch.setattr("app.main.answer_question", missing_evidence)

    response = client.post(
        "/ask",
        headers={
            "X-API-Key": "test-key",
            "Accept": "text/event-stream",
        },
        json={"question": "How do I clean it?"},
    )

    assert response.status_code == 200
    assert (
        'event: error\ndata: {"detail": "RAG evidence store is unavailable"}'
        in response.text
    )


def test_feedback_is_saved_and_can_be_changed(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("CAREVOICE_API_KEY", "test-key")
    database_path = tmp_path / "nested" / "feedback.sqlite3"
    monkeypatch.setenv("CAREVOICE_FEEDBACK_DB", str(database_path))
    feedback = {"message_id": "7ffca116-2f78-4e8d-a47c-f6639f0e2e88"}

    for rating in ("up", "down"):
        response = client.post(
            "/feedback",
            headers={"X-API-Key": "test-key"},
            json={**feedback, "rating": rating},
        )
        assert response.status_code == 200
        assert response.json() == {"status": "saved"}

    with sqlite3.connect(database_path) as connection:
        rows = connection.execute(
            "SELECT message_id, rating FROM feedback"
        ).fetchall()
    assert rows == [(feedback["message_id"], "down")]


def test_feedback_requires_api_key(monkeypatch) -> None:
    monkeypatch.setenv("CAREVOICE_API_KEY", "test-key")

    response = client.post(
        "/feedback",
        json={
            "message_id": "7ffca116-2f78-4e8d-a47c-f6639f0e2e88",
            "rating": "up",
        },
    )

    assert response.status_code == 401
