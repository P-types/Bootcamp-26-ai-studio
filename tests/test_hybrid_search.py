import httpx
import pytest

from carevoice.hybrid_search import (
    OpenRouterClient,
    reciprocal_rank_fusion,
    tokenize,
)


def test_tokenize_supports_tamil_and_english() -> None:
    assert tokenize("உறுதிப்படுத்தும் Email 42") == ["உறுதிப்படுத்தும்", "email", "42"]


def test_reciprocal_rank_fusion_combines_rankings() -> None:
    assert reciprocal_rank_fusion([[2, 1], [1, 3]]) == [
        (1, pytest.approx(1 / 62 + 1 / 61)),
        (2, pytest.approx(1 / 61)),
        (3, pytest.approx(1 / 62)),
    ]


def test_openrouter_client_parses_embeddings_and_rerank() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.0, 2.0]},
                        {"index": 0, "embedding": [3.0, 0.0]},
                    ]
                },
            )
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Grounded answer [manual.pdf, page 1]."}}
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.2},
                ]
            },
        )

    transport = httpx.MockTransport(respond)
    with httpx.Client(
        base_url="https://openrouter.ai/api/v1", transport=transport
    ) as http_client:
        client = OpenRouterClient(api_key="test-key", client=http_client)

        assert client.embed(["first", "second"]) == [[1.0, 0.0], [0.0, 1.0]]
        assert client.rerank("query", ["first", "second"], top_n=2) == [
            (1, 0.9),
            (0, 0.2),
        ]
        assert client.chat_completion(
            model="test/model",
            system_prompt="Use evidence.",
            user_prompt="What is in the manual?",
        ) == "Grounded answer [manual.pdf, page 1]."


def test_openrouter_rerank_rejects_invalid_document_index() -> None:
    http_client = httpx.Client(
        base_url="https://openrouter.ai/api/v1",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={"results": [{"index": 5, "relevance_score": 0.9}]},
            )
        ),
    )
    with http_client:
        client = OpenRouterClient(api_key="test-key", client=http_client)
        with pytest.raises(ValueError, match="invalid rerank result"):
            client.rerank("query", ["document"], top_n=1)
