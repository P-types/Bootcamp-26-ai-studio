from collections.abc import Callable

import pytest
from langchain_core.messages import AIMessage

from carevoice.rag import RAGAnswer
from opspilot.agent import (
    build_agent,
    calculator,
    run_conversation,
    ticket_lookup,
)


class ScriptedModel:
    def __init__(self, replies: list[AIMessage]) -> None:
        self.replies = iter(replies)

    def bind_tools(self, _tools):
        return self

    def invoke(self, _messages):
        return next(self.replies)


def tool_call(name: str, args: dict, call_id: str = "call-1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
    )


def run_script(
    replies: list[AIMessage],
    question: str,
    *,
    approvals: list[bool] | None = None,
    max_steps: int = 8,
) -> tuple[str, list[dict], list[str]]:
    requests: list[dict] = []
    trace: list[str] = []
    decisions = iter(approvals or [])

    def approve(request: dict) -> bool:
        requests.append(request)
        return next(decisions)

    answer = run_conversation(
        build_agent(ScriptedModel(replies), max_steps=max_steps),
        question,
        approve=approve,
        trace=trace.append,
    )
    return answer, requests, trace


def test_calculator_supports_arithmetic_and_rejects_code() -> None:
    assert calculator.invoke({"expression": "(4 + 6) * 3"}) == "30.0"
    assert calculator.invoke({"expression": "__import__('os').system('whoami')"}).startswith(
        "Calculation error:"
    )


def test_ticket_lookup_returns_matching_ticket_and_missing_message() -> None:
    assert "OP-1001" in ticket_lookup.invoke({"ticket_id": "op-1001"})
    assert "No ticket found" in ticket_lookup.invoke({"ticket_id": "missing"})


def test_tool_calls_pause_for_approval_before_execution() -> None:
    answer, requests, trace = run_script(
        [
            tool_call("calculator", {"expression": "2 + 3"}),
            AIMessage(content="2 + 3 is 5."),
        ],
        "What is 2 + 3?",
        approvals=[True],
    )

    assert answer == "2 + 3 is 5."
    assert requests == [{"tool_calls": [{"name": "calculator", "args": {"expression": "2 + 3"}}]}]
    assert "human approved tool calls" in trace


def test_denied_tool_is_not_run_and_agent_can_reply() -> None:
    answer, requests, trace = run_script(
        [
            tool_call("calculator", {"expression": "8 * 8"}),
            AIMessage(content="I did not run the calculation because it was not approved."),
        ],
        "Calculate 8 times 8.",
        approvals=[False],
    )

    assert answer.startswith("I did not run")
    assert len(requests) == 1
    assert "denied tools were not executed" in trace


def test_agent_stops_at_configured_step_limit() -> None:
    answer, requests, trace = run_script(
        [tool_call("calculator", {"expression": "1 + 1"})],
        "Calculate 1 + 1.",
        max_steps=1,
    )

    assert answer == "Stopped after reaching the 1-step limit."
    assert requests == []
    assert "maximum agent steps reached" in trace


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("5 - 2", "3.0"),
        ("3 * 7", "21.0"),
        ("16 / 4", "4.0"),
        ("17 // 5", "3.0"),
        ("2 ** 5", "32.0"),
    ],
)
def test_calculator_sample_conversations(expression: str, expected: str) -> None:
    assert calculator.invoke({"expression": expression}) == expected


def test_agent_rejects_zero_step_limit() -> None:
    with pytest.raises(ValueError, match="max_steps"):
        build_agent(ScriptedModel([]), max_steps=0)


@pytest.mark.parametrize(
    ("question", "expression", "result"),
    [
        ("Add 12 and 8.", "12 + 8", "20.0"),
        ("Subtract 7 from 19.", "19 - 7", "12.0"),
        ("Multiply 9 by 6.", "9 * 6", "54.0"),
        ("Divide 81 by 9.", "81 / 9", "9.0"),
        ("What is the remainder of 17 divided by 5?", "17 % 5", "2.0"),
    ],
)
def test_five_calculator_conversations(
    question: str, expression: str, result: str
) -> None:
    answer, requests, _ = run_script(
        [
            tool_call("calculator", {"expression": expression}),
            AIMessage(content=f"The result is {result}."),
        ],
        question,
        approvals=[True],
    )

    assert answer == f"The result is {result}."
    assert requests[0]["tool_calls"][0]["name"] == "calculator"


def test_ticket_lookup_conversation() -> None:
    answer, requests, _ = run_script(
        [
            tool_call("ticket_lookup", {"ticket_id": "OP-1001"}),
            AIMessage(content="Ticket OP-1001 is open."),
        ],
        "Look up ticket OP-1001.",
        approvals=[True],
    )

    assert answer == "Ticket OP-1001 is open."
    assert requests[0]["tool_calls"][0]["name"] == "ticket_lookup"


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("search_manuals", {"query": "How do I clean it?", "limit": 5}),
        (
            "create_service_ticket",
            {
                "customer_name": "Taylor Sample",
                "service_date": "2026-12-14",
                "service_type": "repair",
            },
        ),
    ],
)
def test_agent_routes_approved_mcp_tools(
    monkeypatch, name: str, arguments: dict
) -> None:
    calls: list[tuple[str, dict]] = []

    def fake_call_mcp_tool(name: str, arguments: dict) -> str:
        calls.append((name, arguments))
        return '{"ok":true}'

    monkeypatch.setattr("opspilot.agent._call_mcp_tool", fake_call_mcp_tool)
    answer, requests, _ = run_script(
        [
            tool_call(name, arguments),
            AIMessage(content="The MCP tool returned successfully."),
        ],
        "Use an MCP tool.",
        approvals=[True],
    )

    assert answer == "The MCP tool returned successfully."
    assert calls == [(name, arguments)]
    assert requests[0]["tool_calls"][0]["name"] == name


def test_rag_search_conversation(monkeypatch) -> None:
    monkeypatch.setattr(
        "opspilot.agent.answer_question",
        lambda _query: RAGAnswer(
            "Clean it with a dry cloth [guide.pdf, page 2].",
            (("guide.pdf", 2),),
            False,
        ),
    )
    answer, requests, _ = run_script(
        [
            tool_call("rag_search", {"query": "How do I clean the device?"}),
            AIMessage(content="Use a dry cloth [guide.pdf, page 2]."),
        ],
        "How do I clean the device?",
        approvals=[True],
    )

    assert answer == "Use a dry cloth [guide.pdf, page 2]."
    assert requests[0]["tool_calls"][0]["name"] == "rag_search"


def test_two_tool_calls_are_approved_separately() -> None:
    answer, requests, _ = run_script(
        [
            tool_call("calculator", {"expression": "2 + 3"}, "calc-1"),
            tool_call("ticket_lookup", {"ticket_id": "OP-1001"}, "ticket-1"),
            AIMessage(content="The sum is 5, and ticket OP-1001 is open."),
        ],
        "Calculate 2 + 3 and look up ticket OP-1001.",
        approvals=[True, True],
    )

    assert answer == "The sum is 5, and ticket OP-1001 is open."
    assert len(requests) == 2
