from __future__ import annotations

import ast
import asyncio
import operator
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, TypedDict
from uuid import uuid4

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

from carevoice.rag import answer_question
from tickets.loader import load_csv

MAX_AGENT_STEPS = 8
TICKETS_PATH = Path(__file__).resolve().parents[2] / "data" / "opspilot_tickets.csv"


@tool
def rag_search(query: str) -> str:
    """Search the CareVoice manuals and return a grounded answer with citations."""
    answer = answer_question(query)
    return answer.answer


@tool
def ticket_lookup(ticket_id: str) -> str:
    """Find a support ticket by its exact ticket ID in the sample ticket store."""
    tickets = load_csv(TICKETS_PATH).valid
    for ticket in tickets:
        if ticket.ticket_id.casefold() == ticket_id.strip().casefold():
            return ticket.model_dump_json()
    return f"No ticket found with ID {ticket_id!r}."


async def _call_mcp_tool_async(name: str, arguments: dict) -> str:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    async with stdio_client(server) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(name, arguments=arguments)

    text = "\n".join(
        item.text for item in result.content if isinstance(item, TextContent)
    )
    if result.isError:
        raise RuntimeError(f"MCP tool {name!r} failed: {text}")
    if not text:
        raise RuntimeError(f"MCP tool {name!r} returned no text result")
    return text


def _call_mcp_tool(name: str, arguments: dict) -> str:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_call_mcp_tool_async(name, arguments))
    raise RuntimeError("MCP-backed tools require the synchronous OpsPilot agent")


@tool
def search_manuals(query: str, limit: int = 5) -> str:
    """Search indexed service manuals and return relevant cited snippets."""
    return _call_mcp_tool("search_manuals", {"query": query, "limit": limit})


@tool
def create_service_ticket(
    customer_name: str, service_date: str, service_type: str
) -> str:
    """Create and persist an open service ticket after human approval."""
    return _call_mcp_tool(
        "create_service_ticket",
        {
            "customer_name": customer_name,
            "service_date": service_date,
            "service_type": service_type,
        },
    )


_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _calculate(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left, right = _calculate(node.left), _calculate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("Exponent magnitude must not exceed 10")
        result = _BINARY_OPERATORS[type(node.op)](left, right)
        if abs(result) > 1e100:
            raise ValueError("Result magnitude is too large")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_calculate(node.operand))
    raise ValueError("Only numeric arithmetic expressions are allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic numeric arithmetic expression without executing code."""
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_calculate(tree.body))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return f"Calculation error: {exc}"


TOOLS = [
    rag_search,
    ticket_lookup,
    calculator,
    search_manuals,
    create_service_ticket,
]


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    trace: Annotated[list[str], operator.add]
    steps: int
    approved: bool


def build_agent(model=None, *, max_steps: int = MAX_AGENT_STEPS):
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if model is None:
        load_dotenv()
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key or api_key == "replace-me":
            raise RuntimeError("Set ANTHROPIC_API_KEY to run the OpsPilot agent")
        model = ChatAnthropic(
            model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
            api_key=api_key,
        )
    model_with_tools = model.bind_tools(TOOLS)
    tools_node = ToolNode(TOOLS)
    graph = StateGraph(AgentState)

    def agent_node(state: AgentState) -> dict:
        response = model_with_tools.invoke(state["messages"])
        return {
            "messages": [response],
            "steps": state["steps"] + 1,
            "trace": [f"agent step {state['steps'] + 1}"],
        }

    def approval_node(state: AgentState) -> dict:
        last_message = state["messages"][-1]
        request = {
            "tool_calls": [
                {"name": call["name"], "args": call["args"]}
                for call in last_message.tool_calls
            ]
        }
        approved = interrupt(request)
        return {
            "approved": bool(approved),
            "trace": ["human approved tool calls" if approved else "human denied tool calls"],
        }

    def denied_node(state: AgentState) -> dict:
        last_message = state["messages"][-1]
        return {
            "messages": [
                ToolMessage(
                    content="Tool call denied by a human; do not retry it.",
                    tool_call_id=call["id"],
                )
                for call in last_message.tool_calls
            ],
            "trace": ["denied tools were not executed"],
        }

    def limit_node(_state: AgentState) -> dict:
        return {
            "messages": [
                AIMessage(content=f"Stopped after reaching the {max_steps}-step limit.")
            ],
            "trace": ["maximum agent steps reached"],
        }

    def route_agent(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
            return END
        if state["steps"] >= max_steps:
            return "limit"
        return "approval"

    def route_approval(state: AgentState) -> str:
        return "tools" if state["approved"] else "denied"

    graph.add_node("agent", agent_node)
    graph.add_node("approval", approval_node)
    graph.add_node("tools", tools_node)
    graph.add_node("denied", denied_node)
    graph.add_node("limit", limit_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_agent)
    graph.add_conditional_edges("approval", route_approval)
    graph.add_edge("tools", "agent")
    graph.add_edge("denied", "agent")
    graph.add_edge("limit", END)
    return graph.compile(checkpointer=MemorySaver())


def run_conversation(
    graph,
    question: str,
    *,
    approve: Callable[[dict], bool],
    trace: Callable[[str], None] = print,
) -> str:
    config = {"configurable": {"thread_id": str(uuid4())}}
    traced_count = 0
    graph.invoke(
        {"messages": [HumanMessage(content=question)], "trace": [], "steps": 0, "approved": False},
        config=config,
    )
    while True:
        snapshot = graph.get_state(config)
        current_trace = snapshot.values.get("trace", [])
        for trace_entry in current_trace[traced_count:]:
            traced_count += 1
            trace(trace_entry)
        if not snapshot.next:
            messages = snapshot.values["messages"]
            return str(messages[-1].content)
        interrupts = [
            item
            for task in snapshot.tasks
            for item in task.interrupts
        ]
        if not interrupts:
            raise RuntimeError("Agent paused without a human-approval interrupt")
        decision = approve(interrupts[0].value)
        graph.invoke(Command(resume=decision), config=config)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run the OpsPilot LangGraph agent.")
    parser.add_argument("question")
    args = parser.parse_args()
    graph = build_agent()

    def approve(request: dict) -> bool:
        print(f"Approval required for: {request['tool_calls']}")
        return input("Approve these tool calls? [y/N] ").strip().lower() == "y"

    try:
        response = run_conversation(graph, args.question, approve=approve)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"Agent failed: {exc}\n")
    print(response)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
