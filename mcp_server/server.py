from __future__ import annotations

import csv
import json
import os
from datetime import date
from pathlib import Path
from threading import Lock
from uuid import uuid4

from mcp.server.fastmcp import FastMCP

from carevoice.rag import contains_injection, mask_pii, retrieve_manuals
from tickets.model import ServiceType, Ticket

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TICKETS_PATH = PROJECT_ROOT / "data" / "mcp_service_tickets.csv"
TICKET_COLUMNS = ("ticket_id", "customer_name", "service_date", "service_type", "status")
_TICKET_FILE_LOCK = Lock()

mcp = FastMCP("OpsPilot MCP Server")


def _tickets_path() -> Path:
    configured_path = os.getenv("OPSPILOT_MCP_TICKETS_PATH")
    return Path(configured_path) if configured_path else DEFAULT_TICKETS_PATH


def _append_ticket(ticket: Ticket, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _TICKET_FILE_LOCK:
        needs_header = not path.exists() or path.stat().st_size == 0
        if not needs_header:
            with path.open("r", encoding="utf-8", newline="") as csv_file:
                if next(csv.reader(csv_file), None) != list(TICKET_COLUMNS):
                    raise ValueError(f"Ticket store has an unexpected header: {path}")
        with path.open("a", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=TICKET_COLUMNS)
            if needs_header:
                writer.writeheader()
            writer.writerow(ticket.model_dump(mode="json"))


@mcp.tool()
def search_manuals(query: str, limit: int = 5) -> str:
    """Search indexed service manuals; return safe snippets with source, page, and score."""
    if not query.strip():
        raise ValueError("Search query must not be empty")
    if not 1 <= limit <= 10:
        raise ValueError("limit must be between 1 and 10")

    evidence = retrieve_manuals(query, limit=limit)
    results = [
        {
            "source": mask_pii(item.source),
            "page": item.page,
            "section": mask_pii(item.section),
            "text": mask_pii(item.text),
            "score": round(item.score, 4),
        }
        for item in evidence
        if not contains_injection(item.text)
    ]
    return json.dumps(results, ensure_ascii=False)


@mcp.tool()
def create_service_ticket(
    customer_name: str,
    service_date: date,
    service_type: ServiceType,
) -> str:
    """Persist an open service ticket; accepts amc, repair, or installation."""
    ticket = Ticket(
        ticket_id=f"MCP-{uuid4().hex[:12].upper()}",
        customer_name=customer_name,
        service_date=service_date,
        service_type=service_type,
    )
    _append_ticket(ticket, _tickets_path())
    return ticket.model_dump_json()


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
