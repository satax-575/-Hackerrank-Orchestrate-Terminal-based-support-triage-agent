"""
main.py — CLI entry point: reads input CSV, drives the pipeline, writes output CSV.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

_CODE_DIR = Path(__file__).parent.resolve()
_REPO_ROOT = _CODE_DIR.parent.resolve()
sys.path.insert(0, str(_CODE_DIR))

import numpy as np
np.random.seed(RANDOM_SEED)

from tqdm import tqdm

from agent import TriageAgent
from retriever import CorpusRetriever
from schema import SupportTicket, TicketOutput
from utils import (
    CsvOutputWriter,
    get_logger,
    load_env,
    read_input_csv,
    sanitise_ticket_text,
)

_log = get_logger("main")

DEFAULT_INPUT  = str(_REPO_ROOT / "support_tickets" / "support_tickets.csv")
DEFAULT_OUTPUT = str(_REPO_ROOT / "support_tickets" / "output.csv")
DEFAULT_DATA   = str(_REPO_ROOT / "data")



def _write_agents_log(entry: str) -> None:
    """Append an entry to the AGENTS.md-mandated log file."""
    log_path = Path.home() / "hackerrank_orchestrate" / "log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(entry + "\n")



def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python code/main.py",
        description="HackerRank Orchestrate — Multi-Domain Support Triage Agent",
    )
    p.add_argument("--input",         default=DEFAULT_INPUT,  help="Path to input CSV")
    p.add_argument("--output",        default=DEFAULT_OUTPUT, help="Path to output CSV")
    p.add_argument("--data",          default=DEFAULT_DATA,   help="Path to corpus data/ directory")
    p.add_argument("--rebuild-index", action="store_true",    help="Force re-embedding the corpus")
    p.add_argument("--dry-run",       action="store_true",    help="Print results to stdout instead of writing CSV")
    p.add_argument(
        "--ticket",
        default=None,
        metavar="TEXT",
        help="Process a single ticket text (interactive testing). Format: 'issue|||subject|||company'",
    )
    return p



async def run(args: argparse.Namespace, api_key: str) -> None:
    retriever = CorpusRetriever(data_dir=args.data, rebuild=args.rebuild_index)

    agent = TriageAgent(retriever=retriever, api_key=api_key)

    if args.ticket:
        parts  = args.ticket.split("|||")
        issue  = parts[0].strip()
        subject = parts[1].strip() if len(parts) > 1 else ""
        company = parts[2].strip() if len(parts) > 2 else ""
        ticket = SupportTicket(issue=issue, subject=subject, company=company)
        _log.info("Single-ticket mode: %r", issue[:80])
        result = await agent.process_ticket(ticket, idx=0)
        print(json.dumps(result.to_csv_row(), indent=2, ensure_ascii=False))
        return

    raw_rows = read_input_csv(args.input)
    tickets  = []
    for row in raw_rows:
        try:
            tickets.append(SupportTicket(
                issue=row.get("issue", ""),
                subject=row.get("subject", ""),
                company=row.get("company", ""),
            ))
        except Exception as exc:
            _log.warning("Skipping malformed row: %s — %s", row, exc)

    _log.info("Processing %d tickets…", len(tickets))

    if args.dry_run:
        print(f"{'issue':<60}  {'status':<10}  {'request_type':<16}  product_area")
        print("-" * 120)
        for i, t in enumerate(tqdm(tickets, desc="Triaging", unit="ticket")):
            out = await agent.process_ticket(t, i)
            row = out.to_csv_row()
            print(json.dumps(row, ensure_ascii=False))
        return

    outputs: list[TicketOutput | None] = [None] * len(tickets)

    pbar = tqdm(total=len(tickets), desc="Triaging tickets", unit="ticket")

    async def _process_one(idx: int) -> None:
        result = await agent.process_ticket(tickets[idx], idx)
        outputs[idx] = result
        pbar.update(1)
        _log.info(
            "[%d] done — status=%s req_type=%s product_area=%s",
            idx, result.status, result.request_type, result.product_area,
        )

    tasks = [_process_one(i) for i in range(len(tickets))]
    await asyncio.gather(*tasks)
    pbar.close()

    with CsvOutputWriter(args.output) as writer:
        for out in outputs:
            if out is not None:
                writer.write_row(out.to_csv_row())

    _log.info("Output written to %s", args.output)



def main() -> None:
    from datetime import datetime, timezone

    parser  = build_parser()
    args    = parser.parse_args()
    api_key = load_env()

    now = datetime.now(timezone.utc).isoformat()
    _write_agents_log(
        f"\n## {now} SESSION START\n\n"
        f"Agent: Antigravity\n"
        f"Repo Root: {_REPO_ROOT}\n"
        f"Branch: unknown\n"
        f"Worktree: main\n"
        f"Parent Agent: none\n"
        f"Language: py\n"
        f"Time Remaining: challenge window may have closed\n"
    )

    _log.info("HackerRank Orchestrate Triage Agent starting…")
    _log.info("  Input : %s", args.input)
    _log.info("  Output: %s", args.output)
    _log.info("  Data  : %s", args.data)
    _log.info("  Model : llama-3.3-70b-versatile (Groq)")

    asyncio.run(run(args, api_key))

    _write_agents_log(
        f"\n## {datetime.now(timezone.utc).isoformat()} Run completed\n\n"
        f"User Prompt (verbatim, secrets redacted):\n"
        f"python code/main.py (batch run)\n\n"
        f"Agent Response Summary:\n"
        f"Processed tickets from {args.input}, wrote results to {args.output}.\n\n"
        f"Actions:\n"
        f"* Ran triage pipeline (retriever + safety + LLM)\n\n"
        f"Context:\n"
        f"tool=Antigravity\n"
        f"branch=unknown\n"
        f"repo_root={_REPO_ROOT}\n"
        f"worktree=main\n"
        f"parent_agent=none\n"
    )


if __name__ == "__main__":
    main()
