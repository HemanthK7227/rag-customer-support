"""CLI chat loop for the RAG Customer Support Agent.

First run:
    python -m src.ingest          # index docs/ into the vector store
    python main.py                 # start chatting
"""
import argparse
import logging
import sys

from dotenv import load_dotenv
from rich.console import Console

from src.agent import SupportAgent
from src.config import Config, ConfigError
from src.logging_config import setup_logging

console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG Customer Support Agent")
    parser.add_argument("--quiet", action="store_true", help="Suppress info-level logging")
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()
    setup_logging(level=logging.WARNING if args.quiet else logging.INFO)

    try:
        config = Config.load()
        agent = SupportAgent(config)
    except (ConfigError, FileNotFoundError) as exc:
        console.print(f"[bold red]Startup error:[/bold red] {exc}")
        return 1

    console.print("[bold cyan]Support Agent[/bold cyan] — type 'exit' to quit\n")

    while True:
        try:
            user_message = console.input("[bold]You:[/bold] ")
        except (EOFError, KeyboardInterrupt):
            break
        if user_message.strip().lower() in {"exit", "quit"}:
            break
        if not user_message.strip():
            continue

        try:
            result = agent.ask(user_message)
        except Exception as exc:  # noqa: BLE001 — intentional: keep the chat loop
            # alive on a single failed turn instead of crashing the whole session
            console.print(f"[bold red]Error:[/bold red] {exc}\n")
            continue

        console.print(f"\n[bold green]Agent:[/bold green] {result['answer']}")
        if result["sources"]:
            console.print(f"[dim]Sources: {', '.join(result['sources'])}[/dim]")
        if result["escalated"]:
            console.print("[bold yellow]⚠ Escalated to human support[/bold yellow]")
        console.print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
