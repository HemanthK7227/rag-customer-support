"""Evaluation harness: runs a fixed set of Q&A pairs through the agent and
scores answer correctness + escalation behavior. This is what "AI
evaluation" means in production RAG systems — a repeatable check you run
whenever you change the prompt, the chunking strategy, or the model.

Usage:
    python -m eval.evaluate
    python -m eval.evaluate --testset eval/qa_testset.json
"""
import argparse
import json
import logging
import sys
from dataclasses import dataclass

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from src.agent import SupportAgent
from src.config import Config, ConfigError
from src.logging_config import setup_logging

console = Console()


@dataclass
class CaseResult:
    question: str
    passed: bool
    escalated: bool
    expected_escalation: bool
    matched_phrase: str | None
    answer: str


def load_testset(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def score_case(case: dict, answer: str, escalated: bool) -> CaseResult:
    expected_escalation = not case.get("must_not_escalate", True)
    escalation_ok = escalated == expected_escalation

    must_include_any = case.get("must_include_any", [])
    matched_phrase = None
    content_ok = True
    if must_include_any:
        content_ok = False
        answer_lower = answer.lower()
        for phrase in must_include_any:
            if phrase.lower() in answer_lower:
                content_ok = True
                matched_phrase = phrase
                break

    return CaseResult(
        question=case["question"],
        passed=escalation_ok and content_ok,
        escalated=escalated,
        expected_escalation=expected_escalation,
        matched_phrase=matched_phrase,
        answer=answer,
    )


def run_eval(agent: SupportAgent, testset: list[dict]) -> list[CaseResult]:
    results = []
    for case in testset:
        agent.history = []  # each eval case is independent
        outcome = agent.ask(case["question"])
        results.append(score_case(case, outcome["answer"], outcome["escalated"]))
    return results


def print_report(results: list[CaseResult]):
    table = Table(title="RAG Agent Evaluation")
    table.add_column("Question")
    table.add_column("Result")
    table.add_column("Escalated")
    table.add_column("Matched phrase")

    passed_count = sum(r.passed for r in results)
    for r in results:
        status = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
        table.add_row(r.question, status, str(r.escalated), r.matched_phrase or "-")

    console.print(table)
    console.print(f"\n[bold]{passed_count}/{len(results)} passed "
                   f"({100 * passed_count / len(results):.0f}%)[/bold]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the RAG support agent")
    parser.add_argument("--testset", default="eval/qa_testset.json")
    parser.add_argument("--quiet", action="store_true")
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

    testset = load_testset(args.testset)
    results = run_eval(agent, testset)
    print_report(results)

    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
