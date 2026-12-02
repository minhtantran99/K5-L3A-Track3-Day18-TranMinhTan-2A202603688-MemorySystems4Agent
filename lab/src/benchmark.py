from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    normalized_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in normalized_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality score in [0, 5] for offline evaluation.

    Formula:
        quality = min(5.0, 3.0 * recall_points(answer, expected) + length_score + substance_score)
    where:
        - length_score: 1.0 for 4..120 words, 0.5 for non-empty outside that range, 0.0 for empty
        - substance_score: 1.0 if answer is substantive (not an unknown/refusal reply), else 0.0
    """

    stripped = (answer or "").strip()
    if not stripped:
        return 0.0
    recall = recall_points(stripped, expected)
    words = stripped.split()
    length_score = 1.0 if 4 <= len(words) <= 120 else 0.5
    lowered = _norm(stripped)
    is_refusal = any(
        phrase in lowered
        for phrase in ("chưa có thông tin", "không biết", "chưa có dữ liệu")
    )
    substance_score = 0.0 if is_refusal else 1.0
    return round(min(5.0, 3.0 * recall + length_score + substance_score), 4)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations using isolated recall threads."""

    user_ids = sorted({str(conv["user_id"]) for conv in conversations})
    initial_memory = sum(agent.memory_file_size(uid) for uid in user_ids)

    thread_ids: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"{agent_name}::train::{conv_idx}::{conv_id}"
        thread_ids.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_idx, question_item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{agent_name}::recall::{conv_idx}::{conv_id}::{q_idx}"
            thread_ids.append(recall_thread)
            result = agent.reply(user_id, recall_thread, str(question_item["question"]))
            answer = str(result.get("response", ""))
            expected = list(question_item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in thread_ids)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in thread_ids)
    compactions = sum(agent.compaction_count(tid) for tid in thread_ids)
    final_memory = sum(agent.memory_file_size(uid) for uid in user_ids)
    memory_growth_bytes = final_memory - initial_memory

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored Markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.3f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites offline in clean state."""

    root = Path(__file__).resolve().parents[2]
    base_config = load_config(root)

    suites = [
        (
            "Standard Benchmark (conversations.json)",
            load_conversations(root / "lab/raw-data/conversations.json"),
        ),
        (
            "Long-Context Stress Benchmark (advanced_long_context.json)",
            load_conversations(root / "lab/raw-data/advanced_long_context.json"),
        ),
    ]

    for title, conversations in suites:
        with tempfile.TemporaryDirectory() as tmp_dir:
            suite_state = Path(tmp_dir)
            suite_config = replace(base_config, state_dir=suite_state)
            baseline = BaselineAgent(suite_config, force_offline=True)
            advanced = AdvancedAgent(suite_config, force_offline=True)
            rows = [
                run_agent_benchmark("Baseline", baseline, conversations, suite_config),
                run_agent_benchmark("Advanced", advanced, conversations, suite_config),
            ]
            print(f"=== {title} ===")
            print(format_rows(rows))
            print()


if __name__ == "__main__":
    main()
