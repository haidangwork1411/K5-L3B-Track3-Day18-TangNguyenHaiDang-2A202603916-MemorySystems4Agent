from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
import argparse
import json
import os
import tempfile
import unicodedata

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


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    norm = lambda text: unicodedata.normalize("NFC", text).casefold()
    answer = norm(answer)
    found = sum(norm(item) in answer for item in expected)
    return 1.0 if found == len(expected) else 0.5 if found else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    return 5.0 * recall_points(answer, expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    users = {item["user_id"] for item in conversations}
    before = sum(agent.memory_file_size(user) for user in users)
    threads = []
    recall = []
    quality = []
    for index, conversation in enumerate(conversations):
        user = conversation["user_id"]
        thread = f"training-{index}"
        threads.append(thread)
        for turn in conversation["turns"]:
            agent.reply(user, thread, turn)
        for number, question in enumerate(conversation.get("recall_questions", [])):
            thread = f"recall-{index}-{number}"
            threads.append(thread)
            answer = agent.reply(user, thread, question["question"])["response"]
            expected = question["expected_contains"]
            recall.append(recall_points(answer, expected))
            quality.append(heuristic_quality(answer, expected))
    after = sum(agent.memory_file_size(user) for user in users)
    return BenchmarkRow(
        agent_name, sum(agent.token_usage(t) for t in threads),
        sum(agent.prompt_token_usage(t) for t in threads),
        sum(recall) / len(recall) if recall else 0.0,
        sum(quality) / len(quality) if quality else 0.0,
        after - before, sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    from tabulate import tabulate
    return tabulate(
        [[r.agent_name, r.agent_tokens_only, r.prompt_tokens_processed, r.recall_score,
          r.response_quality, r.memory_growth_bytes, r.compactions] for r in rows],
        headers=["Agent", "Agent tokens only", "Prompt tokens processed", "Cross-session recall",
                 "Response quality", "Memory growth (bytes)", "Compactions"],
        tablefmt="github", floatfmt=".3f",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true", help="Use configured provider; sends lab data and may incur charges")
    modes.add_argument("--smoke-live", action="store_true", help="Send one synthetic message to the configured provider")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as directory:
        previous_state = os.environ.get("LAB_STATE_DIR")
        os.environ["LAB_STATE_DIR"] = str(Path(directory) / "config")
        try:
            config = load_config(root)
        finally:
            if previous_state is None:
                os.environ.pop("LAB_STATE_DIR", None)
            else:
                os.environ["LAB_STATE_DIR"] = previous_state
        if (args.live or args.smoke_live) and not config.live_mode:
            raise SystemExit("Live mode requires LLM_PROVIDER, credentials and LAB_FORCE_OFFLINE disabled.")
        if args.smoke_live:
            agent = UsageTracker(AdvancedAgent(replace(config, state_dir=Path(directory) / "smoke"), force_offline=False))
            result = agent.reply("demo", "smoke", "Xin chào, đây là kiểm tra kết nối.")
            print(f"mode={result['mode']}, provider={config.model.provider}, model={config.model.model_name}, "
                  f"requests={agent.requests}, input_tokens={agent.input_tokens}, "
                  f"output_tokens={agent.output_tokens}, usage_missing={agent.usage_missing}")
            return
        suites = [("Standard", "conversations.json"), ("Long-Context Stress", "advanced_long_context.json")]
        for suite, filename in suites:
            conversations = load_conversations(root / "lab/raw-data" / filename)
            rows = []
            for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
                state = Path(directory) / suite / name
                local_config = replace(config, state_dir=state)
                agent = cls(local_config, force_offline=not args.live)
                if args.live:
                    agent = UsageTracker(agent)
                rows.append(run_agent_benchmark(name, agent, conversations, local_config))
                if args.live:
                    print(f"{suite} / {name}: requests={agent.requests}, input_tokens={agent.input_tokens}, output_tokens={agent.output_tokens}, usage_missing={agent.usage_missing}")
            print(f"## {suite}\n{format_rows(rows)}\n")


class UsageTracker:
    def __init__(self, agent):
        self.agent = agent
        self.requests = self.input_tokens = self.output_tokens = self.usage_missing = 0

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def reply(self, user_id, thread_id, message):
        result = self.agent.reply(user_id, thread_id, message)
        if result.get("mode") != "live":
            raise RuntimeError("Expected a live response; offline fallback is not accepted.")
        self.requests += 1
        usage = result.get("usage_metadata") or {}
        if "input_tokens" not in usage or "output_tokens" not in usage:
            self.usage_missing += 1
        self.input_tokens += int(usage.get("input_tokens") or 0)
        self.output_tokens += int(usage.get("output_tokens") or 0)
        return result


if __name__ == "__main__":
    main()
