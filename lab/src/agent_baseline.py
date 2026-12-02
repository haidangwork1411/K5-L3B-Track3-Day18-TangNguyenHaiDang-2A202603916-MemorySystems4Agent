from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import re

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model, message_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def requested_fields(message: str) -> set[str]:
    patterns = {
        "name": r"\btên\b",
        "location": r"\b(?:ở|sống|nơi ở|chỗ ở|địa điểm cư trú)\b",
        "profession": r"\b(?:nghề|nghề nghiệp|công việc|việc làm|làm nghề|làm gì)\b",
        "response_style": r"\b(?:style|phong cách|cách trả lời|kiểu trả lời|trả lời)\b",
        "interests": r"\b(?:sở thích|mối quan tâm|quan tâm|thích gì|thích những gì)\b",
        "favorite_drink": r"\b(?:đồ uống|thức uống|uống gì|uống yêu thích)\b",
        "favorite_food": r"\b(?:món ăn|đồ ăn|ăn gì|món yêu thích)\b",
        "pet": r"\b(?:thú cưng|con vật|nuôi con|con gì|nuôi)\b",
    }
    return {key for key, pattern in patterns.items() if re.search(pattern, message, re.I)}


def offline_answer(facts: dict[str, str], message: str) -> str:
    if "?" not in message and not re.search(r"\b(?:nhắc lại|tóm tắt|cho biết)\b", message, re.I):
        return "Đã ghi nhận."
    fields = requested_fields(message)
    if not fields and re.search(r"\b(?:tóm tắt|thông tin (?:của|về)|mình là ai|biết .* là ai)\b", message, re.I):
        fields = set(facts)
    selected = {key: value for key, value in facts.items() if key in fields}
    missing = sorted(fields - selected.keys())
    parts = [f"{key}: {value}" for key, value in selected.items()]
    if missing:
        parts.append("Chưa biết: " + ", ".join(missing))
    return "; ".join(parts) if parts else "Mình chưa có thông tin phù hợp."


class BaselineAgent:
    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if not self.force_offline and self.config.live_mode:
            session = self.sessions.get(thread_id, SessionState())
            prompt_messages = session.messages + [{"role": "user", "content": message}]
            prompt = sum(estimate_tokens(m["content"]) for m in prompt_messages)
            try:
                if self.langchain_agent is None:
                    self.langchain_agent = self._maybe_build_langchain_agent()
                result = self.langchain_agent.invoke([(m["role"], m["content"]) for m in prompt_messages])
                answer = message_text(result)
            except Exception:
                raise RuntimeError("Live provider request failed; check provider configuration.") from None
            session.messages.extend([{"role": "user", "content": message}, {"role": "assistant", "content": answer}])
            self.sessions[thread_id] = session
            session.token_usage += estimate_tokens(message) + estimate_tokens(answer)
            session.prompt_tokens_processed += prompt
            return {"response": answer, "mode": "live", "prompt_tokens": prompt,
                    "usage_metadata": getattr(result, "usage_metadata", None)}
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.sessions[thread_id].token_usage if thread_id in self.sessions else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.sessions[thread_id].prompt_tokens_processed if thread_id in self.sessions else 0

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt = sum(estimate_tokens(m["content"]) for m in session.messages)
        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts.update(extract_profile_updates(item["content"]))
        answer = offline_answer(facts, message)
        session.messages.append({"role": "assistant", "content": answer})
        session.token_usage += estimate_tokens(message) + estimate_tokens(answer)
        session.prompt_tokens_processed += prompt
        return {"response": answer, "prompt_tokens": prompt, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
