from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from urllib.parse import quote

from vi_text import normalize_text, split_sentences

PROFILE_FIELDS = {
    "name": "Tên", "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại", "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật", "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích", "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    length = len(text.strip())
    return (length + 3) // 4 if length else 0


@dataclass
class UserProfileStore:
    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id or user_id in {".", ".."} or any(c in user_id for c in "/\\:\x00"):
            raise ValueError("Unsafe user ID")
        encoded = quote(user_id, safe="")
        path = self.root_dir / encoded / "User.md"
        if not path.resolve().is_relative_to(self.root_dir.resolve()):
            raise ValueError("Profile path escapes root")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.is_file() else 0


def extract_profile_updates(message: str) -> dict[str, str]:
    updates: dict[str, str] = {}
    patterns = {
        "name": r"(?:(?:mình|tôi|tớ)\s+tên(?:\s+là)?|tên\s+(?:mình|tôi|tớ)\s+là)\s+([^,.;!?]+)",
        "location": r"\b(?:đang\s+)?(?:chuyển sang\s+)?(?:sống|ở)\s+(?:ở\s+)?([^,.;!?]+)",
        "profession": r"\b(?:làm(?:\s+việc\s+như)?|nghề(?: nghiệp)?(?:\s+của mình)?(?:\s+vẫn)?\s+là|chuyển sang(?!\s+(?:sống|ở)))\s+([^,.;!?]+)",
        "favorite_drink": r"(?:đồ uống yêu thích|thức uống yêu thích)\s+là\s+([^,.;!?]+)",
        "favorite_food": r"(?:món ăn yêu thích|món yêu thích)\s+là\s+([^,.;!?]+)",
        "pet": r"(?:nuôi)\s+([^,.;!?]+)",
        "interests": r"(?:mình|tôi)\s+(?:rất\s+)?thích\s+([^.;!?]+)",
        "response_style": r"(?:trả lời|câu trả lời)\s+([^,.;!?]+)",
    }
    for sentence in split_sentences(normalize_text(message)):
        if "?" in sentence or re.search(r"\b(?:có phải|phải không|chỉ là câu đùa|chỉ là nơi|không sống ở|đừng lấy|nhắc lại|tóm tắt|cho biết)\b", sentence, re.I):
            continue
        for key, pattern in patterns.items():
            matches = list(re.finditer(pattern, sentence, re.I))
            if not matches:
                continue
            match = matches[-1]
            before = sentence[max(0, match.start() - 18):match.start()].casefold()
            if re.search(r"(?:không còn|không|chưa)\s*$", before):
                continue
            if key in {"location", "profession"}:
                prefix = sentence[max(0, match.start() - 50):match.start()].casefold()
                if not re.search(r"\b(?:mình|tôi|tớ)\b", prefix) and not re.match(r"nghề", match.group(0), re.I):
                    continue
                if re.search(r"\b(?:không được|đừng|phải|nên|có thể)\s*$", prefix):
                    continue
            value = match.group(1).strip()
            value = re.split(r"\s+(?:chứ không|nhưng|và đang|cho một|cho startup|nữa\b|mỗi ngày)\b", value, maxsplit=1, flags=re.I)[0].strip()
            if key == "location":
                value = re.sub(r"^(?:hiện tại|bây giờ)\s+(?:là\s+)?", "", value, flags=re.I)
                value = re.split(r"\s+(?:dù|để|trong giai đoạn|bởi vì|vì|chứ|nhưng)\b", value, maxsplit=1, flags=re.I)[0].strip()
            if key == "profession" and re.search(r"^(?:đúng|sai|việc|gì|ở|sống|tại|với|cho|của|cách)\b", value, re.I):
                continue
            if key == "location" and re.search(r"^(?:đâu|đó|hiện tại|đây|đấy|nhà|gì|đã|được|sẽ)\b", value, re.I):
                continue
            if key == "name" and re.search(r"^(?:ai|gì|một|người)\b", value, re.I):
                continue
            if value and len(value) <= 100:
                updates[key] = value
    return updates


def extract_confident_updates(message: str, threshold: float) -> dict[str, str]:
    """Filter uncertain statements using an uncalibrated rule-based confidence."""
    updates: dict[str, str] = {}
    for sentence in split_sentences(normalize_text(message)):
        confidence = 0.4 if re.search(r"\b(?:có lẽ|có thể|hình như|không chắc|chắc là)\b", sentence, re.I) else 0.9
        if confidence >= threshold:
            updates.update(extract_profile_updates(sentence))
    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    facts: dict[str, str] = {}
    excerpts: list[str] = []
    for message in messages:
        content = message.get("content", "")
        if message.get("role") == "summary":
            for line in content.splitlines():
                key, separator, value = line.partition(": ")
                if separator and key in PROFILE_FIELDS:
                    facts[key] = value
                elif line and len(excerpts) < max_items:
                    excerpts.append(line[:100])
            continue
        facts.update(extract_profile_updates(content))
        if content and len(excerpts) < max_items:
            excerpt = normalize_text(content)[:100]
            if excerpt not in excerpts:
                excerpts.append(excerpt)
    parts = [f"{key}: {value}" for key, value in facts.items()]
    parts.extend(excerpts[:max(0, max_items - len(parts))])
    return "\n".join(parts)


@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        ctx = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages = ctx["messages"]
        messages.append({"role": role, "content": content})
        total = estimate_tokens(ctx["summary"]) + sum(estimate_tokens(m["content"]) for m in messages)
        keep = max(0, self.keep_messages)
        if total > self.threshold_tokens and len(messages) > keep:
            split = len(messages) - keep
            old = messages[:split]
            previous = ctx["summary"]
            inputs = ([{"role": "summary", "content": previous}] if previous else []) + old
            ctx["summary"] = summarize_messages(inputs)
            ctx["messages"] = messages[split:]
            ctx["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        ctx = self.state.get(thread_id, {"messages": [], "summary": "", "compactions": 0})
        return {"messages": [dict(m) for m in ctx["messages"]], "summary": ctx["summary"], "compactions": ctx["compactions"]}

    def compaction_count(self, thread_id: str) -> int:
        return int(self.context(thread_id)["compactions"])
