from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    estimate_tokens,
    extract_profile_updates,
    is_question,
    merge_profile_facts,
)
from model_provider import build_chat_model
from vi_text import normalize_text, split_sentences

# System prompt dùng chung cho cả hai agent; được tính vào prompt tokens ở MỖI lượt.
SYSTEM_PROMPT = "Bạn là trợ lý tiếng Việt. Trả lời ngắn gọn, đúng fact hiện tại của người dùng."

# ---------------------------------------------------------------------------
# Bộ sinh câu trả lời offline xác định — dùng chung cho Baseline và Advanced, để hai agent
# chỉ khác nhau ở NGUỒN fact (lịch sử trong thread vs hồ sơ bền vững + summary), không khác
# nhau ở cách trả lời.
# ---------------------------------------------------------------------------

# Từ khoá nhận biết câu hỏi đang hỏi field nào.
_FIELD_QUERIES: dict[str, re.Pattern[str]] = {
    "name": re.compile(r"\btên\b|là ai", re.IGNORECASE),
    "location": re.compile(r"ở đâu|nơi ở|\bsống\b|đang ở|còn ở",re.IGNORECASE),
    "profession": re.compile(r"nghề|làm gì|công việc|là ai", re.IGNORECASE),
    "response_style": re.compile(r"style|kiểu trả lời|trả lời như thế nào|cách trả lời", re.IGNORECASE),
    "interests": re.compile(r"quan tâm|sở thích|thích gì|là ai", re.IGNORECASE),
    "favorite_drink": re.compile(r"\buống\b", re.IGNORECASE),
    "favorite_food": re.compile(r"\bmón\b|\băn\b", re.IGNORECASE),
    "pet": re.compile(r"\bnuôi\b|thú cưng|con gì", re.IGNORECASE),
}
_RECALL_REQUEST = re.compile(r"nhắc lại|cho mình biết|tóm tắt|kể lại|nhớ lại", re.IGNORECASE)

_ACK_LABELS = {
    "name": "tên",
    "location": "nơi ở",
    "profession": "nghề nghiệp",
    "response_style": "style trả lời",
    "interests": "mối quan tâm",
    "favorite_drink": "đồ uống",
    "favorite_food": "món ăn",
    "pet": "thú cưng",
}


def facts_from_messages(messages: list[dict[str, str]]) -> dict[str, str]:
    """Trích fact từ các tin nhắn user theo thứ tự (fact sau thay fact trước)."""

    facts: dict[str, str] = {}
    for message in messages:
        if message.get("role") == "user":
            facts = merge_profile_facts(facts, extract_profile_updates(message.get("content", "")))
    return facts


def is_recall_request(message: str) -> bool:
    sentences = split_sentences(message)
    return any(is_question(s) for s in sentences) or bool(_RECALL_REQUEST.search(normalize_text(message)))


def asked_fields(message: str) -> list[str]:
    text = normalize_text(message)
    return [key for key, pattern in _FIELD_QUERIES.items() if pattern.search(text)]


def compose_offline_response(message: str, facts: dict[str, str], learned: dict[str, str] | None = None) -> str:
    """Sinh câu trả lời offline, xác định.

    - Câu hỏi / yêu cầu nhắc lại: trả lời đúng các field được hỏi bằng fact hiện tại;
      field chưa biết thì nói rõ là chưa có thông tin (không đoán, không nhắc giá trị cũ).
    - Câu khẳng định: xác nhận ngắn những loại thông tin vừa ghi nhận.
    """

    if is_recall_request(message):
        fields = asked_fields(message)
        if not fields:
            return "Mình chưa rõ bạn muốn hỏi thông tin nào, bạn nói cụ thể hơn giúp mình nhé."
        known = [f"{PROFILE_FIELDS[k]}: {facts[k]}" for k in fields if facts.get(k)]
        unknown = [_ACK_LABELS[k] for k in fields if not facts.get(k)]
        parts = []
        if known:
            parts.append(". ".join(known) + ".")
        if unknown:
            parts.append("Mình chưa có thông tin về " + ", ".join(unknown) + " của bạn.")
        return " ".join(parts)

    if learned:
        return "Đã ghi nhận " + ", ".join(_ACK_LABELS.get(k, k) for k in learned) + " của bạn."
    return "Mình đã nghe, bạn cứ tiếp tục nhé."


# ---------------------------------------------------------------------------
# Baseline agent
# ---------------------------------------------------------------------------


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A — chỉ có within-session memory.

    - Lịch sử nằm trong RAM, tách theo `thread_id`; thread mới bắt đầu rỗng.
    - Không ghi `User.md`, nên user ID không giúp mang fact sang thread khác.
    - Mỗi lượt đưa TOÀN BỘ lịch sử thread vào prompt -> prompt tăng tuyến tính theo lượt.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả `{"response": str, "prompt_tokens": int, "mode": str}`.

        `user_id` không được dùng để nhớ: Baseline không có persistent memory.
        """

        # Live mode là bonus; core luôn chạy offline.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _prompt_tokens(self, session: SessionState) -> int:
        """Prompt của lượt này = system + toàn bộ lịch sử thread (đã gồm user hiện tại 1 lần)."""

        return estimate_tokens(SYSTEM_PROMPT) + sum(estimate_tokens(m["content"]) for m in session.messages)

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())

        # 1. Append user message vào lịch sử của thread.
        session.messages.append({"role": "user", "content": message})
        # 2. Đo prompt thực sự đưa vào lượt này.
        prompt_tokens = self._prompt_tokens(session)
        # 3. Fact chỉ lấy từ lịch sử CỦA THREAD NÀY.
        facts = facts_from_messages(session.messages)
        learned = extract_profile_updates(message)
        response = compose_offline_response(message, facts, learned)
        # 4. Append assistant + cộng counter.
        session.messages.append({"role": "assistant", "content": response})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)

        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
