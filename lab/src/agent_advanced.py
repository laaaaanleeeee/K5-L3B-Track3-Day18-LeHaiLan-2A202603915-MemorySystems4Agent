from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_baseline import SYSTEM_PROMPT, compose_offline_response
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B — ba lớp memory:

    1. within-session memory: recent messages của thread (trong `CompactMemoryManager`)
    2. persistent `User.md`: fact ổn định của từng user, đọc lại được sau khi tạo instance mới
    3. compact memory: phần lịch sử cũ được nén thành summary khi thread dài

    Thread được khoá nội bộ theo cặp (user_id, thread_id) để hai user dùng trùng tên thread
    không thấy lịch sử của nhau; các counter công khai vẫn tính theo `thread_id`.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # thread_id -> các khoá nội bộ (user_id, thread_id) đã dùng thread đó
        self._thread_keys: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    # ---- public API ---------------------------------------------------------------------

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả `{"response": str, "prompt_tokens": int, "mode": str, "profile_updates": dict}`."""

        # Live mode là bonus; core luôn chạy offline.
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, []))

    # ---- internals ----------------------------------------------------------------------

    def _memory_key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}\x1f{thread_id}"
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return key

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._memory_key(user_id, thread_id)

        # 1-2. Trích fact ổn định và ghi vào User.md (correction thay fact cũ; câu hỏi/nhiễu bị bỏ).
        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # 3. Append user message (có thể kích hoạt compact).
        self.compact_memory.append(key, "user", message)

        # 4. Đo prompt thực sự dùng ở lượt này: system + User.md + summary + recent (+ user hiện tại 1 lần).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id, message)

        # 5. Sinh câu trả lời từ hồ sơ bền vững.
        response = self._offline_response(user_id, thread_id, message, learned=updates)

        # 6. Append assistant + cộng counter.
        self.compact_memory.append(key, "assistant", response)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )

        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline", "profile_updates": updates}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str, message: str | None = None) -> int:
        """Ước lượng context đưa vào một lượt: system + `User.md` + summary + recent messages.

        Message hiện tại đã nằm trong recent sau khi append; chỉ cộng riêng nếu nó đã bị nén
        mất khỏi recent (trường hợp `keep_messages = 0`), để luôn được tính đúng một lần.
        """

        context = self.compact_memory.context(self._memory_key(user_id, thread_id))
        messages = context["messages"]
        total = estimate_tokens(SYSTEM_PROMPT)
        total += estimate_tokens(self.profile_store.read_text(user_id))
        total += estimate_tokens(context["summary"])
        total += sum(estimate_tokens(m["content"]) for m in messages)
        if message is not None and not (messages and messages[-1] == {"role": "user", "content": message}):
            total += estimate_tokens(message)
        return total

    def _offline_response(
        self, user_id: str, thread_id: str, message: str, learned: dict[str, str] | None = None
    ) -> str:
        """Trả lời xác định dựa trên hồ sơ bền vững `User.md`.

        Hồ sơ đã được cập nhật ở bước 1-2 nên luôn chứa fact mới nhất (kể cả từ tin nhắn
        hiện tại). Chỉ trả lời bằng fact hiện tại, không nhắc giá trị đã bị đính chính.
        """

        facts = self.profile_store.facts(user_id)
        return compose_offline_response(message, facts, learned)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
