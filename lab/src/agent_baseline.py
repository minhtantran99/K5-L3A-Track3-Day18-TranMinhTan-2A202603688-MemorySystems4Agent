from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()
        else:
            self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return agent response and token accounting for one turn."""

        if self.langchain_agent is not None and not self.force_offline:
            # Optional live path fallback
            result = self.langchain_agent.invoke(
                {"messages": [{"role": "user", "content": message}]},
                config={"configurable": {"thread_id": thread_id}},
            )
            messages = result.get("messages", [])
            text = str(getattr(messages[-1], "content", "")) if messages else ""
            session = self.sessions.setdefault(thread_id, SessionState())
            session.messages.append({"role": "user", "content": message})
            turn_prompt = sum(estimate_tokens(m["content"]) for m in session.messages)
            session.messages.append({"role": "assistant", "content": text})
            session.prompt_tokens_processed += turn_prompt
            session.token_usage += estimate_tokens(message) + estimate_tokens(text)
            return {"response": text, "prompt_tokens": turn_prompt, "mode": "live"}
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

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic within-thread baseline reply without cross-thread persistence."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += turn_prompt_tokens

        reply_text = self._generate_thread_reply(session.messages[:-1], message)
        session.messages.append({"role": "assistant", "content": reply_text})

        turn_agent_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        session.token_usage += turn_agent_tokens
        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "agent_tokens": turn_agent_tokens,
            "mode": "offline",
        }

    def _generate_thread_reply(self, prior_messages: list[dict[str, str]], message: str) -> str:
        thread_facts: dict[str, str] = {}
        for msg in prior_messages:
            if msg.get("role") == "user":
                thread_facts.update(extract_profile_updates(msg.get("content", "")))

        lowered = normalize_text(message).casefold()
        is_query = "?" in lowered or any(
            kw in lowered
            for kw in (
                "tên gì",
                "tên mình",
                "là ai",
                "ở đâu",
                "nghề gì",
                "đồ uống",
                "món ăn",
                "nuôi con gì",
                "style trả lời",
                "nhắc lại",
                "tóm tắt",
            )
        )
        if not is_query:
            return "Đã ghi nhận thông tin trong phiên trò chuyện hiện tại."

        parts: list[str] = []
        if any(k in lowered for k in ("tên", "là ai", "tóm tắt")) and "name" in thread_facts:
            parts.append(f"Tên: {thread_facts['name']}")
        if any(k in lowered for k in ("ở đâu", "nơi ở", "còn ở", "đang sống", "nơi mình", "chỗ ở")) and "location" in thread_facts:
            parts.append(f"Nơi ở: {thread_facts['location']}")
        if any(k in lowered for k in ("nghề", "làm gì", "tóm tắt")) and "profession" in thread_facts:
            parts.append(f"Nghề nghiệp: {thread_facts['profession']}")
        if any(k in lowered for k in ("style", "kiểu trả lời")) and "response_style" in thread_facts:
            parts.append(f"Style: {thread_facts['response_style']}")
        if any(k in lowered for k in ("quan tâm", "tóm tắt")) and "interests" in thread_facts:
            parts.append(f"Quan tâm: {thread_facts['interests']}")
        if any(k in lowered for k in ("đồ uống", "uống")) and "favorite_drink" in thread_facts:
            parts.append(f"Đồ uống yêu thích: {thread_facts['favorite_drink']}")
        if any(k in lowered for k in ("món ăn", "ăn")) and "favorite_food" in thread_facts:
            parts.append(f"Món ăn yêu thích: {thread_facts['favorite_food']}")
        if any(k in lowered for k in ("nuôi", "thú cưng", "con gì")) and "pet" in thread_facts:
            parts.append(f"Thú cưng: {thread_facts['pet']}")

        if parts:
            return "; ".join(parts) + "."
        return "Mình chưa có thông tin đó trong phiên trò chuyện này."

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
