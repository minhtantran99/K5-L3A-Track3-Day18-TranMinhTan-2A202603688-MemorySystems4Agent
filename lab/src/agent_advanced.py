from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    extract_profile_updates_above,
)
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session recent memory + persistent `User.md` + compact memory."""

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
        self._thread_keys: dict[str, list[str]] = {}

        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()
        else:
            self.langchain_agent = None

    def _scope_thread(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        keys = self._thread_keys.setdefault(thread_id, [])
        if scoped not in keys:
            keys.append(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and optional live mode."""

        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        scoped = self._scope_thread(user_id, thread_id)
        updates = self._extract_confident_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)
        self.compact_memory.append(scoped, "user", message)
        turn_prompt = self._estimate_prompt_context_tokens(user_id, scoped)
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped)
        prompt_parts = [f"Hồ sơ người dùng:\n{profile_text}" if profile_text else ""]
        if ctx["summary"]:
            prompt_parts.append(f"Tóm tắt lịch sử:\n{ctx['summary']}")
        prompt_parts.append(f"Câu hỏi hiện tại: {message}")
        result = self.langchain_agent.invoke("\n\n".join(p for p in prompt_parts if p))
        reply_text = str(getattr(result, "content", result))
        self.compact_memory.append(scoped, "assistant", reply_text)
        self.thread_tokens[scoped] = self.thread_tokens.get(scoped, 0) + estimate_tokens(message) + estimate_tokens(reply_text)
        self.thread_prompt_tokens[scoped] = self.thread_prompt_tokens.get(scoped, 0) + turn_prompt
        return {"response": reply_text, "prompt_tokens": turn_prompt, "mode": "live"}

    def token_usage(self, thread_id: str) -> int:
        keys = self._thread_keys.get(thread_id)
        if not keys:
            return self.thread_tokens.get(thread_id, 0)
        return sum(self.thread_tokens.get(k, 0) for k in keys)

    def prompt_token_usage(self, thread_id: str) -> int:
        keys = self._thread_keys.get(thread_id)
        if not keys:
            return self.thread_prompt_tokens.get(thread_id, 0)
        return sum(self.thread_prompt_tokens.get(k, 0) for k in keys)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_keys.get(thread_id)
        if not keys:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(k) for k in keys)

    def _extract_confident_updates(self, message: str) -> dict[str, str]:
        threshold = getattr(self.config, "confidence_threshold", 0.7)
        return extract_profile_updates_above(message, min_confidence=threshold)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline advanced path: extract -> persist -> append -> measure -> reply."""

        scoped = self._scope_thread(user_id, thread_id)
        updates = self._extract_confident_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        self.compact_memory.append(scoped, "user", message)
        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, scoped)

        reply_text = self._offline_response(user_id, scoped, message)
        self.compact_memory.append(scoped, "assistant", reply_text)

        turn_agent_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        self.thread_tokens[scoped] = self.thread_tokens.get(scoped, 0) + turn_agent_tokens
        self.thread_prompt_tokens[scoped] = self.thread_prompt_tokens.get(scoped, 0) + turn_prompt_tokens

        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "agent_tokens": turn_agent_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate context carried into one turn: User.md + summary + kept recent messages."""

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        summary = str(ctx.get("summary", ""))
        messages = ctx.get("messages", [])
        return (
            estimate_tokens(profile_text)
            + estimate_tokens(summary)
            + sum(estimate_tokens(m.get("content", "")) for m in messages)  # type: ignore[union-attr]
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Generate deterministic response from User.md, compact summary, and recent messages."""

        facts = self.profile_store.read_facts(user_id)
        if not facts:
            raw_profile = self.profile_store.read_text(user_id)
            if raw_profile:
                facts.update(extract_profile_updates(raw_profile))

        ctx = self.compact_memory.context(thread_id)
        summary = str(ctx.get("summary", ""))
        recent_messages = ctx.get("messages", [])
        if not facts and summary:
            facts.update(extract_profile_updates(summary))
        for msg in recent_messages:  # type: ignore[union-attr]
            if msg.get("role") == "user":
                for k, v in extract_profile_updates(msg.get("content", "")).items():
                    facts.setdefault(k, v)

        lowered = normalize_text(message).casefold()
        is_query = "?" in lowered or any(
            kw in lowered
            for kw in (
                "tên gì",
                "tên mình",
                "là ai",
                "ở đâu",
                "nơi ở",
                "nghề",
                "công việc",
                "đồ uống",
                "món ăn",
                "nuôi",
                "thú cưng",
                "con gì",
                "style",
                "kiểu trả lời",
                "quan tâm",
                "nhắc lại",
                "tóm tắt",
                "mô tả ngắn",
            )
        )

        if not is_query:
            if "3 bullet" in facts.get("response_style", "").casefold():
                return "- Đã cập nhật ghi nhớ dài hạn.\n- Tiếp tục theo dõi ngữ cảnh phiên.\n- Giữ phản hồi gọn và rõ trade-off."
            return "Đã ghi nhận thông tin và cập nhật bộ nhớ dài hạn."

        items: list[str] = []
        is_summary = any(k in lowered for k in ("tóm tắt", "mô tả ngắn", "là ai"))

        if (is_summary or any(k in lowered for k in ("tên",))) and "name" in facts:
            items.append(f"Tên: {facts['name']}")
        if (
            is_summary
            or any(k in lowered for k in ("ở đâu", "nơi ở", "còn ở", "sống ở", "đang sống", "nơi mình", "chỗ ở", "đâu mới là"))
        ) and "location" in facts:
            items.append(f"Nơi ở hiện tại: {facts['location']}")
        if (is_summary or any(k in lowered for k in ("nghề", "công việc", "làm gì"))) and "profession" in facts:
            items.append(f"Nghề nghiệp hiện tại: {facts['profession']}")
        if any(k in lowered for k in ("style", "kiểu trả lời", "cách trả lời")) and "response_style" in facts:
            items.append(f"Style trả lời: {facts['response_style']}")
        if (is_summary or any(k in lowered for k in ("quan tâm", "kỹ thuật", "sở thích"))) and "interests" in facts:
            items.append(f"Quan tâm kỹ thuật: {facts['interests']}")
        if any(k in lowered for k in ("đồ uống", "uống")) and "favorite_drink" in facts:
            items.append(f"Đồ uống yêu thích: {facts['favorite_drink']}")
        if any(k in lowered for k in ("món ăn", "ăn")) and "favorite_food" in facts:
            items.append(f"Món ăn yêu thích: {facts['favorite_food']}")
        if any(k in lowered for k in ("nuôi", "thú cưng", "con gì")) and "pet" in facts:
            items.append(f"Thú cưng: {facts['pet']}")

        if not items and facts:
            # Fallback to current known profile summary if query didn't match specific field keywords
            for k in ("name", "location", "profession", "response_style"):
                if k in facts:
                    items.append(f"{k}: {facts[k]}")

        if not items:
            return "Hiện tại hồ sơ chưa có thông tin để trả lời câu hỏi này."

        if "3 bullet" in facts.get("response_style", "").casefold() and len(items) >= 2:
            bullets = items[:3]
            if len(items) > 3:
                bullets[2] = "; ".join(items[2:])
            return "\n".join(f"- {b}" for b in bullets)
        return "; ".join(items) + "."

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
