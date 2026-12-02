from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LOW_CONFIDENCE_RE = re.compile(
    r"\b(hình như|có lẽ|chưa chắc|đang cân nhắc|có thể sẽ|phân vân|tạm thời)\b",
    re.IGNORECASE,
)
_QUESTION_END_RE = re.compile(
    r"\b(tên gì|làm nghề gì|ở đâu|là gì|con gì|như thế nào|phải không|được không)[.!?]*$"
    r"|\b(có biết|nhắc lại giúp|cho mình hỏi|đâu mới là|hỏi lại về|quay lại hỏi về|nhớ lại xem)\b",
    re.IGNORECASE,
)
_JOKE_SENTENCE_RE = re.compile(r"\b(câu đùa|chỉ là đùa|mình đùa|nói đùa)\b", re.IGNORECASE)
_META_EXAMPLE_RE = re.compile(
    r"\b(như ví dụ cũ|đừng lấy .* làm nơi ở|đừng nói .* nữa|vì đó là thông tin cũ)\b",
    re.IGNORECASE,
)
_NEGATED_LOC_CLAUSE_RE = re.compile(
    r"\b(không còn ở|không sống ở|không ở|không phải nơi ở|chỉ là nơi|đi họp|ra họp|công tác|"
    r"lúc đầu .* nói|trước đó có nhắc|chứ không còn|chứ không phải)\b",
    re.IGNORECASE,
)
_POSITIVE_LOC_CLAUSE_RE = re.compile(
    r"\b(?:hiện(?:\s+tại|\s+đang)?\s+ở|giờ(?:\s+mình)?(?:\s+đang)?\s+ở|đang\s+sống\s+ở|sống\s+ở|"
    r"chuyển\s+(?:sang|về|tới|đến)\s+(?:sống\s+)?ở|nơi\s+ở\s+hiện\s+tại(?:\s+là)?|"
    r"đang\s+làm\s+việc\s+ở|mình\s+(?:vẫn\s+|đang\s+)?ở)\b",
    re.IGNORECASE,
)
_LOCATION_TRANSITION_RE = re.compile(
    r"\b(?:chuyển|cập nhật|đổi)\s+(?:nơi ở\s+)?từ\s+.+?\s+sang\s+(.+?)(?:[,.;!?]|$)",
    re.IGNORECASE,
)
_NEGATED_JOB_CLAUSE_RE = re.compile(
    r"\b(không còn làm|chứ không còn|đừng nói|thông tin cũ|câu đùa|mình đùa|chỉ là đùa|case nghề nghiệp)\b",
    re.IGNORECASE,
)
_NON_ROLE_FIRST_WORDS = {
    "việc",
    "sạch",
    "sai",
    "đúng",
    "gì",
    "bài",
    "lab",
    "demo",
    "benchmark",
    "code",
    "thử",
    "quen",
    "người",
    "một",
    "cho",
    "lại",
    "thêm",
    "hơn",
    "rõ",
    "nghiệp",
    "hiện",
    "mới",
    "cũ",
    "nhé",
    "thì",
    "nếu",
    "của",
    "gồm",
}
_NAME_STOP_WORDS = {"gì", "nào", "ai", "sao", "mình", "bạn", "tôi", "và", "nghề", "nơi", "tuổi", "của", "đây"}


def estimate_tokens(text: str) -> int:
    """Deterministic character-based token estimator shared across agents."""

    normalized = " ".join((text or "").split())
    if not normalized:
        return 0
    return max(1, math.ceil(len(normalized) / 4))


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _clean_captured_phrase(text: str) -> str:
    cleaned = normalize_text(text).strip(" .,:;!?\"'")
    # Trim common Vietnamese trailing particles
    cleaned = re.sub(r"\s+(?:nhé|nha|ạ|đấy|nhỉ|nữa|cả|đâu)$", "", cleaned, flags=re.IGNORECASE).strip(" ,.;:")
    return cleaned


def _split_clauses(sentence: str) -> list[str]:
    parts = re.split(
        r"\s*(?:,|;|\bnhưng\s+thực\s+ra\b|\bnhưng\b|\bchứ\b|\bdù\b|\btuy\s+nhiên\b)\s*",
        sentence,
        flags=re.IGNORECASE,
    )
    return [p.strip() for p in parts if p.strip()]


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` files."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if not raw or ".." in raw or "/" in raw or "\\" in raw or ":" in raw or "\x00" in raw:
            raise ValueError(f"Unsafe or empty user_id: {user_id!r}")
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_") or "user"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        folder = f"{slug}_{digest}"
        root_resolved = self.root_dir.resolve()
        target = (root_resolved / folder / "User.md").resolve()
        if not target.is_relative_to(root_resolved):
            raise ValueError(f"Path escapes profile root for user_id: {user_id!r}")
        return self.root_dir / folder / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        if updated == current:
            return False
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.is_file():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse `- **key**: value` lines from `User.md`."""

        text = self.read_text(user_id)
        facts: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*-\s+\*\*([a-zA-Z0-9_]+)\*\*:\s*(.+?)\s*$", line)
            if match:
                facts[match.group(1)] = match.group(2)
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Merge extracted facts into structured `User.md`, preserving extra notes."""

        if not updates:
            return self.path_for(user_id)
        existing_text = self.read_text(user_id)
        facts = self.read_facts(user_id)
        extra_lines: list[str] = []
        for line in existing_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("# "):
                continue
            if re.match(r"^\s*-\s+\*\*([a-zA-Z0-9_]+)\*\*:\s*(.+?)\s*$", line):
                continue
            extra_lines.append(line)

        changed = False
        for key, value in updates.items():
            clean_val = normalize_text(value)
            if not clean_val:
                continue
            if key in {"response_style", "interests"} and key in facts and facts[key]:
                merged = _merge_list_like_value(facts[key], clean_val)
                if merged != facts[key]:
                    facts[key] = merged
                    changed = True
            elif facts.get(key) != clean_val:
                facts[key] = clean_val
                changed = True

        if not changed and self.path_for(user_id).is_file():
            return self.path_for(user_id)

        lines = [f"# User Profile: {user_id}", ""]
        ordered_keys = [k for k in PROFILE_FIELDS if k in facts] + [k for k in facts if k not in PROFILE_FIELDS]
        for key in ordered_keys:
            lines.append(f"- **{key}**: {facts[key]}")
        if extra_lines:
            lines.append("")
            lines.extend(extra_lines)
        content = "\n".join(lines).rstrip() + "\n"
        return self.write_text(user_id, content)


def _merge_list_like_value(existing: str, incoming: str) -> str:
    existing_parts = [p.strip() for p in re.split(r"[,;]+", existing) if p.strip()]
    incoming_parts = [p.strip() for p in re.split(r"[,;]+", incoming) if p.strip()]
    folded_existing = {_fold(p) for p in existing_parts}
    merged = list(existing_parts)
    for part in incoming_parts:
        part_fold = _fold(part)
        if part_fold not in folded_existing and not any(part_fold in ex for ex in folded_existing):
            merged.append(part)
            folded_existing.add(part_fold)
    return ", ".join(merged)


def _is_question_sentence(sentence: str) -> bool:
    stripped = sentence.strip()
    if not stripped or stripped.endswith("?"):
        return True
    if _QUESTION_END_RE.search(stripped) and not re.search(
        r"\b(tên\s+(?:mình|tôi)?\s*là|đang\s+ở|làm\s+[A-Za-z]|yêu\s+thích\s+là)\b",
        stripped,
        re.IGNORECASE,
    ):
        return True
    return False


def _extract_name(sentence: str) -> str | None:
    patterns = (
        r"\b(?:mình|tôi)\s+tên\s+(?:là\s+)?([^\.,;!?]+)",
        r"\btên\s+(?:của\s+)?(?:mình|tôi)\s+(?:là\s+)?([^\.,;!?]+)",
        r"(?:^|[:;,]\s*)tên\s+(?:là\s+)?([A-ZÀ-Ỹ][^\.,;!?]*)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1)
        raw = re.split(
            r"\s+(?:và|hiện|đang|ở|làm|thích|nhé|nha|ạ|rồi|chứ|nghề|nơi)\b",
            raw,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        candidate = _clean_captured_phrase(raw)
        words = candidate.split()
        if not candidate or len(words) > 5:
            continue
        if _fold(words[0]) in _NAME_STOP_WORDS or _fold(candidate) in _NAME_STOP_WORDS:
            continue
        return candidate
    return None


def _extract_location(sentence: str) -> str | None:
    if _META_EXAMPLE_RE.search(sentence):
        return None
    trans_match = _LOCATION_TRANSITION_RE.search(sentence)
    if trans_match:
        locs = find_known_locations(trans_match.group(1))
        if locs:
            return locs[-1][0]

    best_location: str | None = None
    for clause in _split_clauses(sentence):
        if _NEGATED_LOC_CLAUSE_RE.search(clause):
            continue
        has_positive = bool(_POSITIVE_LOC_CLAUSE_RE.search(clause))
        if not has_positive:
            continue
        known = find_known_locations(clause)
        if known:
            best_location = known[-1][0]
            continue
        # Fallback for cities outside KNOWN_LOCATIONS
        loc_match = re.search(
            r"(?:sống\s+ở|chuyển\s+(?:sang|về|tới|đến)\s+(?:sống\s+)?ở|nơi\s+ở\s+hiện\s+tại\s*(?:là|:)?\s*|hiện\s+(?:đang\s+)?ở)\s+"
            r"([A-ZÀ-Ỹ][A-Za-zÀ-ỹ.\-]+(?:\s+[A-ZÀ-Ỹ][A-Za-zÀ-ỹ.\-]+){0,3})",
            clause,
        )
        if loc_match:
            candidate = _clean_captured_phrase(loc_match.group(1))
            if candidate and _fold(candidate) not in {"đó", "đây", "đâu"}:
                best_location = candidate
    return best_location


def _extract_profession(sentence: str) -> str | None:
    if _META_EXAMPLE_RE.search(sentence):
        return None
    if re.search(r"\b(thông tin nghề nghiệp|hỏi về nghề nghiệp|thông tin ổn định gồm)\b", sentence, re.IGNORECASE):
        return None
    has_joke = bool(_JOKE_SENTENCE_RE.search(sentence))
    best_job: str | None = None
    for clause in _split_clauses(sentence):
        if _NEGATED_JOB_CLAUSE_RE.search(clause):
            continue
        if has_joke and not re.search(
            r"\bnghề(?:\s+nghiệp)?(?:\s+của\s+mình)?(?:\s+hiện\s+tại)?\s+(?:thì\s+)?(?:vẫn\s+)?là\b",
            clause,
            re.IGNORECASE,
        ):
            continue
        patterns = (
            r"\bnghề(?:\s+nghiệp)?(?:\s+của\s+mình)?(?:\s+hiện\s+tại)?(?:\s+thì)?(?:\s+vẫn|\s+mới)?\s+là\s+([A-Za-zÀ-ỹ0-9_+#.-]+(?:\s+[A-Za-zÀ-ỹ0-9_+#.-]+){0,3})",
            r"\b(?:giờ\s+|mình\s+)?chuyển\s+sang\s+(?:làm\s+)?([A-Za-zÀ-ỹ0-9_+#.-]+(?:\s+[A-Za-zÀ-ỹ0-9_+#.-]+){0,3})",
            r"\b(?:đang\s+làm|mình\s+làm|công\s+việc\s+là)\s+([A-Za-zÀ-ỹ0-9_+#.-]+(?:\s+[A-Za-zÀ-ỹ0-9_+#.-]+){0,3})",
            r"(?:^|[:,;]\s*)nghề\s+(?!nghiệp\b)([A-Za-zÀ-ỹ0-9_+#.-]+(?:\s+[A-Za-zÀ-ỹ0-9_+#.-]+){0,3})",
        )
        for pattern in patterns:
            match = re.search(pattern, clause, re.IGNORECASE)
            if not match:
                continue
            raw = match.group(1)
            raw = re.split(
                r"\s+(?:cho|tại|ở|để|với|không|nữa|nhé|nha|ạ|và|cũng)\b",
                raw,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            candidate = _clean_captured_phrase(raw)
            words = candidate.split()
            if not candidate or _fold(words[0]) in _NON_ROLE_FIRST_WORDS:
                continue
            # Avoid picking up a city after "chuyển sang ở Huế"
            if find_known_locations(candidate) and not re.search(r"engineer|manager|developer|analyst|scientist", candidate, re.I):
                continue
            best_job = candidate
    return best_job


def _extract_response_style(sentence: str) -> str | None:
    if not re.search(r"\b(style\s+trả\s+lời|trả\s+lời|câu\s+trả\s+lời|giải\s+thích)\b", sentence, re.IGNORECASE):
        return None
    if not re.search(r"\b(muốn|thích|hãy|nên|ưu\s+tiên|giữ|theo\s+dạng|thành)\b", sentence, re.IGNORECASE):
        return None
    if re.search(r"\b(bắt đầu mơ hồ|thế nào|như thế nào|như mình từng nhắc|style trả lời mình thích)\b", sentence, re.IGNORECASE):
        return None
    traits: list[str] = []
    if re.search(r"\b3\s*bullet\b", sentence, re.IGNORECASE):
        traits.append("3 bullet")
    elif re.search(r"\bbullet\b", sentence, re.IGNORECASE):
        traits.append("bullet ngắn")
    if re.search(r"\b(ngắn\s+gọn|câu\s+trả\s+lời\s+gọn|ngắn\s+và\s+có\s+cấu\s+trúc|đừng\s+lan\s+man)\b", sentence, re.IGNORECASE):
        traits.append("ngắn gọn")
    if re.search(r"\brõ\s+ý\b", sentence, re.IGNORECASE):
        traits.append("rõ ý")
    if re.search(r"\bví\s+dụ\s+(?:thực\s+tế|thực\s+chiến)\b", sentence, re.IGNORECASE):
        match = re.search(r"(ví\s+dụ\s+(?:thực\s+tế|thực\s+chiến))", sentence, re.IGNORECASE)
        traits.append(match.group(1) if match else "ví dụ thực tế")
    if re.search(r"\btrade-?off\b", sentence, re.IGNORECASE):
        traits.append("ưu tiên trade-off")
    if not traits:
        match = re.search(
            r"(?:hãy\s+trả\s+lời|trả\s+lời\s+theo\s+(?:kiểu|dạng)|style\s+trả\s+lời[^:]*?(?:là|:))\s+([^.,;!?]+)",
            sentence,
            re.IGNORECASE,
        )
        if match:
            cand = _clean_captured_phrase(match.group(1))
            if cand and _fold(cand) not in {"mình thích", "gì", "thế nào"}:
                traits.append(cand)
    return ", ".join(traits) if traits else None


def _extract_favorite_drink(sentence: str) -> str | None:
    match = re.search(
        r"\b(?:đồ uống yêu thích(?:\s+của\s+mình)?\s+là|(?:mình\s+)?(?:vẫn|hay|thích)\s+uống)\s+([^.,;!?]+)",
        sentence,
        re.IGNORECASE,
    )
    if not match:
        return None
    raw = re.split(r"\s+(?:như cũ|nhưng|để|mỗi|khi)\b", match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
    candidate = _clean_captured_phrase(raw)
    if not candidate or _fold(candidate) in {"gì", "nào", "đó", "đây"}:
        return None
    return candidate


def _extract_favorite_food(sentence: str) -> str | None:
    patterns = (
        r"\bmón\s+ăn\s+yêu\s+thích(?:\s+của\s+mình)?\s+là\s+([^.,;!?]+)",
        r"\bmón\s+ruột(?:\s+của\s+mình)?\s+là\s+([^.,;!?]+)",
        r"\băn\s+([^.,;!?]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột\b",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if match:
            candidate = _clean_captured_phrase(match.group(1))
            if candidate and _fold(candidate) not in {"gì", "nào", "đó", "đây"}:
                return candidate
    return None


def _extract_pet(sentence: str) -> str | None:
    patterns = (
        r"\bmình\s+nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?([^.,;!?]+)",
        r"\bthú\s+cưng(?:\s+của\s+mình)?\s+là\s+([^.,;!?]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if match:
            raw = re.split(r"\s+(?:vì|để|nhưng)\b", match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
            candidate = _clean_captured_phrase(raw)
            if candidate and _fold(candidate) not in {"gì", "con gì", "nào"}:
                return candidate
    return None


def _extract_interests(sentence: str) -> str | None:
    if re.search(r"\b(câu\s+trả\s+lời|trả\s+lời|style)\b", sentence, re.IGNORECASE) and not re.search(
        r"\b(Python|AI|MLOps|RAG|benchmark|memory|evaluation)\b",
        sentence,
        re.IGNORECASE,
    ):
        return None
    match = re.search(
        r"\b(?:mình\s+(?:vẫn\s+|rất\s+)?thích|mình\s+đang\s+quan\s+tâm(?:\s+nhiều)?\s+(?:đến|tới)|"
        r"mối\s+quan\s+tâm(?:\s+kỹ\s+thuật)?(?:\s+chính)?\s+là)\s+([^.,;!?]+(?:,\s*[^.,;!?]+)*)",
        sentence,
        re.IGNORECASE,
    )
    if not match:
        return None
    raw = match.group(1)
    if re.search(r"\b(cách\s+giải\s+thích|câu\s+trả\s+lời|cách\s+trình\s+bày|trả\s+lời|style)\b", raw, re.IGNORECASE):
        raw = re.split(
            r"\s+(?:và\s+)?(?:cách\s+trình\s+bày|cách\s+giải\s+thích|cách|kiểu|style|trả\s+lời)\b",
            raw,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
    raw = re.sub(r"\s+và\s+", ", ", raw, flags=re.IGNORECASE)
    items: list[str] = []
    for part in raw.split(","):
        cleaned = _clean_captured_phrase(part)
        if not cleaned or len(cleaned) > 50:
            continue
        if re.search(r"^(?:cà phê sữa đá|cà phê|trà|các câu)\b", cleaned, re.IGNORECASE):
            continue
        items.append(cleaned)
    return ", ".join(items) if items else None


def extract_profile_candidates(message: str) -> list[tuple[str, str, float]]:
    """Extract `(field, value, confidence)` candidates from a raw user message."""

    results: list[tuple[str, str, float]] = []
    for sentence in split_sentences(message):
        if _is_question_sentence(sentence):
            continue
        confidence = 0.45 if _LOW_CONFIDENCE_RE.search(sentence) else 0.92
        extractors = (
            ("name", _extract_name),
            ("location", _extract_location),
            ("profession", _extract_profession),
            ("response_style", _extract_response_style),
            ("favorite_drink", _extract_favorite_drink),
            ("favorite_food", _extract_favorite_food),
            ("pet", _extract_pet),
            ("interests", _extract_interests),
        )
        for field_name, fn in extractors:
            val = fn(sentence)
            if val:
                results.append((field_name, val, confidence))
    return results


def extract_profile_updates_above(message: str, min_confidence: float = 0.7) -> dict[str, str]:
    """Convert raw user text into stable profile facts above `min_confidence`."""

    updates: dict[str, str] = {}
    for field_name, value, confidence in extract_profile_candidates(message):
        if confidence < min_confidence:
            continue
        if field_name in {"response_style", "interests"} and field_name in updates:
            updates[field_name] = _merge_list_like_value(updates[field_name], value)
        else:
            updates[field_name] = value
    return updates


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts above confidence threshold."""

    return extract_profile_updates_above(message, min_confidence=0.7)


def _condense_text(text: str, max_chars: int = 110) -> str:
    clean = normalize_text(text)
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a bounded, fact-preserving summary of older messages."""

    if not messages:
        return ""
    fact_lines: list[str] = []
    topic_lines: list[str] = []
    seen_prefixes: set[str] = set()

    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        prefix_key = _fold(content[:60])
        has_fact = role == "user" and bool(extract_profile_updates(content))
        if has_fact:
            # Keep short sentences carrying facts intact so repeated compactions preserve them
            fact_sents = [s for s in split_sentences(content) if extract_profile_updates(s)]
            snippet = _condense_text(" ".join(fact_sents) or content, max_chars=140)
            line = f"- [{role}] {snippet}"
            if _fold(line) not in seen_prefixes:
                fact_lines.append(line)
                seen_prefixes.add(_fold(line))
        elif prefix_key not in seen_prefixes:
            seen_prefixes.add(prefix_key)
            topic_lines.append(f"- [{role}] {_condense_text(content, max_chars=95)}")

    combined = fact_lines[:max_items]
    remaining = max(0, max_items - len(combined))
    if remaining:
        combined.extend(topic_lines[-remaining:])
    return "\n".join(combined)


@dataclass
class CompactMemoryManager:
    """Manage per-thread recent messages and bounded compact summaries."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary = str(entry["summary"])
        total_tokens = estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in messages)
        if total_tokens > self.threshold_tokens and len(messages) > self.keep_messages:
            if self.keep_messages > 0:
                older = messages[:-self.keep_messages]
                recent = messages[-self.keep_messages:]
            else:
                older = list(messages)
                recent = []
            entry["summary"] = self._merge_summary(summary, older)
            entry["messages"] = recent
            entry["compactions"] = int(entry["compactions"]) + 1

    def _merge_summary(self, existing_summary: str, older_messages: list[dict[str, str]]) -> str:
        fact_lines: list[str] = []
        topic_lines: list[str] = []
        seen_fact_keys: set[str] = set()
        seen_topic_prefixes: set[str] = set()

        def _classify_line(line: str) -> None:
            stripped = line.strip()
            if not stripped:
                return
            body = re.sub(r"^-\s*\[[^\]]+\]\s*", "", stripped)
            if extract_profile_updates(body):
                key = _fold(stripped)
                if key not in seen_fact_keys:
                    seen_fact_keys.add(key)
                    fact_lines.append(stripped)
            else:
                prefix = _fold(body[:60])
                if prefix not in seen_topic_prefixes:
                    seen_topic_prefixes.add(prefix)
                    topic_lines.append(stripped)

        for line in existing_summary.splitlines():
            _classify_line(line)

        new_summary = summarize_messages(older_messages, max_items=6)
        for line in new_summary.splitlines():
            _classify_line(line)

        kept = fact_lines[:6] + topic_lines[-3:]
        return "\n".join(kept)

    def context(self, thread_id: str) -> dict[str, object]:
        entry = self.state.get(thread_id)
        if not entry:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in entry["messages"]],  # type: ignore[index]
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        entry = self.state.get(thread_id)
        if not entry:
            return 0
        return int(entry["compactions"])
