from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline config pointing state into `tmp_path` with a low compact threshold."""

    base = load_config(Path(__file__).resolve().parents[3])
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, read, updated, and edited once without cross-user leaks."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("minh_tan") == ""
    assert store.file_size("minh_tan") == 0

    written_path = store.write_text("minh_tan", "Nơi ở: Cần Thơ và Cần Thơ\nNghề: QA engineer\n")
    store.write_text("other_user", "Nơi ở: Hải Phòng\n")

    assert written_path == store.path_for("minh_tan")
    assert store.edit_text("minh_tan", "Cần Thơ", "Vũng Tàu") is True
    assert store.read_text("minh_tan") == "Nơi ở: Vũng Tàu và Cần Thơ\nNghề: QA engineer\n"
    assert store.edit_text("minh_tan", "không có chuỗi này", "X") is False
    assert store.read_text("other_user") == "Nơi ở: Hải Phòng\n"
    assert store.file_size("minh_tan") == len("Nơi ở: Vũng Tàu và Cần Thơ\nNghề: QA engineer\n".encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, preserve recent messages, and keep earlier facts."""

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("thread_alpha", "user", "Mình tên là Minh Tân.")
    for idx in range(8):
        manager.append(
            "thread_alpha",
            "user",
            f"Nhật ký kỹ thuật chi tiết lần {idx}: " + ("kiểm tra compact memory và token budget. " * 8),
        )
    manager.append("thread_alpha", "user", "tin nhắn gần nhất 1")
    manager.append("thread_alpha", "assistant", "tin nhắn gần nhất 2")

    ctx = manager.context("thread_alpha")
    assert manager.compaction_count("thread_alpha") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread_alpha")
    assert ctx["messages"] == [
        {"role": "user", "content": "tin nhắn gần nhất 1"},
        {"role": "assistant", "content": "tin nhắn gần nhất 2"},
    ]
    assert "minh tân" in _norm(str(ctx["summary"]))
    assert manager.compaction_count("thread_beta") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify AdvancedAgent remembers across restarts/threads while BaselineAgent forgets in new threads."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Minh Tân. Mình đang sống ở Quy Nhơn và thích uống trà ô long."
    baseline.reply("tan_sv", "session_1", intro)
    advanced.reply("tan_sv", "session_1", intro)

    assert "minh tân" in _norm(baseline.reply("tan_sv", "session_1", "Mình tên gì?")["response"])
    base_new = baseline.reply("tan_sv", "session_2", "Mình tên gì và đồ uống yêu thích là gì?")["response"]
    assert "minh tân" not in _norm(base_new)
    assert "trà ô long" not in _norm(base_new)

    restarted = AdvancedAgent(cfg, force_offline=True)
    adv_new = restarted.reply("tan_sv", "session_2", "Mình tên gì, đang ở đâu và đồ uống yêu thích là gì?")["response"]
    norm_adv = _norm(adv_new)
    assert "minh tân" in norm_adv
    assert "quy nhơn" in norm_adv
    assert "trà ô long" in norm_adv
    assert restarted.memory_file_size("tan_sv") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt tokens of BaselineAgent vs AdvancedAgent on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        turn = f"Lượt {idx}: " + ("phân tích đánh đổi giữa recall và chi phí prompt trong hệ thống agent dài hạn. " * 8)
        baseline.reply("stress_user", "long_thread", turn)
        advanced.reply("stress_user", "long_thread", turn)

    assert advanced.compaction_count("long_thread") > 0
    assert baseline.compaction_count("long_thread") == 0
    assert 0 < advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")


def test_unseen_correction_and_noise_isolation(tmp_path: Path) -> None:
    """Verify unseen corrections, meeting/joke noise, and per-user isolation outside fixed datasets."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("thao_nguyen", "t1", "Mình tên là Thảo Nguyên. Mình đang sống ở Cần Thơ. Mình làm data analyst.")
    agent.reply("thao_nguyen", "t1", "Mình không còn ở Cần Thơ, giờ chuyển sang sống ở Vũng Tàu.")
    agent.reply("thao_nguyen", "t1", "Singapore chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("thao_nguyen", "t1", "Có lúc mình đùa rằng chuyển sang product designer, nhưng đó chỉ là câu đùa.")
    agent.reply("thao_nguyen", "t1", "Mình không còn làm data analyst nữa, giờ chuyển sang AI engineer.")
    agent.reply("thao_nguyen", "t2", "Mình có đang sống ở Cần Thơ không?")
    agent.reply("khach_khac", "t1", "Mình tên là Hoàng Nam. Mình ở Hải Phòng.")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = _norm(restarted.reply("thao_nguyen", "fresh", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"])
    assert "vũng tàu" in ans and "ai engineer" in ans
    assert "cần thơ" not in ans and "singapore" not in ans and "data analyst" not in ans and "product designer" not in ans
    assert "hoàng nam" not in ans and "hải phòng" not in ans


def test_confidence_threshold_blocks_uncertain_facts(tmp_path: Path) -> None:
    """Bonus B1 check: uncertain updates below threshold are ignored while confident facts persist."""

    strict_cfg = make_config(tmp_path / "strict")
    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    strict_agent.reply("u1", "s1", "Mình đang sống ở Huế.")
    strict_agent.reply("u1", "s1", "Có lẽ mình sẽ chuyển sang sống ở Hải Phòng.")
    ans_strict = _norm(strict_agent.reply("u1", "s2", "Hiện tại mình đang ở đâu?")["response"])
    assert "huế" in ans_strict and "hải phòng" not in ans_strict

    permissive_cfg = replace(make_config(tmp_path / "permissive"), confidence_threshold=0.4)
    permissive_agent = AdvancedAgent(permissive_cfg, force_offline=True)
    permissive_agent.reply("u1", "s1", "Mình đang sống ở Huế.")
    permissive_agent.reply("u1", "s1", "Có lẽ mình sẽ chuyển sang sống ở Hải Phòng.")
    ans_perm = _norm(permissive_agent.reply("u1", "s2", "Hiện tại mình đang ở đâu?")["response"])
    assert "hải phòng" in ans_perm
