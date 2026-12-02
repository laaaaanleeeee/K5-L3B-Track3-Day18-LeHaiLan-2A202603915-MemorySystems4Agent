from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, threshold: int = 80, keep: int = 2):
    """Config cô lập: state nằm trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=threshold,
        compact_keep_messages=keep,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md: tạo, đọc lại sau instance mới, edit đúng 1 lần, correction có cấu trúc, tách user, chặn path."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("minh_thu") == ""
    assert store.file_size("minh_thu") == 0

    path = store.write_text("minh_thu", "Cần Thơ, Cần Thơ")
    assert path == store.path_for("minh_thu") and path.name == "User.md"
    assert store.edit_text("minh_thu", "Cần Thơ", "Quy Nhơn") is True
    assert store.read_text("minh_thu") == "Quy Nhơn, Cần Thơ"  # chỉ thay lần đầu
    assert store.edit_text("minh_thu", "Hải Phòng", "x") is False
    assert store.read_text("minh_thu") == "Quy Nhơn, Cần Thơ"  # không tìm thấy -> không đổi
    assert store.file_size("minh_thu") == len("Quy Nhơn, Cần Thơ".encode("utf-8"))

    # Fact có cấu trúc: correction thay giá trị cũ, list field được gộp.
    store.upsert_facts("bao", {"location": "Cần Thơ", "interests": "Rust"})
    store.upsert_facts("bao", {"location": "Quy Nhơn", "interests": "Kubernetes"})
    reopened = UserProfileStore(tmp_path / "profiles")
    facts = reopened.facts("bao")
    assert facts["location"] == "Quy Nhơn"
    assert "cần thơ" not in norm(reopened.read_text("bao"))
    assert facts["interests"] == "Rust; Kubernetes"
    assert reopened.read_text("minh_thu") == "Quy Nhơn, Cần Thơ"  # user khác không bị ảnh hưởng

    # ID khác nhau (kể cả chỉ khác hoa/thường) không dùng chung file; không thoát root.
    assert store.path_for("Bao") != store.path_for("bao")
    for unsafe in ("../../etc/passwd", "a/../../b", "D:\\x"):
        assert store.path_for(unsafe).resolve().is_relative_to((tmp_path / "profiles").resolve())


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread ngắn không compact; thread dài compact, giữ đúng recent, summary giữ fact sớm."""

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("short", "user", "Chào bạn.")
    manager.append("short", "assistant", "Chào bạn, mình giúp gì được?")
    assert manager.compaction_count("short") == 0
    assert manager.context("short")["summary"] == ""

    manager.append("long", "user", "Mình tên là Trần Bảo Ngọc. Mình nuôi một con mèo tên Mướp.")
    filler = [f"Ghi chú kỹ thuật số {i}: " + "pipeline dữ liệu và kiểm thử hồi quy. " * 8 for i in range(8)]
    for text in filler:
        manager.append("long", "user", text)

    ctx = manager.context("long")
    assert manager.compaction_count("long") >= 2
    assert ctx["compactions"] == manager.compaction_count("long")
    assert ctx["messages"] == [{"role": "user", "content": t} for t in filler[-2:]]
    summary = norm(ctx["summary"])
    assert "trần bảo ngọc" in summary and "mèo tên mướp" in summary
    # Summary ngắn hơn phần lịch sử đã bị thay thế.
    replaced = ["Mình tên là Trần Bảo Ngọc. Mình nuôi một con mèo tên Mướp.", *filler[:-2]]
    assert estimate_tokens(ctx["summary"]) < sum(estimate_tokens(t) for t in replaced)
    assert manager.compaction_count("short") == 0  # thread khác không bị ảnh hưởng


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance + thread mới (kể cả correction/nhiễu); Baseline quên; không lẫn user."""

    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    learning = [
        "Mình tên là Trần Bảo Ngọc. Mình sống ở Cần Thơ và làm data scientist.",
        "Mình không còn ở Cần Thơ nữa, giờ mình chuyển về sống ở Quy Nhơn.",
        "Đà Lạt chỉ là nơi mình đi du lịch tuần trước.",
        "Mình có sống ở Cần Thơ không?",
    ]
    for message in learning:
        advanced.reply("ngoc", "learn", message)
        baseline.reply("ngoc", "learn", message)
    advanced.reply("vy", "learn-vy", "Mình tên là Hoàng Vy. Mình ở Hải Phòng.")

    restarted = AdvancedAgent(config, force_offline=True)
    question = "Mình tên gì, hiện đang ở đâu và làm nghề gì?"
    answer = norm(restarted.reply("ngoc", "fresh", question)["response"])
    assert "trần bảo ngọc" in answer and "quy nhơn" in answer and "data scientist" in answer
    assert "cần thơ" not in answer and "đà lạt" not in answer
    assert "hoàng vy" not in answer and "hải phòng" not in answer

    other = norm(restarted.reply("vy", "fresh-vy", question)["response"])
    assert "hoàng vy" in other and "hải phòng" in other and "trần bảo ngọc" not in other

    # Baseline: nhớ trong thread cũ, quên ở thread mới, không tạo User.md.
    assert "quy nhơn" in norm(baseline.reply("ngoc", "learn", "Mình đang ở đâu?")["response"])
    fresh = norm(baseline.reply("ngoc", "fresh", question)["response"])
    assert "trần bảo ngọc" not in fresh and "quy nhơn" not in fresh
    assert baseline.memory_file_size("ngoc") == 0
    assert advanced.memory_file_size("ngoc") > 0


def test_extraction_regressions_found_by_benchmark() -> None:
    """Hồi quy cho các lỗi tìm được khi đọc chi tiết benchmark (ngoài 4 test bắt buộc)."""

    # Lỗi 1: câu khẳng định kết thúc bằng "AI." bị coi là câu hỏi ("ai?") -> mất cả nơi ở lẫn nghề.
    facts = extract_profile_updates("Mình sống ở Vinh và làm platform engineer cho một nhóm AI.")
    assert facts.get("location") == "Vinh" and facts.get("profession") == "platform engineer"
    # Lỗi 2: "sang" bị nuốt vào chức danh -> correction nghề không được nhận.
    assert extract_profile_updates("Giờ mình chuyển sang data engineer.").get("profession") == "data engineer"
    # Lỗi 3: yêu cầu nhắc lại (không có dấu ?) bị lưu thành style/interest rác.
    assert extract_profile_updates("Nhắc lại giúp mình style trả lời mình thích và món ăn yêu thích.") == {}
    # Lỗi 4: "giải thích" chứa "thích" -> câu kể bị hiểu là preference.
    assert "response_style" not in extract_profile_updates("Mình thích markdown vì dễ giải thích cho đồng nghiệp.")


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Thread dài: Advanced compact và xử lý ít prompt hơn Baseline; thread ngắn: Advanced tốn hơn."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(30):
        text = f"Nhật ký vận hành ngày {index}: " + "hệ thống hàng đợi xử lý sự kiện và giám sát độ trễ. " * 8
        baseline.reply("ops", "long", text)
        advanced.reply("ops", "long", text)

    assert advanced.compaction_count("long") > 0
    assert baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 2
    # Token hội thoại (user + assistant) không bị compact làm thay đổi cách đếm.
    assert advanced.token_usage("long") > 0 and baseline.token_usage("long") > 0

    # Trade-off: hội thoại ngắn, profile được nạp vào prompt nên Advanced tốn prompt hơn Baseline.
    short_config = make_config(tmp_path / "short", threshold=600, keep=4)
    short_base = BaselineAgent(short_config, force_offline=True)
    short_adv = AdvancedAgent(short_config, force_offline=True)
    for message in ("Mình tên là Trần Bảo Ngọc. Mình sống ở Quy Nhơn.", "Mình thích Rust và Kubernetes."):
        short_base.reply("ngoc", "short", message)
        short_adv.reply("ngoc", "short", message)
    assert short_adv.prompt_token_usage("short") > short_base.prompt_token_usage("short")
