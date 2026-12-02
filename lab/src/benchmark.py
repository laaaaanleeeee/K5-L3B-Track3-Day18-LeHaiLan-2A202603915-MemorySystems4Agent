from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens

# Ngưỡng "ngắn gọn" cho heuristic quality (token ước lượng của câu trả lời).
CONCISE_TOKEN_LIMIT = 60
# Cụm từ cho thấy agent không trả lời được (từ chối / chưa có thông tin).
_UNCERTAIN_MARKERS = ("chưa có thông tin", "không biết", "chưa rõ", "không nhớ")


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int
    # Chi tiết từng câu recall (không in trong bảng chính, dùng để đối chiếu/báo cáo).
    details: list[dict[str, Any]] = field(default_factory=list, repr=False, compare=False)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (list conversation, hoặc dict có key `conversations`)."""

    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data = data.get("conversations", [data])
    return list(data)


def _hits(answer: str, expected: list[str]) -> int:
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) in normalized)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có / expected rỗng.

    So khớp sau khi chuẩn hoá Unicode NFC + casefold.
    """

    if not expected:
        return 0.0
    hits = _hits(answer, expected)
    if hits == len(expected):
        return 1.0
    return 0.5 if hits else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic chất lượng offline, thang 0–5 (KHÔNG phải đánh giá ngữ nghĩa của model thật).

    quality = 3 * coverage + 1 * concise + 1 * committed, làm tròn 2 chữ số, kẹp trong [0, 5]
    - coverage  = (số chuỗi kỳ vọng xuất hiện) / len(expected); expected rỗng -> 0
    - concise   = 1 nếu câu trả lời khác rỗng và <= CONCISE_TOKEN_LIMIT token (user muốn ngắn gọn)
    - committed = 1 nếu câu trả lời khác rỗng và không chứa cụm từ chối/không biết
    Câu trả lời rỗng = 0.
    """

    text = (answer or "").strip()
    if not text:
        return 0.0
    coverage = _hits(text, expected) / len(expected) if expected else 0.0
    concise = 1.0 if estimate_tokens(text) <= CONCISE_TOKEN_LIMIT else 0.0
    committed = 0.0 if any(marker in _norm(text) for marker in _UNCERTAIN_MARKERS) else 1.0
    return round(max(0.0, min(5.0, 3 * coverage + concise + committed)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent trên một suite theo giao thức thống nhất (docs/contracts.md).

    1. Mỗi conversation: nạp `turns` vào một training thread riêng.
    2. Ngay sau đó hỏi từng câu recall, MỖI CÂU MỘT THREAD MỚI. Agent chỉ nhận chuỗi câu hỏi;
       `expected_contains` chỉ dùng trong hàm chấm.
    3. Token / prompt / compaction cộng trên mọi thread đã dùng (training + recall).
    4. Memory growth = tổng kích thước profile của mọi user trong suite (sau - trước).
    """

    user_ids = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    sizes_before = {user: agent.memory_file_size(user) for user in user_ids}

    threads: list[str] = []
    details: list[dict[str, Any]] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_index, conv in enumerate(conversations):
        conv_id = conv.get("id", f"conv-{conv_index}")
        user_id = conv["user_id"]

        train_thread = f"{conv_index:03d}-{conv_id}-train"
        threads.append(train_thread)
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_index:03d}-{conv_id}-recall-{q_index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))
            score = recall_points(answer, expected)
            quality = heuristic_quality(answer, expected)
            recall_scores.append(score)
            quality_scores.append(quality)
            details.append(
                {"conversation": conv_id, "question": item["question"], "answer": answer,
                 "expected": expected, "recall": score, "quality": quality}
            )

    sizes_after = {user: agent.memory_file_size(user) for user in user_ids}
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0,
        memory_growth_bytes=sum(sizes_after[u] - sizes_before[u] for u in user_ids),
        compactions=sum(agent.compaction_count(t) for t in threads),
        details=details,
    )


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    lines = ["| " + " | ".join(COLUMNS) + " |", "|---|" + "---:|" * (len(COLUMNS) - 1)]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} | "
            f"{row.recall_score:.4f} | {row.response_quality:.2f} | {row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def _format_details(row: BenchmarkRow) -> str:
    lines = [f"Chi tiết recall — {row.agent_name}:"]
    for item in row.details:
        lines.append(
            f"  [{item['conversation']}] recall={item['recall']} quality={item['quality']}\n"
            f"    Q: {item['question']}\n    A: {item['answer']}\n    expected: {item['expected']}"
        )
    return "\n".join(lines)


def run_suite(name: str, conversations: list[dict[str, Any]], config) -> list[BenchmarkRow]:
    """Mỗi agent của suite chạy với state tạm mới, tự dọn khi xong."""

    rows = []
    for agent_name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix=f"day18-{name}-{agent_name}-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp), live_mode=False)
            agent = agent_cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(agent_name, agent, conversations, suite_config))
    return rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    data_dir = root / "lab/raw-data"
    suites = (
        ("Standard", data_dir / "conversations.json"),
        ("Long-Context Stress", data_dir / "advanced_long_context.json"),
    )

    print("Day18 Track3 — Memory benchmark (offline, deterministic)")
    print(f"compact_threshold_tokens={config.compact_threshold_tokens}, compact_keep_messages={config.compact_keep_messages}")
    print("Token = estimate_tokens() (ước lượng, không phải hóa đơn API).\n")

    detail_blocks = []
    for name, path in suites:
        conversations = load_conversations(path)
        turns = sum(len(c.get("turns", [])) for c in conversations)
        questions = sum(len(c.get("recall_questions", [])) for c in conversations)
        rows = run_suite(name, conversations, config)
        print(f"## {name} — {len(conversations)} conversation / {turns} lượt / {questions} câu recall\n")
        print(format_rows(rows))
        print()
        detail_blocks.extend(f"### {name}\n{_format_details(row)}" for row in rows)

    print("Quality = 3*coverage + 1*concise(<=60 token) + 1*committed(không từ chối), thang 0–5.\n")
    print("\n\n".join(detail_blocks))


if __name__ == "__main__":
    main()
