from __future__ import annotations

import hashlib
import math
import re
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

# Field dạng danh sách: fact mới được GỘP vào (preference tích luỹ dần), không thay thế.
# Các field còn lại là fact đơn trị: giá trị mới (correction) THAY giá trị cũ.
LIST_FIELDS = {"interests": 8, "response_style": 8}
LIST_SEPARATOR = "; "


# ---------------------------------------------------------------------------
# Token estimator
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Ước lượng token, dùng chung cho mọi agent và benchmark.

    Công thức: max(số từ, ceil(số ký tự / 4)) sau khi chuẩn hoá NFC và gộp khoảng trắng.
    - `ceil(chars/4)` là quy ước phổ biến cho tiếng Anh.
    - Tiếng Việt có nhiều âm tiết ngắn, mỗi âm tiết thường >= 1 token, nên lấy max với số từ
      để không đánh giá thấp chi phí. Đây chỉ là ước lượng, không phải tokenizer thật.
    Chuỗi rỗng / chỉ khoảng trắng trả 0; chuỗi có nội dung luôn >= 1. Hàm thuần, xác định.
    """

    cleaned = normalize_text(text or "")
    if not cleaned:
        return 0
    return max(1, len(cleaned.split()), math.ceil(len(cleaned) / 4))


# ---------------------------------------------------------------------------
# Persistent profile store (User.md)
# ---------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"^[a-z0-9_-]{1,64}$")
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
_FACT_LINE = re.compile(r"^- (?P<key>[a-z_]+)(?: \([^)]*\))?: (?P<value>.*)$")
PROFILE_HEADER = "# User.md\n\n<!-- Hồ sơ bền vững: mỗi dòng `- key (Nhãn): giá trị`. -->\n"


def merge_profile_facts(current: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Gộp fact mới vào fact cũ.

    - Field đơn trị (name, location, profession, ...): giá trị mới thay giá trị cũ (correction).
    - Field danh sách (interests, response_style): thêm mục mới, mục trùng được đưa về cuối
      (được nhắc lại gần đây hơn), giữ tối đa N mục mới nhất để hồ sơ không phình vô hạn.
    """

    merged = dict(current)
    for key, value in updates.items():
        value = normalize_text(value)
        if not value:
            continue
        if key in LIST_FIELDS:
            items = [x for x in (merged.get(key) or "").split(LIST_SEPARATOR) if x.strip()]
            for item in (x.strip() for x in value.split(LIST_SEPARATOR)):
                if not item:
                    continue
                items = [x for x in items if x.casefold() != item.casefold()]
                items.append(item)
            merged[key] = LIST_SEPARATOR.join(items[-LIST_FIELDS[key]:])
        else:
            merged[key] = value
    return merged


def parse_profile_facts(markdown: str) -> dict[str, str]:
    """Đọc các dòng fact `- key (Nhãn): value` từ nội dung User.md; bỏ qua dòng khác."""

    facts: dict[str, str] = {}
    for line in (markdown or "").splitlines():
        match = _FACT_LINE.match(line.strip())
        if match:
            facts[match.group("key")] = match.group("value").strip()
    return facts


def _fact_line(key: str, value: str) -> str:
    label = PROFILE_FIELDS.get(key)
    return f"- {key} ({label}): {value}" if label else f"- {key}: {value}"


@dataclass
class UserProfileStore:
    """Persistent storage cho `User.md`: mỗi user một file `<root>/<slug>/User.md`."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        """Ánh xạ user id -> đường dẫn an toàn, không thoát khỏi `root_dir`.

        - ID "sạch" (chữ thường, số, `_`, `-`) dùng nguyên làm tên thư mục.
        - ID khác (có `/`, `..`, `:`, chữ hoa, dấu...) được slug hoá và gắn thêm 10 ký tự
          sha256 của ID gốc, để hai ID khác nhau không bao giờ dùng chung file (kể cả trên
          filesystem không phân biệt hoa/thường như Windows).
        """

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        if _SAFE_USER_ID.match(user_id) and user_id not in _WINDOWS_RESERVED:
            slug = user_id
        else:
            base = re.sub(r"[^a-z0-9_-]+", "_", user_id.casefold()).strip("_-")[:40] or "user"
            digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:10]
            slug = f"{base}-{digest}"
        root = self.root_dir.resolve()
        path = (root / slug / "User.md").resolve()
        if not path.is_relative_to(root):  # phòng thủ lớp 2, về lý thuyết không xảy ra
            raise ValueError(f"unsafe user_id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        with path.open("r", encoding="utf-8", newline="") as handle:
            return handle.read()

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # newline="" để không đổi \n thành \r\n trên Windows -> kích thước file nhất quán.
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Thay đúng MỘT lần xuất hiện đầu tiên; không thấy chuỗi tìm thì trả False, không ghi."""

        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # ---- helper có cấu trúc (dùng ở CP3) -----------------------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile_facts(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> bool:
        """Gộp `updates` vào hồ sơ. Chỉ sửa dòng fact tương ứng, giữ nguyên các dòng khác.

        Trả True nếu file thay đổi.
        """

        if not updates:
            return False
        content = self.read_text(user_id)
        merged = merge_profile_facts(parse_profile_facts(content), updates)
        lines = content.splitlines() if content else PROFILE_HEADER.splitlines()
        for key in updates:
            if key not in merged:
                continue
            new_line = _fact_line(key, merged[key])
            for index, line in enumerate(lines):
                match = _FACT_LINE.match(line.strip())
                if match and match.group("key") == key:
                    lines[index] = new_line
                    break
            else:
                lines.append(new_line)
        new_content = "\n".join(lines) + "\n"
        if new_content == content:
            return False
        self.write_text(user_id, new_content)
        return True


# ---------------------------------------------------------------------------
# Fact extraction (heuristic, offline)
# ---------------------------------------------------------------------------

_SUBJECT = r"(?:mình|tôi|tớ|em)"
# Không dùng "ai" đơn lẻ: dễ nhầm với "AI" (trí tuệ nhân tạo) ở cuối câu khẳng định.
_QUESTION_END_WORDS = ("gì", "đâu", "nào", "không", "chưa", "sao", "nhỉ", "hả", "là ai", "mấy", "bao nhiêu", "phải không")
# Yêu cầu nhắc lại/tóm tắt là câu hỏi trá hình: không được tạo fact (vd "Nhắc lại style mình thích").
_RECALL_REQUEST = re.compile(r"\b(?:nhắc lại|tóm tắt|nhớ lại|kể lại|cho mình biết)\b", re.IGNORECASE)
_CLAUSE_SPLIT = re.compile(r"[,;:]|\s(?:chứ|nhưng|dù|mặc dù)\s", re.IGNORECASE)
_TRAILING_FILLERS = re.compile(r"(?:\s+(?:nhé|nha|nhá|ạ|nữa|đấy|đó|luôn|như cũ|mỗi ngày))+$", re.IGNORECASE)
_VALUE_CUT = re.compile(r"\s+(?:như|nhưng|vì|để|khi|nếu|hơn là|và thấy|rồi)\s", re.IGNORECASE)

# Nhiễu: địa danh/nghề xuất hiện nhưng KHÔNG phải fact của người dùng.
_LOCATION_NOISE = re.compile(r"đi họp|ra họp|bay ra|công tác|du lịch|đùa|chỉ là nơi|không phải nơi ở|ghé qua|quá cảnh", re.IGNORECASE)
_PROFESSION_NOISE = re.compile(r"đùa|giả sử|mơ ước|ước gì|hay là", re.IGNORECASE)
# Mốc cũ / phủ định: giá trị này đã hết hiệu lực.
_OLD_MARKERS = re.compile(r"không còn|không ở|không sống|không làm|không phải|đừng|trước đó|trước đây|lúc đầu|từng|rời|khỏi|\bcũ\b|nhắc", re.IGNORECASE)
_LOCATION_VERB_END = re.compile(r"(?:\bở|sống tại|\btại|\bsang|\bđến|\btới|\bvề)\s*$", re.IGNORECASE)
_LOCATION_IS_END = re.compile(r"nơi ở[^,]*\blà\s*$", re.IGNORECASE)
_PROFESSION_VERB_END = re.compile(r"(?:làm|là|nghề|nghiệp|sang|thành|vị trí)\s*(?:một\s+|1\s+)?$", re.IGNORECASE)
_FROM_END = re.compile(r"\btừ\s*$", re.IGNORECASE)

_EN_ROLES = r"engineer|developer|dev|manager|scientist|analyst|designer|architect|researcher|consultant|tester|intern|specialist|administrator|lead"
_VI_ROLES = (
    "kỹ sư phần mềm", "kỹ sư dữ liệu", "kỹ sư", "lập trình viên", "giáo viên", "giảng viên", "bác sĩ", "y tá",
    "sinh viên", "kế toán", "luật sư", "nhà thiết kế", "nhà nghiên cứu", "nhà báo", "dược sĩ", "kiến trúc sư",
)
_PROFESSION_PATTERN = re.compile(
    # Tiền tố chức danh: tối đa 2 từ Latin, trừ hư từ tiếng Việt viết không dấu như "sang", "cho".
    r"(?<!\w)((?:(?!(?:sang|cho|va|con|la|lam|ve|tu|den|toi)\s)[A-Za-z][A-Za-z0-9+#.\-]*\s+){0,2}(?:" + _EN_ROLES + r"))(?!\w)"
    r"|(?<!\w)(" + "|".join(re.escape(x) for x in _VI_ROLES) + r")(?!\w)",
    re.IGNORECASE,
)

_NAME_PATTERN = re.compile(
    r"(?:" + _SUBJECT + r"\s+tên(?:\s+là)?|tên\s+(?:của\s+)?" + _SUBJECT + r"\s+là)\s+"
    r"([^\s,.;!?]+(?:\s+[^\s,.;!?]+){0,3})",
    re.IGNORECASE,
)
_DRINK_PATTERNS = (
    re.compile(r"(?:đồ|thức)\s+uống\s+(?:yêu thích|ưa thích|ruột)(?:\s+(?:của\s+)?" + _SUBJECT + r")?\s*(?:là|:)\s*([^.,;!?]+)", re.IGNORECASE),
    re.compile(_SUBJECT + r"\s+(?:rất\s+|vẫn\s+|hay\s+|thường\s+|cũng\s+)*thích\s+uống\s+([^.,;!?]+)", re.IGNORECASE),
)
_FOOD_PATTERNS = (
    re.compile(r"món(?:\s+ăn)?\s+(?:yêu thích|ưa thích|ruột)(?:\s+(?:của\s+)?" + _SUBJECT + r")?\s*(?:là|:)\s*([^.,;!?]+)", re.IGNORECASE),
    re.compile(_SUBJECT + r"\s+(?:rất\s+|vẫn\s+|hay\s+|thường\s+|cũng\s+)*thích\s+ăn\s+([^.,;!?]+)", re.IGNORECASE),
)
_PET_PATTERN = re.compile(
    _SUBJECT + r"\s+(?:đang\s+|có\s+|vẫn\s+)*nuôi\s+(?:một\s+|1\s+)?(?:bé\s+|con\s+|chú\s+|cô\s+)?([^.,;!?]+)",
    re.IGNORECASE,
)
_INTEREST_PATTERN = re.compile(
    _SUBJECT + r"\s+(?:vẫn\s+|đang\s+|rất\s+|cũng\s+|còn\s+|luôn\s+)*"
    r"(?:thích|quan tâm(?:\s+nhiều)?(?:\s+(?:đến|tới))?|đam mê|mê)\s+(.+)$",
    re.IGNORECASE,
)
_INTEREST_BAD_START = re.compile(r"^(?:cách|kiểu|câu|các câu|những câu|tin|uống|ăn|khi|lúc|việc)\b", re.IGNORECASE)
# "thích" nhưng không phải "giải thích"; bỏ "style" đơn lẻ vì hay xuất hiện trong câu kể/hỏi.
_STYLE_CUE = re.compile(r"\b(?:muốn|hãy|(?<!giải )thích|nên|ưu tiên|giữ)\b", re.IGNORECASE)
# "giải thích" chỉ tính là động từ style khi đi với "cách/hãy/bạn" (tránh "dễ giải thích cho sinh viên").
_STYLE_VERB = re.compile(r"(?:trả lời|(?:cách|hãy|bạn)\s+giải thích|trình bày)\s+(?:thành\s+|theo dạng\s+|theo kiểu\s+|theo\s+|dạng\s+|bằng\s+)?(?=[^\s,.;:!?])", re.IGNORECASE)
_STYLE_CUT = re.compile(r"\s+(?:như|khi|nếu|hơn là|vì)\s.*$|\s+khi có thể$", re.IGNORECASE)


def is_question(sentence: str) -> bool:
    """Câu hỏi không được lưu thành fact: kết thúc bằng `?` hoặc bằng từ để hỏi."""

    text = normalize_text(sentence).rstrip(" .!…")
    if not text:
        return False
    if sentence.rstrip().endswith("?"):
        return True
    lowered = text.casefold()
    return any(lowered == w or lowered.endswith(" " + w) for w in _QUESTION_END_WORDS)


def _is_conditional(sentence: str) -> bool:
    return bool(re.match(r"^\s*(?:nếu|giả sử|ví dụ như)\b", sentence, re.IGNORECASE))


def _clean_value(value: str) -> str:
    value = _VALUE_CUT.split(normalize_text(value), maxsplit=1)[0]
    value = _TRAILING_FILLERS.sub("", value).strip(" .,:;-")
    return value


def _clauses(sentence: str) -> list[str]:
    return [c for c in _CLAUSE_SPLIT.split(sentence) if c and c.strip()]


def _extract_name(sentence: str) -> str | None:
    for match in _NAME_PATTERN.finditer(sentence):
        words = []
        for word in match.group(1).split():
            if not word[:1].isupper():
                break
            words.append(word)
        if words:
            return " ".join(words)
    return None


def _extract_location(sentence: str) -> str | None:
    """Địa danh là nơi ở khi đứng sau động từ cư trú, không bị phủ định / đánh dấu cũ / nhiễu.

    Nếu trong câu có nhiều địa danh hợp lệ thì lấy địa danh cuối (thông tin mới nhất).
    """

    found = None
    for clause in _clauses(sentence):
        if _LOCATION_NOISE.search(clause):
            continue
        previous_end = 0
        for name, start in find_known_locations(clause):
            clause_norm = normalize_text(clause)
            window = clause_norm[previous_end:start]
            previous_end = start + len(name)
            if _FROM_END.search(window) or _OLD_MARKERS.search(window):
                continue
            if _LOCATION_VERB_END.search(window) or _LOCATION_IS_END.search(window):
                found = name
    return found


def _extract_profession(sentence: str) -> str | None:
    found = None
    for clause in _clauses(sentence):
        if _PROFESSION_NOISE.search(clause):
            continue
        clause = normalize_text(clause)
        previous_end = 0
        for match in _PROFESSION_PATTERN.finditer(clause):
            title = match.group(1) or match.group(2)
            window = clause[previous_end:match.start()]
            previous_end = match.end()
            if _FROM_END.search(window) or _OLD_MARKERS.search(window):
                continue
            if _PROFESSION_VERB_END.search(window):
                title = re.sub(r"^(?:a|an|the)\s+", "", title.strip(), flags=re.IGNORECASE)
                found = title
    return found


def _extract_first(patterns: tuple[re.Pattern[str], ...], sentence: str) -> str | None:
    for pattern in patterns:
        match = pattern.search(sentence)
        if match:
            value = _clean_value(match.group(1))
            if value:
                return value
    return None


def _extract_pet(sentence: str) -> str | None:
    match = _PET_PATTERN.search(sentence)
    return _clean_value(match.group(1)) or None if match else None


def _extract_interests(sentence: str) -> list[str]:
    match = _INTEREST_PATTERN.search(sentence)
    if not match:
        return []
    body = match.group(1)
    if re.match(r"^(?:không|chẳng|mà|hơn)\b", body, re.IGNORECASE):
        return []  # "Điều mình quan tâm không phải ...", "mình thích hơn là ..." -> không phải danh sách sở thích
    body = re.split(r"\s+(?:vì|để|khi|hơn là|hơn)\s", body, maxsplit=1)[0]
    items = []
    for raw in re.split(r",|\s+và\s+", body):
        item = _clean_value(raw)
        if not item or len(item) > 40 or _INTEREST_BAD_START.match(item):
            continue
        if re.search(r"\b(?:này|đó|kia)\b", item, re.IGNORECASE):
            continue
        items.append(item)
    return items


def _extract_style(sentence: str) -> list[str]:
    if not _STYLE_CUE.search(sentence):
        return []
    verbs = list(_STYLE_VERB.finditer(sentence))
    if not verbs:
        return []
    body = sentence[verbs[-1].end():]
    if ":" in body:  # "Style trả lời vẫn giữ nguyên: 3 bullet ngắn, ..." -> lấy phần sau dấu hai chấm
        body = body.split(":", 1)[1]
    items = []
    for raw in re.split(r",|\s+và\s+", body):
        item = _STYLE_CUT.sub("", normalize_text(raw))
        item = _TRAILING_FILLERS.sub("", item).strip(" .,:;!-")
        # Mệnh đề bắt đầu bằng chủ ngữ ("mình thích") là câu kể, không phải mô tả style.
        if item and len(item) <= 60 and not re.match(r"^(?:mình|tôi|em|bạn)\b", item, re.IGNORECASE):
            items.append(item)
    return items


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển câu của người dùng thành fact ổn định (dict field -> giá trị chuỗi).

    Quy tắc chính:
    1. Tách câu; bỏ câu hỏi (kết thúc `?` hoặc từ để hỏi).
    2. Câu điều kiện ("Nếu ...") không tạo fact về tên / nơi ở / nghề.
    3. Nơi ở & nghề: chỉ nhận giá trị đứng sau động từ khẳng định ("ở", "sống ở", "làm",
       "là", "chuyển sang"...); bỏ giá trị bị phủ định/đánh dấu cũ ("không còn", "từ X",
       "lúc đầu", "trước đó") và mệnh đề nhiễu ("đi họp", "câu đùa").
    4. Fact đơn trị: giá trị cuối cùng hợp lệ trong tin nhắn thắng (correction).
       Fact danh sách (interests, response_style): gộp các mục, phân tách bằng "; ".
    """

    updates: dict[str, str] = {}
    interests: list[str] = []
    styles: list[str] = []
    for sentence in split_sentences(message or ""):
        if is_question(sentence) or _RECALL_REQUEST.search(sentence):
            continue
        conditional = _is_conditional(sentence)
        if not conditional:
            for key, extractor in (("name", _extract_name), ("location", _extract_location), ("profession", _extract_profession)):
                value = extractor(sentence)
                if value:
                    updates[key] = value
        drink = _extract_first(_DRINK_PATTERNS, sentence)
        if drink:
            updates["favorite_drink"] = drink
        food = _extract_first(_FOOD_PATTERNS, sentence)
        if food:
            updates["favorite_food"] = food
        pet = _extract_pet(sentence)
        if pet:
            updates["pet"] = pet
        interests.extend(_extract_interests(sentence))
        styles.extend(_extract_style(sentence))
    if interests:
        updates["interests"] = LIST_SEPARATOR.join(dict.fromkeys(interests))
    if styles:
        updates["response_style"] = LIST_SEPARATOR.join(dict.fromkeys(styles))
    return updates


# ---------------------------------------------------------------------------
# Summary + compact memory
# ---------------------------------------------------------------------------

_SNIPPET_CHARS = 80


def _collect_facts(messages: list[dict[str, str]], base: dict[str, str] | None = None) -> dict[str, str]:
    """Trích fact từ message của USER theo thứ tự thời gian (assistant có thể nhắc lại fact cũ)."""

    facts = dict(base or {})
    for message in messages:
        if message.get("role") == "user":
            facts = merge_profile_facts(facts, extract_profile_updates(message.get("content", "")))
    return facts


def _snippet(message: dict[str, str]) -> str | None:
    sentences = split_sentences(message.get("content", ""))
    if not sentences:
        return None
    text = sentences[0]
    if len(text) > _SNIPPET_CHARS:
        text = text[: _SNIPPET_CHARS - 1].rstrip() + "…"
    role = "U" if message.get("role") == "user" else "A"
    return f"{role}: {text}"


def _render_summary(facts: dict[str, str], notes: list[str], compacted: int) -> str:
    lines = [f"[Tóm tắt {compacted} message cũ]"]
    if facts:
        ordered = [k for k in PROFILE_FIELDS if k in facts] + [k for k in facts if k not in PROFILE_FIELDS]
        lines.append("Fact: " + " | ".join(f"{PROFILE_FIELDS.get(k, k)}: {facts[k]}" for k in ordered))
    if notes:
        lines.append("Ý chính:")
        lines.extend(f"- {note}" for note in notes)
    return "\n".join(lines)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic, không gọi model:

    - Dòng `Fact:` giữ các fact ổn định trích từ tin nhắn user (đã áp dụng correction).
    - Dòng `Ý chính:` giữ câu đầu (cắt <= 80 ký tự) của tối đa `max_items` message gần nhất.
    Nhờ đó summary ngắn hơn nhiều so với lịch sử gốc nhưng không mất fact cần recall.
    """

    notes = [s for s in (_snippet(m) for m in messages) if s]
    limit = max(0, max_items)
    return _render_summary(_collect_facts(messages), notes[-limit:] if limit else [], len(messages))


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài.

    - Giữ nguyên `keep_messages` message gần nhất.
    - Khi tổng token (summary + messages) vượt `threshold_tokens` và có phần cũ để nén,
      chuyển phần cũ vào summary. Summary mới = fact cũ + fact mới, ý chính cũ + ý chính mới,
      nên fact từ các lần nén trước không bị mất.
    - Đếm số lần compact riêng cho từng thread.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_notes: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "facts": {},
                "notes": [],
                "compacted_messages": 0,
            }
        return self.state[thread_id]

    def thread_tokens(self, thread_id: str) -> int:
        """Token của context thread hiện tại (summary + messages), cùng estimator."""

        thread = self.state.get(thread_id)
        if not thread:
            return 0
        return estimate_tokens(thread["summary"]) + sum(estimate_tokens(m["content"]) for m in thread["messages"])

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})
        if self.thread_tokens(thread_id) > self.threshold_tokens:
            self._compact(thread)

    def _compact(self, thread: dict[str, object]) -> None:
        messages: list[dict[str, str]] = thread["messages"]
        keep = max(0, self.keep_messages)
        split_at = len(messages) - keep
        if split_at <= 0:
            return  # không có phần cũ để nén -> không tăng counter
        old, recent = messages[:split_at], messages[split_at:]

        facts = _collect_facts(old, base=thread["facts"])
        # Ý chính chỉ lấy từ tin nhắn user: câu trả lời offline được sinh lại từ fact nên không mang
        # thông tin mới, giữ chúng chỉ tốn token summary. Bỏ ý chính trùng lặp.
        notes = list(thread["notes"])
        for snippet in (_snippet(m) for m in old if m.get("role") == "user"):
            if snippet and snippet not in notes:
                notes.append(snippet)
        notes = notes[-self.max_notes:] if self.max_notes > 0 else []
        compacted = thread["compacted_messages"] + len(old)

        # Ngân sách: summary không chiếm quá nửa ngưỡng -> bỏ bớt ý chính cũ nhất (fact luôn giữ).
        budget = max(1, self.threshold_tokens // 2)
        summary = _render_summary(facts, notes, compacted)
        while notes and estimate_tokens(summary) > budget:
            notes.pop(0)
            summary = _render_summary(facts, notes, compacted)

        thread.update(
            messages=list(recent),
            summary=summary,
            facts=facts,
            notes=notes,
            compacted_messages=compacted,
            compactions=thread["compactions"] + 1,
        )

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if not thread:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
