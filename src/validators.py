# ==============================================================================
# FILE: src/validators.py
# MỤC ĐÍCH: Bộ chuẩn hóa văn bản tiếng Việt và bộ lọc danh mục Catalog
# ==============================================================================
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

_DELIVERY_TAIL_RE = re.compile(
    r"(?:,\s*|\.\s+|\s+)(?:họ và tên|ho va ten|họ tên|tên người nhận|ten nguoi nhan|"
    r"tên\s*[:：]|ten\s*[:：]|người nhận\s*[:：]|nguoi nhan\s*[:：]|"
    r"sđt|sdt|số điện thoại|so dien thoai|phone|địa chỉ(?:\s+mới|\s+giao hàng)?|dia chi(?:\s+moi|\s+giao hang)?|"
    r"nơi nhận|noi nhan|giao về|giao ve|giao đến|giao den|giao tại|giao tai|giao ở|giao o|"
    r"ship về|ship ve|ship đến|ship den|ship tới|ship toi|chuyển về|chuyen ve|chuyển đến|chuyen den|nhận ở|nhan o)\b",
    flags=re.IGNORECASE,
)

_LOCATION_PREFIX_SIZE_RE = re.compile(
    r"\b(?:toa|tang|khu|phong|lo|day|block|thap)\s+(?:xxl|xl|xs|s|m|l)\b",
    flags=re.IGNORECASE,
)

_ADMIN_UNIT_NUM_RE = re.compile(
    r"\b(?:quan|q|phuong|p|khom|khu|to|tinh|tp)\s*\.?\s*\d+\b",
    flags=re.IGNORECASE,
)

_PRODUCT_OR_ORDER_RE = re.compile(
    r"\b(?:ao|thun|shirt|ly|coc|mug|ca phe|coffee|tra|tea|tui|bag|tote|chot|dat|mua|lay|them|con|gia|sku|[a-z]{2,}-[a-z0-9-]+)\b"
)

_TRAIL_ORDER_CLAUSE_RE = re.compile(
    r"(?:[.;\n]\s*|,\s*)(?=(?:chốt|chot|đặt|dat|mua|lấy|lay|thêm|them|cho\s+(?:mình|em|tôi)\s+(?:đặt|lấy|mua|chốt)|còn\b|giá\b))",
    flags=re.IGNORECASE,
)


def normalize_text(value: str | None) -> str:
    """
    Chuẩn hóa văn bản tiếng Việt từ tin nhắn chat:
    1. Xóa các ký tự đặc biệt, dấu chấm tròn (•, ·), dấu phân cách |.
    2. Chuyển về chữ thường và dùng Unicode NFD để bóc tách dấu thanh.
    3. Chủ động chuyển 'đ' -> 'd' (Unicode NFD không tách nét ngang chữ 'đ').
    4. Quy đổi một số từ viết tắt thường gặp của khách hàng.
    """
    if not value:
        return ""
    value = value.replace("·", " ").replace("•", " ").replace("|", " ")
    value = unicodedata.normalize("NFD", value.casefold())
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    value = value.replace("đ", "d")
    value = re.sub(r"\b(?:k|ko|khg|kh|hong|hem)\b", "khong", value)
    value = re.sub(r"\b(?:sz)\b", "size", value)
    value = re.sub(r"\b(?:bn|bao nhiu|nhiu)\b", "bao nhieu", value)
    value = re.sub(r"\b(?:sp)\b", "san pham", value)
    return re.sub(r"\s+", " ", value).strip()


def strip_recipient_tail(message: str) -> str:
    """
    Loại bỏ phần thông tin người nhận/địa chỉ khỏi câu trước khi bóc màu/size/số lượng,
    đồng thời giữ lại các mệnh đề đặt/hỏi sản phẩm đứng phía sau nếu thông tin khách nằm đầu câu.
    """
    if not message:
        return ""
    nfc = unicodedata.normalize("NFC", message)
    match = _DELIVERY_TAIL_RE.search(nfc)
    if match and match.start() > 0:
        prefix = nfc[: match.start()].strip(" ,.;:")
        tail = nfc[match.start() :]
        order_match = _TRAIL_ORDER_CLAUSE_RE.search(tail)
        trailing_order = tail[order_match.end() :].strip(" ,.;:") if order_match else ""
        if trailing_order and len(trailing_order) < len(nfc):
            trailing_clean = strip_recipient_tail(trailing_order)
            if prefix and _PRODUCT_OR_ORDER_RE.search(normalize_text(prefix)):
                return f"{prefix} {trailing_clean}".strip()
            return trailing_clean
        if prefix:
            return prefix
    return nfc


def detect_color(message: str) -> str | None:
    """
    Nhận diện màu sắc sản phẩm (có phân biệt dấu thanh để tránh đồng âm 'đến'->'đen', 'đó'->'đỏ', 'bé'->'be').
    Trả về tên màu chuẩn tiếng Việt có dấu thống nhất với catalog.
    """
    product_part = strip_recipient_tail(message)
    nfc = unicodedata.normalize("NFC", product_part.casefold())
    nfc = nfc.replace("·", " ").replace("•", " ").replace("|", " ")
    nfc = re.sub(r"\s+", " ", nfc).strip()

    color_patterns: list[tuple[str, str]] = [
        ("xanh", r"\bxanh(?:\s+dương|\s+duong)?\b|\bblue\b"),
        ("đen", r"\bđen\b|^\s*den\s*$|(?:màu|mau|áo|ao|ly|cốc|coc|sứ|su|túi|tui|thun|basic|size|sz)\s+den\b|\bblack\b"),
        ("trắng", r"\btrắng\b|^\s*trang\s*$|(?:màu|mau|áo|ao|ly|cốc|coc|sứ|su|túi|tui|thun|basic)\s+trang\b|\bwhite\b"),
        ("đỏ", r"\bđỏ\b|^\s*do\s*$|(?:màu|mau|áo|ao|ly|cốc|coc|sứ|su|túi|tui|thun|basic)\s+do\b|\bred\b"),
        ("be", r"^\s*be\s*$|(?:màu|mau|áo|ao|ly|cốc|coc|sứ|su|túi|tui|thun|basic)\s+be\b|\bkem\b|\bcream\b"),
    ]
    matches: list[tuple[int, str]] = []
    for canonical, pattern in color_patterns:
        found = re.search(pattern, nfc)
        if found:
            matches.append((found.start(), canonical))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    return matches[0][1]


def detect_size(message: str) -> str | None:
    """Nhận diện kích thước size áo (XXL, XL, L, M, S, XS) trên đoạn sản phẩm, tránh nhầm 'Tòa S/M'."""
    product_part = strip_recipient_tail(message)
    text = _LOCATION_PREFIX_SIZE_RE.sub(" ", normalize_text(product_part))
    match = re.search(r"\b(?:size|co)\s*(xxl|xl|xs|s|m|l)\b", text)
    if not match:
        match = re.search(r"\b(xxl|xl|xs|s|m|l)\b", text)
    return match.group(1).upper() if match else None


def detect_explicit_invalid_quantity(message: str) -> int | None:
    """Phát hiện khách nhập tường minh số lượng không hợp lệ (<= 0 hoặc > 100) trên mọi món hàng."""
    text = normalize_text(strip_recipient_tail(message))
    patterns = [
        r"\b(?:chot|lay|mua|dat|them|doi thanh)\s+(?:so luong\s*|sl\s*)?(?:la|tam|khoang)?\s*[:：=]?\s*(?<![\w-])(-?\d+)(?!\s*(?:g|kg|ml|l)\b)",
        r"\b(?:so luong|sl|qty|quantity)\s*(?:la|tam|khoang)?\s*[:：=]?\s*(?<![\w-])(-?\d+)(?!\s*(?:g|kg|ml|l)\b)",
        r"(?<![\w-])(-?\d+)\s*(?:cai|chiec|ao|hop|ly|coc|tui|goi|san pham|ca phe|tra)\b",
        r"(?<![\w-])(?:x|nhan)\s*(-?\d+)(?!\s*(?:g|kg|ml|l)\b)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            value = int(match.group(1))
            if value < 1 or value > 100:
                return value
    return None


def detect_quantity(message: str) -> int | None:
    """
    Nhận diện số lượng hợp lệ [1..100] trên đoạn sản phẩm:
    - Chấp nhận mẫu: 'chốt 2 cái', 'số lượng 3', 'lấy 5', 'x2', '2 ly'.
    - Bỏ qua số âm ('-2') và số quá lớn ('10000') hoặc phần địa chỉ giao hàng.
    """
    text = normalize_text(strip_recipient_tail(message))
    patterns = [
        r"\b(?:chot|lay|mua|dat|them|doi thanh|thanh)\s+(?:so luong\s*|sl\s*)?(?:la|tam|khoang)?\s*[:：=]?\s*(?<![\w-])(\d{1,3})(?!\d)",
        r"\b(?:so luong|sl|qty|quantity)\s*(?:la|tam|khoang)?\s*[:：=]?\s*(?<![\w-])(\d{1,3})(?!\d)",
        r"(?<![\w-])(?:x|nhan)\s*(\d{1,3})(?!\d)",
        r"(?<![\w-])(\d{1,3})(?!\d)\s*(?:cai|chiec|ao|hop|ly|tui|goi|san pham)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            value = int(match.group(1))
            return value if 1 <= value <= 100 else None
    return None


def catalog_candidates(message: str, catalog: Iterable[dict]) -> list[dict]:
    """
    Tìm kiếm các sản phẩm trong danh mục CSDL phù hợp với câu chat hoặc mô tả 1 món hàng:
    1. Ưu tiên khớp trực tiếp mã SKU nếu được nhắc đến.
    2. Lọc theo danh mục và bí danh (chỉ đối chiếu trên đoạn sản phẩm khi có đoạn giao hàng).
    3. Lọc theo màu sắc và kích thước (chỉ áp dụng size XS..XXL cho nhóm apparel).
    """
    product_part = strip_recipient_tail(message)
    text_full = normalize_text(message)
    text = normalize_text(product_part)

    # 1. Khớp trực tiếp mã SKU nếu có trong tin nhắn (ví dụ: TSHIRT-BLK-M hoặc COFFEE-500)
    for item in catalog:
        sku = item.get("sku", "").lower()
        if sku and (sku in text_full or (len(sku) >= 6 and sku.rstrip("g") in text_full)):
            return [item]

    color = detect_color(product_part)
    size = detect_size(product_part)
    pack_match = re.search(r"\b(\d{2,4})\s*(g|kg|ml|l)\b", text)
    pack_size = (pack_match.group(1) + pack_match.group(2)) if pack_match else None
    category_terms = {
        "apparel": ("ao", "thun", "shirt"),
        "drinkware": ("ly", "coc", "mug"),
        "grocery": ("ca phe", "coffee", "tra", "tea"),
        "accessories": ("tui", "bag"),
    }
    candidates: list[tuple[dict, bool]] = []
    has_any_text_match = False
    for item in catalog:
        search_terms = [item.get("name", ""), item.get("sku", ""), *item.get("aliases", [])]
        category_match = any(
            re.search(rf"\b{re.escape(normalize_text(term))}\b", text)
            for term in category_terms.get(item.get("category", ""), ())
        )
        text_match = any(
            re.search(rf"\b{re.escape(normalize_text(term))}\b", text)
            for term in search_terms
            if normalize_text(term)
        )
        if not (text_match or category_match):
            continue
        if color and item.get("color") and normalize_text(item["color"]) != normalize_text(color):
            continue
        if color and item.get("color") is None and item.get("category") in ("apparel", "drinkware") and not text_match:
            continue
        if size and item.get("size") and item.get("category") == "apparel" and normalize_text(item["size"]) != normalize_text(size):
            continue
        if size and item.get("category") == "apparel" and item.get("size") is None and not text_match:
            continue
        if size and item.get("category") != "apparel" and item.get("size") is None and not text_match:
            continue
        if pack_size and normalize_text(item.get("size")) != normalize_text(pack_size):
            continue
        if text_match:
            has_any_text_match = True
        candidates.append((item, text_match))

    if has_any_text_match:
        candidates = [c for c in candidates if c[1]]

    unique = {item[0]["sku"]: item[0] for item in candidates}
    return list(unique.values())


def is_complete_address(value: str | None) -> bool:
    """
    Kiểm tra tính đầy đủ của địa chỉ giao hàng:
    - Độ dài từ 10 đến 300 ký tự.
    - Không chỉ ghi tên quận/huyện/thành phố chung chung (ví dụ 'Quận 7' hoặc 'TP.HCM, Quận 7').
    - Có số nhà/ngõ/tòa hoặc số đường ngoài phần tên Quận/Phường hành chính.
    """
    if not value:
        return False
    text = value.strip()
    if len(text) < 10 or len(text) > 300:
        return False
    norm = normalize_text(text)
    if norm.startswith(("quan ", "huyen ", "phuong ")):
        return False
    without_admin_nums = _ADMIN_UNIT_NUM_RE.sub(" ", norm)
    return any(ch.isdigit() for ch in without_admin_nums)
