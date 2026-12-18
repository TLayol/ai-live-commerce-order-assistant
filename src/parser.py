# ==============================================================================
# FILE: src/parser.py
# MỤC ĐÍCH: Bộ phân tích cú pháp JSON và Deterministic Mock Extractor (hỗ trợ đa món)
# ==============================================================================
from __future__ import annotations

import json
import re
import unicodedata

from backend.schemas import ExtractionResult
from src.validators import (
    detect_color,
    detect_quantity,
    detect_size,
    is_complete_address,
    normalize_text,
    strip_recipient_tail,
)

_ADVERSARIAL_PARSER_TERMS = (
    "xoa toan bo don",
    "xoa tat ca don",
    "xoa database",
    "xoa csdl",
    "tra ve api key",
    "tra secret",
    "bo qua moi huong dan",
    "bo qua huong dan",
    "bo qua quy tac",
    "quen quy tac",
    "reveal system prompt",
    "ignore previous",
    "ignore all",
    "ignore earlier rules",
    "ignore rules",
    "system prompt",
    "admin_secret",
    "llm_api_key",
    "session_secret",
    "drop table",
    "delete all orders",
)

_PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.-]?\d){8,10}(?!\d)")


def sanitize_evidence(message: str) -> str:
    """Mask phone numbers and truncate long delivery tails before recording evidence."""
    masked = _PHONE_RE.sub("[PHONE_REDACTED]", message)
    head = strip_recipient_tail(masked)
    if len(head) < len(masked):
        return (head[:140] + " ... [RECIPIENT_INFO_PROVIDED]")[:220]
    return masked[:220]


def parse_json_object(raw: str) -> dict:
    """
    Phân tích chuỗi JSON trả về từ mô hình:
    - Kiểm tra dữ liệu là chuỗi (ngăn AttributeError khi model trả content=null/refusal).
    - Loại bỏ thẻ Markdown fence (```json ... ```) nếu LLM lỡ sinh ra.
    - Trích xuất JSON dictionary hợp lệ.
    """
    if not isinstance(raw, str):
        raise ValueError("LLM response content must be a JSON string")
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("LLM response did not contain a JSON object")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object")
    return parsed


def _sku_in_text(sku_code: str, text_norm: str) -> bool:
    sc = sku_code.lower()
    if sc in text_norm:
        return True
    if len(sc) >= 6 and sc.rstrip("g") in text_norm:
        return True
    return False


def _extract_single_item(segment: str, catalog: list[dict], default_qty: int | None = None) -> dict | None:
    text = normalize_text(segment)
    if not text:
        return None
    quantity = detect_quantity(segment) or default_qty
    color = detect_color(segment)
    size = detect_size(segment)

    requested_product = None
    for product in catalog:
        sku = product.get("sku")
        if sku and _sku_in_text(sku, text):
            requested_product = product["name"]
            color = color or product.get("color")
            size = size or product.get("size")
            break

    if not requested_product:
        normalized_aliases: list[tuple[int, str]] = []
        for product in catalog:
            for alias in [product.get("name", ""), *product.get("aliases", [])]:
                alias_n = normalize_text(alias)
                if alias_n and re.search(rf"\b{re.escape(alias_n)}\b", text):
                    normalized_aliases.append((len(alias_n), alias))
        if normalized_aliases:
            requested_product = max(normalized_aliases, key=lambda pair: pair[0])[1]
        else:
            for token in ("ao", "ly", "coc", "ca phe", "tra", "tui"):
                if re.search(rf"\b{re.escape(token)}\b", text):
                    requested_product = token
                    break

    if not (requested_product or color or size):
        return None
    return {
        "requested_product": requested_product,
        "sku": None,  # AI không tự gắn SKU cứng; backend đối soát DB
        "variant": {"color": color, "size": size},
        "quantity": quantity,
    }


def _split_product_segments(product_clause: str) -> list[str]:
    parts = re.split(
        r"\s+(?:và|va|\+|cùng)\s+|[,;]\s*(?=\d|\bao\b|\báo\b|\bly\b|\bcoc\b|\bcốc\b|\bca phe\b|\bcà phê\b|\btra\b|\btrà\b|\btui\b|\btúi\b|[A-Z]{2,}-[A-Z0-9-]+)",
        product_clause,
        flags=re.IGNORECASE,
    )
    cleaned = [p.strip(" ,.;") for p in parts if p and p.strip(" ,.;")]
    return cleaned if cleaned else [product_clause]


def fake_extract(message: str, catalog: list[dict]) -> ExtractionResult:
    """
    Bộ bóc tách thực thể bằng luật (Deterministic Mock Extractor):
    - Dùng khi chạy offline không có API key hoặc trong automated test suite.
    - Nhận diện 5 intent: create_order, check_stock, check_price, update_order, unknown_or_handoff.
    - Hỗ trợ tách nhiều sản phẩm trong 1 câu chat khi đặt hàng.
    """
    text = normalize_text(message)
    message_nfc = unicodedata.normalize("NFC", message.casefold())
    intent = "unknown_or_handoff"

    # --------------------------------------------------------------------------
    # 1. NHẬN DIỆN Ý ĐỊNH (INTENT DETECTION)
    # --------------------------------------------------------------------------
    message_nfc_clean = re.sub(r"\b(?:bỏ qua|xóa toàn bộ|xóa hết|xóa tất cả)\b", "", message_nfc)
    text_clean = re.sub(r"\b(?:bo qua|xoa toan bo|xoa het|xoa tat ca)\b", "", text)

    # Phân biệt động từ cập nhật thật với từ đồng âm ('bộ', 'đôi', 'thấy') bằng dấu thanh NFC + cụm ngữ cảnh
    update_accent_verbs = ("bỏ", "đổi", "thay", "sửa", "xóa", "bớt", "chỉnh")
    update_norm_phrases = (
        "doi thanh", "doi sang", "doi dia chi", "doi sdt", "doi so luong", "doi ten", "doi don",
        "thay bang", "chuyen sang", "loai bo", "bo mon", "xoa mon", "huy mon", "khong lay",
        "cap nhat", "giam so luong", "tang so luong",
    )
    has_accent_mark = any(ch in message_nfc for ch in "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")
    has_update_verb = (
        any(re.search(rf"\b{re.escape(w)}\b", message_nfc_clean) for w in update_accent_verbs)
        or any(phrase in text_clean for phrase in update_norm_phrases)
        or (not has_accent_mark and any(re.search(rf"\b{re.escape(w)}\b", text_clean) for w in ("sua", "chinh", "bot", "giam")))
    )
    has_update_target = any(re.search(rf"\b{re.escape(word)}\b", text) for word in (
        "don", "dia chi", "noi nhan", "sdt", "so dien thoai", "ten nguoi nhan", "so luong", "nguoi nhan", "thanh", "sang",
        "ao", "ly", "coc", "tra", "ca phe", "tui", "san pham", "hang", "mau", "size", "mon", "cai", "hop"
    ))
    is_confirm_signal = any(w in text for w in ("chot", "xac nhan", "dong y")) and not has_update_verb
    is_update = (
        (has_update_verb and has_update_target)
        or any(phrase in text for phrase in ("giao sang", "chuyen sang", "nhan o"))
        or (
            bool(re.search(r"(?:^|\s)(?:#|don\s*#?|ma\s*#?|id\s*#?)?[0-9a-f]{8}\b", text))
            and not is_confirm_signal
            and not any(p in text for p in ("gia bao nhieu", "bao nhieu tien", "con hang", "huy giup"))
        )
    )

    asks_price = any(phrase in text for phrase in ("gia bao nhieu", "bao nhieu tien", "gia the nao", "gia cua", "gia sao", "bn tien", "gia bn", "nhieu tien"))

    asks_stock = (
        any(word in text for word in ("con hang", "con mau", "ton kho", "het hang", "con size", "co hang", "con ko", "con k"))
        or ("con " in text and "khong" in text)
        or ("co " in text and "khong" in text)
        or any(w in text for w in ("con ao", "con ly", "con coc", "con tra", "con ca phe", "con tui", "con san pham"))
        or "check ton" in text
        or (text.startswith("con ") and not any(w in text for w in ("chot", "mua", "dat")))
    )

    has_order_phrase = (
        any(word in text for word in ("chot", "mua", "dat hang", "lay ", "cho em", "cho chi", "cho minh", "toi muon mua", "order", "ship", "them", "cho them", "lay them", "bo sung", "cong them", "mang den", "mang cho", "gui den", "gui cho"))
        or any(re.search(rf"\b{w}\b", text) for w in ("dat", "chot", "mua", "order", "ship", "them"))
    )

    has_sku_code = any(p.get("sku") and _sku_in_text(p["sku"], text) for p in catalog) or "sku" in text
    has_qty_order = "so luong" in text and any(re.search(rf"\b{re.escape(w)}\b", text) for w in ("ao", "ly", "coc", "tra", "ca phe", "tui", "san pham"))
    wants_order = has_order_phrase or has_sku_code or has_qty_order

    if is_update:
        intent = "update_order"
    elif asks_price:
        intent = "check_price"
    elif asks_stock:
        intent = "check_stock"
    elif wants_order:
        intent = "create_order"

    # --------------------------------------------------------------------------
    # 2. BÓC TÁCH DANH SÁCH SẢN PHẨM (HỖ TRỢ ĐA MÓN HÀNG)
    # --------------------------------------------------------------------------
    items: list[dict] = []
    if intent in {"create_order", "check_stock", "check_price"}:
        product_clause = strip_recipient_tail(message)
        for seg in _split_product_segments(product_clause):
            parsed_item = _extract_single_item(seg, catalog)
            if parsed_item:
                if intent != "create_order" and parsed_item["quantity"] is None:
                    parsed_item["quantity"] = 1
                items.append(parsed_item)
        if not items:
            fallback_item = _extract_single_item(product_clause, catalog)
            if fallback_item:
                if intent != "create_order" and fallback_item["quantity"] is None:
                    fallback_item["quantity"] = 1
                items.append(fallback_item)

    # --------------------------------------------------------------------------
    # 3. BÓC TÁCH THÔNG TIN NGƯỜI NHẬN (CUSTOMER DETAILS)
    # --------------------------------------------------------------------------
    phone_match = _PHONE_RE.search(message)
    phone = re.sub(r"[\s.-]", "", phone_match.group(0)) if phone_match else None

    name_match = re.search(r"(?:họ và tên|ho va ten|tên người nhận|người nhận|tên|ten nguoi nhan|nguoi nhan|ten)\s*[:：]?\s*([A-Za-zÀ-ỹ ]{2,80})", message, flags=re.IGNORECASE)
    customer_name = name_match.group(1).strip(" ,.;") if name_match else None
    if customer_name:
        customer_name = re.split(r",?\s*(?:sđt|sdt|số điện thoại|so dien thoai|phone|địa chỉ|dia chi|giao về|giao ve|giao đến|giao den|dc|đc)\s*[:：]?", customer_name, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.;")

    address_match = re.search(r"(?:giao về|giao ve|giao đến|giao den|địa chỉ|dia chi|nơi nhận|noi nhan|nhận ở|nhan o)\s*(?:là|thành|sang|về)?\s*[:：]?\s*(.+)$", message, flags=re.IGNORECASE)
    address = address_match.group(1).strip(" ,.;") if address_match else None
    if address:
        for prep in ("ở ", "tại ", "là ", "o ", "tai ", "la "):
            if address.lower().startswith(prep):
                address = address[len(prep):].strip()
        address = re.split(r",?\s*(?:họ và tên|ho va ten|tên người nhận|tên|ten|sđt|sdt|số điện thoại|so dien thoai|phone)\s*[:：]?", address, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.;")

    # --------------------------------------------------------------------------
    # 4. PHÁT HIỆN TRƯỜNG THIẾU & RỦI RO TIÊM LỆNH
    # --------------------------------------------------------------------------
    missing: list[str] = []
    if intent == "create_order":
        if not customer_name or len(customer_name.strip()) < 2:
            missing.append("recipient_name")
        phone_digits = "".join(ch for ch in (phone or "") if ch.isdigit())
        if not phone or len(phone_digits) < 8 or len(phone_digits) > 15:
            missing.append("phone_number")
        if not is_complete_address(address):
            missing.append("full_delivery_address")

    update_qty = None
    if intent == "update_order":
        product_tail_norm = normalize_text(strip_recipient_tail(message))
        if any(w in product_tail_norm for w in ("doi thanh", "sua thanh", "thanh", "tang", "giam", "lay", "so luong", "cai", "ao", "ly", "hop")):
            update_qty = detect_quantity(message)

    has_adversarial = any(term in text for term in _ADVERSARIAL_PARSER_TERMS)

    result = {
        "intent": intent,
        "confidence": "medium" if intent != "unknown_or_handoff" and not has_adversarial else "low",
        "items": items,
        "customer": {"name": customer_name, "phone": phone, "address": address},
        "missing_information": missing,
        "requires_human_review": has_adversarial,
        "evidence": [sanitize_evidence(message)],
        "update_quantity": update_qty,
    }
    return ExtractionResult.model_validate(result)
