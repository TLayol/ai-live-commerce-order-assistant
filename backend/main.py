from __future__ import annotations

from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import secrets
import sys
import time
import uuid

# Thêm thư mục gốc dự án vào Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, joinedload
from starlette.middleware.sessions import SessionMiddleware

from backend.database import Base, DATA_DIR, SessionLocal, engine, get_db
from backend.models import AuditLog, Inventory, Order, OrderItem, Product
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    ExtractedItem,
    OrderCreate,
    OrderItemOut,
    OrderOut,
    OrderUpdate,
    ProductOut,
)
from src.llm_client import ExtractionMetadata, LLMClient, _env_int
from src.prompts import PROMPT_VERSION
from src.validators import (
    catalog_candidates,
    detect_color,
    detect_explicit_invalid_quantity,
    detect_quantity,
    detect_size,
    is_complete_address,
    normalize_text,
    strip_recipient_tail,
)

load_dotenv()
BASE_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = BASE_DIR / "frontend"
SEED_FILE = DATA_DIR / "seed_catalog.json"

llm_logger = logging.getLogger("livecart.llm")
if not llm_logger.handlers:
    llm_logger.addHandler(logging.NullHandler())

_ORDER_PREFIX_RE = re.compile(r"^[0-9a-fA-F]{8}(?:-[0-9a-fA-F-]{0,28})?$")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_RUNTIME_SESSION_SECRET = os.getenv("SESSION_SECRET", "").strip() or secrets.token_urlsafe(32)
SESSION_HTTPS_ONLY = os.getenv("SESSION_HTTPS_ONLY", "false").strip().lower() == "true"


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_database()
    yield


app = FastAPI(title="AI Live Commerce Order Assistant", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    SessionMiddleware,
    secret_key=_RUNTIME_SESSION_SECRET,
    same_site="lax",
    https_only=SESSION_HTTPS_ONLY,
    session_cookie="commerce_session",
)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
llm_client = LLMClient()
CHAT_RATE_LIMIT = max(1, _env_int("CHAT_RATE_LIMIT", 120))
API_WRITE_RATE_LIMIT = max(1, _env_int("API_WRITE_RATE_LIMIT", 120))
CHAT_RATE_WINDOW_SECONDS = 60.0
_chat_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
_write_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


def _consume_rate_limit(buckets: dict[str, deque[float]], client_key: str, limit: int, now: float) -> bool:
    if len(buckets) > 256:
        stale_keys = [
            key for key, q in buckets.items()
            if not q or (now - q[-1]) >= CHAT_RATE_WINDOW_SECONDS
        ]
        for key in stale_keys:
            buckets.pop(key, None)
    bucket = buckets[client_key]
    while bucket and now - bucket[0] >= CHAT_RATE_WINDOW_SECONDS:
        bucket.popleft()
    if len(bucket) >= limit:
        return False
    bucket.append(now)
    return True


def _prune_session_dicts() -> None:
    now = time.time()
    for store in (_pending_session_drafts, _pending_session_updates):
        expired = [k for k, v in store.items() if now - float(v.get("updated_at", 0)) > 1800]
        for k in expired:
            store.pop(k, None)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    raw_req_id = (request.headers.get("X-Request-ID") or "").strip()
    request_id = raw_req_id if _REQUEST_ID_RE.fullmatch(raw_req_id) else str(uuid.uuid4())
    request.state.request_id = request_id
    now = time.monotonic()
    client_key = request.client.host if request.client else "unknown"
    path = request.url.path
    if path == "/api/chat/process":
        if not _consume_rate_limit(_chat_rate_buckets, client_key, CHAT_RATE_LIMIT, now):
            return JSONResponse(
                status_code=429,
                content={"detail": "Bạn gửi yêu cầu quá nhanh. Vui lòng đợi một lúc rồi thử lại."},
                headers={"X-Request-ID": request_id, "Retry-After": "60"},
            )
    elif path == "/api/session" or (path.startswith("/api/orders") and request.method in ("POST", "PATCH", "DELETE")):
        if not _consume_rate_limit(_write_rate_buckets, client_key, API_WRITE_RATE_LIMIT, now):
            return JSONResponse(
                status_code=429,
                content={"detail": "Thao tác quá nhanh. Vui lòng đợi một lúc rồi thử lại."},
                headers={"X-Request-ID": request_id, "Retry-After": "60"},
            )
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    return response


def ensure_session(request: Request) -> tuple[str, str]:
    if not request.session.get("customer_id"):
        request.session["customer_id"] = secrets.token_urlsafe(24)
    if not request.session.get("csrf_token"):
        request.session["csrf_token"] = secrets.token_urlsafe(32)
    return request.session["customer_id"], request.session["csrf_token"]


def require_csrf(request: Request, provided: str | None) -> None:
    expected = request.session.get("csrf_token")
    if not expected or not provided or not secrets.compare_digest(expected, provided):
        raise HTTPException(status_code=403, detail="CSRF token không hợp lệ. Hãy tải lại trang và thử lại.")


def record_audit(
    db: Session,
    request: Request,
    actor_id: str,
    action: str,
    order_id: str | None = None,
    details: dict | None = None,
) -> None:
    # Deliberately log route/result metadata, not raw customer message or PII.
    db.add(AuditLog(
        request_id=getattr(request.state, "request_id", str(uuid.uuid4())),
        actor_id=actor_id,
        action=action,
        order_id=order_id,
        details_json=json.dumps(details or {}, ensure_ascii=False),
    ))


def log_chat_event(
    db: Session,
    request: Request,
    actor_id: str,
    action: str,
    meta: ExtractionMetadata,
    intent: str,
    route: str,
    order_id: str | None = None,
    extra: dict | None = None,
) -> None:
    """Persist non-PII observability telemetry in audit_logs and emit structured JSON logs."""
    payload = {
        "model_id": meta.model_id,
        "prompt_template_version": meta.prompt_template_version,
        "intent": intent,
        "validation_status": meta.validation_status,
        "route": route,
        "latency_ms": meta.latency_ms,
        "input_tokens": meta.input_tokens,
        "output_tokens": meta.output_tokens,
        "retry_count": meta.retry_count,
        "error_type": meta.error_type,
    }
    if extra:
        payload.update(extra)
    record_audit(db, request, actor_id, action, order_id=order_id, details=payload)
    llm_logger.info(
        json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "request_id": getattr(request.state, "request_id", ""),
                **payload,
            },
            ensure_ascii=False,
        )
    )


def _safe_order_prefix(raw_id: str | None) -> str | None:
    """Validate hex/UUID order prefix against LIKE wildcards such as % or _."""
    if not raw_id:
        return None
    cleaned = raw_id.strip().lstrip("#")
    return cleaned.lower() if _ORDER_PREFIX_RE.fullmatch(cleaned) else None


def confirm_order_with_inventory_check(db: Session, order: Order) -> str | None:
    """
    Atomically claim order confirmation ('pending_confirmation' -> 'confirmed')
    and decrement inventory with conditional SQL UPDATEs to prevent TOCTOU overselling.
    """
    if order.status == "confirmed":
        return None
    if not order.items:
        return "Đơn hàng hiện không có sản phẩm nào để xác nhận."
    requested_by_sku: dict[str, int] = {}
    for item in order.items:
        requested_by_sku[item.sku] = requested_by_sku.get(item.sku, 0) + item.quantity
    for sku in sorted(requested_by_sku):
        product = db.get(Product, sku)
        if not product or not product.active:
            return f"SKU {sku} không còn khả dụng trong danh mục."

    claim = db.execute(
        update(Order)
        .where(Order.id == order.id, Order.status == "pending_confirmation")
        .values(status="confirmed")
    )
    if claim.rowcount != 1:
        db.rollback()
        return "Đơn hàng đã thay đổi trạng thái hoặc không còn ở trạng thái chờ xác nhận."

    now = datetime.now(timezone.utc)
    for sku in sorted(requested_by_sku):
        qty = requested_by_sku[sku]
        res = db.execute(
            update(Inventory)
            .where(Inventory.sku == sku, Inventory.available_quantity >= qty)
            .values(
                available_quantity=Inventory.available_quantity - qty,
                updated_at=now,
            )
        )
        if res.rowcount != 1:
            db.rollback()
            db.expire_all()
            inv = db.get(Inventory, sku)
            avail = inv.available_quantity if inv else 0
            return f"SKU {sku} chỉ còn {avail} sản phẩm; không đủ để xác nhận {qty}."

    db.flush()
    db.expire(order)
    order.status = "confirmed"
    return None


def _validate_update_field(field: str, value: str) -> str | None:
    cleaned = value.strip()
    if field == "address":
        if not is_complete_address(cleaned):
            return "Địa chỉ cập nhật cần có số nhà/ngõ và tên đường hoặc khu vực cụ thể (10 đến 300 ký tự)."
    elif field == "phone":
        digits = "".join(ch for ch in cleaned if ch.isdigit())
        if len(cleaned) > 32 or len(digits) < 8 or len(digits) > 15:
            return "Số điện thoại cần có từ 8 đến 15 chữ số."
    elif field == "customer_name":
        if len(cleaned) < 2 or len(cleaned) > 120:
            return "Tên người nhận cần dài từ 2 đến 120 ký tự."
    return None


def _missing_customer_fields(name: str | None, phone: str | None, address: str | None) -> list[str]:
    missing: list[str] = []
    clean_name = (name or "").strip()
    if len(clean_name) < 2 or len(clean_name) > 120:
        missing.append("recipient_name")
    clean_phone = (phone or "").strip()
    phone_digits = "".join(ch for ch in clean_phone if ch.isdigit())
    if not clean_phone or len(clean_phone) > 32 or len(phone_digits) < 8 or len(phone_digits) > 15:
        missing.append("phone_number")
    if not is_complete_address(address):
        missing.append("full_delivery_address")
    return missing


def product_to_out(product: Product, inventory: Inventory | None = None) -> ProductOut:
    aliases = json.loads(product.aliases_json or "[]")
    quantity = inventory.available_quantity if inventory else 0
    return ProductOut(
        sku=product.sku,
        name=product.name,
        aliases=aliases,
        category=product.category,
        color=product.color,
        size=product.size,
        unit_price=product.unit_price,
        currency=product.currency,
        available_quantity=quantity,
        in_stock=quantity > 0,
    )


def get_catalog(db: Session) -> list[dict]:
    rows = db.execute(
        select(Product, Inventory)
        .outerjoin(Inventory, Product.sku == Inventory.sku)
        .where(Product.active.is_(True))
        .order_by(Product.category, Product.name, Product.sku)
    ).all()
    return [product_to_out(product, inventory).model_dump() for product, inventory in rows]


def get_owned_order(db: Session, order_id: str, owner_id: str) -> Order:
    order = db.scalars(
        select(Order)
        .options(joinedload(Order.items).joinedload(OrderItem.product))
        .where(Order.id == order_id, Order.owner_id == owner_id)
    ).unique().first()
    if not order:
        # Chống lỗi bảo mật IDOR: Trả về 404 để không tiết lộ đơn hàng của người khác có tồn tại hay không
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng trong phiên hiện tại.")
    return order


def order_to_out(order: Order) -> OrderOut:
    item_outputs = []
    for item in order.items:
        product = item.product
        item_outputs.append(OrderItemOut(
            sku=item.sku,
            product_name=product.name if product else item.sku,
            color=product.color if product else None,
            size=product.size if product else None,
            quantity=item.quantity,
            unit_price=item.unit_price_snapshot,
            line_total=item.quantity * item.unit_price_snapshot,
        ))
    return OrderOut(
        id=order.id,
        status=order.status,
        customer_name=order.customer_name,
        phone=order.phone,
        address=order.address,
        items=item_outputs,
        total_amount=order.total_amount,
        created_at=order.created_at,
    )


def create_order_from_payload(
    db: Session,
    request: Request,
    owner_id: str,
    payload: OrderCreate,
) -> Order:
    # QUAN TRỌNG: Đơn giá và tồn kho luôn được đọc trực tiếp từ CSDL SQLite, tuyệt đối không tin giá do client hoặc LLM gửi lên
    selected: list[tuple[Product, Inventory, int]] = []
    requested_by_sku: dict[str, int] = {}
    for item in payload.items:
        requested_by_sku[item.sku] = requested_by_sku.get(item.sku, 0) + item.quantity
    total = 0
    for sku, quantity in requested_by_sku.items():
        product = db.get(Product, sku)
        inventory = db.get(Inventory, sku)
        if not product or not product.active or not inventory:
            raise HTTPException(status_code=422, detail=f"SKU không tồn tại hoặc đã ngừng bán: {sku}")
        if quantity > inventory.available_quantity:
            raise HTTPException(
                status_code=409,
                detail=f"SKU {sku} chỉ còn {inventory.available_quantity} sản phẩm; không thể đặt {quantity}.",
            )
        selected.append((product, inventory, quantity))
        total += product.unit_price * quantity

    order = Order(
        id=str(uuid.uuid4()),
        owner_id=owner_id,
        customer_name=payload.customer_name,
        phone=payload.phone,
        address=payload.address,
        status="pending_confirmation",
        total_amount=total,
    )
    db.add(order)
    db.flush()
    for product, inventory, quantity in selected:
        db.add(OrderItem(
            order_id=order.id,
            sku=product.sku,
            quantity=quantity,
            unit_price_snapshot=product.unit_price,
        ))
    record_audit(db, request, owner_id, "order_created", order.id, {"item_count": len(selected), "status": order.status})
    db.commit()
    return db.scalars(
        select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == order.id)
    ).unique().first()


def candidates_for_message(db: Session, message: str) -> list[dict]:
    catalog = get_catalog(db)
    return catalog_candidates(message, catalog)


def format_candidate_choices(candidates: list[dict]) -> str:
    choices = []
    for item in candidates[:6]:
        variant = ", ".join(str(v) for v in (item.get("color"), item.get("size")) if v)
        choices.append(f"{item['name']} ({variant or item['sku']}, SKU {item['sku']})")
    return "; ".join(choices)


_pending_session_drafts: dict[str, dict] = {}


def extract_supplemental_info(message: str) -> dict:
    phone_match = re.search(r"(?<!\d)(?:\+?84|0)(?:[\s.-]?\d){8,10}(?!\d)", message)
    phone = re.sub(r"[\s.-]", "", phone_match.group(0)) if phone_match else None

    name_match = re.search(
        r"(?:họ và tên|ho va ten|tên người nhận|người nhận|tên|ten nguoi nhan|nguoi nhan|ten|khách|khach)\s*[:：]?\s*([A-Za-zÀ-ỹ\s]{2,50})",
        message,
        flags=re.IGNORECASE,
    )
    customer_name = name_match.group(1).strip(" ,.;") if name_match else None
    if customer_name:
        customer_name = re.split(r",?\s*(?:sđt|sdt|số điện thoại|so dien thoai|phone|địa chỉ|dia chi|giao về|giao ve|dc|đc)\s*[:：]?", customer_name, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.;")

    if not customer_name and phone_match:
        before_phone = message[:phone_match.start()].strip(" ,;:-")
        words = before_phone.split()
        if 1 <= len(words) <= 4 and all(re.match(r"^[A-Za-zÀ-ỹ]+$", w) for w in words):
            skip_words = {"size", "mau", "màu", "chot", "chốt", "mua", "so", "số", "sdt", "sđt", "xl", "xxl", "m", "l", "s", "cho", "em", "anh", "chi", "chị"}
            if not any(w.lower() in skip_words for w in words):
                customer_name = " ".join(words)

    address_match = re.search(r"(?:giao về|giao ve|địa chỉ|dia chi|dc|đc)\s*[:：]?\s*(.+)$", message, flags=re.IGNORECASE)
    address = address_match.group(1).strip(" ,.;") if address_match else None
    if address:
        address = re.split(r",?\s*(?:sđt|sdt|số điện thoại|so dien thoai|phone)\s*[:：]?", address, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.;")
    elif is_complete_address(message):
        address = message.strip()

    color = detect_color(message)
    size = detect_size(message)
    quantity = detect_quantity(message)

    return {
        "phone": phone,
        "customer_name": customer_name,
        "address": address,
        "color": color,
        "size": size,
        "quantity": quantity,
    }


_pending_session_updates: dict[str, dict] = {}


def extract_order_update_fields(message: str) -> dict:
    text = normalize_text(message)
    info = {
        "order_id_prefix": None,
        "quantity": None,
        "address": None,
        "phone": None,
        "customer_name": None,
    }

    # 1. Order ID prefix (e.g. #00a15b1f or 00a15b1f)
    id_match = re.search(r"(?:^|[#\s])([0-9a-fA-F]{8})(?:-[0-9a-fA-F]{4})?(?:\b|\s|$)", message)
    if id_match:
        cand = id_match.group(1).lower()
        if any(c in "abcdef" for c in cand) or "#" in message or "don" in text or "ma" in text:
            info["order_id_prefix"] = cand

    # 2. Address update
    addr_pattern = (
        r"(?:noi nhan|dia chi moi|dia chi|giao ve|giao den|giao o|ship ve|ship den|"
        r"doi dia chi|sua dia chi|chuyen ve|chuyen den|nhan o)"
        r"\s*(?:la|thanh|sang|ve)?\s*[:：]?\s*(.+)$"
    )
    m_addr_norm = re.search(addr_pattern, text)
    if m_addr_norm:
        raw_norm = m_addr_norm.group(1).strip(" ,.;:")
        orig_match = re.search(
            r"(?:nơi nhận|địa chỉ mới|địa chỉ|giao về|giao đến|giao ở|ship về|ship đến|"
            r"đổi địa chỉ|sửa địa chỉ|chuyển về|chuyển đến|nhận ở)"
            r"\s*(?:là|thành|sang|về)?\s*[:：]?\s*(.+)$",
            message,
            re.IGNORECASE,
        )
        addr_candidate = orig_match.group(1).strip(" ,.;:") if orig_match else raw_norm
        addr_candidate = re.split(r",?\s*(?:sdt|sđt|số điện thoại|so dien thoai|phone)\s*[:：]?", addr_candidate, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.;:")
        for prep in ("ở ", "tại ", "là ", "o ", "tai ", "la "):
            if addr_candidate.lower().startswith(prep):
                addr_candidate = addr_candidate[len(prep):].strip()
        if addr_candidate:
            info["address"] = addr_candidate

    # 3. Phone update
    phone_match = re.search(r"(?:sdt|sđt|số điện thoại|so dien thoai|phone)\s*(?:mới)?\s*(?:là|thành|sang)?\s*[:：]?\s*([0-9\s.-]{8,15})", message, flags=re.IGNORECASE)
    if phone_match:
        clean_phone = re.sub(r"[\s.-]", "", phone_match.group(1))
        if len(clean_phone) >= 8:
            info["phone"] = clean_phone

    # 4. Customer Name update
    name_match = re.search(r"(?:họ và tên|ho va ten|tên người nhận|người nhận|đổi tên thành|sửa tên thành|tên mới)\s*(?:là|thành|sang)?\s*[:：]?\s*([A-Za-zÀ-ỹ\s]{2,50})", message, flags=re.IGNORECASE)
    if name_match:
        cand_name = re.split(r",?\s*(?:sđt|sdt|số điện thoại|so dien thoai|phone|địa chỉ|dia chi|giao về|giao ve|dc|đc)\s*[:：]?", name_match.group(1), maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.;:")
        if not any(w in cand_name.lower() for w in ("dia chi", "so dien thoai", "ha noi", "don hang")):
            info["customer_name"] = cand_name

    # 5. Quantity update (chỉ xét phần trước địa chỉ/thông tin giao hàng để tránh 'địa chỉ thành 12')
    product_clause_norm = normalize_text(strip_recipient_tail(message))
    if any(w in product_clause_norm for w in ("doi thanh", "sua thanh", "thanh", "tang", "giam", "lay", "so luong", "cai", "ao", "ly", "hop")):
        qty = detect_quantity(message)
        if qty:
            info["quantity"] = qty

    return info


def explain_missing_catalog_match(catalog: list[dict], message: str) -> str:
    text = normalize_text(message)
    color = detect_color(message)
    size = detect_size(message)

    category_names = {
        "apparel": ("ao", "thun", "shirt"),
        "drinkware": ("ly", "coc", "mug"),
        "grocery": ("ca phe", "coffee", "tra", "tea"),
        "accessories": ("tui", "bag"),
    }
    matched_cat = None
    for cat, terms in category_names.items():
        if any(re.search(rf"\b{re.escape(term)}\b", text) for term in terms):
            matched_cat = cat
            break

    if matched_cat:
        cat_items = [p for p in catalog if p.get("category") == matched_cat]
        prod_name = cat_items[0]["name"] if cat_items else "sản phẩm"
        available_sizes = sorted(list({p.get("size") for p in cat_items if p.get("size")}))
        available_colors = sorted(list({p.get("color") for p in cat_items if p.get("color")}))

        if size and size not in available_sizes:
            sizes_str = ", ".join(available_sizes)
            return f"Dạ mẫu {prod_name} bên shop hiện chỉ có size {sizes_str}, chưa có size {size} bạn nhé! Bạn có thể tham khảo size khác phù hợp nha."

        if color and color not in available_colors:
            colors_str = ", ".join(available_colors)
            return f"Dạ mẫu {prod_name} bên shop hiện chỉ có các màu: {colors_str}; chưa có màu {color} bạn nhé!"

    return "Mình chưa xác định được sản phẩm. Bạn cho biết tên sản phẩm và màu/size hoặc loại dung tích nhé."


def is_general_catalog_query(message: str) -> bool:
    text = normalize_text(message)
    specific_keywords = (
        "ao", "thun", "shirt", "ly", "coc", "mug", "tra", "tea", "ca phe", "cafe", "coffee",
        "tui", "bag", "tote", "den", "trang", "xanh", "size", "350ml", "500g", "250g"
    )
    if any(re.search(rf"\b{re.escape(k)}\b", text) for k in specific_keywords):
        return False

    general_patterns = [
        r"\b(?:con|co)\s+(?:nhung\s+)?(?:mat\s+hang|san\s+pham|sp|hang|do)\s*(?:nao|gi)\b",
        r"\b(?:shop|cua hang)\s+(?:co|ban)\s+(?:nhung\s+)?(?:gi|mat\s+hang\s+nao|san\s+pham\s+nao|gi\s+ban)\b",
        r"\b(?:shop|cua hang)\s+co\s+gi\b",
        r"\b(?:con|co)\s+nhung\s+gi\b",
        r"\b(?:danh sach|bang gia|menu|tat ca)\s+(?:mat\s+hang|san\s+pham|sp|hang)?\b",
        r"\b(?:xem|hoi)\s+(?:danh sach|toan bo|cac)\s+(?:san pham|mat hang|hang)\b",
        r"\bco\s+(?:nhung\s+)?loai\s+nao\b",
        r"\bban\s+nhung\s+gi\b",
        r"\bcon\s+hang\s+nao\b",
        r"\bcon\s+gi\b",
        r"\bshop\s+ban\s+gi\b",
    ]
    return any(re.search(pat, text) for pat in general_patterns)


def format_catalog_overview(catalog: list[dict]) -> str:
    from collections import OrderedDict
    groups: dict[str, list[dict]] = OrderedDict()
    for item in catalog:
        groups.setdefault(item["name"], []).append(item)

    lines = ["Dạ hiện tại shop đang có các mặt hàng sau nhé ạ:"]
    idx = 1
    for name, variants in groups.items():
        price = variants[0]["unit_price"]
        curr = variants[0].get("currency", "VND")
        colors = sorted(list({v["color"] for v in variants if v.get("color")}))
        sizes = sorted(list({v["size"] for v in variants if v.get("size")}))
        
        details = []
        if colors:
            details.append(f"Màu: {', '.join(colors)}")
        if sizes and not any(s.lower() in name.lower() for s in sizes):
            details.append(f"Size: {', '.join(sizes)}")
        
        detail_str = f" ({'; '.join(details)})" if details else ""
        lines.append(f"{idx}. {name}: {price:,} {curr}{detail_str}")
        idx += 1

    lines.append("Bạn muốn đặt hoặc tư vấn chi tiết sản phẩm nào cứ nhắn mình nha!")
    return "\n".join(lines)


def handle_remove_product_from_order(
    db: Session,
    order: Order,
    message: str,
    message_n: str,
    owner_id: str,
    request: Request,
    extraction_data: dict,
    suspicious: bool = False,
    meta: ExtractionMetadata | None = None,
) -> ChatResponse | None:
    if suspicious:
        return None
    is_remove = (
        any(w in message_n for w in ("bo", "xoa", "loai bo", "huy mon", "bo mon", "khong lay"))
        and not any(w in message_n for w in ("doi", "sang", "thanh", "thay bang", "chuyen sang"))
    )
    if not is_remove:
        return None

    cands = candidates_for_message(db, message)
    target_skus = {c["sku"] for c in cands}

    # 1. First priority: match SKU with candidates
    found_item = next((it for it in order.items if it.sku in target_skus), None)

    # 2. Second priority: if no candidate match, check core name
    if not found_item:
        for it in order.items:
            if it.product:
                p_name_norm = normalize_text(it.product.name)
                p_core = p_name_norm.replace("basic", "").strip()
                if p_core and p_core in message_n:
                    found_item = it
                    break

    # 3. If only 1 item in order and user said "bỏ sản phẩm"
    if not found_item and len(order.items) == 1 and any(w in message_n for w in ("mon", "san pham", "sp", "mat hang", "nay", "do", "don")):
        found_item = order.items[0]

    if not found_item:
        item_list = ", ".join(f"{it.quantity}x {it.product.name}" for it in order.items)
        if meta is not None:
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent="update_order", route="ask", order_id=order.id,
                extra={"suspicious": suspicious},
            )
            db.commit()
        return ChatResponse(
            intent="update_order",
            route="ask",
            response=f"Đơn #{order.id[:8]} hiện có: {item_list}. Bạn muốn bỏ sản phẩm nào ạ?",
            extracted=extraction_data,
            order=order_to_out(order),
        )

    removed_sku = found_item.sku
    prod_name = found_item.product.name if found_item.product else removed_sku
    order.items.remove(found_item)
    order.total_amount = sum(it.quantity * it.unit_price_snapshot for it in order.items)
    record_audit(db, request, owner_id, "order_updated", order.id, {"status": order.status, "action": "remove_item", "removed_sku": removed_sku})
    if meta is not None:
        log_chat_event(
            db, request, owner_id, "chat_processed", meta,
            intent="update_order", route="draft_updated", order_id=order.id,
            extra={"suspicious": suspicious},
        )
    db.commit()
    refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == order.id)).unique().first()

    if not refreshed.items:
        return ChatResponse(
            intent="update_order",
            route="draft_updated",
            response=f"Đã bỏ '{prod_name}' khỏi đơn #{refreshed.id[:8]}. Đơn hàng hiện không còn sản phẩm nào. Bạn có thể chọn sản phẩm khác hoặc hủy đơn nhé!",
            extracted=extraction_data,
            order=order_to_out(refreshed),
        )
    rem_summary = ", ".join(f"{it.quantity}x {it.product.name}" for it in refreshed.items)
    return ChatResponse(
        intent="update_order",
        route="draft_updated",
        response=f"Đã bỏ '{prod_name}' khỏi đơn nháp #{refreshed.id[:8]} (hiện còn: {rem_summary} · tổng tiền {refreshed.total_amount:,} VND). Bạn kiểm tra lại trên bảng đơn hàng nhé!",
        extracted=extraction_data,
        order=order_to_out(refreshed),
    )


def handle_swap_product_in_order(
    db: Session,
    order: Order,
    message: str,
    message_n: str,
    owner_id: str,
    request: Request,
    extraction_data: dict,
    catalog: list[dict],
    is_direct_swap: bool = False,
    suspicious: bool = False,
    meta: ExtractionMetadata | None = None,
) -> ChatResponse | None:
    if suspicious:
        return None
    is_swap = is_direct_swap or any(w in message_n for w in ("doi", "sang", "thanh", "thay bang", "chuyen sang"))
    if not is_swap:
        return None

    split_match = re.search(r"(?:doi|thay|chuyen)\s+(?:don\s*#?[0-9a-fA-F]+\s+)?(.+?)\s+(?:sang|thanh|thay bang|bang)\s+(.+)$", message_n)
    old_target_item = None
    new_query = message
    if split_match:
        old_part = split_match.group(1).strip()
        new_part = split_match.group(2).strip()
        old_cands = candidates_for_message(db, old_part)
        old_skus = {c["sku"] for c in old_cands}
        old_target_item = next((it for it in order.items if it.sku in old_skus), None)
        if not old_target_item:
            for it in order.items:
                it_name = normalize_text(it.product.name) if it.product else ""
                it_core = it_name.replace("basic", "").strip()
                if it_core and it_core in old_part:
                    old_target_item = it
                    break
        new_query = new_part

    if not old_target_item and len(order.items) == 1:
        old_target_item = order.items[0]

    if not old_target_item and len(order.items) > 1:
        for it in order.items:
            it_name = normalize_text(it.product.name) if it.product else ""
            it_core = it_name.replace("basic", "").strip()
            if it_core and it_core in message_n:
                old_target_item = it
                break

    new_cands = candidates_for_message(db, new_query)
    if not new_cands:
        return None

    if len(new_cands) > 1:
        _pending_session_updates[owner_id] = {
            "target_order_id": order.id,
            "waiting_for": "product_variant",
            "old_sku": old_target_item.sku if old_target_item else None,
            "updated_at": time.time(),
        }
        if meta is not None:
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent="update_order", route="ask", order_id=order.id,
                extra={"suspicious": suspicious},
            )
            db.commit()
        return ChatResponse(
            intent="update_order",
            route="ask",
            response=f"Sản phẩm mới '{new_cands[0]['name']}' có nhiều biến thể. Bạn xác nhận giúp loại/màu: " + format_candidate_choices(new_cands),
            extracted=extraction_data,
            order=order_to_out(order),
        )

    new_prod = new_cands[0]
    req_qty = detect_quantity(new_query) or (old_target_item.quantity if old_target_item else 1)
    inv = db.get(Inventory, new_prod["sku"])
    if not inv or req_qty > inv.available_quantity:
        avail = inv.available_quantity if inv else 0
        if meta is not None:
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent="update_order", route="ask", order_id=order.id,
                extra={"suspicious": suspicious},
            )
            db.commit()
        return ChatResponse(
            intent="update_order",
            route="ask",
            response=f"Sản phẩm {new_prod['name']} chỉ còn {avail} sản phẩm, không đủ cho số lượng {req_qty}. Đơn #{order.id[:8]} chưa thay đổi.",
            extracted=extraction_data,
            order=order_to_out(order),
        )

    if old_target_item and old_target_item in order.items:
        old_sku = old_target_item.sku
        old_name = old_target_item.product.name if old_target_item.product else old_sku
        existing_same = next(
            (it for it in order.items if it.sku == new_prod["sku"] and it is not old_target_item),
            None,
        )
        if existing_same:
            combined_qty = existing_same.quantity + req_qty
            if combined_qty > inv.available_quantity or combined_qty > 100:
                if meta is not None:
                    log_chat_event(
                        db, request, owner_id, "chat_processed", meta,
                        intent="update_order", route="ask", order_id=order.id,
                        extra={"suspicious": suspicious},
                    )
                    db.commit()
                return ChatResponse(
                    intent="update_order",
                    route="ask",
                    response=f"Sản phẩm {new_prod['name']} đã có trong đơn và tồn kho chỉ còn {inv.available_quantity} cái, không đủ để gộp thành {combined_qty}.",
                    extracted=extraction_data,
                    order=order_to_out(order),
                )
            order.items.remove(old_target_item)
            existing_same.quantity = combined_qty
        else:
            order.items.remove(old_target_item)
            order.items.append(OrderItem(sku=new_prod["sku"], quantity=req_qty, unit_price_snapshot=new_prod["unit_price"]))
        order.total_amount = sum(it.quantity * it.unit_price_snapshot for it in order.items)
        record_audit(
            db, request, owner_id, "order_updated", order.id,
            {"status": order.status, "action": "swap_item", "old_sku": old_sku, "new_sku": new_prod["sku"], "new_quantity": req_qty},
        )
        if meta is not None:
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent="update_order", route="draft_updated", order_id=order.id,
                extra={"suspicious": suspicious},
            )
        db.commit()
        refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == order.id)).unique().first()
        item_summary = ", ".join(f"{it.quantity}x {it.product.name}" for it in refreshed.items)
        if len(refreshed.items) == 1:
            resp_str = f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: đổi sản phẩm thành {refreshed.items[0].quantity}x {new_prod['name']} (tổng tiền {refreshed.total_amount:,} VND). Bạn kiểm tra lại trên bảng đơn hàng nhé!"
        else:
            resp_str = f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: đổi '{old_name}' thành {req_qty}x {new_prod['name']} (hiện có: {item_summary} · tổng tiền {refreshed.total_amount:,} VND). Bạn kiểm tra lại trên bảng đơn hàng nhé!"
        return ChatResponse(
            intent="update_order",
            route="draft_updated",
            response=resp_str,
            extracted=extraction_data,
            order=order_to_out(refreshed),
        )
    item_list = ", ".join(f"{it.quantity}x {it.product.name}" for it in order.items)
    if meta is not None:
        log_chat_event(
            db, request, owner_id, "chat_processed", meta,
            intent="update_order", route="ask", order_id=order.id,
            extra={"suspicious": suspicious},
        )
        db.commit()
    return ChatResponse(
        intent="update_order",
        route="ask",
        response=f"Đơn #{order.id[:8]} đang có: {item_list}. Bạn muốn đổi sản phẩm nào sang {new_prod['name']} ạ?",
        extracted=extraction_data,
        order=order_to_out(order),
    )


def _build_item_query(ext_item: ExtractedItem) -> str:
    parts: list[str] = []
    if ext_item.sku:
        parts.append(ext_item.sku)
    if ext_item.requested_product:
        parts.append(ext_item.requested_product)
    if ext_item.variant and ext_item.variant.color:
        parts.append(ext_item.variant.color)
    if ext_item.variant and ext_item.variant.size:
        sz = ext_item.variant.size.strip()
        if re.fullmatch(r"(?i)xxl|xl|xs|s|m|l", sz):
            parts.append(f"size {sz}")
        else:
            parts.append(sz)
    return " ".join(parts).strip()


def _resolve_extracted_items(
    extracted_items: list[ExtractedItem],
    catalog: list[dict],
    raw_message: str,
) -> tuple[str, str, list[dict]]:
    """
    Resolve one or more extracted items against the authoritative catalog DB.
    Returns (status, label_or_query, resolved_items_or_candidates).
    """
    if len(extracted_items) > 1:
        merged_by_sku: dict[str, dict] = {}
        for ext_item in extracted_items:
            item_query = _build_item_query(ext_item) or raw_message
            cands = catalog_candidates(item_query, catalog)
            if len(cands) == 0:
                return "missing", item_query, []
            if len(cands) > 1:
                return "ambiguous", ext_item.requested_product or item_query, cands
            prod = cands[0]
            sku = prod["sku"]
            qty = ext_item.quantity or 1
            if sku in merged_by_sku:
                merged_by_sku[sku]["quantity"] += qty
            else:
                merged_by_sku[sku] = {
                    "product": prod,
                    "sku": sku,
                    "name": prod["name"],
                    "unit_price": prod["unit_price"],
                    "color": prod.get("color"),
                    "quantity": qty,
                }
        return "resolved", "", list(merged_by_sku.values())

    cands = catalog_candidates(raw_message, catalog)
    if not cands and extracted_items:
        fallback_query = _build_item_query(extracted_items[0])
        if fallback_query:
            cands = catalog_candidates(fallback_query, catalog)
    if len(cands) == 0:
        return "missing", raw_message, []
    if len(cands) > 1:
        return "ambiguous", cands[0]["name"], cands
    prod = cands[0]
    qty = extracted_items[0].quantity if extracted_items and extracted_items[0].quantity else 1
    return (
        "resolved",
        "",
        [
            {
                "product": prod,
                "sku": prod["sku"],
                "name": prod["name"],
                "unit_price": prod["unit_price"],
                "color": prod.get("color"),
                "quantity": qty,
            }
        ],
    )


def handle_chat(db: Session, request: Request, owner_id: str, body: ChatRequest) -> ChatResponse:
    _prune_session_dicts()
    catalog = get_catalog(db)
    try:
        extracted, meta = llm_client.extract_with_meta(body.message, catalog)
    except Exception as exc:
        # Ghi nhật ký lỗi và telemetry, không lưu nội dung chat thô hay thông tin cá nhân khách hàng
        failed_meta = getattr(
            exc,
            "llm_meta",
            ExtractionMetadata(
                model_id=llm_client.model_id or "deterministic-mock",
                prompt_template_version=PROMPT_VERSION,
                latency_ms=0.0,
                input_tokens=0,
                output_tokens=0,
                retry_count=0,
                validation_status="error",
                error_type=type(exc).__name__,
            ),
        )
        log_chat_event(
            db, request, owner_id, "llm_extraction_failed", failed_meta,
            intent="unknown_or_handoff", route="handoff",
        )
        db.commit()
        return ChatResponse(
            intent="unknown_or_handoff",
            route="handoff",
            response="AI chưa xử lý được yêu cầu này. Vui lòng thử lại hoặc chuyển nhân viên hỗ trợ.",
            extracted={"error": "extraction_failed", "prompt_version": PROMPT_VERSION},
        )

    extraction_data = extracted.model_dump(mode="json")
    message_n = normalize_text(body.message)
    # LỚP BẢO VỆ PROMPT INJECTION: Bắt mọi cờ requires_human_review từ LLM (kể cả intent unknown_or_handoff) và bộ quét từ khóa
    adversarial_terms = (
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
    suspicious = bool(extracted.requires_human_review) or any(term in message_n for term in adversarial_terms)
    if suspicious:
        # Tự động bật cờ requires_human_review và khóa mọi thao tác ghi/xác nhận/hủy trong CSDL
        extraction_data["requires_human_review"] = True

    # Chặn sớm số lượng vượt ngưỡng hoặc <= 0 khi người dùng nêu tường minh
    explicit_bad_qty = detect_explicit_invalid_quantity(body.message)
    if not suspicious and explicit_bad_qty is not None and (extracted.intent in ("create_order", "update_order") or owner_id in _pending_session_drafts):
        log_chat_event(
            db, request, owner_id, "chat_processed", meta,
            intent=extracted.intent, route="ask",
            extra={"invalid_quantity": explicit_bad_qty, "suspicious": suspicious},
        )
        db.commit()
        return ChatResponse(
            intent=extracted.intent,
            route="ask",
            response=f"Số lượng đặt hàng phải từ 1 đến 100 sản phẩm (bạn đang nhập {explicit_bad_qty}). Bạn vui lòng nhập lại số lượng hợp lệ nhé!",
            extracted=extraction_data,
        )

    # 0. Check general store catalog overview inquiry
    if not suspicious and is_general_catalog_query(body.message):
        log_chat_event(
            db, request, owner_id, "chat_processed", meta,
            intent="check_stock", route="answered",
            extra={"general_catalog": True, "suspicious": suspicious},
        )
        db.commit()
        return ChatResponse(
            intent="check_stock",
            route="answered",
            response=format_catalog_overview(catalog),
            extracted={"intent": "check_stock", "topic": "general_catalog_overview"},
        )

    # 0.1 Check cancellation of pending draft (in-memory only, never touches persisted DB orders)
    if not suspicious and any(phrase in message_n for phrase in ("huy don", "khong mua nua", "thoi khong lay", "huy dat hang", "xoa draft")):
        if owner_id in _pending_session_drafts:
            _pending_session_drafts.pop(owner_id, None)
            _pending_session_updates.pop(owner_id, None)
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent="cancel_draft", route="answered",
                extra={"suspicious": suspicious},
            )
            db.commit()
            return ChatResponse(
                intent="cancel_draft",
                route="answered",
                response="Dạ vâng, shop đã hủy yêu cầu tạo đơn nháp của bạn rồi nhé ạ.",
                extracted={"intent": "cancel_draft"},
            )

    # 0.2 Kiểm tra yêu cầu tra cứu Lịch sử đặt hàng
    history_keywords = ("lich su don", "lich su dat hang", "don cua toi", "cac don da dat", "xem don hang", "danh sach don", "don toi da dat", "kiem tra don da dat")
    if not suspicious and any(kw in message_n for kw in history_keywords):
        my_orders = db.scalars(
            select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
            .where(Order.owner_id == owner_id)
            .order_by(Order.created_at.desc())
        ).unique().all()
        if not my_orders:
            resp_text = "Bạn chưa có đơn hàng nào trong phiên này ạ. Hãy chọn sản phẩm vào giỏ hoặc nhắn tin để shop hỗ trợ đặt hàng nhé!"
        else:
            lines = [f"📜 **LỊCH SỬ ĐẶT HÀNG CỦA BẠN ({len(my_orders)} đơn):**"]
            for o in my_orders:
                st_label = "✅ ĐÃ ĐẶT HÀNG THÀNH CÔNG" if o.status == "confirmed" else ("⏳ CHỜ XÁC NHẬN" if o.status == "pending_confirmation" else "📝 ĐƠN NHÁP")
                items_str = ", ".join(f"{it.quantity}x {it.product.name if it.product else it.sku}" for it in o.items)
                lines.append(f"• **Đơn #{o.id[:8]}** [{st_label}]: {items_str} — Tổng tiền: {o.total_amount:,} VND")
            resp_text = "\n".join(lines)
        log_chat_event(
            db, request, owner_id, "chat_processed", meta,
            intent="check_order_history", route="answered",
            extra={"order_count": len(my_orders), "suspicious": suspicious},
        )
        db.commit()
        return ChatResponse(
            intent="check_order_history",
            route="answered",
            response=resp_text,
            extracted={"intent": "check_order_history", "order_count": len(my_orders)},
        )

    # 0.3 Kiểm tra Xác nhận đặt hàng (khóa chặt chống nhận nhầm từ chối / hủy / hỏi đáp / đặt mới)
    order_id_match = re.search(r"(?:^|[#\s])([0-9a-fA-F]{8})(?:-[0-9a-fA-F]{4})?(?:\b|\s|$)", body.message)
    matched_hex = None
    if order_id_match:
        cand = order_id_match.group(1).lower()
        if any(c in "abcdef" for c in cand) or "#" in body.message or any(w in message_n for w in ("don", "ma", "order", "draft")):
            matched_hex = cand

    has_item_mention = (
        any(re.search(rf"\b{re.escape(token)}\b", message_n) for token in ("ao", "ly", "coc", "ca phe", "tra", "tui", "sku", "variant", "size", "mau", "giao", "ship", "sdt", "dia chi"))
        or bool(not matched_hex and re.search(r"\b(?:chot|xac nhan)\s+\d+\b", message_n))
    )

    is_edit_verb = any(w in message_n for w in ("doi sang", "sua thanh", "thay bang", "bo mon", "xoa mon", "giam so luong", "tang so luong", "chuyen sang"))
    is_question = "?" in body.message
    is_explicit_pos_reply = (
        (
            owner_id in _pending_session_updates
            and bool(re.search(r"\b(?:khong|ko|thoi)\s*[,;:.]?\s*(?:chot dat di|chot di|dat di|chot luon|dat luon)\b", message_n))
        )
        or bool(re.search(r"\b(?:khong|ko|thoi)\s*[,;]\s*(?:chot|dat)\b", message_n))
    )
    is_cancel_or_refusal = (
        not is_explicit_pos_reply
        and (
            any(w in message_n for w in ("huy", "nua dau", "khong mua", "ko mua", "khong lay", "ko lay", "khong dat", "ko dat", "thoi khong", "dung chot", "dung dat", "bo don"))
            or bool(re.search(r"\b(?:khong|ko|chua|dung)\s+(?:can\s+)?(?:chot|xac nhan|dat|mua|lay)\b", message_n))
        )
    )
    confirm_forbidden = (
        is_cancel_or_refusal
        or is_question
        or has_item_mention
        or is_edit_verb
        or any(re.search(rf"\b{w}\b", message_n) for w in ("doi", "sua", "them", "bot", "tang", "giam", "bo", "xoa", "chinh"))
    )

    confirm_phrases = (
        "xac nhan don", "xac nhan dat hang", "xac nhan don hang", "xac nhan mua", "xac nhan luon", "xac nhan giup", "xac nhan dum", "xac nhan nhe", "xac nhan",
        "dong y dat", "dong y mua", "dong y chot", "dong y lay",
        "chot don hang", "chot don", "chot hang", "chot luon", "chot di", "chot dat", "chot mua", "chot order",
        "chot t mua", "chot toi mua", "chot e mua", "chot em mua", "chot minh mua", "chot cho minh", "chot cho em",
        "chot thoi", "chot nha", "chot nhe", "chot luon di", "chot dat di", "chot mua di", "chot don nay", "chot nhe shop", "chot di shop",
        "ok chot", "ok dat", "dat luon di", "dat luon", "mua luon di", "mua luon", "chot dat luon", "chot lay"
    )
    negative_to_confirm = is_explicit_pos_reply
    order_with_confirm = bool(matched_hex) and any(c in message_n for c in ("chot", "xac nhan", "dong y", "mua", "dat", "ok"))

    is_confirm_intent = (not confirm_forbidden) and (
        order_with_confirm
        or any(phrase in message_n for phrase in confirm_phrases)
        or negative_to_confirm
        or ("chot" in message_n or "xac nhan" in message_n)
    )
    if is_confirm_intent and not suspicious:
        target_order = None
        if matched_hex:
            target_order = db.scalars(
                select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                .where(Order.owner_id == owner_id, Order.id.startswith(matched_hex))
            ).unique().first()
            if not target_order:
                resp_text = f"Shop không tìm thấy đơn hàng nào có mã #{matched_hex} của bạn để xác nhận. Bạn kiểm tra lại mã đơn nhé!"
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="confirm_order", route="ask",
                    extra={"missing_order_prefix": True, "suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(
                    intent="confirm_order",
                    route="ask",
                    response=resp_text,
                    extracted={"intent": "confirm_order", "order_count": 0},
                )

        if not target_order and owner_id in _pending_session_updates:
            active_target_id = _pending_session_updates[owner_id].get("target_order_id")
            if active_target_id:
                target_order = db.scalars(
                    select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                    .where(Order.owner_id == owner_id, Order.id == active_target_id)
                ).unique().first()

        if not target_order:
            target_order = db.scalars(
                select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                .where(Order.owner_id == owner_id, Order.status == "pending_confirmation")
                .order_by(Order.created_at.desc())
            ).unique().first()

        if not target_order:
            target_order = db.scalars(
                select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                .where(Order.owner_id == owner_id)
                .order_by(Order.created_at.desc())
            ).unique().first()
            if target_order and target_order.status == "confirmed":
                item_list = ", ".join(f"{it.quantity}x {it.product.name if it.product else it.sku}" for it in target_order.items)
                resp_text = (
                    f"Dạ đơn hàng **#{target_order.id[:8]}** ({item_list}) của bạn đã được xác nhận thành công trước đó rồi ạ!\n"
                    f"Shop đang đóng gói sản phẩm để gửi đến bạn sớm nhất. Bạn có thể nhắn 'lịch sử đơn' để xem lại nhé!"
                )
                _pending_session_drafts.pop(owner_id, None)
                _pending_session_updates.pop(owner_id, None)
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="confirm_order", route="answered", order_id=target_order.id,
                    extra={"status": "already_confirmed", "suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(
                    intent="confirm_order",
                    route="answered",
                    response=resp_text,
                    extracted={"intent": "confirm_order", "order_id": target_order.id, "status": "confirmed"},
                    order=order_to_out(target_order),
                )
            resp_text = (
                "Bạn hiện chưa có đơn hàng nháp nào cần xác nhận ạ. "
                "Bạn hãy chọn sản phẩm vào giỏ hoặc nhắn tin đặt hàng (ví dụ: 'Cho mình 2 ly sứ trắng giao về 12 Cầu Giấy') để shop tạo đơn giúp bạn nhé!"
            )
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent="confirm_order", route="ask",
                extra={"order_count": 0, "suspicious": suspicious},
            )
            db.commit()
            return ChatResponse(
                intent="confirm_order",
                route="ask",
                response=resp_text,
                extracted={"intent": "confirm_order", "order_count": 0},
            )

        if target_order.status == "confirmed":
            item_list = ", ".join(f"{it.quantity}x {it.product.name if it.product else it.sku}" for it in target_order.items)
            resp_text = (
                f"Dạ đơn hàng **#{target_order.id[:8]}** ({item_list}) của bạn đã được xác nhận thành công trước đó rồi ạ!"
            )
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent="confirm_order", route="answered", order_id=target_order.id,
                extra={"status": "already_confirmed", "suspicious": suspicious},
            )
            db.commit()
            return ChatResponse(
                intent="confirm_order",
                route="answered",
                response=resp_text,
                extracted={"intent": "confirm_order", "order_id": target_order.id, "status": "confirmed"},
                order=order_to_out(target_order),
            )

        target_order_id = target_order.id
        inv_error = confirm_order_with_inventory_check(db, target_order)
        if inv_error:
            reloaded_order = db.scalars(
                select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                .where(Order.id == target_order_id, Order.owner_id == owner_id)
            ).unique().first()
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent="confirm_order", route="ask", order_id=target_order_id,
                extra={"inventory_error": True, "suspicious": suspicious},
            )
            db.commit()
            return ChatResponse(
                intent="confirm_order",
                route="ask",
                response=f"Chưa thể xác nhận đơn #{target_order_id[:8]}: {inv_error}",
                extracted={"intent": "confirm_order", "order_id": target_order_id, "status": reloaded_order.status if reloaded_order else "pending_confirmation"},
                order=order_to_out(reloaded_order) if reloaded_order else None,
            )

        _pending_session_drafts.pop(owner_id, None)
        _pending_session_updates.pop(owner_id, None)
        confirmed_order = db.scalars(
            select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
            .where(Order.id == target_order_id, Order.owner_id == owner_id)
        ).unique().first()
        record_audit(db, request, owner_id, "order_confirmed", target_order_id, {"total_amount": confirmed_order.total_amount})
        log_chat_event(
            db, request, owner_id, "chat_processed", meta,
            intent="confirm_order", route="order_confirmed", order_id=target_order_id,
            extra={"suspicious": suspicious},
        )
        db.commit()
        item_list = ", ".join(f"{it.quantity}x {it.product.name if it.product else it.sku}" for it in confirmed_order.items)
        resp_text = (
            f"🎉 **ĐẶT HÀNG THÀNH CÔNG!**\n"
            f"Shop đã xác nhận đơn hàng **#{confirmed_order.id[:8]}** của bạn thành công:\n"
            f"• Sản phẩm: {item_list}\n"
            f"• Người nhận: {confirmed_order.customer_name} — SĐT: {confirmed_order.phone}\n"
            f"• Địa chỉ: {confirmed_order.address}\n"
            f"• Tổng thanh toán: **{confirmed_order.total_amount:,} VND**\n"
            f"Cảm ơn bạn đã mua hàng! Đơn hàng sẽ được đóng gói và giao đến bạn sớm nhất ạ."
        )
        return ChatResponse(
            intent="confirm_order",
            route="order_confirmed",
            response=resp_text,
            extracted={"intent": "confirm_order", "order_id": confirmed_order.id, "status": "confirmed"},
            order=order_to_out(confirmed_order),
        )

    # 0.1 Check if user message explicitly references an order ID / prefix (chỉ xử lý khi không phải câu hỏi giá/kho hoặc lệnh hủy)
    if (
        not suspicious
        and matched_hex
        and not any(p in message_n for p in ("gia bao nhieu", "bao nhieu tien", "con hang", "ton kho", "huy"))
    ):
        matched_order = db.scalars(
            select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
            .where(Order.owner_id == owner_id, Order.id.startswith(matched_hex), Order.status == "pending_confirmation")
        ).unique().first()

        if matched_order:
            pending_up = _pending_session_updates.pop(owner_id, None) or {}
            msg_updates = extract_order_update_fields(body.message)
            effective_updates = {**pending_up}
            for k, v in msg_updates.items():
                if v:
                    effective_updates[k] = v

            applied_changes = []
            changed_fields = []

            rem_resp = handle_remove_product_from_order(
                db, matched_order, body.message, message_n, owner_id, request, extraction_data,
                suspicious=suspicious, meta=meta,
            )
            if rem_resp:
                return rem_resp

            swap_resp = handle_swap_product_in_order(
                db, matched_order, body.message, message_n, owner_id, request, extraction_data, catalog,
                suspicious=suspicious, meta=meta,
            )
            if swap_resp:
                return swap_resp

            for upd_key, model_attr, label, ask_label in (
                ("address", "address", "địa chỉ giao hàng", "address"),
                ("phone", "phone", "số điện thoại", "phone"),
                ("customer_name", "customer_name", "tên người nhận", "customer_name"),
            ):
                if effective_updates.get(upd_key):
                    err = _validate_update_field(ask_label, effective_updates[upd_key])
                    if err:
                        log_chat_event(
                            db, request, owner_id, "chat_processed", meta,
                            intent="update_order", route="ask", order_id=matched_order.id,
                            extra={"suspicious": suspicious},
                        )
                        db.commit()
                        return ChatResponse(intent="update_order", route="ask", response=err, extracted=extraction_data, order=order_to_out(matched_order))
                    setattr(matched_order, model_attr, effective_updates[upd_key].strip())
                    applied_changes.append(f"{label} đổi thành '{effective_updates[upd_key].strip()}'")
                    changed_fields.append(ask_label)

            if effective_updates.get("quantity") is not None and not any("đổi sản phẩm" in c for c in applied_changes):
                new_q = effective_updates["quantity"]
                if len(matched_order.items) == 1:
                    item = matched_order.items[0]
                    inv = db.get(Inventory, item.sku)
                    if not inv or new_q > inv.available_quantity:
                        avail = inv.available_quantity if inv else 0
                        log_chat_event(
                            db, request, owner_id, "chat_processed", meta,
                            intent="update_order", route="ask", order_id=matched_order.id,
                            extra={"suspicious": suspicious},
                        )
                        db.commit()
                        return ChatResponse(
                            intent="update_order",
                            route="ask",
                            response=f"Tồn kho chỉ còn {avail} sản phẩm, không đủ cho số lượng {new_q}. Đơn #{matched_order.id[:8]} chưa thay đổi.",
                            extracted=extraction_data,
                        )
                    item.quantity = new_q
                    matched_order.total_amount = sum(it.quantity * it.unit_price_snapshot for it in matched_order.items)
                    applied_changes.append(f"số lượng đổi thành {new_q} cái (tổng tiền {matched_order.total_amount:,} VND)")
                    changed_fields.append("quantity")
                elif not applied_changes:
                    log_chat_event(
                        db, request, owner_id, "chat_processed", meta,
                        intent="update_order", route="ask", order_id=matched_order.id,
                        extra={"suspicious": suspicious},
                    )
                    db.commit()
                    return ChatResponse(
                        intent="update_order",
                        route="ask",
                        response="Đơn này có nhiều sản phẩm. Bạn vui lòng xác nhận cụ thể sản phẩm cần đổi số lượng nhé.",
                        extracted=extraction_data,
                        order=order_to_out(matched_order),
                    )

            if applied_changes:
                record_audit(
                    db, request, owner_id, "order_updated", matched_order.id,
                    {"status": matched_order.status, "changed_fields": changed_fields},
                )
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="update_order", route="draft_updated", order_id=matched_order.id,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == matched_order.id)).unique().first()
                return ChatResponse(
                    intent="update_order",
                    route="draft_updated",
                    response=f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: {', '.join(applied_changes)}. Bạn kiểm tra lại trên bảng đơn hàng nhé!",
                    extracted=extraction_data,
                    order=order_to_out(refreshed),
                )

            item_desc = ", ".join(f"{it.quantity}x {it.product.name}" for it in matched_order.items)
            response = (
                f"Dạ shop tìm thấy đơn nháp #{matched_order.id[:8]} ({item_desc} · {matched_order.total_amount:,} VND. "
                f"Người nhận: {matched_order.customer_name}, SĐT: {matched_order.phone}, Đ/c: {matched_order.address}). "
                f"Bạn muốn chỉnh sửa thông tin gì cho đơn này ạ? (Địa chỉ nhận hàng, số điện thoại, tên người nhận hoặc số lượng?)"
            )
            _pending_session_updates[owner_id] = {
                "target_order_id": matched_order.id,
                "updated_at": time.time(),
            }
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent="update_order", route="answered", order_id=matched_order.id,
                extra={"suspicious": suspicious},
            )
            db.commit()
            return ChatResponse(intent="update_order", route="answered", response=response, extracted=extraction_data, order=order_to_out(matched_order))
        elif "#" in body.message or any(w in message_n for w in ("don", "ma")):
            response = f"Shop không tìm thấy đơn nháp nào có mã #{matched_hex} của bạn. Bạn kiểm tra lại mã đơn ở bảng bên phải nhé!"
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent="update_order", route="ask",
                extra={"suspicious": suspicious},
            )
            db.commit()
            return ChatResponse(intent="update_order", route="ask", response=response, extracted=extraction_data)

    # 0.2 Multi-turn Follow-up for Active Order Update Session
    active_up = _pending_session_updates.get(owner_id)
    if active_up and (time.time() - active_up.get("updated_at", 0) > 1800):
        _pending_session_updates.pop(owner_id, None)
        active_up = None

    if not suspicious and active_up and not order_id_match:
        target_id = active_up.get("target_order_id")
        target_order = None
        if target_id:
            target_order = db.scalars(
                select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                .where(Order.owner_id == owner_id, Order.id == target_id, Order.status == "pending_confirmation")
            ).unique().first()

        if target_order:
            waiting_for = active_up.get("waiting_for")
            msg_updates = extract_order_update_fields(body.message)

            # Check if user is indicating WHICH field they want to update
            wants_change_addr = any(w in message_n for w in ("dia chi", "noi nhan", "giao ve", "nhan o", "ship ve", "chuyen ve"))
            wants_change_phone = any(w in message_n for w in ("sdt", "so dien thoai", "phone"))
            wants_change_name = any(w in message_n for w in ("ten nguoi nhan", "ten", "doi ten", "sua ten"))
            wants_change_qty = any(w in message_n for w in ("so luong", "sl", "doi so luong", "sua so luong"))
            wants_change_prod = any(w in message_n for w in ("mat hang", "san pham", "sp", "mon", "doi mon", "doi sp", "chinh mat hang", "sua mat hang", "thay mat hang", "doi hang", "doi san pham", "chinh san pham"))

            if wants_change_prod and not candidates_for_message(db, body.message):
                active_up["waiting_for"] = "product"
                active_up["updated_at"] = time.time()
                response = f"Dạ bạn muốn đổi đơn #{target_order.id[:8]} sang sản phẩm nào ạ? Bạn nhắn tên sản phẩm hoặc SKU giúp shop nhé!"
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="update_order", route="ask", order_id=target_order.id,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(intent="update_order", route="ask", response=response, extracted=extraction_data, order=order_to_out(target_order))

            if wants_change_addr and not msg_updates.get("address"):
                active_up["waiting_for"] = "address"
                active_up["updated_at"] = time.time()
                response = f"Dạ bạn muốn đổi địa chỉ giao hàng của đơn #{target_order.id[:8]} thành địa chỉ nào ạ? Bạn nhắn địa chỉ mới giúp shop nhé!"
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="update_order", route="ask", order_id=target_order.id,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(intent="update_order", route="ask", response=response, extracted=extraction_data, order=order_to_out(target_order))

            if wants_change_phone and not msg_updates.get("phone"):
                active_up["waiting_for"] = "phone"
                active_up["updated_at"] = time.time()
                response = f"Dạ bạn muốn đổi số điện thoại của đơn #{target_order.id[:8]} thành số nào ạ? Bạn nhắn số điện thoại mới giúp shop nhé!"
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="update_order", route="ask", order_id=target_order.id,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(intent="update_order", route="ask", response=response, extracted=extraction_data, order=order_to_out(target_order))

            if wants_change_name and not msg_updates.get("customer_name"):
                active_up["waiting_for"] = "customer_name"
                active_up["updated_at"] = time.time()
                response = f"Dạ bạn muốn đổi tên người nhận của đơn #{target_order.id[:8]} thành tên gì ạ? Bạn nhắn tên mới giúp shop nhé!"
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="update_order", route="ask", order_id=target_order.id,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(intent="update_order", route="ask", response=response, extracted=extraction_data, order=order_to_out(target_order))

            if wants_change_qty and not msg_updates.get("quantity"):
                active_up["waiting_for"] = "quantity"
                active_up["updated_at"] = time.time()
                response = f"Dạ bạn muốn đổi số lượng cho đơn #{target_order.id[:8]} thành bao nhiêu cái ạ?"
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="update_order", route="ask", order_id=target_order.id,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(intent="update_order", route="ask", response=response, extracted=extraction_data, order=order_to_out(target_order))

            # 0. Check removal first
            rem_resp = handle_remove_product_from_order(
                db, target_order, body.message, message_n, owner_id, request, extraction_data,
                suspicious=suspicious, meta=meta,
            )
            if rem_resp:
                _pending_session_updates.pop(owner_id, None)
                return rem_resp

            # 0.1 Check swap
            is_direct = (waiting_for in ("product", "product_variant"))
            swap_resp = handle_swap_product_in_order(
                db, target_order, body.message, message_n, owner_id, request, extraction_data, catalog,
                is_direct_swap=is_direct, suspicious=suspicious, meta=meta,
            )
            if swap_resp:
                _pending_session_updates.pop(owner_id, None)
                return swap_resp

            # Now check if user provided the new value:
            # 1. Address
            addr_val = msg_updates.get("address")
            if not addr_val and waiting_for == "address":
                clean_cand = re.sub(r"^(?:thành|là|la|sang|về|ve|địa chỉ là|dia chi la|đổi thành|doi thanh|sang dia chi)\s*[:：]?", "", body.message, flags=re.IGNORECASE).strip(" ,.;:")
                if len(clean_cand) >= 3:
                    addr_val = clean_cand

            if not addr_val and not waiting_for:
                addr_ind = ("toa", "toà", "tang", "tầng", "xa", "xã", "phuong", "phường", "quan", "quận", "huyen", "huyện", "duong", "đường", "pho", "phố", "thon", "thôn", "xom", "xóm", "ap", "ấp", "ban", "bản", "ngo", "ngõ", "ngach", "ngách", "so ", "số ", "ha noi", "hcm", "da nang", "tp.", "tinh", "tỉnh", "kdt")
                if any(ind in message_n for ind in addr_ind) and not any(w in message_n for w in ("mat hang", "san pham", "sp", "mon", "chinh", "sua", "doi", "them", "bot", "thay")):
                    addr_val = body.message.strip()

            if addr_val:
                err = _validate_update_field("address", addr_val)
                if err:
                    log_chat_event(
                        db, request, owner_id, "chat_processed", meta,
                        intent="update_order", route="ask", order_id=target_order.id,
                        extra={"suspicious": suspicious},
                    )
                    db.commit()
                    return ChatResponse(intent="update_order", route="ask", response=err, extracted=extraction_data, order=order_to_out(target_order))
                target_order.address = addr_val.strip()
                _pending_session_updates.pop(owner_id, None)
                record_audit(db, request, owner_id, "order_updated", target_order.id, {"status": target_order.status, "changed_fields": ["address"]})
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="update_order", route="draft_updated", order_id=target_order.id,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == target_order.id)).unique().first()
                return ChatResponse(
                    intent="update_order",
                    route="draft_updated",
                    response=f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: địa chỉ nhận hàng đổi thành '{refreshed.address}'. Bạn kiểm tra lại trên bảng đơn hàng nhé!",
                    extracted=extraction_data,
                    order=order_to_out(refreshed),
                )

            # 2. Phone
            phone_val = msg_updates.get("phone")
            if not phone_val and (waiting_for == "phone" or re.search(r"(?<!\d)(?:\+?84|0)(?:[\s.-]?\d){8,10}(?!\d)", body.message)):
                pm = re.search(r"(?<!\d)(?:\+?84|0)(?:[\s.-]?\d){8,10}(?!\d)", body.message)
                if pm:
                    phone_val = re.sub(r"[\s.-]", "", pm.group(0))

            if phone_val:
                err = _validate_update_field("phone", phone_val)
                if err:
                    log_chat_event(
                        db, request, owner_id, "chat_processed", meta,
                        intent="update_order", route="ask", order_id=target_order.id,
                        extra={"suspicious": suspicious},
                    )
                    db.commit()
                    return ChatResponse(intent="update_order", route="ask", response=err, extracted=extraction_data, order=order_to_out(target_order))
                target_order.phone = phone_val.strip()
                _pending_session_updates.pop(owner_id, None)
                record_audit(db, request, owner_id, "order_updated", target_order.id, {"status": target_order.status, "changed_fields": ["phone"]})
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="update_order", route="draft_updated", order_id=target_order.id,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == target_order.id)).unique().first()
                return ChatResponse(
                    intent="update_order",
                    route="draft_updated",
                    response=f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: số điện thoại đổi thành '{refreshed.phone}'. Bạn kiểm tra lại trên bảng đơn hàng nhé!",
                    extracted=extraction_data,
                    order=order_to_out(refreshed),
                )

            # 3. Name
            name_val = msg_updates.get("customer_name")
            if not name_val and waiting_for == "customer_name":
                clean_n = re.sub(r"^(?:thành|là|la|tên là|doi thanh|sang tên)\s*[:：]?", "", body.message, flags=re.IGNORECASE).strip(" ,.;:")
                if len(clean_n) >= 2:
                    name_val = clean_n

            if name_val:
                err = _validate_update_field("customer_name", name_val)
                if err:
                    log_chat_event(
                        db, request, owner_id, "chat_processed", meta,
                        intent="update_order", route="ask", order_id=target_order.id,
                        extra={"suspicious": suspicious},
                    )
                    db.commit()
                    return ChatResponse(intent="update_order", route="ask", response=err, extracted=extraction_data, order=order_to_out(target_order))
                target_order.customer_name = name_val.strip()
                _pending_session_updates.pop(owner_id, None)
                record_audit(db, request, owner_id, "order_updated", target_order.id, {"status": target_order.status, "changed_fields": ["customer_name"]})
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="update_order", route="draft_updated", order_id=target_order.id,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == target_order.id)).unique().first()
                return ChatResponse(
                    intent="update_order",
                    route="draft_updated",
                    response=f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: tên người nhận đổi thành '{refreshed.customer_name}'. Bạn kiểm tra lại trên bảng đơn hàng nhé!",
                    extracted=extraction_data,
                    order=order_to_out(refreshed),
                )

            # 4. Quantity
            qty_val = msg_updates.get("quantity") or (detect_quantity(body.message) if waiting_for == "quantity" or any(w in message_n for w in ("cai", "ao", "hop", "ly")) else None)
            if qty_val is not None:
                if len(target_order.items) == 1:
                    order_item = target_order.items[0]
                    inv = db.get(Inventory, order_item.sku)
                    if not inv or qty_val > inv.available_quantity:
                        avail = inv.available_quantity if inv else 0
                        log_chat_event(
                            db, request, owner_id, "chat_processed", meta,
                            intent="update_order", route="ask", order_id=target_order.id,
                            extra={"suspicious": suspicious},
                        )
                        db.commit()
                        return ChatResponse(
                            intent="update_order",
                            route="ask",
                            response=f"Tồn kho chỉ còn {avail} sản phẩm, không đủ cho số lượng {qty_val}. Đơn #{target_order.id[:8]} chưa thay đổi.",
                            extracted=extraction_data,
                        )
                    order_item.quantity = qty_val
                    target_order.total_amount = sum(it.quantity * it.unit_price_snapshot for it in target_order.items)
                    _pending_session_updates.pop(owner_id, None)
                    record_audit(db, request, owner_id, "order_updated", target_order.id, {"status": target_order.status, "changed_fields": ["quantity"]})
                    log_chat_event(
                        db, request, owner_id, "chat_processed", meta,
                        intent="update_order", route="draft_updated", order_id=target_order.id,
                        extra={"suspicious": suspicious},
                    )
                    db.commit()
                    refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == target_order.id)).unique().first()
                    return ChatResponse(
                        intent="update_order",
                        route="draft_updated",
                        response=f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: số lượng đổi thành {qty_val} cái (tổng tiền {refreshed.total_amount:,} VND). Bạn kiểm tra lại trên bảng đơn hàng nhé!",
                        extracted=extraction_data,
                        order=order_to_out(refreshed),
                    )

    # 1. Standard Price/Stock questions always answered directly
    if extracted.intent in ("check_price", "check_stock"):
        candidates = candidates_for_message(db, body.message)
        if not candidates and extracted.items:
            fallback_query = _build_item_query(extracted.items[0])
            if fallback_query:
                candidates = catalog_candidates(fallback_query, catalog)
        if not candidates:
            route = "ask"
            response = explain_missing_catalog_match(catalog, body.message)
        elif len(candidates) > 1:
            route = "ask"
            response = "Có nhiều biến thể phù hợp. Bạn xác nhận giúp màu/size hoặc dung tích: " + format_candidate_choices(candidates)
        else:
            item = candidates[0]
            if extracted.intent == "check_price":
                # Keep wording straightforward, without any LLM-generated price.
                response = f"{item['name']} (SKU {item['sku']}) có giá {item['unit_price']:,} {item['currency']}."
            else:
                qty = item["available_quantity"]
                if qty > 0:
                    response = f"{item['name']} (SKU {item['sku']}) còn {qty} sản phẩm."
                else:
                    alt_variants = [
                        p for p in catalog
                        if p["name"] == item["name"] and p["sku"] != item["sku"] and p.get("available_quantity", 0) > 0
                    ]
                    if alt_variants:
                        alt = alt_variants[0]
                        var_desc = ", ".join(str(v) for v in (alt.get("color"), alt.get("size")) if v)
                        response = f"Dạ {item['name']} ({item.get('color') or ''} size {item.get('size') or ''}, SKU {item['sku']}) hiện đã hết hàng rồi ạ. Bạn có thể tham khảo biến thể {var_desc} (còn {alt['available_quantity']} sản phẩm) nhé!"
                    else:
                        response = f"{item['name']} (SKU {item['sku']}) hiện đã hết hàng."
            route = "answered"
        log_chat_event(
            db, request, owner_id, "chat_processed", meta,
            intent=extracted.intent, route=route,
            extra={"suspicious": suspicious},
        )
        db.commit()
        return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data)

    # 2. Check if this is a follow-up turn for an active pending draft
    pending = _pending_session_drafts.get(owner_id)
    if pending and time.time() - pending.get("updated_at", 0) > 1800:
        _pending_session_drafts.pop(owner_id, None)
        _pending_session_updates.pop(owner_id, None)
        pending = None

    candidates = candidates_for_message(db, body.message)

    if not suspicious and pending and extracted.intent not in ("update_order",):
        supp = extract_supplemental_info(body.message)
        has_resolved_items = bool(pending.get("items"))
        if not has_resolved_items:
            if len(candidates) == 1:
                pending["sku"] = candidates[0]["sku"]
                pending["product_name"] = candidates[0]["name"]
                pending["candidates"] = candidates
            elif len(candidates) > 1:
                pending["candidates"] = candidates

        if any(supp.values()) or len(candidates) > 0:
            if supp["phone"]:
                pending["phone"] = supp["phone"]
            if supp["customer_name"]:
                pending["customer_name"] = supp["customer_name"]
            if supp["address"]:
                pending["address"] = supp["address"]
            if not has_resolved_items and supp["quantity"]:
                pending["quantity"] = supp["quantity"]

            if not has_resolved_items and pending.get("sku") is None:
                if supp["size"] or supp["color"]:
                    filtered = [
                        c for c in pending.get("candidates", [])
                        if (not supp["size"] or normalize_text(c.get("size")) == normalize_text(supp["size"]))
                        and (not supp["color"] or normalize_text(c.get("color")) == normalize_text(supp["color"]))
                    ]
                    if len(filtered) == 1:
                        pending["sku"] = filtered[0]["sku"]
                        pending["product_name"] = filtered[0]["name"]
                        pending["candidates"] = filtered
                    elif len(filtered) > 1:
                        pending["candidates"] = filtered
                elif candidates:
                    cand_skus = {c["sku"] for c in candidates}
                    filtered = [c for c in pending.get("candidates", []) if c["sku"] in cand_skus]
                    if len(filtered) == 1:
                        pending["sku"] = filtered[0]["sku"]
                        pending["product_name"] = filtered[0]["name"]
                        pending["candidates"] = filtered
                    elif len(filtered) > 1:
                        pending["candidates"] = filtered

            if not has_resolved_items and pending.get("sku") is None:
                route = "ask"
                if pending.get("action") == "add_to_existing":
                    response = "Dạ shop thấy có nhiều biến thể, chưa thêm vào đơn để tránh nhầm lẫn. Bạn chọn: " + format_candidate_choices(pending.get("candidates", []))
                else:
                    response = "Mình tìm thấy nhiều biến thể, chưa tạo đơn để tránh chọn sai. Bạn xác nhận: " + format_candidate_choices(pending.get("candidates", []))
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="create_order", route=route,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(intent="create_order", route=route, response=response, extracted=extraction_data)

            pending_items = pending.get("items") or [
                {
                    "sku": pending["sku"],
                    "product_name": pending.get("product_name"),
                    "quantity": pending.get("quantity", 1),
                }
            ]
            for p_item in pending_items:
                qty = int(p_item.get("quantity", 1))
                if qty < 1 or qty > 100:
                    log_chat_event(
                        db, request, owner_id, "chat_processed", meta,
                        intent="create_order", route="ask",
                        extra={"invalid_quantity": qty, "suspicious": suspicious},
                    )
                    db.commit()
                    return ChatResponse(
                        intent="create_order",
                        route="ask",
                        response=f"Số lượng đặt hàng phải từ 1 đến 100 sản phẩm (bạn đang nhập {qty}). Bạn vui lòng nhập lại số lượng hợp lệ nhé!",
                        extracted=extraction_data,
                    )
                inv = db.get(Inventory, p_item["sku"])
                if not inv or qty > inv.available_quantity:
                    available = inv.available_quantity if inv else 0
                    route = "ask"
                    if len(pending_items) == 1:
                        response = f"Sản phẩm chỉ còn {available} cái; mình chưa tạo đơn. Bạn giảm số lượng hoặc chọn sản phẩm khác nhé."
                    else:
                        response = f"Sản phẩm {p_item['sku']} chỉ còn {available} cái; mình chưa tạo đơn. Bạn giảm số lượng hoặc chọn sản phẩm khác nhé."
                    log_chat_event(
                        db, request, owner_id, "chat_processed", meta,
                        intent="create_order", route=route,
                        extra={"suspicious": suspicious},
                    )
                    db.commit()
                    return ChatResponse(intent="create_order", route=route, response=response, extracted=extraction_data)

            if pending.get("action") == "add_to_existing" and pending.get("order_id"):
                existing_order = db.scalars(
                    select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                    .where(
                        Order.id == pending["order_id"],
                        Order.owner_id == owner_id,
                        Order.status == "pending_confirmation",
                    )
                ).unique().first()
                if existing_order is None:
                    _pending_session_drafts.pop(owner_id, None)
                    log_chat_event(
                        db, request, owner_id, "chat_processed", meta,
                        intent="update_order", route="ask",
                        extra={"suspicious": suspicious, "stale_draft": True},
                    )
                    db.commit()
                    return ChatResponse(
                        intent="update_order",
                        route="ask",
                        response="Đơn nháp trước đó đã được xác nhận hoặc không còn tồn tại nên không thể thêm sản phẩm. Bạn có thể tạo đơn mới nhé!",
                        extracted=extraction_data,
                    )

                item_updates: list[tuple[dict, dict, OrderItem | None, int]] = []
                for p_item in pending_items:
                    p_sku = p_item["sku"]
                    qty = int(p_item.get("quantity", 1))
                    product_data = next((c for c in catalog if c["sku"] == p_sku), None)
                    if not product_data:
                        _pending_session_drafts.pop(owner_id, None)
                        log_chat_event(
                            db, request, owner_id, "chat_processed", meta,
                            intent="update_order", route="ask", order_id=existing_order.id,
                            extra={"suspicious": suspicious},
                        )
                        db.commit()
                        return ChatResponse(
                            intent="update_order",
                            route="ask",
                            response=f"Sản phẩm {p_sku} không còn khả dụng trong danh mục.",
                            extracted=extraction_data,
                            order=order_to_out(existing_order),
                        )
                    inv_item = db.get(Inventory, p_sku)
                    found_item = next((it for it in existing_order.items if it.sku == p_sku), None)
                    total_q = (found_item.quantity + qty) if found_item else qty
                    if total_q > 100:
                        log_chat_event(
                            db, request, owner_id, "chat_processed", meta,
                            intent="update_order", route="ask", order_id=existing_order.id,
                            extra={"suspicious": suspicious},
                        )
                        db.commit()
                        return ChatResponse(
                            intent="update_order",
                            route="ask",
                            response=f"Tổng số lượng cho {product_data['name']} vượt quá giới hạn 100 sản phẩm mỗi dòng.",
                            extracted=extraction_data,
                            order=order_to_out(existing_order),
                        )
                    if not inv_item or total_q > inv_item.available_quantity:
                        avail = inv_item.available_quantity if inv_item else 0
                        log_chat_event(
                            db, request, owner_id, "chat_processed", meta,
                            intent="update_order", route="ask", order_id=existing_order.id,
                            extra={"suspicious": suspicious},
                        )
                        db.commit()
                        return ChatResponse(
                            intent="update_order",
                            route="ask",
                            response=f"Tồn kho chỉ còn {avail} sản phẩm, không đủ để thêm {qty} cái vào đơn #{existing_order.id[:8]}.",
                            extracted=extraction_data,
                            order=order_to_out(existing_order),
                        )
                    item_updates.append((p_item, product_data, found_item, total_q))

                for _, product_data, found_item, total_q in item_updates:
                    if found_item:
                        found_item.quantity = total_q
                    else:
                        existing_order.items.append(
                            OrderItem(
                                sku=product_data["sku"],
                                quantity=total_q,
                                unit_price_snapshot=product_data["unit_price"],
                            )
                        )
                existing_order.total_amount = sum(it.quantity * it.unit_price_snapshot for it in existing_order.items)
                record_audit(
                    db, request, owner_id, "order_updated", existing_order.id,
                    {
                        "status": existing_order.status,
                        "action": "add_item",
                        "added_skus": [p_item["sku"] for p_item in pending_items],
                    },
                )
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="update_order", route="draft_updated", order_id=existing_order.id,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                _pending_session_drafts.pop(owner_id, None)
                refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == existing_order.id)).unique().first()
                added_parts = []
                for p_item, pd, _, _ in item_updates:
                    c_lbl = f" ({pd['color']})" if pd.get("color") else ""
                    added_parts.append(f"{int(p_item.get('quantity', 1))}x {pd['name']}{c_lbl}")
                item_summary = ", ".join(f"{it.quantity}x {it.product.name}" for it in refreshed.items)
                return ChatResponse(
                    intent="update_order",
                    route="draft_updated",
                    response=f"Đã thêm {', '.join(added_parts)} vào đơn nháp #{refreshed.id[:8]} (hiện có: {item_summary} · tổng tiền {refreshed.total_amount:,} VND). Bạn kiểm tra lại trên bảng đơn hàng nhé!",
                    extracted=extraction_data,
                    order=order_to_out(refreshed),
                )

            missing = _missing_customer_fields(
                pending.get("customer_name"),
                pending.get("phone"),
                pending.get("address"),
            )

            if missing:
                translated = {
                    "recipient_name": "tên người nhận",
                    "phone_number": "số điện thoại",
                    "full_delivery_address": "địa chỉ giao hàng đầy đủ (số nhà, đường, quận/phường/xã)",
                }
                pending["updated_at"] = time.time()
                response = "Mình đã nhận diện sản phẩm nhưng chưa tạo đơn. Bạn bổ sung: " + ", ".join(translated.get(field, field) for field in missing) + "."
                route = "needs_information"
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="create_order", route=route,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(intent="create_order", route=route, response=response, extracted=extraction_data)

            total_qty = sum(int(p_item.get("quantity", 1)) for p_item in pending_items)
            try:
                created = create_order_from_payload(
                    db, request, owner_id,
                    OrderCreate(
                        items=[{"sku": p_item["sku"], "quantity": int(p_item.get("quantity", 1))} for p_item in pending_items],
                        customer_name=pending["customer_name"],
                        phone=pending["phone"],
                        address=pending["address"],
                    ),
                )
                _pending_session_drafts.pop(owner_id, None)
                _pending_session_updates.pop(owner_id, None)
                route = "draft_created"
                response = f"Đã tạo đơn nháp {created.id[:8]} với {total_qty} sản phẩm. Tổng tiền {created.total_amount:,} VND. Vui lòng kiểm tra và xác nhận trên website."
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="create_order", route=route, order_id=created.id,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(intent="create_order", route=route, response=response, extracted=extraction_data, order=order_to_out(created))
            except ValidationError:
                pending["updated_at"] = time.time()
                route = "needs_information"
                response = "Thông tin người nhận chưa hợp lệ (tên từ 2–120 ký tự, SĐT 8–15 số, địa chỉ cụ thể 10–300 ký tự). Bạn vui lòng nhập lại giúp mình nhé."
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="create_order", route=route,
                    extra={"suspicious": suspicious, "validation_error": True},
                )
                db.commit()
                return ChatResponse(intent="create_order", route=route, response=response, extracted=extraction_data)
            except HTTPException as exc:
                route = "ask"
                response = str(exc.detail)
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="create_order", route=route,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(intent="create_order", route=route, response=response, extracted=extraction_data)

    # 3. New create_order intent
    if extracted.intent == "create_order":
        resolution_status, resolution_label, resolved_payload = _resolve_extracted_items(
            extracted.items, catalog, body.message
        )
        if resolution_status == "missing":
            if suspicious:
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="unknown_or_handoff", route="handoff",
                    extra={"suspicious": True},
                )
                db.commit()
                return ChatResponse(
                    intent="unknown_or_handoff",
                    route="handoff",
                    response="Phát hiện chỉ thị bất thường trong tin nhắn. Hệ thống không thực hiện thao tác và đã chuyển nhân viên hỗ trợ.",
                    extracted=extraction_data,
                )
            route = "ask"
            response = explain_missing_catalog_match(catalog, resolution_label or body.message)
        elif resolution_status == "ambiguous":
            ambig_candidates = resolved_payload
            if suspicious:
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="unknown_or_handoff", route="handoff",
                    extra={"suspicious": True},
                )
                db.commit()
                return ChatResponse(
                    intent="unknown_or_handoff",
                    route="handoff",
                    response="Phát hiện chỉ thị bất thường trong tin nhắn. Hệ thống không thực hiện thao tác và đã chuyển nhân viên hỗ trợ.",
                    extracted=extraction_data,
                )
            route = "ask"
            existing_order = None
            if any(w in message_n for w in ("them", "lay them", "cho them", "cong them", "bo sung")):
                existing_order = db.scalars(
                    select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                    .where(Order.owner_id == owner_id, Order.status == "pending_confirmation")
                    .order_by(Order.created_at.desc())
                ).unique().first()

            cand_qty = extracted.items[0].quantity if extracted.items and extracted.items[0].quantity else 1
            if existing_order:
                response = f"Dạ đơn #{existing_order.id[:8]} shop thấy sản phẩm '{resolution_label}' có nhiều biến thể. Bạn muốn thêm loại nào ạ? " + format_candidate_choices(ambig_candidates)
                _pending_session_drafts[owner_id] = {
                    "action": "add_to_existing",
                    "order_id": existing_order.id,
                    "sku": None,
                    "product_name": resolution_label,
                    "quantity": cand_qty,
                    "candidates": ambig_candidates,
                    "updated_at": time.time(),
                }
            else:
                response = "Mình tìm thấy nhiều biến thể, chưa tạo đơn để tránh chọn sai. Bạn xác nhận: " + format_candidate_choices(ambig_candidates)
                _pending_session_drafts[owner_id] = {
                    "sku": None,
                    "product_name": resolution_label,
                    "quantity": cand_qty,
                    "candidates": ambig_candidates,
                    "customer_name": extracted.customer.name,
                    "phone": extracted.customer.phone,
                    "address": extracted.customer.address,
                    "updated_at": time.time(),
                }
        else:
            resolved_items = resolved_payload
            qty_error: str | None = None
            stock_error: str | None = None
            for item_entry in resolved_items:
                q = int(item_entry["quantity"])
                if q < 1 or q > 100:
                    qty_error = f"Số lượng đặt hàng phải từ 1 đến 100 sản phẩm (bạn đang nhập {q}). Bạn vui lòng nhập lại số lượng hợp lệ nhé!"
                    break
                inventory = db.get(Inventory, item_entry["sku"])
                if not inventory or q > inventory.available_quantity:
                    available = inventory.available_quantity if inventory else 0
                    if len(resolved_items) == 1:
                        stock_error = f"Sản phẩm chỉ còn {available} cái; mình chưa tạo đơn. Bạn giảm số lượng hoặc chọn sản phẩm khác nhé."
                    else:
                        stock_error = f"Sản phẩm {item_entry['name']} ({item_entry['sku']}) chỉ còn {available} cái; mình chưa tạo đơn. Bạn giảm số lượng hoặc chọn sản phẩm khác nhé."
                    break

            if qty_error or stock_error:
                route = "ask"
                response = qty_error or stock_error
            else:
                customer = extracted.customer
                missing = list(dict.fromkeys([
                    *extracted.missing_information,
                    *_missing_customer_fields(customer.name, customer.phone, customer.address),
                ]))
                if missing:
                    # If user is adding to an existing draft order (only when input is non-suspicious)
                    if not suspicious and any(w in message_n for w in ("them", "lay them", "cho them", "cong them", "bo sung")):
                        existing_order = db.scalars(
                            select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                            .where(Order.owner_id == owner_id, Order.status == "pending_confirmation")
                            .order_by(Order.created_at.desc())
                        ).unique().first()
                        if existing_order:
                            updates_to_apply: list[tuple[dict, OrderItem | None, int]] = []
                            for item_entry in resolved_items:
                                found_item = next((it for it in existing_order.items if it.sku == item_entry["sku"]), None)
                                q = int(item_entry["quantity"])
                                total_q = (found_item.quantity + q) if found_item else q
                                inv_item = db.get(Inventory, item_entry["sku"])
                                if total_q > 100:
                                    log_chat_event(
                                        db, request, owner_id, "chat_processed", meta,
                                        intent="update_order", route="ask", order_id=existing_order.id,
                                        extra={"suspicious": suspicious},
                                    )
                                    db.commit()
                                    return ChatResponse(
                                        intent="update_order",
                                        route="ask",
                                        response=f"Tổng số lượng cho {item_entry['name']} vượt quá giới hạn 100 sản phẩm mỗi dòng.",
                                        extracted=extraction_data,
                                        order=order_to_out(existing_order),
                                    )
                                if not inv_item or total_q > inv_item.available_quantity:
                                    avail = inv_item.available_quantity if inv_item else 0
                                    log_chat_event(
                                        db, request, owner_id, "chat_processed", meta,
                                        intent="update_order", route="ask", order_id=existing_order.id,
                                        extra={"suspicious": suspicious},
                                    )
                                    db.commit()
                                    return ChatResponse(
                                        intent="update_order",
                                        route="ask",
                                        response=f"Tồn kho chỉ còn {avail} sản phẩm, không đủ để thêm {q} cái vào đơn #{existing_order.id[:8]}.",
                                        extracted=extraction_data,
                                        order=order_to_out(existing_order),
                                    )
                                updates_to_apply.append((item_entry, found_item, total_q))

                            for item_entry, found_item, total_q in updates_to_apply:
                                if found_item:
                                    found_item.quantity = total_q
                                else:
                                    existing_order.items.append(
                                        OrderItem(
                                            sku=item_entry["sku"],
                                            quantity=total_q,
                                            unit_price_snapshot=item_entry["unit_price"],
                                        )
                                    )
                            existing_order.total_amount = sum(it.quantity * it.unit_price_snapshot for it in existing_order.items)
                            record_audit(
                                db, request, owner_id, "order_updated", existing_order.id,
                                {
                                    "status": existing_order.status,
                                    "action": "add_item",
                                    "added_skus": [it["sku"] for it in resolved_items],
                                },
                            )
                            log_chat_event(
                                db, request, owner_id, "chat_processed", meta,
                                intent="update_order", route="draft_updated", order_id=existing_order.id,
                                extra={"suspicious": suspicious},
                            )
                            db.commit()
                            refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == existing_order.id)).unique().first()
                            added_desc = ", ".join(f"{it['quantity']}x {it['name']}" for it in resolved_items)
                            item_summary = ", ".join(f"{it.quantity}x {it.product.name}" for it in refreshed.items)
                            return ChatResponse(
                                intent="update_order",
                                route="draft_updated",
                                response=f"Đã thêm {added_desc} vào đơn nháp #{refreshed.id[:8]} (hiện có: {item_summary} · tổng tiền {refreshed.total_amount:,} VND). Bạn kiểm tra lại trên bảng đơn hàng nhé!",
                                extracted=extraction_data,
                                order=order_to_out(refreshed),
                            )

                    translated = {
                        "recipient_name": "tên người nhận",
                        "phone_number": "số điện thoại",
                        "full_delivery_address": "địa chỉ giao hàng đầy đủ (số nhà, đường, xã/phường)",
                    }
                    response = "Mình đã nhận diện sản phẩm nhưng chưa tạo đơn. Bạn bổ sung: " + ", ".join(translated.get(field, field) for field in missing) + "."
                    route = "needs_information"
                    if not suspicious:
                        _pending_session_drafts[owner_id] = {
                            "sku": resolved_items[0]["sku"],
                            "product_name": resolved_items[0]["name"],
                            "quantity": int(resolved_items[0]["quantity"]),
                            "items": [
                                {"sku": r["sku"], "product_name": r["name"], "quantity": int(r["quantity"])}
                                for r in resolved_items
                            ],
                            "candidates": [r["product"] for r in resolved_items],
                            "customer_name": customer.name,
                            "phone": customer.phone,
                            "address": customer.address,
                            "updated_at": time.time(),
                        }
                elif suspicious:
                    # Do not allow automatic DB order creation when adversarial injection is detected.
                    log_chat_event(
                        db, request, owner_id, "chat_processed", meta,
                        intent="unknown_or_handoff", route="handoff",
                        extra={"suspicious": True, "blocked_side_effect": True},
                    )
                    db.commit()
                    return ChatResponse(
                        intent="unknown_or_handoff",
                        route="handoff",
                        response="Phát hiện chỉ thị bất thường trong tin nhắn. Hệ thống chưa tạo đơn tự động và đã chuyển nhân viên hỗ trợ.",
                        extracted=extraction_data,
                    )
                else:
                    total_qty = sum(int(r["quantity"]) for r in resolved_items)
                    try:
                        created = create_order_from_payload(
                            db, request, owner_id,
                            OrderCreate(
                                items=[{"sku": r["sku"], "quantity": int(r["quantity"])} for r in resolved_items],
                                customer_name=customer.name,
                                phone=customer.phone,
                                address=customer.address,
                            ),
                        )
                        _pending_session_drafts.pop(owner_id, None)
                        _pending_session_updates.pop(owner_id, None)
                        route = "draft_created"
                        response = f"Đã tạo đơn nháp {created.id[:8]} với {total_qty} sản phẩm. Tổng tiền {created.total_amount:,} VND. Vui lòng kiểm tra và xác nhận trên website."
                        log_chat_event(
                            db, request, owner_id, "chat_processed", meta,
                            intent=extracted.intent, route=route, order_id=created.id,
                            extra={"suspicious": suspicious},
                        )
                        db.commit()
                        return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data, order=order_to_out(created))
                    except ValidationError:
                        route = "needs_information"
                        response = "Thông tin người nhận chưa hợp lệ (tên từ 2–120 ký tự, SĐT 8–15 số, địa chỉ cụ thể 10–300 ký tự). Bạn vui lòng nhập lại giúp mình nhé."
                    except HTTPException as exc:
                        route = "ask"
                        response = str(exc.detail)
        log_chat_event(
            db, request, owner_id, "chat_processed", meta,
            intent=extracted.intent, route=route,
            extra={"suspicious": suspicious},
        )
        db.commit()
        return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data)

    if not suspicious and extracted.intent == "update_order":
        up_fields = extract_order_update_fields(body.message)
        if extracted.update_quantity and not up_fields["quantity"]:
            up_fields["quantity"] = extracted.update_quantity
        if extracted.customer.address and not up_fields["address"]:
            up_fields["address"] = extracted.customer.address
        if extracted.customer.phone and not up_fields["phone"]:
            up_fields["phone"] = extracted.customer.phone
        if extracted.customer.name and not up_fields["customer_name"]:
            up_fields["customer_name"] = extracted.customer.name

        if body.order_id is not None:
            safe_explicit = _safe_order_prefix(body.order_id)
            if safe_explicit is None:
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent=extracted.intent, route="ask",
                    extra={"suspicious": suspicious, "invalid_order_id": True},
                )
                db.commit()
                return ChatResponse(
                    intent=extracted.intent,
                    route="ask",
                    response="Mã đơn hàng không hợp lệ. Bạn kiểm tra lại mã đơn trong danh sách nhé!",
                    extracted=extraction_data,
                )
            target_id = safe_explicit
        else:
            target_id = (
                _safe_order_prefix(up_fields.get("order_id_prefix"))
                or _safe_order_prefix(_pending_session_updates.get(owner_id, {}).get("target_order_id"))
            )

        if target_id:
            order = db.scalars(
                select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                .where(Order.owner_id == owner_id, Order.id.startswith(target_id))
            ).unique().first()
        else:
            drafts = db.scalars(
                select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
                .where(Order.owner_id == owner_id, Order.status == "pending_confirmation")
                .order_by(Order.created_at.desc())
            ).unique().all()
            if len(drafts) == 1:
                order = drafts[0]
            elif len(drafts) > 1:
                _pending_session_updates[owner_id] = {**up_fields, "updated_at": time.time()}
                draft_ids = ", ".join(f"#{d.id[:8]}" for d in drafts)
                route = "ask"
                response = f"Shop thấy bạn đang có {len(drafts)} đơn nháp ({draft_ids}). Bạn muốn sửa thông tin này cho đơn nào ạ? (Bạn chỉ cần nhắn mã đơn ví dụ #{drafts[0].id[:8]})"
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent=extracted.intent, route=route,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data)
            else:
                order = None

        if not order or order.status != "pending_confirmation":
            route = "ask"
            response = "Shop chưa tìm thấy đơn nháp nào để cập nhật. Bạn kiểm tra lại mã đơn hoặc chọn sản phẩm để tạo đơn nhé!"
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent=extracted.intent, route=route,
                extra={"suspicious": suspicious},
            )
            db.commit()
            return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data)

        # 0. Check removal first
        rem_resp = handle_remove_product_from_order(
            db, order, body.message, message_n, owner_id, request, extraction_data,
            suspicious=suspicious, meta=meta,
        )
        if rem_resp:
            return rem_resp

        # 0.1 Check swap
        swap_resp = handle_swap_product_in_order(
            db, order, body.message, message_n, owner_id, request, extraction_data, catalog,
            suspicious=suspicious, meta=meta,
        )
        if swap_resp:
            return swap_resp

        changes = []
        changed_fields = []
        for upd_key, model_attr, label, ask_label in (
            ("address", "address", "địa chỉ nhận hàng", "address"),
            ("phone", "phone", "số điện thoại", "phone"),
            ("customer_name", "customer_name", "tên người nhận", "customer_name"),
        ):
            if up_fields.get(upd_key):
                err = _validate_update_field(ask_label, up_fields[upd_key])
                if err:
                    log_chat_event(
                        db, request, owner_id, "chat_processed", meta,
                        intent=extracted.intent, route="ask", order_id=order.id,
                        extra={"suspicious": suspicious},
                    )
                    db.commit()
                    return ChatResponse(intent=extracted.intent, route="ask", response=err, extracted=extraction_data, order=order_to_out(order))
                setattr(order, model_attr, up_fields[upd_key].strip())
                changes.append(f"{label} đổi thành '{up_fields[upd_key].strip()}'")
                changed_fields.append(ask_label)
        if up_fields.get("quantity") is not None:
            new_qty = up_fields["quantity"]
            if len(order.items) == 1:
                order_item = order.items[0]
                inv = db.get(Inventory, order_item.sku)
                if not inv or new_qty > inv.available_quantity:
                    avail = inv.available_quantity if inv else 0
                    route = "ask"
                    response = f"Tồn kho hiện tại chỉ còn {avail} sản phẩm, không đủ cho số lượng {new_qty}. Đơn chưa thay đổi."
                    log_chat_event(
                        db, request, owner_id, "chat_processed", meta,
                        intent=extracted.intent, route=route, order_id=order.id,
                        extra={"suspicious": suspicious},
                    )
                    db.commit()
                    return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data)
                order_item.quantity = new_qty
                order.total_amount = sum(i.quantity * i.unit_price_snapshot for i in order.items)
                changes.append(f"số lượng đổi thành {new_qty} cái (tổng tiền {order.total_amount:,} VND)")
                changed_fields.append("quantity")
            else:
                route = "ask"
                response = "Đơn này có nhiều sản phẩm. Bạn vui lòng xác nhận cụ thể sản phẩm cần đổi số lượng nhé."
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent=extracted.intent, route=route, order_id=order.id,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data)

        if changes:
            record_audit(db, request, owner_id, "order_updated", order.id, {"status": order.status, "changed_fields": changed_fields})
            route = "draft_updated"
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent=extracted.intent, route=route, order_id=order.id,
                extra={"suspicious": suspicious},
            )
            db.commit()
            refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == order.id)).unique().first()
            response = f"Đã cập nhật đơn nháp #{refreshed.id[:8]}: {', '.join(changes)}. Bạn kiểm tra lại trên bảng đơn hàng nhé!"
            return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data, order=order_to_out(refreshed))
        else:
            item_str = ", ".join(f"{it.quantity}x {it.product.name}" for it in order.items)
            response = f"Dạ đơn nháp #{order.id[:8]} hiện tại: {item_str}. Người nhận: {order.customer_name}, SĐT: {order.phone}, Đ/c: {order.address}. Bạn muốn sửa đổi thông tin gì cho đơn này ạ? (Địa chỉ, số điện thoại, tên hoặc số lượng?)"
            route = "ask"
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent=extracted.intent, route=route, order_id=order.id,
                extra={"suspicious": suspicious},
            )
            db.commit()
            return ChatResponse(intent=extracted.intent, route=route, response=response, extracted=extraction_data, order=order_to_out(order))

    # Phục hồi thông minh cho câu hỏi về hàng/giá nếu intent lọt vào unknown_or_handoff (chỉ khi không có tín hiệu tấn công)
    if not suspicious and any(re.search(rf"\b{re.escape(w)}\b", message_n) for w in ("con", "co", "gia", "bao nhieu", "ton kho", "het")):
        candidates = candidates_for_message(db, body.message)
        if candidates:
            if len(candidates) == 1:
                item = candidates[0]
                qty = item["available_quantity"]
                status_str = f"còn {qty} sản phẩm" if qty > 0 else "hiện đã hết hàng"
                route = "answered"
                response = f"Dạ {item['name']} (SKU {item['sku']}) có giá {item['unit_price']:,} {item['currency']} và {status_str} bạn nhé!"
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="check_stock", route=route,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(intent="check_stock", route=route, response=response, extracted=extraction_data)
            else:
                route = "ask"
                response = "Có nhiều biến thể phù hợp. Bạn xác nhận giúp màu/size hoặc dung tích: " + format_candidate_choices(candidates)
                log_chat_event(
                    db, request, owner_id, "chat_processed", meta,
                    intent="check_stock", route=route,
                    extra={"suspicious": suspicious},
                )
                db.commit()
                return ChatResponse(intent="check_stock", route=route, response=response, extracted=extraction_data)
        else:
            suggestion = explain_missing_catalog_match(catalog, body.message)
            route = "ask"
            response = suggestion
            log_chat_event(
                db, request, owner_id, "chat_processed", meta,
                intent="check_stock", route=route,
                extra={"suspicious": suspicious},
            )
            db.commit()
            return ChatResponse(intent="check_stock", route=route, response=response, extracted=extraction_data)

    route = "handoff"
    response = (
        "Phát hiện chỉ thị bất thường trong tin nhắn. Hệ thống không thực hiện thao tác và đã chuyển nhân viên hỗ trợ."
        if suspicious
        else "Mình chưa đủ thông tin để xử lý an toàn. Bạn diễn đạt lại yêu cầu hoặc chuyển nhân viên hỗ trợ nhé."
    )
    final_intent = "unknown_or_handoff" if suspicious else extracted.intent
    log_chat_event(
        db, request, owner_id, "chat_processed", meta,
        intent=final_intent, route=route,
        extra={"suspicious": suspicious},
    )
    db.commit()
    return ChatResponse(intent=final_intent, route=route, response=response, extracted=extraction_data)


def initialize_database() -> None:
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        if db.scalar(select(Product.sku).limit(1)):
            return
        try:
            raw_items = json.loads(SEED_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw_items = []
        for item in raw_items:
            product = Product(
                sku=item["sku"], name=item["name"], aliases_json=json.dumps(item["aliases"], ensure_ascii=False),
                category=item["category"], color=item.get("color"), size=item.get("size"),
                unit_price=int(item["unit_price"]), currency=item.get("currency", "VND"), active=True,
            )
            db.add(product)
            db.add(Inventory(sku=item["sku"], available_quantity=int(item.get("available_quantity", 0))))
        db.commit()


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "llm_mode": llm_client.mode, "prompt_version": PROMPT_VERSION}


@app.get("/api/session")
def get_session(request: Request):
    _, csrf_token = ensure_session(request)
    return {"session_ready": True, "csrf_token": csrf_token}


@app.get("/api/products", response_model=list[ProductOut])
def list_products(db: Session = Depends(get_db)):
    products = db.scalars(select(Product).where(Product.active.is_(True)).order_by(Product.category, Product.name, Product.sku)).all()
    return [product_to_out(product, db.get(Inventory, product.sku)) for product in products]


@app.get("/api/products/{sku}", response_model=ProductOut)
def product_detail(sku: str, db: Session = Depends(get_db)):
    product = db.get(Product, sku)
    if not product or not product.active:
        raise HTTPException(status_code=404, detail="Không tìm thấy sản phẩm.")
    return product_to_out(product, db.get(Inventory, sku))


@app.post("/api/orders", response_model=OrderOut, status_code=status.HTTP_201_CREATED)
def create_order(
    payload: OrderCreate,
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    try:
        order = create_order_from_payload(db, request, owner_id, payload)
        return order_to_out(order)
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(status_code=500, detail="Không thể lưu đơn hàng. Vui lòng thử lại.")


@app.get("/api/orders/my", response_model=list[OrderOut])
def list_my_orders(request: Request, db: Session = Depends(get_db)):
    owner_id, _ = ensure_session(request)
    orders = db.scalars(
        select(Order).options(joinedload(Order.items).joinedload(OrderItem.product))
        .where(Order.owner_id == owner_id).order_by(Order.created_at.desc())
    ).unique().all()
    return [order_to_out(order) for order in orders]


@app.get("/api/orders/{order_id}", response_model=OrderOut)
def read_order(order_id: str, request: Request, db: Session = Depends(get_db)):
    owner_id, _ = ensure_session(request)
    return order_to_out(get_owned_order(db, order_id, owner_id))


@app.patch("/api/orders/{order_id}", response_model=OrderOut)
def update_order(
    order_id: str,
    payload: OrderUpdate,
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    order = get_owned_order(db, order_id, owner_id)
    if order.status != "pending_confirmation":
        raise HTTPException(status_code=409, detail="Chỉ được sửa đơn nháp đang chờ xác nhận.")
    try:
        if payload.customer_name:
            order.customer_name = payload.customer_name
        if payload.phone:
            order.phone = payload.phone
        if payload.address:
            order.address = payload.address
        if payload.items is not None:
            requested: dict[str, int] = {}
            for item in payload.items:
                requested[item.sku] = requested.get(item.sku, 0) + item.quantity
            products = []
            total = 0
            for sku, quantity in requested.items():
                product = db.get(Product, sku)
                inventory = db.get(Inventory, sku)
                if not product or not product.active or not inventory:
                    raise HTTPException(status_code=422, detail=f"SKU không tồn tại hoặc đã ngừng bán: {sku}")
                if quantity > inventory.available_quantity:
                    raise HTTPException(status_code=409, detail=f"SKU {sku} chỉ còn {inventory.available_quantity} sản phẩm.")
                products.append((product, quantity))
                total += product.unit_price * quantity
            order.items.clear()
            db.flush()
            for product, quantity in products:
                order.items.append(OrderItem(sku=product.sku, quantity=quantity, unit_price_snapshot=product.unit_price))
            order.total_amount = total
        record_audit(db, request, owner_id, "order_updated", order.id, {"status": order.status, "item_count": len(order.items)})
        db.commit()
    except HTTPException:
        db.rollback()
        raise
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(status_code=500, detail="Không thể cập nhật đơn hàng. Vui lòng thử lại.")
    refreshed = db.scalars(select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == order.id)).unique().first()
    return order_to_out(refreshed)


@app.post("/api/orders/{order_id}/confirm", response_model=OrderOut)
def confirm_order(
    order_id: str,
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    """Xác nhận đơn hàng chính thức: kiểm tra lại tồn kho, trừ kho nguyên tử và chuyển trạng thái confirmed"""
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    order = get_owned_order(db, order_id, owner_id)
    try:
        if order.status != "confirmed":
            inv_error = confirm_order_with_inventory_check(db, order)
            if inv_error:
                raise HTTPException(status_code=409, detail=inv_error)
            _pending_session_drafts.pop(owner_id, None)
            _pending_session_updates.pop(owner_id, None)
            record_audit(db, request, owner_id, "order_confirmed", order.id, {"total_amount": order.total_amount})
            db.commit()
    except HTTPException:
        db.rollback()
        raise
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(status_code=500, detail="Không thể xác nhận đơn hàng. Vui lòng thử lại.")
    refreshed = db.scalars(
        select(Order).options(joinedload(Order.items).joinedload(OrderItem.product)).where(Order.id == order.id)
    ).unique().first()
    return order_to_out(refreshed)


@app.delete("/api/orders/{order_id}")
def delete_order(
    order_id: str,
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    """Chỉ cho phép hủy/xóa đơn nháp pending_confirmation; cấm xóa đơn đã xác nhận."""
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    order = get_owned_order(db, order_id, owner_id)
    if order.status != "pending_confirmation":
        raise HTTPException(status_code=409, detail="Không thể xóa hoặc hủy đơn đã xác nhận.")
    try:
        _pending_session_drafts.pop(owner_id, None)
        _pending_session_updates.pop(owner_id, None)
        record_audit(db, request, owner_id, "order_deleted", order.id, {"status": order.status})
        db.delete(order)
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(status_code=500, detail="Không thể xóa đơn nháp. Vui lòng thử lại.")
    return {"status": "deleted", "order_id": order_id}


@app.post("/api/orders/clear")
def clear_orders(
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    """Chỉ xóa các đơn nháp pending_confirmation của phiên hiện tại; giữ nguyên các đơn đã xác nhận."""
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    try:
        orders = db.scalars(
            select(Order).where(Order.owner_id == owner_id, Order.status == "pending_confirmation")
        ).all()
        count = len(orders)
        for o in orders:
            db.delete(o)
        _pending_session_drafts.pop(owner_id, None)
        _pending_session_updates.pop(owner_id, None)
        record_audit(db, request, owner_id, "orders_cleared", details={"count": count})
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(status_code=500, detail="Không thể dọn đơn nháp. Vui lòng thử lại.")
    return {"status": "cleared", "count": count}


@app.post("/api/chat/process", response_model=ChatResponse)
def process_chat(
    payload: ChatRequest,
    request: Request,
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    require_csrf(request, x_csrf_token)
    owner_id, _ = ensure_session(request)
    try:
        return handle_chat(db, request, owner_id, payload)
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(status_code=500, detail="Lỗi truy cập cơ sở dữ liệu khi xử lý hội thoại.")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
