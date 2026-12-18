# ==============================================================================
# FILE: backend/schemas.py
# MỤC ĐÍCH: Hợp đồng dữ liệu Pydantic v2 với cấu hình chặt chẽ extra='forbid'
# ==============================================================================
from __future__ import annotations

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictSchema(BaseModel):
    """
    Lớp cơ sở Pydantic cấu hình nghiêm ngặt:
    - extra='forbid': Cấm tuyệt đối các trường lạ nằm ngoài schema.
      Nếu client gửi thêm các trường như 'price', 'is_admin' sẽ bị báo lỗi HTTP 422 ngay.
    - str_strip_whitespace=True: Tự động loại bỏ khoảng trắng thừa ở 2 đầu chuỗi.
    """
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ProductOut(StrictSchema):
    """Schema dữ liệu trả về thông tin sản phẩm và tồn kho"""
    sku: str
    name: str
    aliases: list[str]
    category: str
    color: str | None
    size: str | None
    unit_price: int
    currency: str
    available_quantity: int
    in_stock: bool


class OrderItemCreate(StrictSchema):
    """Schema món hàng khi gửi yêu cầu tạo đơn"""
    sku: str = Field(min_length=1, max_length=64)
    quantity: int = Field(ge=1, le=100)  # Ràng buộc số lượng từ 1 đến 100


class OrderCreate(StrictSchema):
    """Schema payload tạo đơn hàng qua HTTP POST /api/orders"""
    items: list[OrderItemCreate] = Field(min_length=1, max_length=20)
    customer_name: str = Field(min_length=2, max_length=120)
    phone: str = Field(min_length=8, max_length=32)
    address: str = Field(min_length=10, max_length=300)

    @field_validator("phone")
    @classmethod
    def phone_has_digits(cls, value: str) -> str:
        """Kiểm tra số điện thoại phải chứa từ 8 đến 15 chữ số."""
        digits = "".join(ch for ch in value if ch.isdigit())
        if len(digits) < 8 or len(digits) > 15:
            raise ValueError("Số điện thoại cần có từ 8 đến 15 chữ số.")
        return value

    @field_validator("address")
    @classmethod
    def address_must_be_specific(cls, value: str) -> str:
        """Không chấp nhận địa chỉ quá mơ hồ như chỉ ghi mỗi tên quận/huyện."""
        from src.validators import is_complete_address

        if not is_complete_address(value):
            raise ValueError("Địa chỉ giao hàng cần có số nhà/ngõ và tên đường hoặc khu vực cụ thể.")
        return value


class OrderUpdate(StrictSchema):
    """Schema cập nhật thông tin đơn hàng"""
    items: list[OrderItemCreate] | None = Field(default=None, min_length=1, max_length=20)
    customer_name: str | None = Field(default=None, min_length=2, max_length=120)
    phone: str | None = Field(default=None, min_length=8, max_length=32)
    address: str | None = Field(default=None, min_length=10, max_length=300)

    @field_validator("phone")
    @classmethod
    def phone_has_digits(cls, value: str | None) -> str | None:
        if value is None:
            return None
        digits = "".join(ch for ch in value if ch.isdigit())
        if len(digits) < 8 or len(digits) > 15:
            raise ValueError("Số điện thoại cần có từ 8 đến 15 chữ số.")
        return value

    @field_validator("address")
    @classmethod
    def address_must_be_specific(cls, value: str | None) -> str | None:
        if value is None:
            return None
        from src.validators import is_complete_address

        if not is_complete_address(value):
            raise ValueError("Địa chỉ giao hàng cần có số nhà/ngõ và tên đường hoặc khu vực cụ thể.")
        return value


class OrderItemOut(StrictSchema):
    """Schema chi tiết từng món hàng trong phản hồi đơn"""
    sku: str
    product_name: str
    color: str | None
    size: str | None
    quantity: int
    unit_price: int
    line_total: int


class OrderOut(StrictSchema):
    """Schema phản hồi đầy đủ thông tin đơn hàng"""
    id: str
    status: str
    customer_name: str
    phone: str
    address: str
    items: list[OrderItemOut]
    total_amount: int
    created_at: datetime


class ChatRequest(StrictSchema):
    """Schema payload gửi vào endpoint /api/chat/process"""
    message: str = Field(min_length=1, max_length=2000)
    order_id: str | None = Field(default=None, max_length=36)


class ExtractedVariant(StrictSchema):
    """Schema biến thể màu sắc và kích thước do AI bóc tách"""
    color: str | None = None
    size: str | None = None


class ExtractedItem(StrictSchema):
    """Schema món hàng do AI bóc tách (chú ý: không có trường unit_price)"""
    requested_product: str | None = None
    sku: str | None = None
    variant: ExtractedVariant = Field(default_factory=ExtractedVariant)
    quantity: int | None = Field(default=None, ge=1, le=100)


class ExtractedCustomer(StrictSchema):
    """Schema thông tin khách hàng do AI bóc tách"""
    name: str | None = None
    phone: str | None = None
    address: str | None = None


class ExtractionResult(StrictSchema):
    """
    Hợp đồng dữ liệu bắt buộc giữa AI Parser và Backend:
    - intent: 1 trong 5 ý định hợp lệ.
    - confidence: Mức độ tin cậy của AI (low, medium, high).
    - items: Danh sách sản phẩm.
    - customer: Thông tin người nhận.
    - missing_information: Các trường còn thiếu cần hỏi lại khách.
    - requires_human_review: Cờ an toàn chuyển giao cho nhân viên khi có nghi vấn.
    """
    intent: Literal["create_order", "check_stock", "check_price", "update_order", "unknown_or_handoff"]
    confidence: Literal["low", "medium", "high"] = "medium"
    items: list[ExtractedItem] = Field(default_factory=list, max_length=20)
    customer: ExtractedCustomer = Field(default_factory=ExtractedCustomer)
    missing_information: list[str] = Field(default_factory=list)
    requires_human_review: bool = False
    evidence: list[str] = Field(default_factory=list, max_length=5)
    update_quantity: int | None = Field(default=None, ge=1, le=100)


class ChatResponse(StrictSchema):
    """
    Schema kết quả trả về cho giao diện chat người dùng:
    - intent: Ý định của khách hàng.
    - route: Hướng điều hướng xử lý (answered, draft_created, handoff, v.v.).
    - response: Nội dung câu trả lời gửi cho khách.
    - extracted: Dữ liệu bóc tách thô (metadata).
    - order: Thông tin đơn hàng (nếu có đơn được tạo hoặc cập nhật).
    """
    intent: str
    route: str
    response: str
    extracted: dict
    order: OrderOut | None = None
