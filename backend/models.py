# ==============================================================================
# FILE: backend/models.py
# MỤC ĐÍCH: Định nghĩa các bảng CSDL ORM SQLAlchemy (Products, Inventory, Orders, Audit)
# ==============================================================================
from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def utc_now() -> datetime:
    """Hàm tiện ích lấy thời gian chuẩn UTC hiện tại"""
    return datetime.now(timezone.utc)


class Product(Base):
    """
    Bảng 'products' - Lưu trữ danh mục sản phẩm của cửa hàng:
    - sku: Mã định danh sản phẩm duy nhất (khóa chính).
    - aliases_json: Danh sách các tên gọi khác của sản phẩm (JSON text).
    - unit_price: Đơn giá niêm yết chính thức (VNĐ).
    """
    __tablename__ = "products"

    sku: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    aliases_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    color: Mapped[str | None] = mapped_column(String(40), nullable=True)
    size: Mapped[str | None] = mapped_column(String(40), nullable=True)
    unit_price: Mapped[int] = mapped_column(Integer, nullable=False)
    currency: Mapped[str] = mapped_column(String(8), nullable=False, default="VND")
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    # Quan hệ 1-1 với bảng tồn kho Inventory
    inventory: Mapped["Inventory"] = relationship(back_populates="product", uselist=False)


class Inventory(Base):
    """
    Bảng 'inventory' - Quản lý số lượng tồn kho theo thời gian thực:
    - sku: Khóa ngoại liên kết với bảng products.
    - available_quantity: Số lượng có thể bán hiện tại (>= 0).
    """
    __tablename__ = "inventory"
    __table_args__ = (
        CheckConstraint("available_quantity >= 0", name="ck_inventory_non_negative"),
    )

    sku: Mapped[str] = mapped_column(ForeignKey("products.sku", ondelete="CASCADE"), primary_key=True)
    available_quantity: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    product: Mapped[Product] = relationship(back_populates="inventory")


class Order(Base):
    """
    Bảng 'orders' - Lưu trữ thông tin đơn hàng:
    - id: Mã đơn hàng (UUID).
    - owner_id: Định danh phiên khách hàng (chống lỗi bảo mật IDOR).
    - status: Trạng thái đơn (pending_confirmation: đơn nháp chờ xác nhận, confirmed: đã xác nhận & trừ kho).
    - total_amount: Tổng tiền do CSDL tính toán, không tin giá từ client.
    """
    __tablename__ = "orders"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    customer_name: Mapped[str] = mapped_column(String(120), nullable=False)
    phone: Mapped[str] = mapped_column(String(32), nullable=False)
    address: Mapped[str] = mapped_column(String(300), nullable=False)
    status: Mapped[str] = mapped_column(String(40), nullable=False, default="pending_confirmation")
    total_amount: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    # Quan hệ 1-N với bảng chi tiết đơn hàng OrderItem
    items: Mapped[list["OrderItem"]] = relationship(back_populates="order", cascade="all, delete-orphan")


class OrderItem(Base):
    """
    Bảng 'order_items' - Chi tiết từng món hàng trong đơn:
    - unit_price_snapshot: Đơn giá tại thời điểm chốt đơn.
      Snapshot cố định từ DB để chống việc thay đổi giá trong tương lai làm sai lệch đơn cũ.
    """
    __tablename__ = "order_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), index=True, nullable=False)
    sku: Mapped[str] = mapped_column(ForeignKey("products.sku"), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price_snapshot: Mapped[int] = mapped_column(Integer, nullable=False)

    order: Mapped[Order] = relationship(back_populates="items")
    product: Mapped[Product] = relationship()


class AuditLog(Base):
    """
    Bảng 'audit_logs' - Nhật ký kiểm toán hệ thống:
    - Ghi lại các hành vi quan trọng (tạo đơn, sửa đơn, cảnh báo prompt injection).
    - Tuyệt đối không lưu mật khẩu, token hay PII nhạy cảm của khách hàng.
    """
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    actor_id: Mapped[str] = mapped_column(String(64), nullable=False)
    action: Mapped[str] = mapped_column(String(80), nullable=False)
    order_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    details_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
