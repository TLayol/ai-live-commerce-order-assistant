# LLM.MP_Group9 — AI Live Commerce Order Assistant

> **Học phần:** LLM & Prompt Engineering (AI Mini-Project)  
> **Nhóm thực hiện:** Nhóm 9 — FPT Software Academy  
> **Công nghệ nền tảng:** Python · FastAPI · SQLAlchemy 2 · SQLite · Pydantic v2 · Vanilla HTML/JS  
> **Chế độ AI:** OpenAI-compatible Chat Completions (Ollama / LM Studio / Cloud API) & Offline Deterministic Mock Engine  
> **Kiểm chứng tự động:** **93/93 Pytest PASSED (0 warnings)** · **20/20 E2E Acceptance Cases PASS**

---

## 1. Tổng Quan & Nguyên Tắc Kiến Trúc

Hệ thống hỗ trợ tiếp nhận đơn hàng qua website bán hàng trực tuyến (**LiveCart**) kết hợp khung chat tiếng Việt cho phép hỏi giá, kiểm tra tồn kho, tạo đơn nháp (một hoặc nhiều món), cập nhật và xác nhận đơn hàng an toàn.

1. **Phân Tách Trách Nhiệm AI – Backend (`Single Source of Truth`):**
   - **LLM / NLU Extractor (`src/llm_client.py`, `src/parser.py`):** Chỉ đọc hiểu ý định (`create_order`, `check_stock`, `check_price`, `update_order`, `unknown_or_handoff`) và bóc tách thực thể thô (`requested_product`, `variant`, `quantity`, thông tin người nhận). Mô hình giữ `sku=null` và **không** được tin để tính giá, kiểm kho hay ghi trực tiếp vào CSDL.
   - **Backend SQLite & Transaction Engine (`backend/main.py`):** Tra cứu giá niêm yết từ bảng `products`, chụp ảnh đơn giá lúc tạo đơn (`unit_price_snapshot`), bật `PRAGMA foreign_keys=ON`, `PRAGMA busy_timeout=5000` và `CheckConstraint("available_quantity >= 0")`, xác thực thông tin người nhận (`_missing_customer_fields`, `is_complete_address`) và kiểm tra/trừ tồn kho nguyên tử qua câu lệnh SQL có điều kiện (`confirm_order_with_inventory_check`). Chỉ cho phép xóa/dọn các đơn nháp `pending_confirmation`; đơn đã `confirmed` là **bất biến** (`DELETE` và `PATCH` trả HTTP 409, `/api/orders/clear` chỉ dọn đơn nháp).

2. **Prompt Engineering (`src/prompts.py`, phiên bản `order-extraction-v2`):**
   - **3-Shot In-Context Learning:** Cung cấp 3 mẫu JSON chuẩn hoàn toàn tách biệt khỏi tập test (đặt hàng tiếng Việt có `sku=null`, hỏi giá và tiêm lệnh độc hại gắn `requires_human_review=true`, che PII trong `evidence`).
   - **Cô Lập Dữ Liệu XML & Chống Breakout:** Bọc tin nhắn khách trong `<customer_message>...</customer_message>` và danh mục tham chiếu trong `<catalog_context>...</catalog_context>`, đồng thời thoát thẻ đóng/mở (kể cả biến thể có khoảng trắng hoặc thuộc tính) qua `sanitize_untrusted_text()` trên **cả hai luồng dữ liệu**.
   - **JSON Schema Contract (`backend/schemas.py`):** Chuẩn Pydantic v2 với `ConfigDict(extra="forbid")` chặn trường giả mạo như `unit_price`, `total_amount` hay `is_admin` (trả HTTP 422); mọi lỗi `ValidationError` trên luồng chat được bắt an toàn để hỏi lại thông tin thay vì gây HTTP 500.

3. **Độ Tin Cậy API & Giám Sát Không Lưu PII (`Observability`):**
   - **Timeout & Bounded Retry:** `LLMClient` đặt `temperature=0`, cấu hình `LLM_TIMEOUT_SECONDS` (tối thiểu 3s, mặc định 30s) và `LLM_MAX_RETRIES` (0–3, mặc định 2). Chỉ thử lại với các lỗi tạm thời (`429`, `500`, `502`, `503`, `504`, `TimeoutException`, `NetworkError`), hỗ trợ parse header `Retry-After` cả dạng số giây và RFC 9110 HTTP-date; lỗi `401`, `content=null`/`refusal`, JSON sai hoặc schema sai dừng ngay với 0 retry.
   - **Telemetry 12 Trường (`log_chat_event`):** Ghi log JSON qua logger `livecart.llm` và bảng `audit_logs` gồm: `timestamp`, `request_id`, `model_id`, `prompt_template_version`, `intent`, `validation_status`, `route`, `latency_ms`, `input_tokens`, `output_tokens`, `retry_count`, `error_type`. Nhật ký kiểm toán chỉ lưu `changed_fields` khi sửa đơn, tuyệt đối không lưu SĐT, tên, địa chỉ hay nội dung chat thô.

4. **Phòng Thủ An Toàn Thông Tin & Chuẩn Hóa Tiếng Việt:**
   - **Anti-IDOR & Session:** Mỗi phiên trình duyệt có `commerce_session` cookie chứa `customer_id`; `SessionMiddleware` (yêu cầu `itsdangerous`) dùng `SESSION_SECRET` từ biến môi trường hoặc khóa ngẫu nhiên 32-byte (`secrets.token_urlsafe(32)`) kèm cờ `SESSION_HTTPS_ONLY`. Truy cập/sửa/xác nhận/xóa đơn của phiên khác trả HTTP 404; tiền tố `order_id` qua chat lọc chặt bằng `_safe_order_prefix`.
   - **CSRF, Request ID & Rate Limiting:** Toàn bộ endpoint ghi (`POST`/`PATCH`/`DELETE`) yêu cầu `X-CSRF-Token`. Middleware tách riêng bucket giới hạn tốc độ cho chat (`_chat_rate_buckets`) và endpoint ghi (`_write_rate_buckets`, 120 req/phút/IP mặc định, trả HTTP 429 kèm `Retry-After: 60`) và làm sạch header `X-Request-ID`.
   - **Prompt Injection & Đồng Âm Tiếng Việt:** Cờ `requires_human_review=True` chặn mọi hành vi tạo/xác nhận/hủy/sửa đơn bất kể `intent`; `src/validators.py` cắt đuôi người nhận (`strip_recipient_tail`) và đối chiếu dấu thanh NFC để tránh `"giao đến"`→`"đen"`, `"Tòa S"`→`"size S"`, `"12 Lê Lợi"`→`quantity=12` hay `"bộ"`/`"đôi"`→`update_order`.

---

## 2. Danh Mục Sản Phẩm Mẫu (`data/seed_catalog.json`)

| Danh mục (`category`) | Số SKU | Tên sản phẩm & Biến thể | Đơn giá (VND) | Tổng tồn ban đầu |
| :--- | :---: | :--- | :---: | :---: |
| **apparel** | 5 | Áo thun basic (`TSHIRT-BLU-M/L`, `TSHIRT-BLK-M/L`, `TSHIRT-WHT-M`) — lưu ý `TSHIRT-BLK-M` hết hàng (`0`) | 199,000 | 32 |
| **drinkware** | 2 | Ly sứ 350ml (`MUG-WHT-350` trắng, `MUG-BLK-350` đen) | 89,000 | 24 |
| **grocery** | 2 | Cà phê rang xay 500g (`COFFEE-500G`), Trà xanh 250g (`TEA-250G`) | 165,000 / 120,000 | 23 |
| **accessories** | 1 | Túi tote basic (`BAG-BLK`, đen) | 79,000 | 11 |

---

## 3. Cấu Trúc Thư Mục

```text
LLM.MP_Group9/
├── backend/
│   ├── __init__.py
│   ├── database.py                        # Kết nối SQLAlchemy & quản lý SessionLocal
│   ├── main.py                            # FastAPI app, API endpoints, session state & observability
│   ├── models.py                          # ORM 5 bảng: products, inventory, orders, order_items, audit_logs
│   └── schemas.py                         # Pydantic v2 schemas (extra="forbid")
├── frontend/
│   ├── index.html                         # Giao diện web LiveCart & khung chat AI (HTML5/ES6)
│   └── vietnam_address.json               # Dữ liệu địa chính tỉnh/thành – phường/xã phục vụ form giao hàng
├── src/
│   ├── __init__.py
│   ├── llm_client.py                      # FakeLLMClient, LLMClient (timeout, retry, telemetry)
│   ├── parser.py                          # parse_json_object & Deterministic Mock Extractor
│   ├── prompts.py                         # Prompt template order-extraction-v2, 3-shot & XML escaping
│   └── validators.py                      # Chuẩn hóa tiếng Việt, kiểm tra địa chỉ, màu/size/số lượng
├── data/
│   ├── seed_catalog.json                  # Danh mục chuẩn 10 SKU (90 đơn vị tồn kho ban đầu)
│   └── test_cases.json                    # 20 kịch bản kiểm thử chấp nhận chuẩn hóa (TC01–TC20)
├── notebooks/
│   ├── 01_prompt_engineering_and_evaluation.ipynb  # Notebook thực nghiệm đã chạy đầy đủ cell
│   └── run_evaluation.py                  # Script đánh giá E2E 20 ca theo rubric §11.2 & xuất CSV/PNG (300 DPI)
├── outputs/
│   ├── figures/                           # 4 biểu đồ thực nghiệm (rubric, latency, group coverage, category)
│   ├── tables/
│   │   ├── benchmark_evaluation.csv       # Kết quả chi tiết 20/20 ca kiểm thử chấp nhận (rubric §11.2)
│   │   ├── prompt_v1_vs_v2_comparison.csv # So sánh định lượng kích thước & phòng thủ v1 vs v2 (15 ca LLM)
│   │   └── failure_analysis.csv           # Phân tích 8 nhóm rủi ro lỗi & cơ chế phòng thủ
│   └── pytest_results.txt                 # Nhật ký kết quả chạy pytest (93/93 PASSED)
├── report/
│   └── llm_project_report.md              # Báo cáo kỹ thuật chi tiết của dự án
├── tests/
│   ├── __init__.py
│   ├── test_api.py                        # 71 test API, Race C1, Immutability C2, Multi-item, CSRF, IDOR, Rate-Limit, PII
│   └── test_validation.py                 # 22 test Pydantic, đồng âm tiếng Việt, XML escaping & LLMClient retry/refusal
├── app.py                                 # Launcher chạy FastAPI + Uvicorn
├── run_app.py                             # Launcher phụ trợ đợi /api/health rồi mở trình duyệt
├── pytest.ini                             # Cấu hình Pytest (error on warnings, lọc riêng UserWarning)
├── requirements.txt                       # Danh sách thư viện phụ thuộc (bao gồm itsdangerous cho SessionMiddleware)
├── .env.example                           # Mẫu cấu hình môi trường (Mock mặc định, có ví dụ Ollama/OpenAI)
├── .gitignore                             # Loại trừ .env, *.db, cache
└── LICENSE                                # MIT License
```

---

## 4. Hướng Dẫn Cài Đặt & Chạy Thử

### 1) Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### 2) Cấu hình môi trường (tùy chọn)
Sao chép `.env.example` thành `.env`:
```bash
cp .env.example .env
```
- **Chế độ mặc định (Offline Deterministic Mock Mode):** Giữ `LLM_API_KEY=` và `LLM_MODEL_ID=` trống; hệ thống chạy hoàn toàn cục bộ không cần API key hay Internet. Khi chạy lần đầu, ứng dụng tự tạo `data/commerce.db` và nạp 10 SKU từ `data/seed_catalog.json`.
- **Chế độ API thật (Ollama / LM Studio / OpenAI-compatible):** Bỏ ghi chú các biến `LLM_API_KEY`, `LLM_MODEL_ID`, `LLM_BASE_URL` trong `.env`.

### 3) Chạy kiểm thử tự động & đánh giá benchmark
```bash
pytest -v
python notebooks/run_evaluation.py
```

### 4) Khởi chạy ứng dụng web
```bash
python app.py
# hoặc mở trình duyệt tự động:
python run_app.py
```
- Giao diện Web: <http://127.0.0.1:8000>
- Swagger API Docs: <http://127.0.0.1:8000/docs>
- Health Check: <http://127.0.0.1:8000/api/health>

---

## 5. Kết Quả Kiểm Chứng Thực Nghiệm

Các số liệu dưới đây được sinh trực tiếp từ mã nguồn hiện tại trong `outputs/pytest_results.txt` và `outputs/tables/benchmark_evaluation.csv` (chạy trên SQLite in-memory cùng Deterministic Mock Extractor và mô phỏng HTTP cho các ca lỗi API `TC10`/`TC11`):

| Hạng mục kiểm chứng | Phạm vi & Phương pháp đo | Kết quả đo thực tế |
| :--- | :--- | :--- |
| **Bộ test tự động Pytest** | `tests/test_api.py` (71) + `tests/test_validation.py` (22) | **93 / 93 PASSED** (0 warnings) |
| **Ma trận chấp nhận E2E (`TC01–TC20`)** | 20 ca thuộc 9 nhóm theo rubric §11.2 trên FastAPI `TestClient` | **20 / 20 PASS** (`rubric_total = 10/10`) |
| **Độ trễ E2E (Mock + SQLite in-memory)** | Đo trực tiếp từng ca qua `time.perf_counter()` | **Trung bình: 16.38 ms** · **P95: 27.36 ms** (10.66–30.26 ms) |
| **Kích thước prompt đầy đủ (`order-extraction-v2`)** | Đo `SYSTEM_PROMPT + build_user_prompt()` kèm 10 SKU (`0` cho 5 ca REST) | **6,398 – 6,494 ký tự** (TB **6,418.3**, ~1,599–1,623 approx tokens theo heuristic ASCII `// 4`) trên 15 ca LLM |

### So Sánh Phiên Bản Prompt (`outputs/tables/prompt_v1_vs_v2_comparison.csv`)

| Phiên bản Prompt | Few-Shot | `SYSTEM_PROMPT` (ký tự) | Prompt Đầy Đủ (15 ca chat) | TB Approx Tokens | Thoát XML Khách & Catalog | Cấm PII thô trong `evidence` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`order-extraction-v1`** (zero-shot) | 0 | 936 | 4,318 – 4,414 (TB 4,338.3) | 1,084.3 | Không | Không |
| **`order-extraction-v2`** (hiện tại) | 3 | 2,982 | 6,398 – 6,494 (TB 6,418.3) | 1,604.3 | Có (cả `<customer_message>` & `<catalog_context>`) | Có |

Chi tiết phân tích từng nhóm kịch bản và 8 nhóm rủi ro lỗi (`TC04`, `TC05`, `TC07 / RACE`, `TC09`, `TC10 & TC11`, `TC12`, `HOMOGRAPH-VN`, `PII-AUDIT`) được trình bày đầy đủ tại [report/llm_project_report.md](report/llm_project_report.md).

---

## 6. Phân Công Nhóm Thực Hiện (Group 9)

| Thành viên | Vai trò chính |
| :--- | :--- |
| **Nguyễn Thành Trung** | Kiến trúc hệ thống (Separation of Concerns), khóa nguyên tử xác nhận đơn & hợp đồng Pydantic v2 |
| **Nguyễn Anh Minh** | Prompt Engineering (`order-extraction-v2`, 3-shot, XML breakout escaping) & FastAPI endpoints |
| **Đào Anh Quân** | Xây dựng harness đánh giá E2E 20 ca theo rubric §11.2 (`run_evaluation.py`), trực quan hóa & notebook |
| **Nguyễn Hoàng Anh** | Bảo mật (Anti-IDOR, CSRF, Session Secret, Prompt Injection Guard, Rate Limit) & xử lý PII trong audit log |
| **Bùi Tùng Lâm** | Giao diện Web LiveCart (`frontend/index.html`) & bộ kiểm thử tự động Pytest (93 ca) |

---

Phát hành theo giấy phép [MIT License](LICENSE).
