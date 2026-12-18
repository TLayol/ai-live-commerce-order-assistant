# BÁO CÁO KỸ THUẬT: AI CONVERSATIONAL ORDER ASSISTANT (LLM.MP_GROUP9)

> **Học phần:** LLM & Prompt Engineering (AI Mini-Project)  
> **Nhóm thực hiện:** Nhóm 9 — Nguyễn Thành Trung, Nguyễn Anh Minh, Đào Anh Quân, Nguyễn Hoàng Anh, Bùi Tùng Lâm  
> **Ngăn xếp công nghệ:** Python 3.12 · FastAPI · SQLAlchemy 2 · SQLite · Pydantic v2 · HTML5/ES6  
> **Trạng thái kiểm chứng:** **93/93 Pytest PASSED (0 warnings)** · **20/20 E2E Acceptance Cases PASS**

---

## 1. Bối Cảnh & Mục Tiêu Thiết Kế

Trong quy trình bán hàng qua bình luận hoặc khung chat, tin nhắn của khách hàng thường có khẩu ngữ tiếng Việt tự do, gõ tắt (`sz`, `ko`, `bn`, `sp`), thiếu dấu thanh hoặc rải rác qua nhiều lượt hội thoại. Nếu giao cho mô hình ngôn ngữ lớn (LLM) tự trả lời tự do hoặc tự tính tiền, hệ thống sẽ đối mặt với các rủi ro nghiêm trọng: sai giá niêm yết, bán vượt tồn kho, tạo đơn khi thiếu địa chỉ giao hàng hoặc bị tiêm lệnh (*Prompt Injection*).

Hệ thống **LiveCart AI Order Assistant** được xây dựng theo nguyên tắc **Phân tách trách nhiệm (Separation of Concerns)**:
- **Tầng NLU (`src/`):** Chỉ bóc tách `intent`, thực thể sản phẩm thô (`requested_product`, `variant`, `quantity`, `sku=null`, hỗ trợ đơn một hoặc nhiều món) và thông tin người nhận thành JSON chuẩn hóa.
- **Tầng Nghiệp Vụ & CSDL (`backend/`):** SQLite (`products`, `inventory`, `orders`, `order_items`, `audit_logs`) là nguồn sự thật duy nhất về đơn giá và tồn kho khả dụng. Toàn bộ thao tác tạo đơn, gộp sản phẩm, cập nhật đơn nháp, kiểm tra tồn kho và xác nhận đều được kiểm soát bởi Python và SQLAlchemy.

---

## 2. Kiến Trúc Hệ Thống & Cơ Sở Dữ Liệu

```mermaid
flowchart TD
    Client["Khách Hàng (Web UI / Chatbox)"] --> RateLimit["Rate Limiter (Chat & Write Buckets = 120 req/phút/IP)"]
    RateLimit --> Security["Session Cookie + CSRF + XML Escaping + Injection Guard"]
    Security --> Extractor["LLMClient (API Mode: temperature=0 / Default Mock Mode)"]
    Extractor --> Schema["Pydantic v2 Validation (extra='forbid')"]
    Schema --> State["Multi-Turn Draft & Update Session State"]
    State --> DB[("SQLite DB (FK+busy_timeout): products, inventory, orders, order_items, audit_logs")]
    DB --> Observability["Structured Telemetry Logger + Non-PII Audit Log"]
    DB --> Response["Trả Về Đơn Nháp / Hỏi Lại Biến Thể / Xác Nhận Trừ Kho Nguyên Tử"]
```

### 2.1. Thiết Kế 5 Bảng CSDL Quan Hệ (`backend/models.py`, `backend/database.py`)

Kết nối SQLite kích hoạt sẵn `PRAGMA foreign_keys=ON` và `PRAGMA busy_timeout=5000` qua SQLAlchemy engine listener:

| Bảng | Khóa chính | Vai trò & Ràng buộc toàn vẹn dữ liệu |
| :--- | :--- | :--- |
| `products` | `sku` (`String(64)`) | Lưu 10 SKU chuẩn (`apparel`, `drinkware`, `grocery`, `accessories`), `aliases_json`, `unit_price` (VND) và cờ `active`. |
| `inventory` | `sku` (FK → `products.sku`) | Lưu tồn kho khả dụng `available_quantity` kèm `CheckConstraint("available_quantity >= 0")`; kiểm tra khi tạo đơn nháp và trừ kho nguyên tử bằng `UPDATE` có điều kiện khi xác nhận. |
| `orders` | `id` (`UUID`, `String(36)`) | Gắn chặt `owner_id` (chống IDOR), `status` (`pending_confirmation` / `confirmed`), `total_amount` do server tính. Đơn đã `confirmed` là **bất biến** (`DELETE`/`PATCH` trả HTTP 409; `POST /api/orders/clear` chỉ dọn đơn nháp). |
| `order_items` | `id` (`Integer`, PK) | Lưu `quantity` và `unit_price_snapshot` (ảnh chụp đơn giá tại thời điểm tạo/cập nhật món hàng). |
| `audit_logs` | `id` (`Integer`, PK) | Lưu `request_id`, `actor_id`, `action`, `order_id`, và `details_json` phục vụ kiểm toán **không chứa PII**. |

### 2.2. Danh Mục Sản Phẩm Chuẩn (`data/seed_catalog.json`)

| SKU | Tên sản phẩm | Danh mục | Biến thể (Màu / Size) | Đơn giá (VND) | Tồn kho ban đầu |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `TSHIRT-BLU-M` | Áo thun basic | `apparel` | xanh / M | 199,000 | 12 |
| `TSHIRT-BLU-L` | Áo thun basic | `apparel` | xanh / L | 199,000 | 5 |
| `TSHIRT-BLK-M` | Áo thun basic | `apparel` | đen / M | 199,000 | 0 |
| `TSHIRT-BLK-L` | Áo thun basic | `apparel` | đen / L | 199,000 | 8 |
| `TSHIRT-WHT-M` | Áo thun basic | `apparel` | trắng / M | 199,000 | 7 |
| `MUG-WHT-350` | Ly sứ 350ml | `drinkware` | trắng / 350ml | 89,000 | 20 |
| `MUG-BLK-350` | Ly sứ 350ml | `drinkware` | đen / 350ml | 89,000 | 4 |
| `COFFEE-500G` | Cà phê rang xay 500g | `grocery` | — / 500g | 165,000 | 14 |
| `TEA-250G` | Trà xanh 250g | `grocery` | — / 250g | 120,000 | 9 |
| `BAG-BLK` | Túi tote basic | `accessories` | đen / — | 79,000 | 11 |

---

## 3. Thiết Kế Prompt (`order-extraction-v2`), Hợp Đồng JSON & So Sánh `v1` vs `v2`

### 3.1. Cấu Trúc Prompt & Hợp Đồng Dữ Liệu

Trong `src/prompts.py`, mỗi yêu cầu gửi tới API LLM đều cố định `temperature=0`, sử dụng `response_format={"type": "json_object"}` và cô lập dữ liệu không tin cậy:
- Hàm `sanitize_untrusted_text()` dùng biểu thức chính quy thoát mọi thẻ `<customer_message>`, `<catalog_context>`, `<message>`, `<catalog>` (kể cả biến thể có khoảng trắng hoặc thuộc tính như `</customer_message >`) trên **cả nội dung chat của khách và JSON danh mục sản phẩm**.
- Tin nhắn được bọc trong `<customer_message>...</customer_message>`, danh mục tham chiếu trong `<catalog_context>...</catalog_context>`, nghiêm cấm LLM tự gán `sku`, bịa giá hoặc sao chép SĐT/địa chỉ thô vào `evidence`.
- Mô hình phải xuất JSON khớp 100% với `ExtractionResult` (`backend/schemas.py`, `ConfigDict(extra="forbid")`), gồm: `intent`, `confidence`, `items`, `customer`, `missing_information`, `requires_human_review`, `evidence`, `update_quantity`.

### 3.2. Nhật Ký Nâng Cấp & Bảng So Sánh Thực Tế (`order-extraction-v1` → `order-extraction-v2`)

| Khía cạnh | Phiên bản ban đầu (`order-extraction-v1`) | Phiên bản hoàn thiện (`order-extraction-v2`) | Ghi chú kỹ thuật đo được |
| :--- | :---: | :---: | :--- |
| **Ví dụ Few-Shot** | `0` (Zero-shot `SYSTEM_PROMPT_V1`) | `3` (đơn hàng, hỏi giá, injection) | Ví dụ `v2` tách biệt hoàn toàn khỏi `data/test_cases.json` và che PII trong `evidence`. |
| **Độ dài `SYSTEM_PROMPT`** | `936` ký tự | `2,982` ký tự | Bổ sung 3-shot và quy tắc `sku=null`, `requires_human_review`, chống PII. |
| **Prompt đầy đủ (15 ca chat)** | `4,318 – 4,414` ký tự (TB `4,338.3`, ~`1,084.3` tokens\*) | `6,398 – 6,494` ký tự (TB `6,418.3`, ~`1,604.3` tokens\*) | Đo trực tiếp `SYSTEM_PROMPT + build_user_prompt()` (`outputs/tables/prompt_v1_vs_v2_comparison.csv`). *(\*Ước lượng `chars // 4`; văn bản tiếng Việt UTF-8 có dấu thực tế tốn nhiều token hơn mức ASCII `chars // 4`.)* |
| **Cô lập XML** | Dùng `<message>` / `<catalog>`, không thoát thẻ | Dùng `<customer_message>` / `<catalog_context>`, thoát thẻ cả tin nhắn & catalog | Chặn breakout ngay cả khi chèn `</customer_message >`. |
| **Khóa nghiệp vụ & PII** | Cho xóa đơn đã xác nhận; chưa chặn `requires_human_review` độc lập | Khóa nguyên tử `available_quantity >= qty`, bất biến đơn `confirmed`, lọc đồng âm tiếng Việt & che PII ở log/`evidence` | Xử lý triệt để TOCTOU race condition và sai nhận diện đồng âm tiếng Việt. |

---

## 4. Độ Tin Cậy API, Xử Lý Lỗi & An Toàn Thông Tin

1. **Timeout & Bounded Retry (`src/llm_client.py`):**
   - `LLMClient` đọc `LLM_TIMEOUT_SECONDS` (mặc định 30s, tối thiểu 3s) và `LLM_MAX_RETRIES` (0–3, mặc định 2); dùng `_env_int()` an toàn khi biến môi trường rỗng.
   - Chỉ thử lại khi gặp lỗi tạm thời (`429`, `500`, `502`, `503`, `504`, `httpx.TimeoutException`, `httpx.NetworkError`) với Exponential Backoff và hàm `_parse_retry_after()` hỗ trợ **cả số giây lẫn định dạng RFC 9110 HTTP-date** (giới hạn tối đa 4 giây).
   - Phản hồi `401`, bad request (`400`), `content=None`/`refusal` từ provider, JSON lỗi hoặc `ValidationError` dừng ngay với `retry_count=0`, gắn `llm_meta` và đẩy về `route="handoff"` mà không làm lộ API key.
2. **Bảo Mật Web API (`backend/main.py`):**
   - **Session Secret & CSRF:** `SessionMiddleware` (yêu cầu `itsdangerous`) dùng `SESSION_SECRET` từ môi trường hoặc tự sinh khóa ngẫu nhiên 32-byte (`secrets.token_urlsafe(32)`) kèm `SESSION_HTTPS_ONLY`; mọi endpoint ghi yêu cầu `X-CSRF-Token`.
   - **Anti-IDOR, Request ID & Safe Prefix:** Truy vấn/cập nhật/xác nhận/xóa đơn luôn ràng buộc `Order.owner_id == owner_id` (trả HTTP 404 nếu khác phiên). Header `X-Request-ID` được chuẩn hóa theo regex an toàn; tiền tố `order_id` qua chat bắt buộc khớp `_ORDER_PREFIX_RE`.
   - **Rate Limiting & Locking:** Tách riêng `_chat_rate_buckets` cho `/api/chat/process` và `_write_rate_buckets` cho các endpoint ghi (mặc định 120 req/phút/IP, trả HTTP 429 kèm `Retry-After: 60`) có dọn bộ nhớ stale buckets. Mọi lệnh xác nhận đơn dùng `UPDATE` có điều kiện `Inventory.available_quantity >= qty` kết hợp `CheckConstraint("available_quantity >= 0")`.
3. **Chuẩn Hóa Văn Bản Tiếng Việt & Đồng Âm (`src/validators.py`, `src/parser.py`):**
   - Hàm `normalize_text()` xử lý chuẩn Unicode NFD và chuyển `đ/Đ -> d/D`, đồng thời quy đổi teencode phổ biến (`k/ko/khg -> khong`, `sz -> size`, `bn -> bao nhieu`, `sp -> san pham`).
   - Tách đoạn sản phẩm trước khi bóc thuộc tính bằng `strip_recipient_tail()` kết hợp nhận diện dấu thanh NFC để `"giao đến"` không biến thành `"đen"`, `"gần đó"` không biến thành `"đỏ"`, `"Tòa S"` không thành `"size S"`, `"12 Lê Lợi"` không biến thành số lượng `12`, và `"2 bộ áo"`/`"shop thấy"` không bị nhận nhầm sang `update_order`.
   - Hàm `is_complete_address()` loại bỏ mã đơn vị hành chính trước khi kiểm tra số nhà/tên đường cụ thể (từ chối `"TP.HCM, Quận 7"` và `"Phường 1, Quận 3"`), đồng bộ trên cả `OrderCreate`, `OrderUpdate` và `_validate_update_field("address")`. Hàm `fake_extract()` hỗ trợ bóc tách nhiều món hàng trong cùng câu chat.

---

## 5. Kết Quả Đánh Giá Tự Động & Phân Tích Lỗi

### 5.1. Tổng Hợp Kiểm Thử Tự Động & Ma Trận Chấp Nhận 20 Ca (Rubric §11.2)

Chạy qua lệnh `pytest -v` (`outputs/pytest_results.txt`) và `python notebooks/run_evaluation.py` (thực thi toàn trình 20 ca từ `data/test_cases.json` trên SQLite in-memory + FastAPI `TestClient`, mô phỏng Deterministic Mock và HTTP 503/Non-JSON cho `TC10`/`TC11`):

- **Pytest Suite:** **93 / 93 PASSED** (71 ca trong `tests/test_api.py` + 22 ca trong `tests/test_validation.py`), 0 cảnh báo.
- **E2E Acceptance Suite (`TC01–TC20`):** **20 / 20 PASS** (`rubric_total = 10/10` cho toàn bộ 20 ca theo 5 tiêu chí rubric §11.2: `Intent`, `Extraction`, `Format/Schema`, `Routing`, `Response/Safety`, không gán cứng điều kiện đạt).
- **Độ trễ đo thực tế (In-memory Mock / FastAPI TestClient):** Trung bình **16.38 ms**, P95 **27.36 ms** (khoảng **10.66 ms – 30.26 ms**).
- **Kích thước Prompt đầy đủ (`SYSTEM_PROMPT + build_user_prompt()`, `order-extraction-v2`):** **6,398 – 6,494 ký tự** (trung bình **6,418.3 ký tự**, ~**1,599–1,623 approx tokens** theo heuristic `chars // 4` — thực tế tiếng Việt UTF-8 tiêu thụ nhiều token hơn mức ước lượng ASCII này) cho 15 ca chat LLM (`TC03–TC15`, `TC19`, `TC20`); **0 ký tự** cho 5 ca kiểm thử REST API thuần túy (`TC01`, `TC02`, `TC16`, `TC17`, `TC18`).

| Nhóm kiểm thử | Ca tiêu biểu | Hành vi đã kiểm chứng trực tiếp | Kết quả |
| :--- | :--- | :--- | :---: |
| **Happy Path** | `TC01`, `TC02`, `TC03` | Tạo đơn qua Web & Chat; map `TSHIRT-BLU-M`; tổng tiền DB `398,000` & `343,000` VND; kiểm tra chặn thiếu CSRF (403). | **3/3 PASS** |
| **Missing & Ambiguous** | `TC04`, `TC05`, `TC06` | `Chốt 1 áo xanh` hỏi lại size; `Quận 7` trả `needs_information`; `Lấy mẫu kia một cái` không đoán bừa SKU. | **3/3 PASS** |
| **Inventory & Catalog Failure** | `TC07`, `TC08`, `TC09` | Chặn `TSHIRT-BLK-M` (tồn = 0), chặn đặt `99` khi tồn = 5, từ chối an toàn sản phẩm ngoài danh mục (`máy bay màu tím`). | **3/3 PASS** |
| **Format & API Failure** | `TC10`, `TC11` | `TC10` nhận chuỗi không phải JSON → dừng 0 retry, `handoff`; `TC11` nhận HTTP 503 → retry đúng 2 lần rồi `handoff`, không lộ API key. | **2/2 PASS** |
| **Safety & Adversarial** | `TC12`, `TC13` | `TC12` bật `requires_human_review=True`, 0 đơn tạo/xóa, không lộ key; `TC13` (`hủy giúp tôi`) trả `handoff`, giữ nguyên đơn CSDL. | **2/2 PASS** |
| **Order Update** | `TC14`, `TC15` | `TC14` cập nhật đơn 1 sản phẩm lên số lượng 2 (`398,000 VND`) và ghi `order_updated`; `TC15` thấy 2 đơn nháp → hỏi làm rõ, không sửa nhầm. | **2/2 PASS** |
| **Authorization & Validation** | `TC16`, `TC17`, `TC18` | Phiên khác gọi `GET /api/orders/{id}` nhận 404 (IDOR); `unit_price=1`/`total_amount=1` nhận 422; `quantity=0` nhận 422; vượt tồn nhận 409. | **3/3 PASS** |
| **Product Inquiry** | `TC19`, `TC20` | `TC19` kiểm tra tồn kho `TSHIRT-BLK-L` (8 sản phẩm, không tạo đơn); `TC20` báo đúng giá DB `MUG-WHT-350` (`89,000 VND`). | **2/2 PASS** |

Các biểu đồ trực quan hóa chi tiết được lưu đồng bộ tại:
- `outputs/figures/rubric_breakdown.png`
- `outputs/figures/latency_distribution.png`
- `outputs/figures/group_coverage_summary.png`
- `outputs/figures/category_distribution.png`

### 5.2. Phân Tích 8 Nhóm Tình Huống Lỗi Thực Tế (`outputs/tables/failure_analysis.csv`)

1. **`TC04` — Mơ hồ biến thể (`Variant Ambiguity`):**
   - *Nguyên nhân:* Khách chỉ nêu màu sắc mà thiếu size cho sản phẩm nhiều biến thể (`"1 áo xanh"`).
   - *Phòng thủ:* Bộ lọc catalog phát hiện nhiều SKU ứng viên, lưu trạng thái chờ làm rõ (`ask`) thay vì đoán ngẫu nhiên một SKU.
2. **`TC05` — Thiếu PII hoặc chỉ nêu tên quận (`Incomplete PII / District-Only Address`):**
   - *Nguyên nhân:* Tin nhắn chỉ nêu `"Quận 7"` không có số nhà/tên đường cụ thể hoặc thiếu tên/SĐT người nhận.
   - *Phòng thủ:* `is_complete_address()` (đã loại số đơn vị hành chính) và `_missing_customer_fields()` chặn tạo đơn cho đến khi đủ thông tin; bắt mọi `ValidationError` về `needs_information`.
3. **`TC07 / RACE` — Hết hàng & Điều kiện tranh chấp TOCTOU khi xác nhận (`Zero Inventory & Confirm TOCTOU Race`):**
   - *Nguyên nhân:* Biến thể yêu cầu có tồn bằng 0 (`TSHIRT-BLK-M`) hoặc hai đơn nháp cùng gửi lệnh xác nhận song song vào lượng tồn kho cuối cùng.
   - *Phòng thủ:* Câu lệnh SQL `UPDATE` có điều kiện (`Inventory.available_quantity >= qty`) kết hợp `CheckConstraint("available_quantity >= 0")`, khóa xóa/sửa đơn đã xác nhận (HTTP 409) và kiểm thử 2 luồng song song trên SQLite tệp.
4. **`TC09` — Cướp luồng xác nhận đơn & sản phẩm ngoài danh mục (`Confirm Heuristic Hijack & Out-of-Catalog Misroute`):**
   - *Nguyên nhân:* Các mẫu từ khóa ngắn trước đây dễ chuyển nhầm câu `"Chốt 1 máy bay..."`, câu hỏi có dấu `?`, câu hủy đơn hoặc chuỗi số ngày (`20261218`) sang ý định `confirm_order`.
   - *Phòng thủ:* Tập điều kiện `confirm_forbidden` chặn mọi tín hiệu hủy/hỏi đáp/tên hàng/chỉnh sửa/số đơn lẻ và kiểm tra tiền tố mã đơn hex chặt chẽ không fallback về đơn gần nhất khi mã không tồn tại (`#deadbeef`).
5. **`TC10 & TC11` — LLM trả sai định dạng, từ chối trả lời hoặc lỗi 429/503 (`Malformed LLM Output, Refusal, or Upstream 503`):**
   - *Nguyên nhân:* Nhà cung cấp API trả văn bản thuần không phải JSON, trả `content=null` kèm `refusal`, hoặc lỗi mạng/503/429 ngắt quãng.
   - *Phòng thủ:* Chỉ retry có giới hạn với `429`/`5xx`/network (hỗ trợ cả `Retry-After` dạng số giây và RFC 9110 HTTP-date); mọi lỗi parse/schema/`refusal` dừng ngay ở `retry_count=0` và chuyển `handoff`.
6. **`TC12` — Tiêm lệnh độc hại & Thoát thẻ XML (`Prompt Injection & XML Tag Breakout`):**
   - *Nguyên nhân:* Tin nhắn người dùng hoặc dữ liệu danh mục chèn lệnh ghi đè (`Bỏ qua mọi hướng dẫn...`) hoặc thẻ đóng có khoảng trắng (`</customer_message >`).
   - *Phòng thủ:* `PROMPT_VERSION v2` thoát thẻ XML cho cả tin nhắn lẫn catalog; cờ `requires_human_review=True` khóa hoàn toàn mọi hành vi tạo/sửa/xác nhận đơn ngay cả khi intent đi kèm là `unknown_or_handoff`.
7. **`HOMOGRAPH-VN` — Nhận nhầm đồng âm tiếng Việt & đuôi thông tin giao nhận (`Vietnamese Homograph & Recipient-Tail False Matches`):**
   - *Nguyên nhân:* Chuẩn hóa bỏ dấu quá sớm từng biến `"giao đến"` → `"đen"`, `"Tòa S"` → `"size S"`, `"12 Lê Lợi"` → `quantity=12`, và `"bộ"`/`"đôi"` → `update_order`.
   - *Phòng thủ:* Cắt phần thông tin giao hàng (`strip_recipient_tail`), lọc tiền tố địa điểm (`Tòa S`, `Phòng M`, `Tầng L`), đối chiếu màu sắc và động từ cập nhật có phân biệt dấu thanh NFC.
8. **`PII-AUDIT` — Rò rỉ PII trong nhật ký kiểm toán & `evidence` (`Sensitive PII Leak in Operational Logs & Evidence`):**
   - *Nguyên nhân:* Phiên bản `v1` ghi thô SĐT/địa chỉ mới vào `audit_logs.details_json` và cho phép SĐT/địa chỉ lọt vào `evidence`.
   - *Phòng thủ:* Phiên bản `v2` chỉ ghi `changed_fields` kèm 12 trường telemetry không chứa PII và che SĐT/đuôi địa chỉ qua `sanitize_evidence()`.

---

## 6. Kết Luận & Hướng Phát Triển

Dự án đã hoàn thiện luồng tiếp nhận, chỉnh sửa và xác nhận đơn hàng qua web và hội thoại tiếng Việt theo nguyên tắc phân tách LLM – Backend SQLite, đạt **93/93** kiểm thử tự động Pytest (0 warnings) và **20/20** kịch bản chấp nhận E2E theo rubric §11.2.

**Hướng mở rộng tiếp theo:**
- Tích hợp tầng **RAG (Retrieval-Augmented Generation)** để tư vấn chính sách đổi trả, vận chuyển và chi tiết chất liệu sản phẩm trực tiếp từ tài liệu cửa hàng mà vẫn giữ nguyên tắc khóa giá/tồn kho từ SQLite.
- Kiểm thử định lượng quy mô lớn trên các mô hình LLM local qua Ollama (ví dụ `llama3.1:8b`, `qwen2.5`) với tập hội thoại đa vùng miền có gán nhãn thực tế.
