# Pima Diabetes Risk — Hệ Đa Agent Tư Vấn Sàng Lọc Bệnh Tiểu Đường

Hệ thống trợ lý ảo hỗ trợ sàng lọc nguy cơ tiểu đường và tư vấn dựa trên kiến trúc **Multi-Agent System (MAS)**, **Học máy**, **Neo4j Knowledge Graph** và **Gemini API** (`google-genai`).

> **Lưu ý y khoa:** Hệ thống sử dụng tập dữ liệu Pima Indians Diabetes (dữ liệu nghiên cứu chủ yếu trên nữ giới), kết quả dự đoán và tư vấn chỉ mang tính chất tham khảo hỗ trợ sàng lọc, không thay thế chẩn đoán hay chỉ định điều trị của bác sĩ chuyên khoa.

---

## 1. Kiến trúc hệ thống (Multi-Agent System)

Hệ thống được điều phối theo mô hình **Supervisor – Worker** trên nền tảng **LangGraph**, giao tiếp thời gian thực với giao diện người dùng thông qua **FastAPI Server-Sent Events (SSE)**. Intake dùng Gemini để trích xuất chủ đề; Supervisor quyết định worker tiếp theo.

### Luồng hoạt động của 6 Agent

```text
[Người dùng] ──► [Supervisor] ──► [Intake + Gemini]
                                      ├── Thiếu chỉ số nguy cơ ──► [Interrupt Form]
                                      ├── Đánh giá nguy cơ đủ dữ liệu ──► [Risk]
                                      └── Ăn uống / vận động / thăm khám ──► [Knowledge]
                                                                            │
                         [Risk] ──► [Knowledge] ──► [Advisor + Gemini] ──► [Critic] ──► [Kết thúc]

```

| Agent | Vai trò & Nhiệm vụ chính |
| --- | --- |
| **Supervisor** | Luôn chạy Intake đầu lượt; chuyển yêu cầu nguy cơ đủ dữ liệu qua Risk, yêu cầu ăn uống/vận động/thăm khám qua Knowledge, và dừng để hỏi thêm khi thiếu hoặc chưa rõ thông tin. Dùng Q-table cho các bước điều phối tiếp theo. |
| **Intake** | Dùng regex để bắt chỉ số rõ ràng và Gemini để trích xuất chỉ số/chủ đề; chuẩn hóa glucose (`mmol/L` $\rightarrow$ `mg/dL`). Chủ đề `RESET_HO_SO` có thể đi cùng chủ đề câu hỏi hiện tại. Reset xóa hồ sơ, nguy cơ và bằng chứng cũ nhưng giữ tóm tắt hội thoại; reset đơn lẻ chỉ trả lời xác nhận. Nếu thiếu chỉ số bắt buộc cho đánh giá nguy cơ, kích hoạt `interrupt`. Chủ đề được xóa sau câu trả lời cuối. |
| **Risk** | Tiền xử lý dữ liệu (điền giá trị thiếu bằng trung vị tập huấn luyện) và dự đoán xác suất mắc bệnh bằng 4 mô hình Scikit-learn: `Decision Tree`, `Random Forest`, `Logistic Regression`, `KNN`. |
| **Knowledge** | Lập kế hoạch chọn quan hệ đồ thị (`CHUAN_DOAN_CHI_SO`, `LOI_KHUYEN`) và truy vấn các đoạn hướng dẫn y khoa cùng bộ ba quan hệ từ cơ sở dữ liệu đồ thị **Neo4j (`ykhoa`)**. |
| **Advisor** | Dùng Gemini tổng hợp hồ sơ, kết quả từ `Risk` (nếu có) và bằng chứng từ `Knowledge` thành câu trả lời theo chủ đề hiện tại. |
| **Critic** | Kiểm duyệt 2 lớp trước khi xuất bản: bắt buộc cảnh báo khẩn cấp khi đường huyết nguy hiểm (`< 70` hoặc `> 250 mg/dL`) và đối chiếu trích dẫn nguồn từ **Vinmec** hoặc **Cục Quản lý Khám, chữa bệnh - Bộ Y tế**. |

---

## 2. Cấu trúc thư mục dự án

```text
```text
Project01-HTTM/
├── app/
│   ├── config.py              # Quản lý cấu hình
│   ├── main.py                # Khởi chạy Web Server
│   ├── service.py             # Tầng dịch vụ
│   │
│   ├── agents/                # Chứa 6 Agent
│   │   ├── __init__.py
│   │   ├── supervisor.py      # Agent điều phối trung tâm
│   │   ├── intake.py          # Agent tiếp nhận, chuẩn hóa chỉ số & ngắt luồng hỏi bổ sung
│   │   ├── risk.py            # Agent đánh giá nguy cơ định lượng từ mô hình ML/DL
│   │   ├── knowledge.py       # Agent lập kế hoạch truy vấn & lọc quan hệ tri thức
│   │   ├── advisor.py         # Agent tổng hợp hồ sơ, kết quả ML & bằng chứng để tư vấn
│   │   └── critic.py          # Agent kiểm duyệt an toàn y khoa & chống ảo giác
│   │
│   ├── core/                  # Thành phần lõi
│   │   ├── agent_state.py     # Định nghĩa schema bộ nhớ dùng chung AgentState
│   │   └── workflow.py        # Luồng thực hiện
│   │
│   └── tools/                 # Các công cụ & lớp kết nối hạ tầng dữ liệu bên ngoài
│
├── database/                  # Dữ liệu & mã nguồn khởi tạo cơ sở dữ liệu đồ thị
│
├── models/                    # Lưu trữ các mô hình Học máy/Học sâu & bộ tiền xử lý đã huấn luyện
│
├── tests/                     # Bộ kiểm thử hệ thống
│
├── web/                       # Giao diện người dùng Frontend (HTML/CSS/JS) tương tác với API
│
├── .env                       # Tệp lưu biến môi trường bảo mật
├── .gitignore
├── requirements.txt           # Danh sách các thư viện Python cần thiết
└── risk.ipynb                 # Jupyter Notebook huấn luyện các mô hình ML/DL
```

```

---

## 3. Đồ thị tri thức (Neo4j Knowledge Graph)

Cơ sở dữ liệu đồ thị **`ykhoa`** lưu trữ tri thức y khoa được trích xuất tự động từ các nguồn chính thống (**Bệnh viện Đa khoa Quốc tế Vinmec** và **Cục Quản lý Khám, chữa bệnh - Bộ Y tế**):

* **Nodes:**
* `(:Disease {id: 'TD', name: 'Tiểu đường'})`
* `(:GuidelineChunk {id, title, text, category})` — phân loại theo 2 nhãn: `"chẩn đoán chỉ số"` và `"lời khuyên"`.
* `(:SourceArticle {id, publisher, url})`


* **Relationships:**
* `(:Disease)-[:CHUAN_DOAN_CHI_SO]->(:GuidelineChunk)`
* `(:Disease)-[:LOI_KHUYEN]->(:GuidelineChunk)`
* `(:GuidelineChunk)-[:TRICH_TU]->(:SourceArticle)`



---

## 4. Hướng dẫn cài đặt và vận hành

### Yêu cầu hệ thống

* Python 3.10+
* Cơ sở dữ liệu **Neo4j** (đã tạo database tên `ykhoa`)
* Khóa **Google Gemini API** được cấu hình trong `.env`.
* Các artifact mô hình có sẵn trong thư mục `models/`, gồm `pima_preprocessor.sav` và bốn file mô hình `.sav`.



### Bước 1: Cài đặt thư viện

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt

```

### Bước 2: Cấu hình biến môi trường (`.env`)

Tạo hoặc cập nhật tệp `.env` tại thư mục gốc:

```env
APP_HOST=127.0.0.1
APP_PORT=8000

NEO4J_URI=bolt://127.0.0.1:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
NEO4J_KNOWLEDGE_DATABASE=ykhoa

GEMINI_API_KEY=your_google_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite

```

Không commit khóa API vào Git. Ứng dụng gọi Gemini trong các bước Intake và Advisor khi xử lý chat.

### Bước 3: Kiểm tra hoặc tạo Q-table cho Supervisor

Q-table hiện đã có tại `app/rl/q_table.json`; **không cần tạo lại mỗi lần chạy ứng dụng**. Nếu file bị thiếu hoặc muốn huấn luyện lại policy mô phỏng, chạy từ thư mục gốc MAS:

```bash
python -m app.rl.train_q
```

Lệnh này chạy 8.000 episode mô phỏng, ghi đè `app/rl/q_table.json` rồi in thử policy. Không gọi Gemini hay Neo4j.

### Bước 4: Nạp dữ liệu vào Neo4j Knowledge Graph

```bash
python -m app.tools.seed_neo4j
```

Lệnh tạo constraint và nạp/cập nhật dữ liệu từ các URL khai báo trong `app/config.py`. Nó **không xóa** graph hiện có khi chạy mặc định. Cần Neo4j đang chạy và máy có thể truy cập các nguồn dữ liệu.

### Bước 5: Khởi chạy ứng dụng

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

```

Truy cập giao diện web tại địa chỉ: **http://127.0.0.1:8000**

---

## 5. Tính năng giao diện người dùng

* **Hội thoại đa lượt & Bổ sung thông tin động (Interrupt):** Tự động nhận diện các chỉ số nhập bằng ngôn ngữ tự nhiên (ví dụ: *"Tôi 42 tuổi, mang thai 2 lần, đường huyết 90..."*) và chỉ hiển thị ô nhập liệu cho các chỉ số còn thiếu.
* **Chuyển đổi mô hình trực tiếp:** Cho phép so sánh kết quả dự đoán giữa 4 thuật toán (`Decision Tree`, `Random Forest`, `Logistic Regression`, `KNN`) ngay trên thanh công cụ.
* **4 Tab quan sát minh bạch (Explainable & Traceable AI):**
1. **Đường đi Agent:** Theo dõi thứ tự định tuyến thời gian thực của `Supervisor` và các worker.
2. **Nguy cơ & Yếu tố:** Hiển thị xác suất mắc bệnh, nhóm nguy cơ và mức đóng góp toàn cục của từng đặc trưng lâm sàng.
3. **Đồ thị tri thức:** Trực quan hóa các bộ ba quan hệ `(Disease) —[:RELATION]→ (GuidelineChunk) —[:TRICH_TU]→ (SourceArticle)` được truy xuất từ Neo4j.
4. **Bằng chứng:** Hiển thị nội dung trích dẫn nguyên văn, độ khớp từ khóa và liên kết trực tiếp tới bài viết gốc của Vinmec / Bộ Y tế.