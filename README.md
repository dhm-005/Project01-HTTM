# Pima Diabetes Risk — Hệ Đa Agent Tư Vấn Sàng Lọc Bệnh Đái Tháo Đường

Hệ thống trợ lý ảo thông minh hỗ trợ sàng lọc nguy cơ bệnh đái tháo đường và tư vấn hướng dẫn y khoa dựa trên kiến trúc **Multi-Agent System (MAS)** kết hợp **Học máy (Machine Learning)**, **Đồ thị tri thức (Neo4j Knowledge Graph)** và **Mô hình ngôn ngữ lớn cục bộ (Ollama `qwen3:4b`)**.

> **Lưu ý y khoa:** Hệ thống sử dụng tập dữ liệu Pima Indians Diabetes (dữ liệu nghiên cứu chủ yếu trên nữ giới), kết quả dự đoán và tư vấn chỉ mang tính chất tham khảo hỗ trợ sàng lọc, không thay thế chẩn đoán hay chỉ định điều trị của bác sĩ chuyên khoa.

---

## 1. Kiến trúc hệ thống (Multi-Agent System)

Hệ thống được điều phối theo mô hình **Supervisor – Worker** trên nền tảng **LangGraph**, giao tiếp thời gian thực với giao diện người dùng thông qua **FastAPI Server-Sent Events (SSE)**.

### Luồng hoạt động của 6 Agent

```text
[Người dùng] ──► [Supervisor] ──► [Intake] ──(Thiếu chỉ số)──► [Interrupt Form]
                      │                                              │
                      │◄──────────────(Bổ sung hồ sơ)────────────────┘
                      ├──► [Risk] (Dự đoán xác suất ML)
                      ├──► [Knowledge] (Truy vấn Neo4j Knowledge Graph)
                      ├──► [Advisor] (Tổng hợp tư vấn JSON Schema)
                      └──► [Critic] (Hậu kiểm an toàn & trích dẫn nguồn) ──► [Kết thúc]

```

| Agent | Vai trò & Nhiệm vụ chính |
| --- | --- |
| **Supervisor** | Điều phối luồng thực thi dựa trên trạng thái `AgentState`, quản lý vòng lặp an toàn theo từng lượt hội thoại (`current_turn_steps`). |
| **Intake** | Trích xuất chỉ số lâm sàng theo cơ chế **Hybrid (Regex + LLM)**: tự động chuẩn hóa đơn vị đường huyết (`mmol/L` $\rightarrow$ `mg/dL`), nhận diện lệnh làm mới hồ sơ, kích hoạt biểu mẫu `interrupt` nếu thiếu 1 trong 5 trường bắt buộc (`Pregnancies`, `Glucose`, `BloodPressure`, `BMI`, `Age`). |
| **Risk** | Tiền xử lý dữ liệu (điền giá trị thiếu bằng trung vị tập huấn luyện) và dự đoán xác suất mắc bệnh bằng 4 mô hình Scikit-learn: `Decision Tree`, `Random Forest`, `Logistic Regression`, `KNN`. |
| **Knowledge** | Lập kế hoạch chọn quan hệ đồ thị (`CHUAN_DOAN_CHI_SO`, `LOI_KHUYEN`) và truy vấn các đoạn hướng dẫn y khoa cùng bộ ba quan hệ từ cơ sở dữ liệu đồ thị **Neo4j (`ykhoa`)**. |
| **Advisor** | Tổng hợp kết quả định lượng từ `Risk` và bằng chứng từ `Knowledge` thành cấu trúc chuẩn 2 phần (`Đánh giá nguy cơ` và `Khuyến nghị`) qua Ollama (`qwen3:4b`) với cơ chế `template_fallback` dự phòng. |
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
* **Ollama** đã cài đặt và tải sẵn mô hình `qwen3:4b`:
```bash
ollama pull qwen3:4b

```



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

OLLAMA_CHAT_MODEL=qwen3:4b

```

### Bước 3: Nạp dữ liệu vào Neo4j Knowledge Graph

Chạy script khởi tạo để xóa dữ liệu cũ, tạo ràng buộc duy nhất và nạp các đoạn tri thức từ Vinmec & Bộ Y tế:

```bash
python -m app.tools.seed_kb

```

### Bước 4: Khởi chạy ứng dụng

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