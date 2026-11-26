```text
Project01-HTTM/
├── app/
│   ├── config.py                             # Quản lý cấu hình
│   ├── main.py                               # Khởi chạy Web Server
│   ├── service.py                            # Tầng dịch vụ
│   │
│   ├── agents/                               # Chứa 6 Agent
│   │   ├── __init__.py
│   │   ├── supervisor.py                     # Agent điều phối trung tâm
│   │   ├── intake.py                         # Agent tiếp nhận, chuẩn hóa chỉ số & ngắt luồng hỏi bổ sung
│   │   ├── risk.py                           # Agent đánh giá nguy cơ định lượng từ mô hình ML/DL
│   │   ├── knowledge.py                      # Agent lập kế hoạch truy vấn & lọc quan hệ tri thức
│   │   ├── advisor.py                        # Agent tổng hợp hồ sơ, kết quả ML & bằng chứng để tư vấn
│   │   └── critic.py                         # Agent kiểm duyệt an toàn y khoa & chống ảo giác
│   │
│   ├── core/                                 # Thành phần lõi
│   │   ├── agent_state.py                    # Định nghĩa schema bộ nhớ dùng chung AgentState
│   │   └── workflow.py                       # Luồng thực hiện
│   │
│   └── tools/                                # Các công cụ & lớp kết nối hạ tầng dữ liệu bên ngoài
│
├── database/                                 # Dữ liệu & mã nguồn khởi tạo cơ sở dữ liệu đồ thị
│
├── models/                                   # Lưu trữ các mô hình Học máy/Học sâu & bộ tiền xử lý đã huấn luyện
│
├── tests/                                    # Bộ kiểm thử hệ thống
│
├── web/                                      # Giao diện người dùng Frontend (HTML/CSS/JS) tương tác với API
│
├── .env                                      # Tệp lưu biến môi trường bảo mật
├── .gitignore
├── requirements.txt                          # Danh sách các thư viện Python cần thiết
└── risk.ipynb                                # Jupyter Notebook tiền xử lý dữ liệu, huấn luyện & đánh giá các mô hình ML/DL
```