import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    # 1. Đầu vào từ người dùng & cấu hình mô hình (main.py / Supervisor)
    question: str                                              # Câu hỏi gốc của người dùng
    model_id: str                                              # Mô hình ML được chọn ("decision_tree", "random_forest", ...)

    # 2. Dữ liệu hồ sơ bệnh nhân & trạng thái bổ sung thông tin (Intake)
    patient: Dict[str, Any]                                    # Dict tối đa 8 chỉ số lâm sàng Pima
    theme: List[str]                                           # Danh sách chủ đề bệnh nhân đang hỏi (DANH_GIA_NGUY_CO, BUA_AN, VAN_DONG, THAM_KHAM)
    extracted_fields: Dict[str, Any]                           # Các chỉ số mới bóc tách được trong lượt này
    missing_fields: List[str]                                  # Danh sách trường bắt buộc còn thiếu hoặc ngoài ngưỡng
    patient_complete: bool                                     # Cờ báo đã đủ 5 chỉ số bắt buộc (Supervisor dùng để rẽ nhánh)
    awaiting_input: bool                                       # Cờ báo đang chờ người dùng nhập bổ sung

    # 3. Kết quả phân tích định lượng (Risk)
    risk: Dict[str, Any]                                       # Xác suất, nhãn dự đoán, nhóm nguy cơ, feature_impacts

    # 4. Truy xuất bằng chứng & Đồ thị tri thức Neo4j (Knowledge)
    evidence: List[Dict[str, Any]]                             # Danh sách đoạn trích y khoa từ Vinmec / Bộ Y tế
    knowledge_strategy: Dict[str, Any]                         # Chiến lược lọc quan hệ, top_k và graph_edges
    retrieval_rounds: int                                      # Số vòng đã truy vấn Neo4j (tối đa 2 vòng)
    retrieval_confidence: float                                # Điểm khớp cao nhất của bằng chứng tìm được
    retrieval_failed: bool                                     # Cờ báo lỗi kết nối hoặc truy vấn Neo4j
    needs_more_evidence: bool                                  # Cờ yêu cầu mở rộng truy vấn vòng 2

    # 5. Soạn thảo & Kiểm duyệt phản biện (Advisor & Critic)
    advice_draft: str                                          # Bản nháp tư vấn do Advisor sinh ra
    critique: Optional[Dict[str, Any]]                         # Kết quả kiểm duyệt từ Critic (passed, errors...)
    revision_rounds: int                                       # Số lần Advisor viết lại theo góp ý Critic (tối đa 2)
    citations: List[Dict[str, str]]
    
    # Bối cảnh dinh dưỡng & lịch sử hội thoại (Intake cập nhật, Advisor đọc)
    diet_profile: Dict[str, Any]      # {"allergies": [...], "meals": [{"day": "...", "meal": "...", "food": "..."}]}
    conversation_summary: str         # Lưu trường 'tom_tat' từ Intake để truyền ngữ cảnh gọn nhẹ cho các agent sau
    messages: Annotated[List[Dict[str, str]], operator.add]  # Lịch sử hội thoại đa lượt (nếu dùng checkpointer/interrupt)

    # 6. Nhật ký theo dõi, hiệu năng & thống kê LLM (Cộng dồn qua từng node)
    llm_provider: str                                          # Provider/model dùng ở bước gần nhất
    llm_providers: Annotated[List[str], operator.add]          # Danh sách các provider đã gọi qua các node
    llm_calls: Annotated[int, operator.add]                    # Tổng số lần gọi LLM trong cả luồng
    errors: Annotated[List[str], operator.add]                 # Danh sách lỗi fallback phát sinh (nếu có)
    trace: Annotated[List[str], operator.add]                  # Lịch sử thứ tự các node đã chạy
    steps: Annotated[List[Dict[str, Any]], operator.add]       # Chi tiết trạng thái & thời gian chạy (time_ms) từng agent

    # Đầu ra cuối cùng gửi về Frontend / User
    final_answer: str