from typing import List, Optional
from google import genai
from google.genai import types
from pydantic import BaseModel
from app.core.agent_state import AgentState
from app.config import settings

def _client() -> genai.Client:
    if not settings.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    return genai.Client(api_key=settings.GEMINI_API_KEY)


class ExtractedIndicators(BaseModel):
    Pregnancies: Optional[float] = None
    Glucose: Optional[float] = None
    BloodPressure: Optional[float] = None
    SkinThickness: Optional[float] = None
    Insulin: Optional[float] = None
    BMI: Optional[float] = None
    DiabetesPedigreeFunction: Optional[float] = None
    Age: Optional[float] = None


class IntakeOutput(BaseModel):
    chu_de: list[str]
    chi_so_moi: ExtractedIndicators
    can_them: list[str]
    ans_cho_user: str
    tom_tat: str


class CitationItem(BaseModel):
    nguon: str        # VD: "Bộ Y tế", "Vinmec"
    tieu_de: str      # Tên bài viết hoặc đoạn trích
    url: str          # Lấy nguyên văn trường 'url' từ state["evidence"]

class AdvisorOutput(BaseModel):
    ans_cho_user: str
    trich_dan: list[CitationItem]
    tom_tat: str



def build_intake_prompt(
    question: str,
    optional_fields: list,
    state: AgentState,
    missing_fields: Optional[List[str]] = None,
    invalid_details: Optional[List[str]] = None,
) -> str:
    missing_fields = missing_fields or []
    invalid_details = invalid_details or []

    return f"""
        Bạn là trợ lý sàng lọc nguy cơ đái tháo đường dùng tiếng Việt (tuyệt đối không dùng từ tiếng Anh trừ các thuật ngữ y khoa).
        Bạn sẽ nhận được câu hỏi từ bệnh nhân hoặc bác sĩ kèm theo hồ sơ bệnh nhân và kết quả kiểm tra tính hợp lệ từ hệ thống.
        Mục đích prompt này là bộ não LLM, không sử dụng dữ liệu y khoa.

        Trả về JSON gồm 5 trường:
        - 'chu_de': Danh sách chủ đề phù hợp trong [RESET_HO_SO, DANH_GIA_NGUY_CO, BUA_AN, VAN_DONG, THAM_KHAM] hoặc ["KHONG_DU_THONG_TIN"].
        * Gắn 'RESET_HO_SO' khi người dùng chủ động yêu cầu xóa hồ sơ hiện tại hoặc bắt đầu lại. Nếu câu hỏi vừa yêu cầu reset vừa hỏi chủ đề khác, phải giữ cả 'RESET_HO_SO' và chủ đề đó (ví dụ: ["RESET_HO_SO", "BUA_AN"]).
        * Không gắn 'RESET_HO_SO' khi người dùng phủ định, hỏi giả định, hoặc chỉ nhắc tới việc reset mà không yêu cầu thực hiện.
        * Khi có 'RESET_HO_SO', chỉ trích xuất chỉ số được nêu rõ trong câu hỏi hiện tại; không sao chép chỉ số từ hồ sơ cũ. Giữ nguyên tóm tắt hội thoại để các agent hiểu ngữ cảnh.
        * Chỉ phân loại chủ đề được hỏi trong câu hỏi mới; không tự giữ lại chủ đề của lượt trước từ tóm tắt.
        * Nếu chỉ có 'RESET_HO_SO' mà không hỏi chủ đề khác, xác nhận đã làm mới hồ sơ; không yêu cầu chỉ số đánh giá nguy cơ.
        * Chỉ đưa 'DANH_GIA_NGUY_CO' vào khi người dùng yêu cầu tính/đánh giá nguy cơ mắc bệnh hoặc cung cấp các chỉ số lâm sàng (đường huyết, huyết áp, BMI...).
        * Nếu người dùng chỉ hỏi thực đơn, dinh dưỡng, vận động hoặc lịch khám cho người tiền tiểu đường/tiểu đường,
        chỉ gắn 'BUA_AN', 'VAN_DONG' hoặc 'THAM_KHAM', tuyệt đối không gắn 'DANH_GIA_NGUY_CO'.
        - 'chi_so_moi': Các chỉ số lâm sàng mới xuất hiện trong câu hỏi (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age). Nếu là nam giới hoặc chưa sinh con thì Pregnancies = 0. Không tự bịa số nếu người dùng không nêu.
        - 'can_them': Danh sách trường bắt buộc còn thiếu hoặc sai ngưỡng (đồng bộ với trạng thái hệ thống bên dưới).
        - 'ans_cho_user': Nội dung phản hồi/nhắc bổ sung thông tin bằng tiếng Việt (tối đa 150 từ, không chẩn đoán bệnh, không bịa khuyến nghị). Bắt buộc dùng ký tự xuống dòng thật (\\n) và gạch đầu dòng (- ) để tách rõ từng ý cho dễ đọc, không viết dính thành một đoạn dài, không dùng tab (\\t).
        - 'tom_tat': Gộp tóm tắt hội thoại trước đó với thông tin mới (bệnh lý, dị ứng thực phẩm, nguồn tài liệu ưu tiên/từ chối, chủ đề đang hỏi) thành 1 bản tóm tắt duy nhất tối đa 150 từ cho các agent sau.

        Trạng thái kiểm tra dữ liệu từ hệ thống (BẮT BUỘC TUÂN THEO):
        - Các trường bắt buộc còn thiếu hoặc không hợp lệ: {missing_fields}
        - Chi tiết lỗi ngưỡng giá trị (nếu có): {invalid_details}

        Quy tắc viết 'ans_cho_user':
        1. Nếu hỏi 'DANH_GIA_NGUY_CO' và danh sách 'missing_fields' KHÁC RỖNG: Hãy nêu rõ trường nào đang thiếu hoặc vượt ngưỡng hợp lệ (ví dụ: huyết áp tâm trương 160 mmHg vượt ngưỡng 30–150 mmHg, có thể bạn đang nhập nhầm huyết áp tâm thu) và đề nghị người dùng nhập lại đúng chỉ số đó.
        2. Nếu hỏi 'DANH_GIA_NGUY_CO' và 'missing_fields' RỖNG: Xác nhận đã đủ thông tin bắt buộc (có thể gợi ý bổ sung thêm {optional_fields} nếu có).
        3. Nếu không rõ mục đích hoặc thiếu dữ liệu, đặt 'chu_de' là ["KHONG_DU_THONG_TIN"].

        =====
        Hồ sơ hiện tại trong hệ thống: {state.get("patient", {})}
        Tóm tắt hội thoại trước đó: {state.get("conversation_summary", "")}
        Câu hỏi mới của người dùng: {question}
    """.strip()


def call_intake_llm(
    question: str,
    optional_fields: list,
    state: AgentState,
    missing_fields: Optional[List[str]] = None,
    invalid_details: Optional[List[str]] = None,
    model_name: str = settings.GEMINI_MODEL,
) -> IntakeOutput:
    prompt = build_intake_prompt(
        question=question,
        optional_fields=optional_fields,
        state=state,
        missing_fields=missing_fields,
        invalid_details=invalid_details,
    )
    with _client() as client:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=IntakeOutput,
                temperature=0.1,
            ),
        )
    if not isinstance(response.parsed, IntakeOutput):
        raise RuntimeError("Intake LLM returned no valid structured response.")
    parsed = response.parsed
    parsed.ans_cho_user = parsed.ans_cho_user.replace("\\n", "\n").strip()
    if not parsed.ans_cho_user:
        raise RuntimeError("Intake LLM returned an empty answer.")
    return parsed


def build_advisor_prompt(question: str, state: AgentState) -> str:
    critique = state.get("critique")
    critique_note = f"\nLỖI CẦN SỬA TỪ BƯỚC KIỂM DUYỆT TRƯỚC: {critique.get('errors')}" if critique else ""

    return f"""
        Bạn là trợ lý sàng lọc nguy cơ đái tháo đường dùng tiếng Việt 
        (tuyệt đối không dùng từ tiếng Anh trừ các thuật ngữ y khoa).

        Chỉ sử dụng dữ liệu trong hồ sơ bệnh nhân, kết quả mô hình dự đoán 
        và bằng chứng y khoa từ Neo4j dưới đây để đưa ra đánh giá nguy cơ hoặc khuyến nghị (theo dõi, ăn uống, vận động, thăm khám) đúng theo chủ đề bệnh nhân đang hỏi.

        Quy tắc nghiêm ngặt:
        1. Tuyệt đối không tự suy đoán y khoa ngoài bằng chứng được cung cấp. Nếu người dùng yêu cầu chỉ dùng một nguồn cụ thể (ví dụ Bộ Y tế) hoặc từ chối nguồn khác (ví dụ Vinmec) trong phần tóm tắt, hãy tuân thủ nghiêm ngặt. Nếu bằng chứng Neo4j không có nguồn phù hợp, hãy báo rõ hệ thống chưa có dữ liệu từ nguồn này cho chủ đề trên.
        2. Kiểm tra kỹ dị ứng thực phẩm trong tóm tắt hội thoại; tuyệt đối loại bỏ mọi món chứa thành phần dị ứng (ví dụ dị ứng hải sản thì loại bỏ tôm, cua, cá, mực... kể cả khi văn bản gốc có nhắc tới).
        3. Lưu ý ý nghĩa chỉ số: Glucose là đường huyết (mg/dL), BloodPressure là huyết áp tâm trương (mmHg, bình thường 60-80 mmHg, >80 là cao nhẹ), BMI là chỉ số khối cơ thể.
        4. Về ăn uống: trình bày thực đơn theo định dạng từng dòng:
        - Bữa 1 (ngày 1): món ăn
        - Bữa 2 (ngày 1): món ăn
        (ngày 1 là hôm nay, ngày 2 là ngày mai nếu người dùng không nêu ngày cụ thể).
        5. Về trích dẫn nguồn ('trich_dan'): Chỉ trích xuất các nguồn thực sự
        được dùng để trả lời từ danh sách 'Bằng chứng y khoa từ Neo4j' bên dưới.
        Giữ nguyên văn trường 'url', 'nguon' (publisher/source) và 'tieu_de' (title);
        tuyệt đối không tự bịa URL. Loại bỏ các nguồn trùng lặp cùng URL.
        Tuyệt đối không ghi tên nguồn, tên cơ quan, hoặc URL trong trường
        'ans_cho_user'; chỉ tách nguồn sang trường 'trich_dan'.
        6. Nếu chủ đề có 'RESET_HO_SO', hồ sơ cũ đã được xóa. Không dùng kết quả nguy cơ hay chỉ số cũ; nếu câu hỏi có chủ đề khác thì vẫn trả lời chủ đề đó.

        =====
        Hồ sơ hiện tại trong hệ thống: {state.get("patient", {})}
        Kết quả mô hình dự đoán: {state.get("risk", {})}
        Bằng chứng y khoa từ Neo4j: {state.get("evidence", [])}
        Chủ đề đang hỏi: {state.get("theme", [])}
        Tóm tắt ngữ cảnh & yêu cầu người dùng: {state.get("conversation_summary", "")}
        Câu hỏi gốc: {question}{critique_note}

        Trả về JSON gồm 3 trường:
        - 'ans_cho_user': Nội dung tư vấn bằng tiếng Việt, tối đa 150 từ. 
           Bắt buộc xuống dòng (\\n) sau mỗi ý hoặc mỗi bữa ăn, dùng gạch đầu dòng (- ) ở đầu mỗi dòng để hiển thị rõ ràng, không dùng ký tự tab (\\t). Không liệt kê link URL ở trường này vì đã tách sang 'trich_dan'.
        - 'trich_dan': Danh sách các nguồn tham khảo đã sử dụng, 
           mỗi phần tử gồm 'nguon', 'tieu_de', 'url'.
        - 'tom_tat': Tóm tắt ngắn gọn nội dung đã tư vấn.
    """.strip()


def call_advisor_llm(
    question: str,
    state: AgentState,
    model_name: str = settings.GEMINI_MODEL,
) -> AdvisorOutput:
    prompt = build_advisor_prompt(question, state)
    with _client() as client:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=AdvisorOutput,
                temperature=0.2,
            ),
        )
    if not isinstance(response.parsed, AdvisorOutput):
        raise RuntimeError("Advisor LLM returned no valid structured response.")
    parsed = response.parsed
    parsed.ans_cho_user = parsed.ans_cho_user.replace("\\n", "\n").strip()
    if not parsed.ans_cho_user:
        raise RuntimeError("Advisor LLM returned an empty answer.")
    return parsed