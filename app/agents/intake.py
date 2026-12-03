import logging
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from langgraph.types import interrupt
from app.core.agent_state import AgentState
from app.tools.call_ggai import call_intake_llm
from app.config import settings

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = ["Pregnancies", "Glucose", "BloodPressure", "BMI", "Age"]
OPTIONAL_FIELDS = ["SkinThickness", "Insulin", "DiabetesPedigreeFunction"]

FIELD_RANGES = {
    "Pregnancies": (0, 17),
    "Glucose": (40, 300),
    "BloodPressure": (30, 150),
    "SkinThickness": (5, 99),
    "Insulin": (10, 850),
    "BMI": (12.0, 68.0),
    "DiabetesPedigreeFunction": (0.05, 2.5),
    "Age": (18, 90),
}

FIELD_LABELS_VI = {
    "Pregnancies": "Số lần mang thai (0 nếu chưa từng mang thai)",
    "Glucose": "Đường huyết Glucose (mg/dL hoặc mmol/L)",
    "BloodPressure": "Huyết áp tâm trương (mmHg)",
    "BMI": "Chỉ số BMI (kg/m²)",
    "Age": "Tuổi (năm)",
}


def _normalize_value(field: str, raw_val: float) -> Optional[float]:
    val = float(raw_val)
    if field == "Glucose" and val < 35.0:
        val = round(val * 18.0, 1)
    return int(val) if field in ["Pregnancies", "Age"] else round(val, 2)


def _extract_by_regex(text: str) -> Tuple[bool, Dict[str, Any]]:
    """Tầng 1: Bắt nhanh lệnh xóa và các chỉ số bằng Regex."""
    normalized = unicodedata.normalize("NFD", text.casefold())
    normalized = "".join(
        c for c in normalized.translate(str.maketrans({"đ": "d"})) if unicodedata.category(c) != "Mn"
    )

    reset_phrases = ["xoa het", "xoa du lieu", "lam lai tu dau", "nhap lai tu dau", "reset", "huy ho so"]
    is_reset = any(p in normalized for p in reset_phrases)

    extracted: Dict[str, Any] = {}
    patterns = {
        "Age": [r"(\d+(?:\.\d+)?)\s*tuoi", r"(?:tuoi|age)[^\d]{0,10}(\d+(?:\.\d+)?)"],
        "Glucose": [r"(?:glucose|duong huyet|duong mau)[^\d]{0,15}(\d+(?:\.\d+)?)"],
        "BloodPressure": [r"(?:huyet ap|bloodpressure|bp)[^\d]{0,15}(\d+(?:\.\d+)?)"],
        "BMI": [r"(?:bmi)[^\d]{0,10}(\d+(?:\.\d+)?)"],
        "Pregnancies": [
            r"(?:mang\s*thai|thai\s*ky|thai|pregnancies)[^\d]{0,10}(\d+)(?:\s*lan)?",
            r"(\d+)\s*(?:lan\s*)?(?:mang\s*thai|thai|sinh\s*con)",
        ],
        "Insulin": [r"(?:insulin)[^\d]{0,10}(\d+(?:\.\d+)?)"],
        "SkinThickness": [r"(?:nep gap da|skinthickness)[^\d]{0,10}(\d+(?:\.\d+)?)"],
        "DiabetesPedigreeFunction": [r"(?:pha he|di truyen|dpf)[^\d]{0,10}(\d+(?:\.\d+)?)"],
    }

    if any(w in normalized for w in ["chua mang thai", "chua tung mang thai", "toi la nam", "nam gioi"]):
        extracted["Pregnancies"] = 0

    for field, pat_list in patterns.items():
        if field in extracted:
            continue
        for pat in pat_list:
            m = re.search(pat, normalized, re.IGNORECASE)
            if m:
                extracted[field] = _normalize_value(field, float(m.group(1)))
                break

    return is_reset, extracted

def _fallback_themes(question: str) -> List[str]:
    q = question.casefold()
    themes = []
    if any(w in q for w in ["ăn", "thực đơn", "dinh dưỡng", "kiêng", "dị ứng", "bữa"]):
        themes.append("BUA_AN")
    if any(w in q for w in ["tập", "vận động", "thể dục", "đi bộ"]):
        themes.append("VAN_DONG")
    if any(w in q for w in ["khám", "bác sĩ", "xét nghiệm", "theo dõi"]):
        themes.append("THAM_KHAM")
    return themes or ["DANH_GIA_NGUY_CO"]


def _validate_patient_detailed(patient: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Trả về (danh_sach_thieu, danh_sach_loi_nguong)"""
    missing = []
    invalid_details = []
    for f in REQUIRED_FIELDS:
        val = patient.get(f)
        if val is None or val == "":
            missing.append(f)
        else:
            try:
                num = float(val)
                lo, hi = FIELD_RANGES[f]
                if not (lo <= num <= hi):
                    missing.append(f)
                    invalid_details.append(f"{f}={num} nằm ngoài ngưỡng hợp lệ ({lo}–{hi})")
            except (ValueError, TypeError):
                missing.append(f)
                invalid_details.append(f"{f} không phải là số hợp lệ")
    return missing, invalid_details


def intake_node(
    state: AgentState,
    llm_enabled: bool = True,
    model_name: str = settings.GEMINI_MODEL,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    question = state.get("question", "")
    patient = dict(state.get("patient") or {})

    # 1. Chạy Regex trước để bắt nhanh các số rõ ràng
    is_reset, extracted = _extract_by_regex(question)
    if is_reset:
        patient = {}
    patient.update(extracted)

    # Kiểm tra sơ bộ trước khi gọi Gemini để truyền trạng thái hiện tại cho LLM
    missing, invalid_details = _validate_patient_detailed(patient)

    # Khởi tạo giá trị mặc định cho các biến cục bộ (tránh UnboundLocalError nếu LLM lỗi hoặc tắt)
    themes: List[str] = _fallback_themes(question)
    llm_reply: str = ""
    summary: str = state.get("conversation_summary", "")
    used_llm: bool = False
    provider: str = "regex_only"

    # 2. Gọi Gemini: phân loại chủ đề + bóc tách các chỉ số diễn đạt tự nhiên + sinh câu trả lời
    if llm_enabled and not is_reset and question.strip():
        try:
            temp_state = {**state, "patient": patient}
            parsed = call_intake_llm(
                question=question,
                required_fields=REQUIRED_FIELDS,
                optional_fields=OPTIONAL_FIELDS,
                invalid_details=invalid_details,
                missing_fields=missing,
                state=temp_state,
                model_name=model_name,
            )
            used_llm = True
            provider = f"gemini:{model_name}"

            if parsed.chu_de:
                themes = parsed.chu_de
            llm_reply = (parsed.ans_cho_user or "").replace("\\n", "\n").strip()
            summary = (parsed.tom_tat or summary).strip()

            # Hợp nhất chỉ số mới từ Gemini
            llm_indicators = parsed.chi_so_moi.model_dump(exclude_none=True)
            for field, val in llm_indicators.items():
                if field in FIELD_RANGES and field not in extracted:
                    norm = _normalize_value(field, float(val))
                    if norm is not None:
                        extracted[field] = norm
                        patient[field] = norm

            # QUAN TRỌNG: Chạy lại validate SAU KHI đã hợp nhất chỉ số từ Gemini
            missing, invalid_details = _validate_patient_detailed(patient)
        except Exception:
            logger.exception("Intake Gemini LLM failed; falling back to regex classification.")

    # 3. Chốt chặn an toàn: Nếu Python phát hiện vượt ngưỡng (vd: huyết áp 160) 
    # mà câu trả lời của LLM lỡ khen "đã đủ", ghi đè bằng thông báo lỗi ngưỡng chính xác
    if invalid_details and ("đủ" in llm_reply.casefold() or not llm_reply):
        llm_reply = (
            f"Chỉ số bạn nhập chưa hợp lệ ({'; '.join(invalid_details)}). "
            "Vui lòng kiểm tra và nhập lại đúng giá trị trong khung bên dưới."
        )

    needs_risk = "DANH_GIA_NGUY_CO" in themes

    # Chỉ chặn lại yêu cầu nhập đủ 5 chỉ số nếu người dùng đang hỏi ĐÁNH GIÁ NGUY CƠ
    while needs_risk and missing:
        missing_vi = [FIELD_LABELS_VI[k] for k in missing]
        if is_reset:
            msg = f"Đã xóa hồ sơ cũ. Vui lòng nhập mới: {', '.join(missing_vi)}."
        elif llm_reply:
            msg = llm_reply
            llm_reply = ""
        else:
            msg = f"Vui lòng bổ sung các chỉ số lâm sàng còn thiếu hoặc chưa hợp lệ: {', '.join(missing_vi)}."

        resume_payload = interrupt({
            "type": "need_input",
            "message": msg,
            "missing_fields": missing,
            "field_labels": {k: FIELD_LABELS_VI[k] for k in missing},
            "current_patient": patient,
        })
        if isinstance(resume_payload, str) or (isinstance(resume_payload, dict) and "raw_text" in resume_payload):
            raw_text = resume_payload if isinstance(resume_payload, str) else str(resume_payload["raw_text"])
            _, text_extracted = _extract_by_regex(raw_text)
            patient.update(text_extracted)
            extracted.update(text_extracted)
        elif isinstance(resume_payload, dict):
            for k, v in resume_payload.items():
                if v is not None and v != "":
                    try:
                        norm = _normalize_value(k, float(v))
                        patient[k] = norm
                        extracted[k] = norm
                    except (ValueError, TypeError):
                        pass
        missing, invalid_details = _validate_patient_detailed(patient)

    complete = not missing
    awaiting = (needs_risk and not complete) or ("KHONG_DU_THONG_TIN" in themes)

    return {
        "patient": patient,
        "theme": themes,
        "extracted_fields": extracted,
        "missing_fields": missing,
        "invalid_details": invalid_details,
        "patient_complete": complete,
        "awaiting_input": awaiting,
        "conversation_summary": summary,
        "final_answer": llm_reply if awaiting else "",
        # Reset các biến trạng thái của lượt hỏi cũ
        "risk": {} if needs_risk else state.get("risk", {}),
        "retrieval_rounds": 0,
        "needs_more_evidence": False,
        "advice_draft": "",
        "critique": None,
        "revision_rounds": 0,
        "llm_provider": provider,
        "llm_providers": [provider] if used_llm else [],
        "llm_calls": 1 if used_llm else 0,
        "trace": ["intake"],
        "steps": [
            {
                "agent": "Intake",
                "status": "need_input" if awaiting else "ok",
                "time_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        ],
    }