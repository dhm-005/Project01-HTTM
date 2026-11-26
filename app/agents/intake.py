import json
import logging
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import ollama
from langgraph.types import interrupt
from app.core.agent_state import AgentState

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = ["Pregnancies", "Glucose", "BloodPressure", "BMI", "Age"]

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


def _extract_and_reply_by_llm(
    text: str,
    current_patient: Dict[str, Any],
    missing_fields: List[str],
    model_name: str = "qwen3:4b",
) -> Tuple[Dict[str, Any], str]:
    """Tầng 2: Trích xuất chỉ số + sinh câu hỏi bổ sung tiếng Việt trong 1 lần gọi LLM."""
    schema = {
        "type": "object",
        "properties": {
            "Pregnancies": {"type": ["number", "null"]},
            "Glucose": {"type": ["number", "null"]},
            "BloodPressure": {"type": ["number", "null"]},
            "SkinThickness": {"type": ["number", "null"]},
            "Insulin": {"type": ["number", "null"]},
            "BMI": {"type": ["number", "null"]},
            "DiabetesPedigreeFunction": {"type": ["number", "null"]},
            "Age": {"type": ["number", "null"]},
            "reply": {"type": "string"},
        },
        "required": ["reply"],
        "additionalProperties": False,
    }
    missing_names_vi = ", ".join(
        FIELD_LABELS_VI[k].split(" (")[0] for k in missing_fields
    )
    existing_names_vi = ", ".join(
        f"{FIELD_LABELS_VI[k].split(' (')[0]}: {v}"
        for k, v in current_patient.items()
        if v is not None
    ) or "chưa có"

    prompt = (
        "1. Trích xuất các chỉ số y tế có trong câu người dùng"
        "(nếu là nam hoặc chưa sinh con thì Pregnancies=0, không tự bịa số).\n"
        "2. Viết trường 'reply' bằng 1 câu tiếng Việt tự nhiên (tối đa 40 từ), bắt đầu bằng: "
        f"'Để đánh giá nguy cơ, hệ thống cần thêm {missing_names_vi}' "
        "và xác nhận ngắn gọn các chỉ số đã ghi nhận.\n"
        f"Chỉ số đã ghi nhận: {existing_names_vi}\n"
        f"Chỉ số còn thiếu: {missing_names_vi}\n"
        f"Câu người dùng vừa nhập: {text}"
    )
    try:
        resp = ollama.chat(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Chỉ trả về JSON hợp lệ theo schema. "
                        "Trường 'reply' viết hoàn toàn bằng tiếng Việt tự nhiên, "
                        "tuyệt đối không dùng tiếng Anh, "
                        "không giải thích hay suy nghĩ nội bộ."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            think=False,
            format=schema,
            options={"num_predict": 200},
        )
        data = json.loads(resp["message"]["content"])
        extracted: Dict[str, Any] = {}
        for field in FIELD_RANGES:
            val = data.get(field)
            if val is not None:
                extracted[field] = _normalize_value(field, float(val))

        reply = (data.get("reply") or "").strip()
        if re.search(r"\b(?:okay|let's|the user|wait|i need to|so,)\b", reply.casefold()):
            reply = ""

        return extracted, reply
    except Exception:
        logger.warning("Intake LLM extraction failed; falling back to regex only.")
        return {}, ""

def _validate_patient(patient: Dict[str, Any]) -> List[str]:
    missing_or_invalid = []
    for f in REQUIRED_FIELDS:
        val = patient.get(f)
        if val is None or val == "":
            missing_or_invalid.append(f)
        else:
            try:
                num = float(val)
                lo, hi = FIELD_RANGES[f]
                if not (lo <= num <= hi):
                    missing_or_invalid.append(f)
            except (ValueError, TypeError):
                missing_or_invalid.append(f)
    return missing_or_invalid


def intake_node(state: AgentState, llm_enabled: bool = True, model_name: str = "qwen3:4b") -> Dict[str, Any]:
    t0 = time.perf_counter()
    question = state.get("question", "")
    patient = dict(state.get("patient") or {})

    # Bước 1: Chạy Regex trước
    is_reset, extracted = _extract_by_regex(question)
    llm_reply = ""

    # Kiểm tra xem sau Regex đã đủ 5 trường bắt buộc chưa
    temp_patient = {} if is_reset else dict(patient)
    temp_patient.update(extracted)
    still_missing = _validate_patient(temp_patient)

    # Bước 2: Nếu chưa đủ 5 trường -> gọi LLM 1 lần để vừa bóc tách ngữ cảnh tự nhiên vừa lấy câu hỏi bổ sung
    used_llm = False
    if llm_enabled and not is_reset and still_missing and question.strip():
        llm_extracted, llm_reply = _extract_and_reply_by_llm(
            question, current_patient=temp_patient, missing_fields=still_missing, model_name=model_name
        )
        used_llm = True
        for k, v in llm_extracted.items():
            if k not in extracted:
                extracted[k] = v

    if is_reset:
        patient = {}

    patient.update(extracted)
    missing = _validate_patient(patient)

    while missing:
        missing_vi = [FIELD_LABELS_VI[k] for k in missing]
        if is_reset:
            msg = f"Đã xóa hồ sơ cũ. Vui lòng nhập mới: {', '.join(missing_vi)}."
        elif llm_reply:
            msg = llm_reply
            llm_reply = ""  # Chỉ dùng câu LLM cho lần hỏi đầu tiên; nếu nhập thiếu tiếp thì dùng fallback rõ ràng
        else:
            msg = f"Vui lòng bổ sung các chỉ số lâm sàng còn thiếu hoặc chưa hợp lệ: {', '.join(missing_vi)}."

        resume_payload = interrupt({
            "type": "need_input",
            "message": msg,
            "missing_fields": missing,
            "field_labels": {k: FIELD_LABELS_VI[k] for k in missing},
            "current_patient": patient,
        })
        if isinstance(resume_payload, dict):
            for k, v in resume_payload.items():
                if v is not None and v != "":
                    try:
                        norm = _normalize_value(k, float(v))
                        patient[k] = norm
                        extracted[k] = norm
                    except (ValueError, TypeError):
                        pass
        missing = _validate_patient(patient)

    complete = not missing
    return {
        "patient": patient,
        "extracted_fields": extracted,
        "missing_fields": missing,
        "patient_complete": complete,
        "awaiting_input": not complete,
        "llm_calls": 1 if used_llm else 0,
        "trace": ["intake"],
        "steps": [
            {
                "agent": "Intake",
                "status": "ok" if complete else "need_input",
                "time_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        ],
    }