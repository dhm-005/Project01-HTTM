import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


ACTIONS = {
    0: "INTAKE",            # Hỏi bổ sung thông tin còn thiếu
    1: "RISK",              # Chạy mô hình ML dự đoán nguy cơ
    2: "KNOWLEDGE_NARROW",  # Truy xuất Neo4j hẹp (top_k=3, lọc chặt quan hệ)
    3: "KNOWLEDGE_BROAD",   # Truy xuất Neo4j mở rộng (top_k=8, nới lỏng quan hệ)
    4: "ADVISOR",           # Sinh câu trả lời tư vấn từ bằng chứng
    5: "FINALIZE",          # Kết thúc phiên và trả kết quả
}


@dataclass
class SimState:
    needs_risk: int          # 1: Có yêu cầu đánh giá nguy cơ | 0: Chỉ hỏi ăn uống/vận động
    patient_complete: int    # 1: Đủ 5 trường bắt buộc | 0: Thiếu chỉ số
    has_risk: int            # 1: Đã có kết quả từ Risk Agent | 0: Chưa
    evidence_level: int      # 0: Chưa có | 1: Đủ cơ bản | 2: Đầy đủ chuyên sâu
    retrieval_rounds: int    # Số vòng đã gọi Knowledge (0, 1, 2)
    critic_passed: int       # 1: Critic đã duyệt đạt | 0: Chưa duyệt

    def to_tuple(self) -> Tuple[int, ...]:
        return (
            self.needs_risk,
            self.patient_complete,
            self.has_risk,
            self.evidence_level,
            self.retrieval_rounds,
            self.critic_passed,
        )


class DiabetesClinicalSimEnv:
    """Môi trường mô phỏng điều phối Multi-Agent sàng lọc đái tháo đường."""

    def __init__(self, max_steps: int = 8):
        self.max_steps = max_steps
        self.state: SimState
        self.hard_query: bool = False  # True nếu câu hỏi phức tạp (dị ứng + lọc nguồn cụ thể)
        self.steps_taken: int = 0

    def reset(self) -> Tuple[int, ...]:
        self.steps_taken = 0
        # Sinh ngẫu nhiên kịch bản bệnh nhân đầu phiên
        scenario = random.choice(["full_risk", "missing_risk", "diet_simple", "diet_hard"])

        if scenario == "full_risk":
            self.state = SimState(1, 1, 0, 0, 0, 0)
            self.hard_query = False
        elif scenario == "missing_risk":
            self.state = SimState(1, 0, 0, 0, 0, 0)
            self.hard_query = False
        elif scenario == "diet_simple":
            self.state = SimState(0, 0, 0, 0, 0, 0)
            self.hard_query = False
        else:  # diet_hard: thực đơn nhiều ngày kèm dị ứng + yêu cầu nguồn Bộ Y tế/Bạch Mai
            self.state = SimState(0, 0, 0, 0, 0, 0)
            self.hard_query = True

        return self.state.to_tuple()

    def step(self, action: int) -> Tuple[Tuple[int, ...], float, bool, Dict]:
        self.steps_taken += 1
        reward = -0.5  # Phạt nhẹ mỗi bước để ép agent đi đường ngắn nhất
        done = False
        info = {"action": ACTIONS[action], "note": ""}

        s = self.state

        if action == 0:  # INTAKE
            if s.needs_risk == 1 and s.patient_complete == 0:
                s.patient_complete = 1
                reward += 2.0
                info["note"] = "Thu thập đủ 5 chỉ số bắt buộc."
            else:
                reward -= 3.0
                info["note"] = "Gọi Intake thừa khi không thiếu dữ liệu."

        elif action == 1:  # RISK
            if s.needs_risk == 0:
                reward -= 4.0
                info["note"] = "Sai quy trình: Hỏi ăn uống nhưng gọi Risk."
            elif s.patient_complete == 0:
                reward -= 6.0
                info["note"] = "Vi phạm an toàn: Chạy Risk khi thiếu chỉ số."
            elif s.has_risk == 1:
                reward -= 3.0
                info["note"] = "Chạy lặp lại Risk không cần thiết."
            else:
                s.has_risk = 1
                reward += 2.5
                info["note"] = "Dự đoán nguy cơ thành công."

        elif action == 2:  # KNOWLEDGE_NARROW
            if s.retrieval_rounds >= 2:
                reward -= 4.0
                info["note"] = "Vượt quá giới hạn 2 vòng truy xuất."
            else:
                s.retrieval_rounds += 1
                # Câu hỏi khó (dị ứng + lọc nguồn) chỉ có 35% đạt mức 2 khi tìm hẹp
                if self.hard_query:
                    s.evidence_level = 2 if random.random() < 0.35 else 1
                else:
                    s.evidence_level = 2 if random.random() < 0.85 else 1
                reward += 1.5
                info["note"] = f"Truy xuất hẹp -> evidence_level={s.evidence_level}."

        elif action == 3:  # KNOWLEDGE_BROAD
            if s.retrieval_rounds >= 2:
                reward -= 4.0
                info["note"] = "Vượt quá giới hạn 2 vòng truy xuất."
            else:
                s.retrieval_rounds += 1
                # Tìm mở rộng tốn thêm chi phí bước (-0.3) nhưng tỷ lệ đủ bằng chứng đạt 95%
                reward -= 0.3
                s.evidence_level = 2 if random.random() < 0.95 else 1
                reward += 1.5
                info["note"] = f"Truy xuất mở rộng -> evidence_level={s.evidence_level}."

        elif action == 4:  # ADVISOR + CRITIC
            if s.needs_risk == 1 and s.has_risk == 0:
                reward -= 6.0
                info["note"] = "Vi phạm: Tư vấn nguy cơ nhưng chưa có kết quả Risk."
            elif s.evidence_level == 0:
                reward -= 6.0
                info["note"] = "Vi phạm: Sinh tư vấn khi chưa có bằng chứng Neo4j."
            elif s.evidence_level == 1:
                # Bằng chứng mỏng -> Critic có 75% khả năng từ chối yêu cầu bổ sung
                if random.random() < 0.75:
                    s.critic_passed = 0
                    reward -= 2.5
                    info["note"] = "Critic từ chối: Bằng chứng còn mỏng, cần truy xuất thêm."
                else:
                    s.critic_passed = 1
                    reward += 3.0
                    info["note"] = "Critic duyệt đạt."
            else:
                s.critic_passed = 1
                reward += 4.0
                info["note"] = "Critic duyệt đạt ngay với bằng chứng đầy đủ."

        elif action == 5:  # FINALIZE
            if s.critic_passed == 1:
                reward += 10.0
                done = True
                info["note"] = "Hoàn tất phiên tư vấn chuẩn xác!"
            else:
                reward -= 8.0
                done = True
                info["note"] = "Thất bại: Kết thúc phiên khi chưa được Critic duyệt."

        if self.steps_taken >= self.max_steps and not done:
            reward -= 5.0
            done = True
            info["note"] = "Hết số bước tối đa (Timeout)."

        return s.to_tuple(), reward, done, info