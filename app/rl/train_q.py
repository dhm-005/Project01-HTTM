import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from app.rl.sim_env import ACTIONS, DiabetesClinicalSimEnv, SimState


def train_q_learning(
    episodes: int = 8000,
    alpha: float = 0.15,
    gamma: float = 0.95,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
) -> Dict[Tuple[int, ...], List[float]]:
    env = DiabetesClinicalSimEnv()
    q_table: Dict[Tuple[int, ...], List[float]] = defaultdict(lambda: [0.0] * len(ACTIONS))

    for ep in range(episodes):
        state = env.reset()
        epsilon = max(eps_end, eps_start - (eps_start - eps_end) * (ep / (episodes * 0.8)))
        done = False

        while not done:
            if random.random() < epsilon:
                action = random.randint(0, len(ACTIONS) - 1)
            else:
                action = max(range(len(ACTIONS)), key=lambda a: q_table[state][a])

            next_state, reward, done, _ = env.step(action)

            best_next_q = 0.0 if done else max(q_table[next_state])
            td_target = reward + gamma * best_next_q
            q_table[state][action] += alpha * (td_target - q_table[state][action])

            state = next_state

    return dict(q_table)


def save_q_table(q_table: Dict[Tuple[int, ...], List[float]], path: str = "app/rl/q_table.json") -> None:
    serializable = {"_".join(map(str, k)): [round(v, 4) for v in vals] for k, vals in q_table.items()}
    Path(path).write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def demo_policy(q_table: Dict[Tuple[int, ...], List[float]]) -> None:
    env = DiabetesClinicalSimEnv()
    test_cases = [
        ("1. Hỏi nguy cơ (Đủ 5 chỉ số)", SimState(1, 1, 0, 0, 0, 0), False),
        ("2. Hỏi nguy cơ (Thiếu chỉ số)", SimState(1, 0, 0, 0, 0, 0), False),
        ("3. Hỏi thực đơn đơn giản", SimState(0, 0, 0, 0, 0, 0), False),
        ("4. Hỏi thực đơn phức tạp (Dị ứng + lọc nguồn)", SimState(0, 0, 0, 0, 0, 0), True),
    ]

    for title, init_state, is_hard in test_cases:
        env.state = SimState(*init_state.to_tuple())
        env.hard_query = is_hard
        env.steps_taken = 0
        s = env.state.to_tuple()
        trace = []
        total_r = 0.0
        done = False

        while not done:
            q_vals = q_table.get(s, [0.0] * len(ACTIONS))
            action = max(range(len(ACTIONS)), key=lambda a: q_vals[a])
            trace.append(ACTIONS[action])
            s, r, done, _ = env.step(action)
            total_r += r

        print(f"{title}:")
        print(f"   Chuỗi hành động: {' -> '.join(trace)} | Tổng điểm thưởng: {total_r:.2f}")


if __name__ == "__main__":
    print("Đang huấn luyện Q-Learning Supervisor trên môi trường mô phỏng...")
    trained_q = train_q_learning(episodes=8000)
    save_q_table(trained_q)
    print(f"Đã lưu bảng Q ({len(trained_q)} trạng thái) vào app/rl/q_table.json\n")
    demo_policy(trained_q)