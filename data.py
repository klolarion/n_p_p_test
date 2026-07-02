"""가상 설비 진동 센서 시계열 생성기.

실제 수집기 대신 재현 가능한(seed 고정) 합성 데이터를 쓴다:
기저 사인파(부하 주기) + 가우시안 노이즈 + 간헐 스파이크(주입 이상).
주입 여부를 라벨로 남겨 탐지기의 적중률을 계산할 수 있게 한다.
"""

import math
import random


def generate_series(n: int = 288, seed: int = 42) -> list[dict]:
    """5분 간격 하루치(288포인트) 진동값(mm/s). 이상 스파이크 약 3% 주입."""
    rng = random.Random(seed)
    points = []
    for i in range(n):
        base = 2.0 + 0.8 * math.sin(2 * math.pi * i / 96)  # 8시간 주기 부하 패턴
        noise = rng.gauss(0, 0.15)
        value = base + noise
        injected = rng.random() < 0.03
        if injected:
            value += rng.uniform(1.2, 2.5)
        points.append({"t": i, "value": round(value, 3), "injected": injected})
    return points
