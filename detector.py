"""이상탐지 v1 — 이동평균 ± k·표준편차 임계.

알려진 한계: 윈도 진입 초기 구간이 부정확하고, 부하 주기 성분을 노이즈로
취급해 상승 구간에서 오탐이 발생한다. v2에서 z-score/EWMA 와 비교 예정.
"""


def moving_average_detect(
    points: list[dict], window: int = 12, k: float = 3.0
) -> list[bool]:
    """직전 window 개 값의 평균±k·표준편차를 벗어나면 이상으로 판정."""
    values = [p["value"] for p in points]
    flags: list[bool] = []
    for i in range(len(values)):
        lo = max(0, i - window)
        ref = values[lo:i] or values[:1]
        mean = sum(ref) / len(ref)
        var = sum((v - mean) ** 2 for v in ref) / len(ref)
        std = var**0.5
        flags.append(std > 0 and abs(values[i] - mean) > k * std)
    return flags
