"""이상탐지기 모음.

v1 (moving_average_detect): 이동평균 ± k·표준편차 임계.
  한계 — 윈도 진입 초기 구간 부정확, 부하 주기 성분을 노이즈로 취급해
  상승 구간에서 오탐.
v2 (ewma_detect): EWMA 잔차 기반. 최근 값에 지수 가중을 줘 부하 주기
  추종이 빨라 v1 의 상승 구간 오탐을 줄이는 것이 목표.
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


def ewma_detect(
    points: list[dict], alpha: float = 0.3, k: float = 3.0, warmup: int = 12
) -> list[bool]:
    """EWMA 평균·분산 대비 잔차가 k·표준편차를 넘으면 이상으로 판정.

    이상으로 판정된 값은 통계 갱신에서 제외한다 — 스파이크가 평균/분산을
    끌어올려 후속 이상을 놓치는 오염(masking)을 막기 위함. 대신 조용한
    구간에서 분산이 0 으로 수렴하면 잡음까지 전부 이상 판정되고 통계 갱신이
    멈추는 자기잠금이 생기므로, 워밍업 구간 표준편차를 하한(floor)으로 둔다.
    """
    values = [p["value"] for p in points]
    flags: list[bool] = []
    mean = values[0]
    var = 0.0

    # 하한은 워밍업 구간 1차 차분의 MAD 로 추정. 원시값 표준편차는 부하 추세가
    # 섞여 과대(→미탐)하고, 차분 표준편차는 워밍업에 스파이크가 끼면 오염되므로
    # 이상치에 강건한 MAD 를 쓴다. 1.4826 은 정규분포 std 환산 계수.
    ref = values[: max(warmup, 3)]
    diffs = sorted(b - a for a, b in zip(ref, ref[1:]))
    d_med = diffs[len(diffs) // 2]
    abs_dev = sorted(abs(d - d_med) for d in diffs)
    mad = abs_dev[len(abs_dev) // 2]
    floor = 1.4826 * mad / 2**0.5

    for i, v in enumerate(values):
        resid = v - mean
        std = max(var**0.5, floor)
        is_anomaly = i >= warmup and abs(resid) > k * std
        flags.append(is_anomaly)
        if not is_anomaly:
            mean = alpha * v + (1 - alpha) * mean
            var = alpha * resid**2 + (1 - alpha) * var
    return flags
