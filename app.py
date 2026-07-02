"""센서 이상탐지 실험 대시보드 (SSR).

연구노트 자동 생성 파이프라인 실험용 저장소 — 화면은 서버에서 그린 SVG 하나로
최소화한다 (클라이언트 JS 없음).

실행: uvicorn app:app --port 9001 --reload
"""

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from data import generate_series
from detector import ewma_detect, moving_average_detect

app = FastAPI(title="npp — 센서 이상탐지 실험")
templates = Jinja2Templates(directory="templates")

W, H, PAD = 900, 260, 30


def to_svg_coords(points: list[dict]) -> list[tuple[float, float]]:
    n = len(points)
    vmin = min(p["value"] for p in points)
    vmax = max(p["value"] for p in points)
    span = (vmax - vmin) or 1.0
    coords = []
    for p in points:
        x = PAD + (W - 2 * PAD) * p["t"] / (n - 1)
        y = H - PAD - (H - 2 * PAD) * (p["value"] - vmin) / span
        coords.append((round(x, 1), round(y, 1)))
    return coords


@app.get("/", response_class=HTMLResponse)
def dashboard(
    request: Request,
    method: str = "ma",
    window: int = 12,
    k: float = 3.0,
    alpha: float = 0.3,
):
    points = generate_series()
    if method == "ewma":
        flags = ewma_detect(points, alpha=alpha, k=k)
    else:
        flags = moving_average_detect(points, window=window, k=k)
    coords = to_svg_coords(points)

    anomalies = [
        {
            "x": coords[i][0],
            "y": coords[i][1],
            "t": p["t"],
            "value": p["value"],
            "injected": p["injected"],
        }
        for i, p in enumerate(points)
        if flags[i]
    ]
    injected_total = sum(1 for p in points if p["injected"])
    hits = sum(1 for a in anomalies if a["injected"])

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "polyline": " ".join(f"{x},{y}" for x, y in coords),
            "anomalies": anomalies,
            "method": method,
            "window": window,
            "k": k,
            "alpha": alpha,
            "detected": len(anomalies),
            "injected_total": injected_total,
            "hits": hits,
            "W": W,
            "H": H,
        },
    )
