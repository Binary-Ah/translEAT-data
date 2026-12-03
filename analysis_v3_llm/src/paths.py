"""경로와 열 이름을 한 곳에 둔다."""
from pathlib import Path

V3 = Path(__file__).resolve().parents[1]
REPO = V3.parent
V2 = REPO / "analysis_v2"
DATA = V2 / "data"                      # 비공개 (리뷰 원문)
EVAL = V3 / "eval_set"
SHEET = EVAL / "labeling_sheet.csv"     # 비공개
LABELS = EVAL / "labels.csv"            # 공개 (item_id와 라벨만)
PRIVATE = V3 / "private"                # 비공개 (원문이 들어간 중간 산출물)
RESULTS = V3 / "results"
FIGURES = V3 / "figures"

ASPECTS = ["taste", "service", "price", "wait", "atmosphere"]
# labeling_sheet.csv의 열 이름 -> labels.csv의 열 이름
SHEET_COLS = {"text_star(1-5)": "text_star", **{f"{a}(0/1)": a for a in ASPECTS},
              "translation_ok(0/1)": "translation_ok"}
