"""공용 지표. 모든 WP가 같은 정의로 계산하도록 한 곳에 둔다.

- 항목 판정(taste/service/price/wait/atmosphere): 정밀도·재현율·F1, macro-F1
- text_star: MAE, 스피어만 상관, 이차 가중 κ
- 언어 불변성: 같은 리뷰의 두 조건 판정 불일치율, text_star 차이
- 모든 지표에 부트스트랩 95% 구간 (행 단위 재표집, 1,000회, seed=42)
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

ASPECTS = ["taste", "service", "price", "wait", "atmosphere"]
SEED = 42
N_BOOT = 1000


def prf(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """이진 정밀도·재현율·F1. 분모가 0이면 0.0 (sklearn zero_division=0과 같다)."""
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def macro_f1(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    """Y: (n, 항목 수) 0/1 행렬. 항목별 F1의 단순 평균."""
    Y_true, Y_pred = np.asarray(Y_true), np.asarray(Y_pred)
    return float(np.mean([prf(Y_true[:, j], Y_pred[:, j])[2] for j in range(Y_true.shape[1])]))


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(spearmanr(a, b).statistic)


def weighted_kappa(a, b) -> float:
    """1~5 순서형에 대한 이차 가중 κ."""
    return float(cohen_kappa_score(np.asarray(a, int), np.asarray(b, int),
                                   labels=[1, 2, 3, 4, 5], weights="quadratic"))


def flip_rate(Y_a: np.ndarray, Y_b: np.ndarray) -> float:
    """같은 리뷰의 두 조건에서 항목 판정이 하나라도 다른 리뷰의 비율."""
    return float(np.mean(np.any(np.asarray(Y_a) != np.asarray(Y_b), axis=1)))


def cell_flip_rate(Y_a: np.ndarray, Y_b: np.ndarray) -> float:
    """(리뷰, 항목) 칸 단위로 판정이 다른 비율."""
    return float(np.mean(np.asarray(Y_a) != np.asarray(Y_b)))


def bootstrap_ci(fn, *arrays, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """행 단위 재표집 백분위 구간. fn(*재표집된 배열) -> float.

    반환: {"value": 전체 표본 값, "lo": 2.5%, "hi": 97.5%, "n": 행 수, "n_boot": 유효 반복 수}
    NaN이 나온 반복(예: 재표집에서 값이 전부 같아 상관이 정의되지 않음)은 제외하고 그 수를 기록한다.
    """
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    assert all(len(a) == n for a in arrays), "배열 길이가 다르다"
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = fn(*[a[idx] for a in arrays])
        if not np.isnan(v):
            vals.append(v)
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan))
    return {"value": float(fn(*arrays)), "lo": float(lo), "hi": float(hi),
            "n": int(n), "n_boot": len(vals)}


def bootstrap_diff(fn, arrays_a: list, arrays_b: list, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """같은 행에 대한 두 시스템의 지표 차이 (a − b)의 쌍체 부트스트랩 구간.

    게이트 판정(예: macro-F1 차이 0.03)에 쓴다. 두 시스템을 같은 재표집 인덱스로 평가한다.
    """
    arrays_a = [np.asarray(a) for a in arrays_a]
    arrays_b = [np.asarray(a) for a in arrays_b]
    n = len(arrays_a[0])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = fn(*[a[idx] for a in arrays_a]) - fn(*[a[idx] for a in arrays_b])
        if not np.isnan(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"value": float(fn(*arrays_a) - fn(*arrays_b)), "lo": float(lo), "hi": float(hi),
            "n": int(n), "n_boot": len(vals)}


def aspect_report(Y_true: np.ndarray, Y_pred: np.ndarray, aspects: list[str] = ASPECTS) -> dict:
    """항목별 P/R/F1과 macro-F1, 모두 95% 구간 포함."""
    Y_true, Y_pred = np.asarray(Y_true), np.asarray(Y_pred)
    out = {"per_aspect": {}}
    for j, name in enumerate(aspects):
        yt, yp = Y_true[:, j], Y_pred[:, j]
        out["per_aspect"][name] = {
            "precision": bootstrap_ci(lambda a, b: prf(a, b)[0], yt, yp),
            "recall": bootstrap_ci(lambda a, b: prf(a, b)[1], yt, yp),
            "f1": bootstrap_ci(lambda a, b: prf(a, b)[2], yt, yp),
            "support": int(yt.sum()),
        }
    out["macro_f1"] = bootstrap_ci(macro_f1, Y_true, Y_pred)
    return out


def star_report(star_true, star_pred, ordinal_pred: bool = True) -> dict:
    """text_star 지표. ordinal_pred=False면(예: Ridge의 실수 예측) 가중 κ를 생략한다."""
    out = {"mae": bootstrap_ci(mae, star_true, star_pred),
           "spearman": bootstrap_ci(spearman, star_true, star_pred)}
    if ordinal_pred:
        out["weighted_kappa"] = bootstrap_ci(weighted_kappa, star_true, star_pred)
    return out


def invariance_report(Y_a, Y_b, star_a, star_b) -> dict:
    """언어 불변성: 조건 a(한국어 원문)와 b(영어 번역문)의 판정 차이."""
    d = np.asarray(star_a, float) - np.asarray(star_b, float)
    return {
        "review_flip_rate": bootstrap_ci(flip_rate, Y_a, Y_b),
        "cell_flip_rate": bootstrap_ci(cell_flip_rate, Y_a, Y_b),
        "per_aspect_flip_rate": {
            name: bootstrap_ci(lambda a, b: float(np.mean(a != b)),
                               np.asarray(Y_a)[:, j], np.asarray(Y_b)[:, j])
            for j, name in enumerate(ASPECTS)},
        "star_diff_mean": bootstrap_ci(lambda x: float(np.mean(x)), d),
        "star_abs_diff_mean": bootstrap_ci(lambda x: float(np.mean(np.abs(x))), d),
        "star_diff_hist": {str(int(k)): int(v) for k, v in zip(*np.unique(d, return_counts=True))},
    }
