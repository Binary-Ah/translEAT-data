"""RatingLens 재분석 공용 함수: 고정효과 회귀(가게·연도·작성자) + 군집 표준오차."""
import numpy as np, pandas as pd

def _demean(v, g, n):
    return v - (np.bincount(g, weights=v, minlength=len(n)) / n)[g]

def fe_ols(d, y, xcols, fe, cluster, tol=1e-9, max_iter=500):
    """y ~ xcols + 고정효과(fe 목록). 고정효과는 교대 평균 제거(alternating projections)로 흡수하고,
    표준오차는 cluster 열 기준 군집 강건(sandwich) 추정. 반환: 계수 DataFrame(b, se, ci_lo, ci_hi)."""
    Y = d[y].to_numpy(float).copy(); X = d[xcols].to_numpy(float).copy()
    codes = [pd.factorize(d[f])[0] for f in fe]
    counts = [np.bincount(c).astype(float) for c in codes]
    Z = np.column_stack([Y, X])
    for it in range(max_iter):
        prev = Z.copy()
        for c, n in zip(codes, counts):
            for j in range(Z.shape[1]):
                Z[:, j] = _demean(Z[:, j], c, n)
        if len(fe) < 2 or np.abs(Z - prev).max() < tol:
            break
    Y, X = Z[:, 0], Z[:, 1:]
    XtX_inv = np.linalg.inv(X.T @ X); b = XtX_inv @ X.T @ Y; e = Y - X @ b
    cl = pd.factorize(d[cluster])[0]; G = cl.max() + 1
    S = np.column_stack([np.bincount(cl, weights=X[:, j] * e, minlength=G) for j in range(X.shape[1])])
    V = XtX_inv @ (S.T @ S) @ XtX_inv * (G / (G - 1)); se = np.sqrt(np.diag(V))
    return pd.DataFrame({"b": b, "se": se, "ci_lo": b - 1.96 * se, "ci_hi": b + 1.96 * se}, index=xcols).round(4)

def jsd(a, b):
    """Jensen-Shannon divergence (bits). a, b: 빈도 벡터."""
    a = a / a.sum(); b = b / b.sum(); m = (a + b) / 2
    kl = lambda p, q: np.sum(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1) / q), 0))
    return float((kl(a, m) + kl(b, m)) / 2)

CUISINE_PATTERNS = {  # 구글맵 자기신고 primary_category 문자열 기준
    "Korean": r"korean",
    "Japanese": r"japanese|sushi|ramen|izakaya|udon|tempura|yakitori|teppanyaki",
    "Chinese": r"chinese|dim sum|cantonese|sichuan|szechuan|taiwanese|hot pot|dumpling",
    "SE Asian": r"thai|vietnamese|pho|filipino|indonesian|malaysian",
    "Mexican/Latin": r"mexican|taco|burrito|latin|salvadoran|peruvian|brazilian",
    "American": r"american|hamburger|burger|steak|diner|barbecue|bbq|chicken wings|hot dog|sandwich|fast food",
    "Italian/Pizza": r"italian|pizza",
    "Cafe/Bakery/Dessert": r"cafe|coffee|bakery|dessert|ice cream|donut|tea|juice|pastry|cake|yogurt",
}
def cuisine_group(cat: pd.Series) -> pd.Series:
    s = cat.fillna("").str.lower(); out = pd.Series("Other", index=cat.index)
    for name, pat in reversed(list(CUISINE_PATTERNS.items())):
        out[s.str.contains(pat, regex=True)] = name
    return out
