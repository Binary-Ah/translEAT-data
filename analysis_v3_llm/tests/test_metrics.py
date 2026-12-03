import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import metrics as M  # noqa: E402


def _rand(n=300, k=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, (n, k)), rng.integers(0, 2, (n, k))


def test_prf_matches_sklearn():
    Yt, Yp = _rand()
    for j in range(Yt.shape[1]):
        p, r, f, _ = precision_recall_fscore_support(Yt[:, j], Yp[:, j], average="binary", zero_division=0)
        assert np.allclose(M.prf(Yt[:, j], Yp[:, j]), (p, r, f))


def test_macro_f1_matches_sklearn():
    Yt, Yp = _rand(seed=1)
    assert np.isclose(M.macro_f1(Yt, Yp), f1_score(Yt, Yp, average="macro", zero_division=0))


def test_prf_zero_division():
    assert M.prf(np.zeros(5), np.zeros(5)) == (0.0, 0.0, 0.0)


def test_perfect_and_bounds():
    Yt, _ = _rand(seed=2)
    r = M.bootstrap_ci(M.macro_f1, Yt, Yt)
    assert r["value"] == r["lo"] == r["hi"] == 1.0
    Yt, Yp = _rand(seed=3)
    r = M.bootstrap_ci(M.macro_f1, Yt, Yp)
    assert r["lo"] <= r["value"] <= r["hi"] and r["n"] == 300 and r["n_boot"] == 1000


def test_bootstrap_is_seeded():
    Yt, Yp = _rand(seed=4)
    assert M.bootstrap_ci(M.macro_f1, Yt, Yp) == M.bootstrap_ci(M.macro_f1, Yt, Yp)


def test_bootstrap_diff_paired():
    Yt, Yp = _rand(seed=5)
    d = M.bootstrap_diff(M.macro_f1, [Yt, Yt], [Yt, Yp])
    assert d["lo"] > 0.03  # 완벽한 시스템 대 무작위: 차이가 확실히 양수
    same = M.bootstrap_diff(M.macro_f1, [Yt, Yp], [Yt, Yp])
    assert same["value"] == same["lo"] == same["hi"] == 0.0


def test_star_metrics():
    a = np.array([1, 2, 3, 4, 5] * 20)
    assert M.mae(a, a) == 0 and M.weighted_kappa(a, a) == 1.0 and np.isclose(M.spearman(a, a), 1.0)
    assert M.mae(a, np.clip(a + 1, 1, 5)) == 0.8
    assert np.isnan(M.spearman(a, np.ones_like(a)))
    rep = M.star_report(a, a.astype(float) + 0.3, ordinal_pred=False)
    assert "weighted_kappa" not in rep and np.isclose(rep["mae"]["value"], 0.3)


def test_invariance():
    Yt, _ = _rand(seed=6)
    Yb = Yt.copy()
    Yb[:30, 0] ^= 1  # 30개 리뷰에서 한 항목만 뒤집는다
    s = np.full(300, 4)
    rep = M.invariance_report(Yt, Yb, s, s - 1)
    assert np.isclose(rep["review_flip_rate"]["value"], 0.1)
    assert np.isclose(rep["cell_flip_rate"]["value"], 30 / 1500)
    assert np.isclose(rep["per_aspect_flip_rate"]["taste"]["value"], 0.1)
    assert rep["star_diff_mean"]["value"] == 1.0 and rep["star_diff_hist"] == {"1": 300}
