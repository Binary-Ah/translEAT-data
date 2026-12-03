"""WP1. 지금 방식(키워드 사전, TF-IDF + Ridge)의 정확도.

  python analysis_v3_llm/src/01_baseline.py

1단계(라벨 불필요): 평가셋 300건에 대한 기준선 판정을 results/01_baseline_preds.csv에 저장한다.
2단계(labels.csv 필요): 사람 라벨과 비교해 results/01_baseline.json을 만든다. 라벨이 없으면 1단계만 한다.

사전과 모델 설정은 analysis_v2/02_text_analysis.ipynb의 셀 3, 9에서 글자 그대로 옮겼다.
옮긴 것이 맞는지는 v2가 저장한 수치(results_02_text_analysis.json)를 다시 계산해 확인한다.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

import metrics as M
from paths import ASPECTS, DATA, LABELS, RESULTS, SHEET, V2

warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")

# analysis_v2/02_text_analysis.ipynb 셀 9 (평가 항목 5개만)
EN = {"taste": r"\b(?:tast\w*|delicious|flavou?r\w*|yum\w*|bland|salty|sweet|spicy|greasy|savory|fresh)\b",
      "service": r"\b(?:service|staff|server\w*|waiter\w*|waitress\w*|friendly|rude|attentive|kind|employee\w*|owner\w*|manager\w*)\b",
      "price": r"\b(?:price\w*|pricey|expensive|cheap\w*|affordable|value|worth|overpriced|cost\w*)\b|\$",
      "wait": r"\b(?:wait\w*|line|queue|crowded|busy|reservation\w*)\b",
      "atmosphere": r"\b(?:atmosphere|ambiance|ambience|vibe\w*|interior|decor|cozy|view\w*|music|mood)\b"}
KO = {"taste": r"맛|짜[요다서고]|짠|싱겁|달달|달콤|달아|매콤|매운|매워|느끼|고소|신선",
      "service": r"서비스|친절|직원|종업원|서버|사장|주인|응대|알바",
      "price": r"가격|가성비|비싸|비쌈|비싼|저렴|싸고|싼|싸요|값",
      "wait": r"웨이팅|대기|기다[리려렸]|줄\s?서|줄이|예약|붐비|사람이?\s?많",
      "atmosphere": r"분위기|인테리어|뷰|경치|아늑|전망|음악"}


def kw_en(text: pd.Series) -> np.ndarray:
    return np.column_stack([text.str.contains(EN[a], case=False, regex=True).values for a in ASPECTS]).astype(int)


def kw_ko(text: pd.Series) -> np.ndarray:
    return np.column_stack([text.str.contains(KO[a], regex=True).values for a in ASPECTS]).astype(int)


def fit_ridge():
    """셀 3과 같은 설정. 학습: 한국어 리뷰가 없는 가게의 영어 리뷰 40만 건."""
    en = pd.read_parquet(DATA / "text_en_sample.parquet")
    train, test = en[~en.in_ko_place], en[en.in_ko_place]
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=5, max_features=300_000,
                          sublinear_tf=True, dtype=np.float32)
    Xtr = vec.fit_transform(train.text_en)
    model = Ridge(alpha=1.0, solver="sag", max_iter=30, random_state=0).fit(Xtr, train.rating.astype(float))
    predict = lambda s: np.clip(model.predict(vec.transform(s)), 1, 5)  # noqa: E731
    return predict, len(train), test


def reproduction_check(predict, en_test) -> dict:
    """v2 노트북이 저장한 수치를 다시 계산해 나란히 둔다. 옮기다 틀린 곳이 있으면 여기서 드러난다."""
    v2 = json.load(open(V2 / "results_02_text_analysis.json"))
    ko = pd.read_parquet(DATA / "text_ko.parquet")
    ko = ko[ko.text_tr.fillna("").str.len() > 0]
    out = {}
    for name, text, rating in [("영어 (처음 보는 가게)", en_test.text_en, en_test.rating),
                               ("한국어 번역문", ko.text_tr, ko.rating)]:
        p = predict(text)
        out[f"ridge/{name}"] = {
            "MAE": {"v3": round(float(np.abs(p - rating).mean()), 3), "v2": v2["model_eval"][name]["MAE"]},
            "상관계수": {"v3": round(float(np.corrcoef(p, rating)[0, 1]), 3), "v2": v2["model_eval"][name]["상관계수"]}}
    mt, mo = kw_en(ko.text_tr).mean(0), kw_ko(ko.text_ko).mean(0)
    for j, a in enumerate(ASPECTS):
        out[f"keyword/{a}"] = {
            "한국어(번역문)": {"v3": round(float(mt[j]), 3), "v2": v2["aspects"][a]["한국어(번역문)"]},
            "한국어(원문 사전)": {"v3": round(float(mo[j]), 3), "v2": v2["aspects"][a]["한국어(원문 사전)"]}}
    pairs = [(m["v3"], m["v2"]) for d in out.values() for m in d.values()]
    out["max_abs_diff"] = round(max(abs(a - b) for a, b in pairs), 4)
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    sheet = pd.read_csv(SHEET, dtype={"item_id": str})
    predict, n_train, en_test = fit_ridge()

    preds = pd.DataFrame({"item_id": sheet.item_id})
    Yko, Yen = kw_ko(sheet.text_ko), kw_en(sheet.text_tr)
    for j, a in enumerate(ASPECTS):
        preds[f"kw_ko_{a}"], preds[f"kw_en_{a}"] = Yko[:, j], Yen[:, j]
    preds["ridge_star"] = predict(sheet.text_tr).round(4)
    preds.to_csv(RESULTS / "01_baseline_preds.csv", index=False)

    rep = reproduction_check(predict, en_test)
    res = {"n_eval": len(sheet), "ridge_n_train": n_train,
           "config": {"keyword": "analysis_v2/02_text_analysis.ipynb 셀 9의 KO, EN (5개 항목)",
                      "ridge": "셀 3: TF-IDF(1-2gram, min_df 5, max_features 300k, sublinear_tf) + Ridge(alpha 1, sag, 30 iter, random_state 0)",
                      "bootstrap": {"n_boot": M.N_BOOT, "seed": M.SEED, "ci": "percentile 95%"}},
           "reproduction_of_v2": rep}
    print("v2 수치 재현 — 최대 차이:", rep["max_abs_diff"])

    if not LABELS.exists():
        json.dump(res, open(RESULTS / "01_baseline_repro.json", "w"), ensure_ascii=False, indent=1)
        print(f"{LABELS.name} 가 없다. 판정만 저장했다 (results/01_baseline_preds.csv). 라벨 동결 후 다시 실행한다.")
        sys.exit(0)

    lab = pd.read_csv(LABELS, dtype={"item_id": str}).set_index("item_id").loc[sheet.item_id]
    Yt = lab[ASPECTS].to_numpy()
    res["keyword_ko_on_original"] = M.aspect_report(Yt, Yko)
    res["keyword_en_on_translation"] = M.aspect_report(Yt, Yen)
    res["keyword_ko_vs_en_invariance"] = {
        "review_flip_rate": M.bootstrap_ci(M.flip_rate, Yko, Yen),
        "cell_flip_rate": M.bootstrap_ci(M.cell_flip_rate, Yko, Yen)}
    res["ridge_star_on_translation"] = M.star_report(lab.text_star.to_numpy(), preds.ridge_star.to_numpy(),
                                                     ordinal_pred=False)
    ok = lab.translation_ok.to_numpy() == 1
    res["n_translation_ok"] = int(ok.sum())
    res["keyword_en_on_translation__translation_ok_only"] = M.aspect_report(Yt[ok], Yen[ok])
    res["human_label_rates"] = {a: round(float(Yt[:, j].mean()), 4) for j, a in enumerate(ASPECTS)}
    json.dump(res, open(RESULTS / "01_baseline.json", "w"), ensure_ascii=False, indent=1)
    for k in ["keyword_ko_on_original", "keyword_en_on_translation"]:
        m = res[k]["macro_f1"]
        print(f"{k}: macro-F1 {m['value']:.3f} [{m['lo']:.3f}, {m['hi']:.3f}]")
    s = res["ridge_star_on_translation"]
    print(f"ridge: MAE {s['mae']['value']:.3f} [{s['mae']['lo']:.3f}, {s['mae']['hi']:.3f}], "
          f"spearman {s['spearman']['value']:.3f}")


if __name__ == "__main__":
    main()
