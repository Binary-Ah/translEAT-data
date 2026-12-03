"""WP3-1. 학습 데이터 후보 풀을 만든다 (평가셋 제외, 검증 2,000건 분리).

  python analysis_v3_llm/src/03_make_train.py pool

교사 라벨을 다는 단계는 WP2에서 모델·조건이 정해진 뒤 이 파일에 추가한다.

제외 규칙 (WORK_ORDER 규칙 2):
- 평가셋 300건과 원문(text_ko)이 같은 한국어 리뷰는 전부 뺀다. 공백을 정규화한 뒤 비교한다.
- 평가셋의 번역문(text_tr)과 같은 영어 리뷰도 뺀다.
- 프롬프트를 다듬는 데 쓰는 50건(prompt_dev)과 예시 후보도 학습·검증에서 뺀다.
제외 건수는 results/03_pool_log.json에 남긴다.
"""
import argparse
import json

import pandas as pd

from paths import DATA, PRIVATE, RESULTS, SHEET

SEED = 42
N_EN = 30_000
N_VAL = 2_000
N_PROMPT_DEV = 50
MIN_LEN, MAX_LEN = 1, 2000  # 글자 수. 짧은 글("굿")도 제품 입력이므로 남긴다. 빈 글과 지나치게 긴 글만 뺀다


def norm(s: pd.Series) -> pd.Series:
    return s.fillna("").str.replace(r"\s+", " ", regex=True).str.strip()


def make_pool():
    PRIVATE.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    sheet = pd.read_csv(SHEET, dtype={"item_id": str})
    eval_ko, eval_tr = set(norm(sheet.text_ko)), set(norm(sheet.text_tr))
    log = {"seed": SEED, "n_eval": len(sheet)}

    ko = pd.read_parquet(DATA / "text_ko.parquet").reset_index(names="src_row")
    ko["text"] = norm(ko.text_ko)
    log["ko_total"] = len(ko)
    in_eval = ko.text.isin(eval_ko)
    log["ko_excluded_same_text_as_eval"] = int(in_eval.sum())
    log["eval_texts_found_in_ko"] = int(pd.Series(sorted(eval_ko)).isin(set(ko.text)).sum())
    ko = ko[~in_eval]
    bad_len = ~ko.text.str.len().between(MIN_LEN, MAX_LEN)
    log["ko_excluded_length"] = int(bad_len.sum())
    ko = ko[~bad_len]
    n_before = len(ko)
    ko = ko.drop_duplicates("text")
    log["ko_excluded_duplicate_text"] = n_before - len(ko)

    en = pd.read_parquet(DATA / "text_en_sample.parquet").reset_index(names="src_row")
    en["text"] = norm(en.text_en)
    log["en_total"] = len(en)
    en_in_eval = en.text.isin(eval_tr)
    log["en_excluded_same_text_as_eval_translation"] = int(en_in_eval.sum())
    en = en[~en_in_eval & en.text.str.len().between(MIN_LEN, MAX_LEN)].drop_duplicates("text")
    en = en.sample(N_EN, random_state=SEED)
    log["en_sampled"] = len(en)

    cols = ["src_row", "gmap_id", "rating", "text"]
    pool = pd.concat([ko[cols].assign(lang="ko"), en[cols].assign(lang="en")], ignore_index=True)
    pool = pool.sample(frac=1, random_state=SEED).reset_index(drop=True)
    pool.insert(0, "pool_id", [f"P{i:06d}" for i in range(len(pool))])

    # 프롬프트 개발용 50건: 한국어에서만, 별점별로 고르게 (지시문을 다듬을 때만 본다)
    ko_pool = pool[pool.lang == "ko"]
    dev = pd.concat([ko_pool[ko_pool.rating == r].sample(N_PROMPT_DEV // 5, random_state=SEED) for r in range(1, 6)])
    rest = pool.drop(dev.index)
    # 검증 2,000건: 언어 비율을 유지해 뽑는다
    val = pd.concat([rest[rest.lang == lang].sample(round(N_VAL * (rest.lang == lang).mean()), random_state=SEED)
                     for lang in ["ko", "en"]])
    train = rest.drop(val.index)

    assert not (set(norm(train.text)) | set(norm(val.text)) | set(dev.text)) & (eval_ko | eval_tr), "평가셋 누출"
    assert not set(train.pool_id) & set(val.pool_id) and not set(dev.pool_id) & (set(train.pool_id) | set(val.pool_id))
    for name, d in [("prompt_dev", dev), ("val", val), ("train", train)]:
        d.to_parquet(PRIVATE / f"pool_{name}.parquet", index=False)
        log[f"n_{name}"] = {"total": len(d), **d.lang.value_counts().to_dict()}
    log["leak_check"] = "train·val·prompt_dev와 평가셋(원문, 번역문) 사이에 같은 글 0건"
    json.dump(log, open(RESULTS / "03_pool_log.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(log, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pool"])
    ap.parse_args()
    make_pool()
