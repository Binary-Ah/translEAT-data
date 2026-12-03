"""WP0. 사람 라벨을 검증하고 동결한다.

  python analysis_v3_llm/src/00_freeze_labels.py            # 검증만 (정답 파일을 열지 않는다)
  python analysis_v3_llm/src/00_freeze_labels.py --freeze   # labels.csv 생성 + 정답 파일과 병합

- 300행에 빈칸이 없고 값이 범위 안일 때만 동결한다.
- 정답 파일은 --freeze이고 검증을 통과한 뒤에만 연다.
- labels.csv가 이미 있으면 덮어쓰지 않는다 (동결 뒤에는 라벨을 고치지 않는다).
"""
import argparse
import hashlib
import sys

import pandas as pd

from paths import ASPECTS, EVAL, LABELS, PRIVATE, SHEET, SHEET_COLS

N_EXPECTED = 300


def validate(sheet: pd.DataFrame) -> list[str]:
    errs = []
    if len(sheet) != N_EXPECTED:
        errs.append(f"행 수 {len(sheet)} (기대 {N_EXPECTED})")
    if sheet.item_id.duplicated().any():
        errs.append("item_id 중복")
    for col, name in SHEET_COLS.items():
        if col not in sheet.columns:
            errs.append(f"열 없음: {col}")
            continue
        v = pd.to_numeric(sheet[col], errors="coerce")
        n_blank = int(v.isna().sum())
        if n_blank:
            errs.append(f"{col}: 빈칸 또는 숫자가 아닌 값 {n_blank}건 "
                        f"(item_id 예: {sheet.item_id[v.isna()].head(5).tolist()})")
        allowed = {1, 2, 3, 4, 5} if name == "text_star" else {0, 1}
        bad = v.notna() & ~v.isin(allowed)
        if bad.any():
            errs.append(f"{col}: 범위 밖 값 {int(bad.sum())}건 (item_id 예: {sheet.item_id[bad].head(5).tolist()})")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()

    sheet = pd.read_csv(SHEET, dtype={"item_id": str})
    errs = validate(sheet)
    if errs:
        print("검증 실패:")
        for e in errs:
            print("  -", e)
        sys.exit(1)
    labels = sheet[["item_id", *SHEET_COLS]].rename(columns=SHEET_COLS)
    labels[list(SHEET_COLS.values())] = labels[list(SHEET_COLS.values())].astype(int)
    print("검증 통과. 라벨 분포:")
    print(labels.text_star.value_counts().sort_index().to_string())
    print(labels[[*ASPECTS, "translation_ok"]].mean().round(3).to_string())
    if not args.freeze:
        return
    if LABELS.exists():
        sys.exit(f"{LABELS} 가 이미 있다. 동결된 라벨은 덮어쓰지 않는다.")
    if not (EVAL / "label_guide.md").exists():
        sys.exit("eval_set/label_guide.md 가 없다. 라벨 기준을 먼저 적는다.")

    labels.to_csv(LABELS, index=False)
    sha = hashlib.sha256(LABELS.read_bytes()).hexdigest()
    (EVAL / "labels.sha256").write_text(sha + "\n")
    print(f"동결: {LABELS} (sha256 {sha[:16]}…)")

    keys = sorted(EVAL.glob("answer_key_*.csv"))
    if len(keys) != 1:
        sys.exit(f"정답 파일이 1개가 아니다: {keys}")
    key = pd.read_csv(keys[0], dtype={"item_id": str})
    merged = sheet.merge(labels, on="item_id").merge(key, on="item_id", how="left", validate="one_to_one",
                                                     suffixes=("", "_key"))
    n_missing = int(merged[[c for c in key.columns if c != "item_id"][0]].isna().sum())
    PRIVATE.mkdir(exist_ok=True)
    merged.to_csv(PRIVATE / "eval_full.csv", index=False)
    print(f"병합: private/eval_full.csv ({len(merged)}행, 정답 파일에 없는 item_id {n_missing}건)")


if __name__ == "__main__":
    main()
