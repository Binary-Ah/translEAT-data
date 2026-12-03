"""터미널 라벨링 도구. 리뷰를 한 건씩 보여 주고 사람이 입력한 값을 labeling_sheet.csv에 저장한다.

  python analysis_v3_llm/src/label_cli.py            # 빈칸인 첫 행부터 이어서
  python analysis_v3_llm/src/label_cli.py R017       # 해당 item_id부터 (고칠 때)

판정은 전부 사람이 입력한다. 이 도구는 값을 제안하거나 채우지 않고, 정답 파일을 열지 않는다.
한 건을 입력할 때마다 바로 저장하므로 중간에 끊겨도 이어서 할 수 있다.
"""
import sys
import textwrap

import pandas as pd

from paths import ASPECTS, SHEET, SHEET_COLS

KEYS = {"t": "taste", "s": "service", "p": "price", "w": "wait", "a": "atmosphere"}
STAR, OK, MEMO = "text_star(1-5)", "translation_ok(0/1)", "memo"


def ask(prompt, valid):
    while True:
        v = input(prompt).strip().lower()
        if v in ("q", "b") or valid(v):
            return v
        print("    다시 입력: 형식이 맞지 않는다")


def main():
    df = pd.read_csv(SHEET, dtype=str, keep_default_na=False)
    start = sys.argv[1] if len(sys.argv) > 1 else None
    if start:
        i = df.index[df.item_id == start][0]
    else:
        blank = df.index[df[STAR] == ""]
        if len(blank) == 0:
            print("300건 모두 입력돼 있다. 고치려면 item_id를 인자로 준다.")
            return
        i = blank[0]
    print("입력 중 q = 저장하고 종료, b = 앞 건으로 돌아가기\n"
          "항목: 언급한 것의 글자를 붙여 쓴다. t 맛, s 서비스, p 가격, w 대기, a 분위기. 없으면 그냥 Enter\n")
    while i < len(df):
        r = df.loc[i]
        done = int((df[STAR] != "").sum())
        print("=" * 78)
        print(f"[{r.item_id}]  {i + 1}/{len(df)}   (입력 완료 {done}건)")
        print("\n[원문]\n" + textwrap.fill(r.text_ko, 76, replace_whitespace=False))
        print("\n[번역문]\n" + textwrap.fill(r.text_tr, 76, replace_whitespace=False) + "\n")
        if r[STAR]:
            cur = "".join(k for k, a in KEYS.items() if r[f"{a}(0/1)"] == "1")
            print(f"  (현재 값: 별 {r[STAR]}, 항목 '{cur}', 번역 {r[OK]}, 메모 '{r[MEMO]}')")

        star = ask("  글의 만족도 1-5: ", lambda v: v in list("12345"))
        if star == "q":
            break
        if star == "b":
            i = max(i - 1, 0)
            continue
        asp = ask("  언급 항목 [tspwa]: ", lambda v: set(v) <= set(KEYS) and len(set(v)) == len(v))
        if asp == "q":
            break
        if asp == "b":
            continue
        ok = ask("  번역이 뜻·어조를 살렸나 1/0: ", lambda v: v in ("0", "1"))
        if ok == "q":
            break
        if ok == "b":
            continue
        memo = input("  메모 (없으면 Enter): ").strip()

        df.loc[i, STAR] = star
        for k, a in KEYS.items():
            df.loc[i, f"{a}(0/1)"] = "1" if k in asp else "0"
        df.loc[i, OK] = ok
        df.loc[i, MEMO] = memo
        df.to_csv(SHEET, index=False)
        i += 1
    df.to_csv(SHEET, index=False)
    print(f"\n저장했다. 입력 완료 {int((df[STAR] != '').sum())}/{len(df)}건")
    assert list(SHEET_COLS) == [STAR, *[f"{a}(0/1)" for a in ASPECTS], OK]


if __name__ == "__main__":
    main()
