"""엔진 스모크 테스트. 정확도를 재는 것이 아니다.

확인하는 것: (1) vLLM이 모델을 올린다 (2) JSON 스키마 강제가 걸려 모든 출력이 파싱된다
(3) 같은 입력 3회의 출력이 같다 (4) thinking이 꺼져 있다.
리뷰는 직접 지어낸 문장이고, 지시문은 임시다 (실제 지시문은 label_guide.md 확정 후 작성).

  CUDA_VISIBLE_DEVICES=5 python analysis_v3_llm/tests/smoke_engine.py Qwen/Qwen3-0.6B
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import llm_engine as E  # noqa: E402

REVIEWS = [
    "국물이 진하고 맛있어요. 다만 주말엔 40분은 기다려야 합니다.",
    "직원이 불친절하고 가격만 비쌈. 다시는 안 감.",
    "분위기 좋고 데이트하기 괜찮아요.",
    "The broth is rich, but expect a 40 minute wait on weekends.",
    "Rude staff and overpriced. Never again.",
    "그냥 그래요.",
]
SYSTEM = ("Read the restaurant review. Output JSON: text_star (1-5 satisfaction expressed in the text) and, "
          "for taste, service, price, wait, atmosphere, 1 if the review mentions it, else 0.")


def main():
    model = sys.argv[1]
    n_gpus = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    llm = E.load_llm(model, n_gpus=n_gpus)
    convs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": r}] for r in REVIEWS]
    runs = []
    for _ in range(3):
        t = time.perf_counter()
        parsed, raw = E.extract(llm, convs)
        runs.append(raw)
        print(f"batch {len(convs)}건: {time.perf_counter() - t:.3f}s")
    for r, p, t in zip(REVIEWS, parsed, runs[-1]):
        print(repr(r[:30]), "->", t)
    n_fail = sum(p is None for p in parsed)
    n_unstable = sum(len({run[i] for run in runs}) > 1 for i in range(len(REVIEWS)))
    print(f"SMOKE parse_fail={n_fail}/{len(REVIEWS)} unstable={n_unstable}/{len(REVIEWS)} "
          f"think_leak={sum('<think>' in t for t in runs[-1])}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
