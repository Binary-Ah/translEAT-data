# AI 에이전트 사용 기록

작업 패키지별로 에이전트가 한 일, 본인이 직접 한 일, 소요 시간을 적는다. 에이전트 결과 중 틀려서 고친 사례는 **[수정]** 으로 표시한다.

## 준비 단계 (2026-12-03, 서버)

에이전트: Claude Code (Claude Fable 5.2). 소요 약 35분 (대부분 모델 내려받기와 패키지 설치 대기).

### 에이전트가 한 일
- 저장소 복제, `git config`, 파이썬 3.12 가상환경, `requirements-lock.txt`
- Hugging Face에서 모델 7종의 존재·라이선스·리비전 확인 후 고정 리비전으로 내려받기 (123GB). 더 새 Qwen 세대가 있는 것을 확인하고 DECISIONS D-3으로 올림
- `src/metrics.py`: 항목 P/R/F1·macro-F1, text_star MAE·스피어만·가중 κ, 언어 불변성 지표, 부트스트랩 95% 구간(1,000회, seed 42), 게이트 판정용 쌍체 부트스트랩. `tests/test_metrics.py` 8건 통과 (sklearn 값과 대조)
- `src/llm_engine.py`: vLLM 로딩, JSON 스키마 강제, temperature 0, thinking 끔, 리비전 고정
- `tests/smoke_engine.py`: 지어낸 리뷰 6건과 임시 지시문으로 엔진만 확인. **정확도 측정이 아니다**

### 스모크 테스트 결과 (지어낸 리뷰 6건, 3회 반복)
| 모델 | GPU | 파싱 실패 | 3회 중 출력이 바뀐 건 | 6건 배치 시간(워밍업 후) |
|---|---|---|---|---|
| Qwen3-0.6B | 4090 1장 | 0/6 | 0/6 | 0.10초 |
| Qwen3-32B | 4090 4장 (tensor parallel) | 0/6 | 0/6 | 1.27초 (여러 줄 JSON일 때. 한 줄 JSON 적용 후에는 재지 않음) |

- 32B는 4090 4장에 올라간다. WORK_ORDER의 14B 대체안은 필요 없다
- 배치 시간은 임시 지시문·6건 기준이라 WP4의 지연 수치로 쓰지 않는다

### [수정] 에이전트가 처음에 틀렸던 것
1. `pip install vllm` 최신(0.34.0, CUDA 13 빌드)이 서버 드라이버(560.35.03, CUDA 12.6)에서 뜨지 않았다. vLLM 0.32.0+cu129, torch 2.13.0+cu129로 내렸고 torchaudio·torchcodec도 같은 빌드로 맞췄다 → DECISIONS D-4
2. 한 줄 JSON 옵션(`disable_any_whitespace`)을 요청 단위로 넣었으나 적용되지 않았다. 엔진 설정(`StructuredOutputsConfig`, backend=xgrammar)으로 옮긴 뒤 출력으로 확인했다
3. 첫 스모크 테스트는 리비전을 넘기지 않아 `main`으로 올라갔다. 엔진이 고정 리비전 표를 기본값으로 쓰게 고쳤고 로그에서 해시를 확인했다

### 서버에서 실행할 때 주의
- `/tmp`에 다른 사용자(uid 1001)의 vLLM 잠금 파일이 있어 권한 오류가 난다. `export TMPDIR=~/.cache/transleat_tmp` 를 먼저 실행한다

### 본인이 직접 한 일
- (본인 기입)

### 아직 못 한 것과 이유
- WP0~WP5 스크립트: `analysis_v2/`, `analysis_v3_llm/eval_set/`, `build_dataset.txt`, 데이터 3개 파일이 서버에 없다. 열 이름과 사전(`KO`, `EN`), `rl_utils.fe_ols`를 실제 파일로 확인한 뒤 작성한다
- WP2 프롬프트: `label_guide.md`(본인이 처음 20건 라벨링 후 작성)가 있어야 쓴다
