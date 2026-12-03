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

## WP0·WP1·WP3 준비 (2026-12-03, 파일 전송 후)

에이전트 소요 약 20분.

### 에이전트가 한 일
- `src/00_freeze_labels.py`: 라벨 검증(300행, 빈칸, 값 범위) → `labels.csv` 동결 → 정답 파일 병합. 정답 파일은 검증 통과 후 `--freeze`에서만 연다. **에이전트는 정답 파일을 열지 않았고 `labeling_sheet.csv`의 라벨 열을 채우지 않았다** (현재 300행 모두 빈칸)
- `src/01_baseline.py`: v2 노트북 셀 3·9의 사전과 Ridge 설정을 옮김. v2가 저장한 수치 14개를 다시 계산해 대조 → 최대 차이 0.001 (`results/01_baseline_repro.json`). 평가셋 300건의 기준선 판정은 저장해 둠 (`results/01_baseline_preds.csv`). 사람 라벨과의 비교는 라벨 동결 후 같은 명령으로 실행
- `src/03_make_train.py pool`: 학습 후보 풀. 평가셋과 원문이 같은 한국어 리뷰 300건, 번역문이 같은 영어 리뷰 2건 제외. 학습 44,531건(한국어 15,820 / 영어 28,711), 검증 2,000건, 프롬프트 개발용 50건 (`results/03_pool_log.json`)
- DECISIONS D-5, D-6 제안

### [수정] 에이전트가 처음에 틀렸던 것
4. 학습 풀에서 5자 미만 글을 뺐다(936건). 짧은 글도 확장 프로그램이 실제로 읽는 입력이고 WORK_ORDER는 "한국어 리뷰 전체"라고 했으므로 되돌렸다
5. 가짜 무작위 라벨로 `01_baseline.py`의 지표 계산 경로를 점검했다. 저장소 밖 임시 폴더에서만 했고 그 수치는 어디에도 쓰지 않는다

### 본인이 직접 한 일
- 맥에서 서버로 파일 전송
- (본인 기입)

### 아직 못 한 것과 이유
- WP0 라벨링 300건, `label_guide.md`: 본인 작업
- `01_baseline.json`: 라벨 동결 후 실행
- WP2 프롬프트와 `02_llm_extract.py`: `label_guide.md`가 있어야 지시문을 쓴다
- WP3 교사 라벨링·LoRA, WP4, WP5: WP2 게이트 결과에 달려 있다
