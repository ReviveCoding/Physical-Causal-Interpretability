# Physical-Causal Interpretability 실험 재현

사전등록 원문, 추가 비교군 등록, 학습·표본 선택 코드, 최종 예측과 집계표를 같은 묶음에 수록했다. 보고서 위치는 `branches/physical_causal/reports/Physical_Causal_Experiment_Results_KO.md`이다. 아래 명령은 압축을 푼 디렉터리에서 시작한다. Python 3.12.14와 PyTorch 2.10.0 CPU 빌드에서 실행했다.

## 결과를 확인하는 순서

1. 압축 최상위에서 파일 해시를 점검한다.

```bash
sha256sum -c SHA256SUMS
```

2. 실험 디렉터리에 환경을 만든다.

```bash
cd branches/physical_causal/execution
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1
```

3. 체크포인트를 다시 학습할 필요 없이 57개 핵심 예측 파일에서 주 가설의 점추정, 95% 구간과 판정을 다시 계산한다.

```bash
python supplemental/replay_primary.py
```

4. 시드별 모델을 읽어 원본 분할, 파일 해시, 유한한 예측, 라벨 수와 실측 원본 연결을 점검한다. 이 명령은 검사 결과 파일을 쓴다. 원본 묶음을 보존하려면 복사본에서 실행한다.

```bash
python supplemental/audit.py
```

## 표와 예측

| 경로 (execution 기준) | 내용 |
|---|---|
| evidence/diagnosis_decisions.json, repair_decisions.json | 등록 문턱, 적격 원본 수, paired 95% 구간, 다중검정 결과 |
| evidence/forecast_metrics.csv, forecast_strata.csv, transfer_intervals.csv | 모든 학습 손실 및 선택기, 각 시드·조건, 전류·에너지·물리 제한과 사이트 군집 구간 |
| evidence/diagnostic_slices.csv, diagnostic_controls.csv, identifiability.csv, effect_direction.csv | 단일 및 혼합 donor, ridge·MLP, SVD, rank, 다른 위치, 셔플, 관측 가능 여부, 무개입·복구 |
| evidence/postrepair_equal_axes.csv, postrepair_equal_axes_intervals.csv | 수정 후 세 기전쌍의 두 방향을 균등 반영한 효과 오차, 고정 및 재학습 기저 |
| evidence/triage_metrics.csv, triage_abstention.csv, risk_coverage_curve.csv, cause_conditional.csv | 첫 검토 시점의 위험·기권, 확률 보정과 시뮬레이션 원인 판독 |
| evidence/all_window_triage.csv, all_window_triage_intervals.csv, field_simple_triage.csv, field_triage_sensitivity.csv | 전체 실측 예측 시점, 무학습 불일치 경보 및 세션·달력 주 군집 민감도 |
| evidence/main_training_*.json, cost_*.json, selector_overlap.csv, selector_profiles.csv | 시드별 학습·선택 원본 해시, 겹침 및 원본 특성, 동등 경과시간 비교와 미달 |
| evidence/physical_collisions.csv, physical_collision_sensitivity.json | 독립 랜덤 원본 사이의 물리 시나리오 우연 일치 및 이를 제외한 민감도 |
| evidence/field_inventory_audit.json, field_download.json, field_split.json, field_pilot_trace_audit.csv | 공개 자료 해시·출처, 적격 처리와 분모, 실측 pilot 시각 검수 |
| evidence/gru_*.csv, evidence/gru_predictions, supplemental/gru_plan.json | 별도 등록한 GRU 및 같은 새 원본의 Transformer |
| evidence/legacy.log, legacy_acceptance_replay.csv | 원본 Transformer와 잠재 수용전류의 독립 CPU 재학습 결과 |
| evidence/*receipt.json, access.jsonl, split_*.json, run_manifests.json, execution_audit.json | 분할, 동결, 접근 기록, 실행 검수 |
| evidence/predictions, evidence/postrepair_predictions | 원본 순서와 세 시드의 핵심 예측 및 두 방향의 수리 후 교환 예측 |
| input/field_final_*.npz, models | 모델 입력에 사용한 공개 특징, 시드별 Transformer·선택기·판독기·GRU 가중치 |
| evidence/*_resources.jsonl | 실행별 경과시간, CPU 시간, Linux 최대 상주 메모리(KiB) 및 종료 상태 |

원본·분모와 동결 해시는 이 배포본의 실제 결과를 가리킨다. `src/analysis.py`의 10,000회 재표집은 동일 원본의 비교군과 시드를 함께 이동시킨다. `S`, `T`, `P`는 초기 SOC, 테이퍼 시작 SOC, 최대 수용 전류다. T4의 하위 조건 0·1·2는 센서 잡음, 두 시점 누락, 10분 간격이다. `randerr`와 `normerr` 필드는 이미 16개 방향의 절대오차를 평균했고, `swap`·`wrong` 등은 전류 변화 예측이다. 비활성·부분 식별의 빈 셀이나 불가능한 시간 비교는 결측으로 유지한다. 실제 관측 특징에서 빈 과거 전류는 mask로 표시되며 예측기에 넣기 전에 앞선 관측 혹은 훈련 중앙값으로 채운다.

## 처음부터 같은 방식으로 학습

새 위치에 소스, configs, rootkit, registries, 입력 파일을 복사한다. 실행 전에는 `execution/evidence`와 `execution/models`가 빈 새 작업 트리를 사용한다. 다음 명령에서 `$ARCHIVED_EVIDENCE`는 배포 원본의 evidence 디렉터리를 가리킨다. field_split 원본은 동결한 특징 파일과 함께 제공한다. 공식 라이브러리에서 ACN-Sim을 별도로 설치할 필요 없이 원래 저장소에서 사용한 배터리 코드와 라이선스를 포함했다.

```bash
mkdir -p evidence models
cp "$ARCHIVED_EVIDENCE"/{amendment,binding,field_split}.json evidence/
python vendor/TwinResolve/tools/verify_transformer.py
python src/fit.py main
python src/fit.py proxy
python src/pilot.py
python src/confirm.py diagnosis
python src/budgets.py
python src/confirm.py repair
python src/summaries.py
python supplemental/controls.py
python supplemental/gru_transfer.py
python supplemental/acceptance_replay.py
python supplemental/postrepair.py
python supplemental/practical_checks.py
python supplemental/all_windows.py
python supplemental/source_collisions.py
```

장비 또는 부하가 달라지면 경과시간에 따른 체크포인트, 시간·환경이 기록된 해시 및 타임스탬프가 달라질 수 있다. 저장된 예측값을 이용하는 재계산은 고정한 원래 시간 예산의 결과를 재현한다. GRU 등록, 근접 시나리오 민감도와 무학습 경보 비교는 핵심 Transformer 가설과 구분해 기록했다.

## 공개 원시계측에서 실측 특징 다시 만들기

고정한 공개 배포본과 원시 파일 Git blob 목록을 포함했다. 네 개의 과거 공개 노출 명세는 `supplemental/acn_exposure/prior_public_manifests.zip` 안에 있다. `src/field_download.py`는 큰 공개 tar 아카이브를 순차적으로 읽으며 50,026개 후보를 저장한다. 처음부터 다시 받을 때는 새 `input/field_raw` 폴더에서 실행한다. 파일 목록도 다시 생성하려면 첫 줄부터 시작하고, 동결된 목록으로 특징만 다시 만들려면 두 번째 줄부터 실행한다. 원시 파일은 ZIP에 중복해서 넣지 않았다.

```bash
python supplemental/rebuild_field_inventory.py
python src/field_download.py
python src/field_ingest.py
python supplemental/field_timing_audit.py
```

실제 split의 기준 시계는 파일에서 읽은 첫 관측 시각이다. 파일명에 있는 시각과 차이가 나는 경우가 있으며 공식 플러그 연결 이벤트를 별도 대조할 수 없다. 예측기의 실제 운영 지연, 전력 제어 성과와 고장 원인 정답은 이 자료에서 측정되지 않았다. [공개 ACN-Data](https://ev.caltech.edu/dataset) · [고정 자료](https://github.com/tongxin-li/ACN-Data-Static/tree/abb7cf15cc7108913e965d4375cc7270d532b65f)

