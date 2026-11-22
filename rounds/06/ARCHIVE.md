# Physical-Causal Interpretability 6차 실험

기존 전류 예측 Transformer 세 개의 내부 표현을 평가한 결과 묶음이다. 1차원 및 선택된 2차원의 기전 검정과 추가 개선 검정은 모두 전체 기준 미통과였다. 2차원 보정의 도전군 MAE는 3.308471 A에서 2.811396 A로 감소했다. 공통 방향 보정은 2.390 A, 전체 이력 부스팅은 1.489 A였다.

## 수치와 표본

- R6/protocol.json은 평가 전에 확정한 설계다. R6/freeze.json에는 최종 점수를 열기 전에 계산한 74개 파일 해시가 있다. R6/results/audit.json에는 별도 재계산 결과가 있다.
- R6/results/decisions.json에 등록 조건별 단측 신뢰한계, 시드 값, 문턱, 통과 여부가 있다. 정밀도 표의 lcb와 ucb는 각각 단측 98.75%다. ci95는 양측 95%다. 세 시드의 점추정 방향 요건이 있는 행에서는 평균 신뢰한계만으로 판정을 재구성할 수 없다.
- R6/results/comparisons.csv와 behavior_paired_intervals.csv에 사실 전류 오차와 두 세계의 효과 오차가 별도로 있다. 평가 단위는 물리 원본이고 두 지시, 여러 시드, 여러 편집은 원본 내 반복이다.
- R6/results/rows에는 각 평가군·센서 조건·다음 지시·시드·차수별 배열이 있다. 동일 파일명의 common에는 두 세계 또는 네 세계의 참값과 관측 기반 비교 예측이 있다. 고정 24 A 블록은 짝수 행이 활성, 다음 홀수 행이 비활성이다. A와 B는 각 1,024원본이다. 데이터 파일의 ids가 행 순서를 부여한다.
- R6/data에는 분할 전체, 독립 공여자, 공여 매칭 성패가 있다. q의 마지막 차원 순서는 시작 충전율, 테이퍼 시작점, 차량 최대 수용 전류다. 저장된 y의 마지막 차원은 공급 8, 32, 24, 16 A 순서다. 네 세계는 기준, P 변화, 다른 원인 변화, 동시 변화 순서다. 두 세계 진단은 양 방향을 모두 평가한다.
- R6/results/secondary.json, mixed_cause_errors.csv, mixed_sign_standardized.csv에 다중 원인 동시 진단, 개입, 동일 사례 승패가 있다. read_permutation.csv가 등록된 이력 유형을 맞춘 읽기 좌표 치환의 기준 결과다. 행별 ad_read_replaced는 비층화 좌표 교체를 사용한 보조 실행이다.
- R6/results/trajectory.json과 trajectory_refit.csv는 과거 사실 라벨 학습과 원본 단위로 섞은 정답 학습의 경로다. R6/fit의 가중치와 판독기, 지원 범위 모델을 보존했다. 보정 분할에서 일부 연속 지표의 검출 정밀도를 계산했으며, 전용 24 A 블록 등 모든 조건을 결합한 공동 검출력은 이 표본으로 추정할 수 없었다.
- R6/results/field에 미국, 영국, 독일 자료의 거래 단위 집계, 컷오프 의미, 데이터 자격, 예측값과 비교 결과가 있다. 영국의 신규 평가는 uk_independent 파일군이다. UK_cached_new_observed와 UK_held_replay는 5차에서 사용한 자료의 재평가다. ACN 예비 파서의 no_issued_pilot 표기는 사용 가능한 파일럿 계측이 없는 레코드를 가리킨다. 독립된 명령 발행 로그를 받았음을 뜻하지 않는다. 미국 신규 평가는 과거 품질 심사 대상 중 학습·평가 ID 및 근접 중복을 제외한 최근 20%다. 영국 원자료는 해시가 일치하는 공식 배포본이다.
- 로그의 train은 발견·보정, final은 확정 예측 기록, stats는 저장 원본에서의 통계 집계다. 개별 단계별 전체 RSS 이력은 최초 실행에서 수집하지 않았다. latency.csv에는 독립적인 배치 1 지연 재계측과 해당 프로세스 RSS가 있다.

## 재현

ZIP을 새 디렉터리에 풀고 아래 명령을 그 디렉터리에서 실행한다. Python 3.12와 CPU PyTorch 환경에 requirements.txt에 기록한 패키지가 필요하다. R6/run은 BLAS와 PyTorch용 계산 스레드를 고정한다. 실행 환경에 torch가 이미 설치되어 있으면 별도 경로를 지정할 필요가 없다.

```bash
python -m pip install -r requirements.txt
bash R6/run R6/src/recheck_saved.py
```

재검산은 결과 파일을 쓰지 않는다. 평가 전 해시, 7,168개 최종 원본의 아홉 번째 전류를 네 공급 지시에서 검증한다. 보존 모델과 보정기로 주요 예측을 다시 계산해 원본별 배열 및 보고 수치와 대조한다. CPU용 C++ 공유 라이브러리의 운영체제가 다르면 해당 Linux 환경을 쓰거나 Physical_Causal_R5_Canonical/src/fast.cpp와 physics_general.cpp를 해당 플랫폼에서 컴파일한다.

```bash
c++ -O3 -shared -fPIC Physical_Causal_R5_Canonical/src/fast.cpp -o Physical_Causal_R5_Canonical/src/fast.so
c++ -O3 -shared -fPIC Physical_Causal_R5_Canonical/src/physics_general.cpp -o Physical_Causal_R5_Canonical/src/physics_general.so
```

저장된 원본에서 통계 표를 재계산하려면 복제한 작업 폴더에서 bash R6/run R6/src/stats6.py를 실행한다. 새 과학적 실험에는 새로운 프로토콜과 새 평가 표본을 쓴다. 기존 표를 재계산할 때 추가 원본이나 시드를 도입하지 않는다. 공개 원자료 재수집 및 과거 중복 전체 감사에는 아래 1~5차 원본의 과거 파일과 ACN 정적 미러가 별도로 필요하다. 원본 자료 소유자의 배포 조건을 따른다. 배포본에 기록한 공식 영국 원자료 체크섬은 ed001d0dfe9cf59540a11f7da45e5500c7981a9acfccb2c0e6b4aae0ee4a4f42다.

[1~5차 원본 및 코드](https://chatgpt.com/library?file_id=libfile_fde3_f-9b051324ac4c8191858e27002e6a71bf_ff6a3d996f2c8191b0fad313f27925d8&account_id=personal)

[평가 전 보존한 설정 및 해시](https://chatgpt.com/library?file_id=libfile_fde3_f-04ac299895e0819192f4980195c39a0a_ff6a3d996f2c8191b0fad313f27925d8&account_id=personal)

[ACN 공개 자료](https://ev.caltech.edu/dataset) · [영국 Electric Nation](https://commercial.nationalgrid.co.uk/electric-nation-data) · [독일 KIT](https://doi.org/10.5281/zenodo.17866847)

