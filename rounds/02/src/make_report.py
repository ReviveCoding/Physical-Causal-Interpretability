from pathlib import Path
import json
import numpy as np,pandas as pd
from followup_io import HOME,RES
def df(f):return pd.read_csv(RES/(f+'.csv'))
def js(f):return json.loads((RES/(f+'.json')).read_text())
def table(cols,rows):
    return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def f(x):return f'{x:.3f}'
def pc(x):return f'{100*x:.1f}%'
def delta(x):return f'{x:+.3f}'
def band(a,b):return f'[{a:+.3f}, {b:+.3f}]'
sites={'caltech':'Caltech','jpl':'JPL','office_01':'Office 01','crowdcharge':'영국 CrowdCharge'}
domains={'T1':'일반 조건','T2':'기존 값의 새 조합','T3':'격자 범위 밖','T4':'센서 열화','continuous':'연속 파라미터','law_shift':'배터리 법칙 변화'}
anames={'random':'균등 무작위','strat_random':'비율 유지 무작위','strat_old_obs':'기존 관측 점수','strat_old_internal':'기존 내부 진단 점수','strat_gain_obs':'추가 라벨 효용, 관측값','strat_gain_internal':'추가 라벨 효용, 내부 정보 추가'}
def main():
    field=pd.concat([df('field_metrics'),df('field_external_metrics')],ignore_index=True)
    pairs=pd.concat([df('field_paired'),df('field_external_paired')],ignore_index=True)
    extra=df('field_extra');mm=df('mechanism_metrics');comp=df('mechanism_comparisons')
    h=df('hybrid_metrics');a=df('acq_metrics');ac=df('acq_contrasts');cost=df('acq_costs')
    uk=js('uk_ingestion');audit=js('verification');cal=js('mechanism_calibration');wit=js('mechanism_witness')
    overall=field.query('regime=="all"')
    lookup=lambda s,mode,m:overall.query('site==@s and mode==@mode and method==@m').iloc[0]
    g=lookup('crowdcharge','external','taper');base=lookup('crowdcharge','external','persist')
    out=['# Physical-Causal Interpretability 후속 실험 결과',
    '2026년 11월 21일 | 전기차 충전 전류 예측, 혼합 원인의 반사실 효과, 라벨 취득 | 후속 실험 v2',
    f'가장 명확한 현장 성과는 영국 가정용 충전에서 나왔다. 미국 실험에서 정한 무학습 테이퍼 규칙은 249개 충전기, {uk["sessions"]:,}세션의 다음 5분 전류 MAE를 {f(base.mae)} A에서 {f(g.mae)} A로 {100*(1-g.mae/base.mae):.1f}% 줄였다. 절대오차 2 A 이상 비율은 {pc(base.large)}에서 {pc(g.large)}로 낮아졌다. 반면 내부 진단을 활용해 라벨을 고르면 같은 예산에서 무작위보다 오차가 컸다.',
    '혼합 원인의 효과는 물리적으로 가능한 충전 상태를 재구성하면 더 잘 추정됐다. 관측 이력이 충분하고 배터리의 가능한 값이 학습 지식과 맞는 조건에서 효과가 가장 컸다. 파라미터 범위나 배터리 법칙이 바뀌면 추가 센서가 오차 또는 과신을 키우는 사례도 관찰됐다.',
    '## 1. 평가 규모와 판정 기준',
    table(['실험','독립 단위와 모델','평가 목적'],[
    ['미국 충전소','기존 채점 세션과 겹치지 않는 적격 4,358세션·33,012창. 최종 1,091세션·8,771창을 두 배포 조건에 공통 사용','현장별 시계열 전이와 사이트 전체 제외 전이'],
    ['영국 외부 네트워크',f'원본 계측 {uk["raw_rows"]:,}행, 해시 추출 {uk["sampled_transactions"]:,}거래, 적격 {uk["sessions"]:,}세션·{uk["windows"]:,}창','미국에서 고정한 예측기와 규칙의 지리적 전이'],
    ['물리 효과와 구간','회귀 학습 2,048원본, 구간 보정 768원본, 최종 6조건 × 512원본, 영효과 대조군 256원본','점오차, 효과 방향, 구간 포함률·폭, 판단 유보'],
    ['물리적으로 구성한 내부 개입','독립 6조건 × 256원본, 고정 Transformer 3개','동일한 물리 궤적으로 내부 축 교환과 전체 출력 비교'],
    ['라벨 취득','독립 후보군 6개 × 4,096원본, 초기 모델 시드 3개, 선택법 6개, 완전 학습 108회','같은 신규 라벨 수와 같은 시간 예산에서 균등 무작위 우위 검정']]),
    '주 설계와 비교 방법을 새 결과 채점 전에 로컬에 고정했다. 추가 지시값 규칙은 미국 주 결과를 보고 영국 결과를 열기 전에 정했다. 물리 재구성 후 내부 개입은 주 모의 결과를 본 뒤 별도 원본에서 실행했다. 외부 시각 인증을 받은 사전등록으로 분류하지 않았다. 아래 구간은 달리 표시하지 않으면 기술용 95% 구간이며 여러 표의 비교에 대한 다중성 보정은 적용하지 않았다.',
    '## 2. 실제 충전소에서 다음 5분 전류 예측',
    '미국은 고정된 ACN-Data 스냅숏의 기존 중복 제외 목록을 사용했다. 각 사이트의 이전 최종 평가 시작일과 그 직전 7일을 제외하고 해시순으로 후보 14,962개를 가져와 Git blob을 검증했다. 이 프로젝트에서 처음 채점하는 과거 세션이다. 각 사이트에서 적격 세션을 실제 시각순으로 나눈 뒤 가장 늦은 25%를 최종 시험에 썼다. 모든 학습·보정 세션의 마지막 목표 구간은 시험 시작보다 7일 이상 앞선다. 같은 사이트와 사이트 제외 모델은 같은 최종 세션을 평가한다. 세션 안에서 창별 오차를 먼저 평균하고 세션에 같은 가중치를 줬다.',
    '예측 입력은 과거 8개 5분 구간의 전류와 지시값, 예측 시점의 지시값, 결측 표시다. 각 세션의 창은 45분 간격으로 겹치지 않게 추출했다. 기본값은 직전 전류를 현재 지시값으로 제한한 값이다. 무학습 테이퍼 규칙은 최근 세 전류 c₀, c₁, c₂가 연속 감소하거나 같고 지시값 변동이 0.5 A 이내일 때 c₂√(c₂/c₀)를 사용하고 그 밖에는 기본값을 사용한다. c₀가 양수이고 세 전류가 모두 측정된 경우에만 감소율을 사용한다.',
    '직접 예측기와 잔차 예측기는 절대오차 손실의 히스토그램 그래디언트 부스팅이다. 조건부 보정기는 먼저 앞선 학습 세션으로 잔차를 학습하고, 별도의 이후 보정 세션에서 직전값 대비 실제 절대오차 감소량을 학습했다. 예상 이득이 양수일 때만 잔차 예측을 적용한다. 미국의 주요 이유를 확인하도록 지시값 상한을 두지 않은 직전값과 관측값 ridge도 비교했다.',
    '### 사이트와 예측기별 MAE',
    '모든 수치의 단위는 A다. 같은 사이트는 그 사이트의 과거 자료만 학습에 사용했다. 사이트 제외는 해당 사이트의 데이터를 학습·보정에서 모두 뺐다. 영국은 미국 3곳으로 고정한 모델을 사용했다.']
    rows=[]
    for s,mode in [('caltech','later_same_site'),('caltech','held_out_site'),('jpl','later_same_site'),('jpl','held_out_site'),('office_01','later_same_site'),('office_01','held_out_site'),('crowdcharge','external')]:
        item=lookup(s,mode,'persist');rows.append([sites[s],{'later_same_site':'같은 사이트','held_out_site':'사이트 제외','external':'외부 전이'}[mode],f'{item.sessions:,} / {item.windows:,}',*[f(lookup(s,mode,m).mae) for m in ['persist','raw_persist','taper','ridge','direct','residual','gate']]])
    out+=[table(['사이트','학습 조건','세션 / 창','상한 직전값','무상한 직전값','테이퍼','ridge','직접 예측','잔차','조건부 보정'],rows),
    '시험 기간은 Caltech 2020-01-06~2020-08-02, JPL 2020-09-28~2020-10-21, Office 01 2019-11-21~2020-01-13이다. 영국은 2017-03-31~2018-12-16의 가정용 기록이다. 영국 자료는 이번 연구에서 처음 사용한 네트워크지만 수집 달력상 미국 학습 이후 기간은 아니다. 따라서 영국 결과는 지리적·운영 환경 전이에 대한 소급 평가다.',
    '### 현장별 불확실성과 실제 오차',
    '조건부 보정과 상한 직전값의 차이를 같은 세션에서 계산했다. 음의 MAE 차이는 개선이다. 편향은 예측 전류에서 실측 전류를 뺀 값이다. 큰 오차는 절대오차 2 A 이상인 창의 세션 가중 비율이다. 주 단위 구간은 같은 달력 주에 속한 세션을 함께 재표집했다.']
    rows=[]
    for s,mode in [('caltech','later_same_site'),('caltech','held_out_site'),('jpl','later_same_site'),('jpl','held_out_site'),('office_01','later_same_site'),('office_01','held_out_site'),('crowdcharge','external')]:
        v=pairs.query('site==@s and mode==@mode and method=="gate" and comparison=="persist" and metric=="mae"').iloc[0];i=lookup(s,mode,'persist');j=lookup(s,mode,'gate')
        rows.append([sites[s],{'later_same_site':'같은 사이트','held_out_site':'사이트 제외','external':'외부 전이'}[mode],delta(v.delta),band(v.session_lo,v.session_hi),band(v.week_lo,v.week_hi),delta(i.bias)+' → '+delta(j.bias),pc(i.large)+' → '+pc(j.large)])
    out+=[table(['사이트','학습 조건','MAE 차이 (A)','세션 구간','주 구간','평균 편향 (A)','큰 오차 비율'],rows),
    'JPL은 사이트 전체를 제외해도 조건부 보정이 개선됐다. Office 01의 사이트 제외 결과는 세션 구간과 주 구간의 판단이 달랐다. Caltech에서는 조건부 보정이 상한 직전값보다 악화되는 전이 조건이 있었고, 무상한 직전값 0.933 A가 학습 모델 모두를 앞섰다. 수집 지시값과 실제 계측의 관계가 달라지는 현장을 따로 검증할 필요가 있다.',
    '영국 자료는 프로젝트 운영자가 공개한 1분 MaxAmpsUsed와 충전기에 적용된 AmpsAllocated를 사용했다. 공개 원본의 거래 식별자를 해시로 1/32 추출했다. 각 5분에 서로 다른 분의 유효 측정이 최소 네 개 있어야 한다. 목표 구간에는 예측 시점 이후에 기록된 계측만 들어간다. 일부 충전기 소프트웨어는 연결 중이지만 충전하지 않을 때 30분 간격으로 전송했다. 따라서 결과의 적용 범위는 이 계측 밀도 조건을 충족한 구간이다. 미국 ACN은 24초 측정 유효기간과 80% 이상 관측 기준을 썼고, 하드웨어 명령 발행 시각의 독립 로그는 확보되지 않았다.',
    '영국에서 테이퍼 규칙과 상한 직전값의 MAE 차이는 −0.0757 A였다. 95% 구간은 세션 [−0.0917, −0.0605], 주 [−0.0919, −0.0612], 충전기 [−0.0947, −0.0588] A였다. 테이퍼 규칙은 안정적 지시값과 감소 추세를 보인 5,197개 창에서 0.759 A를 0.499 A로 줄였다. 반면 최근 저전류 이후 재개 징후가 관측된 106개 창에서는 상한 직전값과 같은 4.240 A였다. 조건부 보정의 영국 평균 편향은 +0.051 A였으나 테이퍼 규칙의 MAE가 조건부 보정보다 0.052 A 낮았고 그 차이의 충전기 구간도 0을 벗어났다.',
    '### 미국 결과를 본 뒤 고정한 지시값 규칙',
    '과거 세 구간 중 두 구간 이상에서 측정 전류가 해당 구간의 지시값을 0.5 A 넘게 초과하고 현재 지시값이 직전보다 0.5 A 넘게 떨어지지 않았으면 직전 전류를 그대로 썼다. 그 밖에는 상한 직전값을 사용했다.']
    rows=[]
    for s in sites:
        z=extra.query('site==@s').set_index('ref');v=z.loc['raw_persist'];rows.append([sites[s],pc(v.use),f(v.mae),delta(z.loc['persist','delta']),delta(v.delta),band(v.session_lo,v.session_hi)])
    out+=[table(['사이트','상한을 해제한 비율','규칙 MAE (A)','상한 직전값 대비','무상한 직전값 대비','무상한 대비 세션 구간'],rows),
    '이 규칙은 Caltech에서 0.897 A를 기록했다. 상한을 잘못 적용했을 때 생기는 손실을 줄이는 현장 사례다. 미국 수치는 사후 비교다. 독립적으로 고정한 영국에서는 상한을 해제할 조건이 거의 발생하지 않아 변화가 0.0001 A 미만이었다.',
    '## 3. 혼합 물리 원인의 점효과와 불확실성',
    '초기 충전 상태 S, 테이퍼 시작 상태 T, 최대 수용 전류 P 중 두 축이 바뀌는 비교 세션을 생성했다. 정답은 다른 원인을 원래 값으로 고정하고 요청한 원인 하나만 바꿔 처음부터 다시 적분한 마지막 5분 전류의 변화다. 같은 원본에서 두 효과를 평가했으며 방향 6개에 같은 가중치를 줬다. 이 결과는 시뮬레이터에서 정의된 반사실 효과다.',
    '기준선은 관측값 ridge, 동결 Transformer 3개의 평균 축 교환 예측, 배터리 상태 72개를 이용한 이산 물리 역추정이다. 연속 후보 방법은 이산 상태에 5차원 Sobol 표본 1,024개를 더했다. 초기 충전 상태, 테이퍼 시작점, 최대 수용 전류, 용량, 테이퍼 지수를 바꿀 수 있다. 기본·비교 이력별 적합도가 높은 14개씩을 조합하고, 용량·법칙 및 공통 원인과 양립하는 정도를 평가해 요청 파라미터만 바꿨다. 점추정은 효과의 가중 중앙값이다. 물리적으로 가능한 전체 집합을 수학적으로 열거한 결과는 아니므로 구간의 포함률을 실측했다.',
    '모든 경우에 과거 16개 지시값과 다음 지시값을 사용할 수 있다. 짧은 이력은 최근 8개 전류(40분), 긴 이력은 16개 전류(80분)다. BMS 조건은 긴 이력에 예측 시점의 충전 상태(표준편차 1%p)와 용량 계측(표준편차 1 kWh)을 추가한 모의 센서 실험이다. 기본·비교 세션의 전류 센서 잡음은 독립적으로 생성했다. 이전 연구의 9구간 모의 표와 평가 시계, 표본, 정답 이력이 달라 직접 전후 비교하지 않았다.',
    '### 기준선과 물리 추정의 효과 MAE',
    '아래에서 처음 네 열은 같은 40분 관측을 사용한다. 마지막 두 열은 연속 후보 방식의 추가 정보 비교다.']
    rows=[]
    for pp,pan in domains.items():
        sub=mm.query('panel==@pp and interval=="cal"').set_index(['information','method'])
        v=comp.query('panel==@pp and method=="short_continuous" and ref=="short_discrete"').iloc[0]
        rows.append([pan,*[f(sub.loc[k,'mae']) for k in [('short','ridge'),('short','axis'),('short','discrete'),('short','continuous'),('long','continuous'),('bms','continuous')]],band(v.lo,v.hi)])
    out+=[table(['조건','ridge','모델 내부 축','이산 물리','연속 물리 40분','연속 물리 80분','80분+BMS','40분 연속−이산 구간 (A)'],rows),
    '학습값의 새 조합에서는 연속 후보 추정이 40분 0.268 A, 80분 0.010 A, 추가 센서 0.005 A였다. 반면 격자 범위 밖에서는 1.330 → 1.419 → 1.445 A였다. 짧은 이력에서 연속 후보와 이산 물리 추정의 차이는 격자 밖 −0.455 A, 배터리 법칙 변화 −0.754 A였다. 센서 열화에서는 짧은 이력의 연속 후보 우위가 뚜렷하지 않았다. 새 조합 T2의 512원본은 모두 관측 시작부터 테이퍼 상태였다. 이 조건의 긴 이력 효과를 테이퍼 진입 관측의 효과로 해석할 근거는 없다.',
    '### 효과 구간과 판단 유보',
    '각 원본에서 두 요청 효과에 대해 원시 구간이 놓친 거리의 최댓값을 보정 점수로 사용했다. 독립 보정 원본 768개의 유한표본 95% 순서통계량만큼 양끝을 확장했다. 표의 포함률은 같은 원본의 두 실제 효과가 모두 구간에 들어간 비율이다. 구간 전체가 양수 또는 음수일 때만 방향을 보고했다. 방향 정확도는 이렇게 보고한 경우에 계산하므로 보고 비율과 함께 읽어야 한다.']
    rows=[]
    for pp,pan in domains.items():
        sub=mm.query('panel==@pp and method=="continuous" and interval=="cal"').set_index('information')
        l=sub.loc['long'];b=sub.loc['bms']
        rows.append([pan,pc(sub.loc['short','joint95']),pc(l.joint95),pc(b.joint95),f(l.width),pc(l.call),pc(l.call_accuracy),pc(1-l.call)])
    out+=[table(['조건','40분 포함률','80분 포함률','80분+BMS 포함률','80분 평균 폭 (A)','방향 보고','보고한 방향 정확도','판단 유보'],rows),
    '격자 밖의 80분 추정은 95.3%를 포함했지만 평균 폭이 9.669 A였고 방향은 10.6%만 보고했다. 법칙 변화에서는 보정 전 80.5%, 보정 후 91.8%를 포함해 명목 95%에 미달했다. BMS를 추가하면 일반·센서 열화 조건에서 개선됐지만 격자 밖과 연속 파라미터에서는 각각 88.3%, 88.5%만 포함했다. 기존 보정 분포와 시험 분포의 차이, 유한 후보 근사, 믿을 수 있는 센서로 판정한 적합도 범위가 함께 영향을 줄 수 있으며 개별 기여는 분리되지 않았다.',
    f'동일 관측 반례에서는 같은 64 kWh, 초기 충전 상태 90%, 지시값 32 A에서 기본 궤적과 두 원인이 바뀐 비교 궤적이 두 세계에서 정확히 같았다. 80분 이력 후 최대 수용 전류만 바꾼 마지막 구간 효과는 {wit["P_effect_A"][0]:+.3f} A와 {wit["P_effect_A"][1]:+.3f} A였다. 80분 방식은 두 세계에 같은 점추정 {wit["outputs"]["long_continuous"]["estimate"][0]:+.3f} A를 냈고, 보정 구간 {band(*wit["outputs"]["long_continuous"]["calibrated"])} A는 두 부호를 포함했다. 반사실의 방향을 유보하는 것이 올바른 구성이다. 동일 세션 대조군 128원본에서 80분 연속 방법의 점오차는 0.000 A였고 방향 보고도 0건이었다. 한 원인만 바뀐 별도 대조군에서도 실제 영효과 방향에 대한 허위 부호 보고는 0건이었다.',
    '## 4. 물리적으로 가능한 비교 이력을 만들어 내부 축을 교환한 결과',
    '별도 1,536원본에서 80분 이력으로 적합도가 가장 높은 기본·비교 상태 쌍을 골랐다. 목표 파라미터만 교체한 후 같은 지시 일정을 다시 적분하고, 기본 이력과 목표 이력을 동결 Transformer에 넣었다. 아래 비교는 동일한 세 모델과 같은 반사실 정답을 사용한다. 물리 효과 열에는 신경망을 거치기 전의 동일한 후보 쌍의 전류 차이를 적었다.']
    rows=[]
    for pp,pan in domains.items():
        z=h.query('panel==@pp and selection=="all"').set_index('method')
        rows.append([pan,*[f(z.loc[n,'mae']) for n in ['observed_mixed_axis','reconstructed_axis','reconstructed_wrong_axis','reconstructed_full','map_physics']]])
    out+=[table(['조건','관측 혼합 이력의 목표 축','재구성 후 목표 축','재구성 후 다른 축','재구성 후 전체 출력','후보 쌍의 물리 효과'],rows),
    '재구성한 목표 축은 여섯 조건 모두에서 기존 혼합 이력 축의 평균 오차보다 낮았다. 새 조합 T2의 짝지은 차이 −0.050 A는 95% 구간 [−0.103, +0.004] A로 0을 포함했다. 나머지 다섯 조건의 기술용 구간은 개선 방향이었다. 재구성한 전체 출력을 비교하면 모든 조건에서 목표 축보다 더 정확했다. 특히 새로운 조합에서 물리 효과 0.001 A, 전체 출력 1.125 A, 목표 축 1.680 A의 차이가 났다. 이 결과는 원인별 비교 이력을 구성하는 기술적 성과와, 내부 축이 고유한 메커니즘임을 설명하는 주장을 분리한다.',
    '## 5. 라벨 선택을 실제 예측 손실 감소량으로 학습한 결과',
    '추가 라벨 3개를 얻었을 때 예측 MAE가 얼마나 줄어드는지 추정했다. 기존 발견 자료 2,048원본에서 5개 분할을 만들었다. 고정된 Transformer 인코더의 ridge 판독기에 각 후보의 사실 라벨을 먼저 반영하고, 3개 개입 라벨을 더했을 때 별도 대리 분포(D2·D3·D4)의 검증 MAE가 변한 양을 정밀 행렬 갱신으로 계산했다. 이 값을 관측 특징 또는 내부 특징을 추가한 회귀로 예측해 새 후보를 정렬했다. 과거 발견 자료의 개입 라벨과 대리 분포 1,152개의 사실 라벨은 점수 학습을 위한 추가 배경 정보다. 무작위 방법은 이 배경 라벨이 필요 없다.',
    '각 후보군에서 819개를 고르고 2,457개 추가 라벨을 얻은 뒤 같은 Transformer를 200회 업데이트했다. 비율 유지 방법은 3개 원인쌍과 4개 명령 수준으로 구성한 12개 셀에 후보군 비율대로 배정했다. 최종 4,096원본은 후보군과 분리했다. 미관측 평균은 T2, T3, T4를 같은 비중으로 집계했다.']
    rows=[]
    for key,name in anames.items():
        d=a.query('method==@key').groupby('mode')[['T1','T2','T3','T4','ood']].mean();k=cost.query('method==@key')
        c=ac.query('mode=="fixed" and method==@key and ref=="random"')
        rows.append([name,f(d.loc['fixed','ood']),f(d.loc['online','ood']),f(d.loc['cold','ood']),f(d.loc['fixed','T2']),f(d.loc['fixed','T4']),band(c.iloc[0].pool_lo,c.iloc[0].pool_hi) if len(c) else '기준',str(int(c.iloc[0].winning_pools))+'/6' if len(c) else '기준'])
    out+=[table(['표본 선택','200회 MAE','시간 일치, 점수 학습 완료','시간 일치, 점수 학습 포함','새 조합 T2','센서 열화 T4','200회 무작위 대비 구간','무작위를 앞선 후보군'],rows),
    '효용 점수에 내부 정보를 추가한 선택의 미관측 MAE는 0.877 A, 관측값만 쓴 효용 선택은 0.931 A, 균등 무작위는 0.767 A였다. 각각 6개 후보군 중 1개에서 무작위를 앞섰다. 기존 관측 점수는 T2에서 0.638 A로 무작위 0.688 A보다 정확했지만 T4에서는 0.929 A 대 0.841 A로 열세였다. 학습에 노출됐을 수 있는 물리 궤적의 우연 중복도 검사했다. 후보군과 기존 주요 학습 자료의 모든 상태를 보수적으로 비교해 배터리 파라미터·용량·지시값 일정이 모두 같은 T1 99개와 T4 96개를 더 제외했다. 미관측 MAE는 무작위 0.773 A, 내부 효용 선택 0.884 A, 관측 효용 선택 0.936 A로 순서가 유지됐다.',
    '새 효용 점수의 교차 분할 Spearman 상관은 관측 정보에서 0.225~0.364, 내부 정보 추가 시 0.236~0.382였다. 점수가 학습한 한 원본의 ridge 판독기 개선량과 819원본을 동시에 이용한 전체 Transformer 재학습의 이득은 서로 다른 양이다. 관측된 결과는 이 차이의 영향을 시사하지만, 배치 간 중복성과 최적화기의 기여를 따로 계량하지 않았다.',
    '각 시드·후보군에서 한 스레드로 무작위 경과시간을 3회 측정해 중앙값을 예산으로 사용했다. 18개 예산의 중앙값은 약 1.50초였다. 모든 방법에 공통인 후보 사실 자료 준비는 따로 기록했고, 선택 점수 계산·추가 라벨 생성·학습·최종 추론은 예산에 넣었다. 저장한 25회 간격 체크포인트 중 추론을 끝낼 수 있는 가장 늦은 것을 채점했다. 적격 체크포인트가 없을 때의 수치는 이미 존재하는 수정 전 모델로 돌아간 값이다. 추가 발견·보정 전체 절차 중 측정 가능한 점수 학습 시간을 더한 cold 수치는 보수적인 비용 하한이다. 실제 운영에서 이 비용을 분산시키는 횟수는 별도 결정이다. 6개 후보군 단위의 짝지은 재표집 구간을 제시했고 3개 시드를 독립 표본으로 불리지 않았다.',
    '## 6. 최종 판단',
    '현장 예측에서 유지할 결과는 영국 가정용 충전의 테이퍼 규칙이다. JPL의 사이트 제외 조건부 보정과 Caltech에서의 지시값 신뢰성 진단도 적용 조건이 명확하다. 미국과 영국 전체를 위한 단일 학습 모델 우위, 실제 장애 원인 분류 정확도, 운영 비용 절감은 이 시험의 측정 범위 밖이다.',
    '연구 기여는 물리적으로 구성한 비교 이력이 혼합 원인 효과 추정을 어디에서 개선하는지, 그리고 관측만으로 방향을 정할 수 없는 경우를 수치화한 것이다. 법칙 변화와 일부 추가 센서 조건이 목표 포함률을 충족하지 못했고 일부 조건은 넓은 구간을 대가로 높은 포함률을 달성했다. 모델 내부 축의 고유성이나 분포 변화에서의 95% 보장은 주장하기 어렵다.',
    '이번 예산과 예측 목적에는 균등 무작위 라벨 선택이 가장 낮은 전체 미관측 오차와 낮은 계산비용을 함께 기록했다. 새 효용 선택기는 연구 가설에 대한 음성 결과로 보존한다.',
    '### 검증과 근거 자료',
    f'재현 패키지에는 설계 고정본, 시드·세션·시간 분할, 전류와 효과의 개별 예측, 보정량, 구간 집계, 선택된 원본, 시간별 체크포인트 기록, 새 계산을 다시 수행하는 코드가 있다. 기존 모의 평가와의 중복 검사에서 새로 등록한 {audit["distinct_registered_new_roots"]:,}개 원본 ID가 서로 분리됐다. 미국 이전 최종 3,209세션과의 교집합은 0이었다. 현장 출력은 결과값을 제거하고 다시 예측해 일치함을 확인했다. 물리 추정은 숨은 파라미터와 정답을 제거해 다시 실행했고, BMS 값을 변경해도 40분·80분 관측 전용 결과가 변하지 않았다. JPL의 사이트 제외 예측기를 처음부터 다시 적합한 결과는 저장된 예측과 최대 3.6×10⁻¹⁵ A 차이였다. 시드 17과 후보군 1개에서 균등 무작위와 내부 효용 방법을 각각 200회 다시 학습한 결과는 네 시험 패널 모두 저장 예측과 일치했다. 시뮬레이터의 선형 테이퍼 분기는 기존 연속 ACN 적분과 최대 '+f'{cal["engine_max_A"]:.2e} A 차이였다.',
    '미국 현장 데이터와 충전 시뮬레이터의 근거 문서. [ACN-Data](https://ev.caltech.edu/dataset) · [고정 공개 스냅숏](https://github.com/tongxin-li/ACN-Data-Static/tree/abb7cf15cc7108913e965d4375cc7270d532b65f) · [ACN-Sim 배터리 모델](https://acnportal.readthedocs.io/en/latest/acnsim/models.html)',
    '영국 계측 필드·보고 주기·표본 설계의 근거 문서. [National Grid Electric Nation](https://commercial.nationalgrid.co.uk/electric-nation-data) · [Meter Value and Allocation Data](https://connecteddata.nationalgrid.co.uk/dataset/a33247f4-e48e-49f1-ae4e-75e8448bb31c/resource/0f33e5d6-2aec-4a75-b24e-19b3692c7900/download/data-explanation-meter-values.pdf)',
    '반사실 부분 식별과 예측 구간의 방법론적 근거. [Zhang, Tian and Bareinboim, ICML 2022](https://proceedings.mlr.press/v162/zhang22ab.html) · [Angelopoulos and Bates, 2023](https://doi.org/10.1561/2200000101) · [Geiger et al., Distributed Alignment Search](https://proceedings.mlr.press/v236/geiger24a.html)']
    folder=HOME/'delivery';folder.mkdir(exist_ok=True)
    (folder/'Physical_Causal_Followup_Experiments_KO.md').write_text('\n\n'.join(out)+'\n')
if __name__=='__main__':main()
