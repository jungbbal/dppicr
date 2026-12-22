# 실험 설계 — Physics-Grounded Context for Diffusion Policies under Unseen Payload Mass

제안서: `RL_proposal-3.pdf` (430.758 Generative Diffusion Models, Track F).
작성일 2026-12-20. 이 문서는 "우리 자원으로 어떻게 돌릴 것인가"의 1차 설계안이다.

---

## 0. 결론 먼저

- **전부 이 머신에서 돌아간다.** RTX 4090 24 GB 1장, 32 코어, 125 GB RAM, 디스크 62 GB 여유.
  시스템 `python3` = 3.8.10, torch 2.4.1+cu121, numpy/scipy/matplotlib/h5py, casadi 3.6.7, cvxpy 1.5.2, mujoco 3.2.3.
  (`~/picr-venv`는 Python 3.10인데 torch가 없다 → 쓰지 않는다. diffusers 미설치, py3.8이라 설치도 비추 → DDPM/DDIM 스케줄러는 직접 쓴다. 30줄.)
- **PICR, RMA, 적응 프로토콜, latent 분석은 기존 코드에서 가져온다.** import 테스트 완료:
  `cdelan.models.delan.DeLaNCore(robot_dof=2, use_film=True)`, `cdelan.models.context.ContextEncoder`,
  `rma_baseline.models.rma_pred.RmaPredAdapter(in_dim=6, history_len=12)` 모두 동작.
- **새로 짜야 하는 것은 셋뿐이다.** (1) 2-D 점질량 시뮬 + 장애물 + MPC 전문가, (2) Diffusion Policy(1-D U-Net + DDIM 10 step) + MSE-BC, (3) 평가 하네스/게이트.
- **설계상 가장 중요한 결정 두 가지.**
  1. 질량이 "전략"을 바꾸게 만들기 위해 **입력 포화 |u| ≤ u_max**를 넣는다 (제안서의 risk "near-linear dynamics may hide differences"를 사전에 차단).
     돌리기 전에 **G1 게이트(잘못된 질량을 믿는 전문가가 실패하는가)**로 확인한다.
  2. 제안서의 핵심 가설 "PICR z는 질량 방향으로 계속 연장되고 RMA z는 포화한다"는 **가정이 아니라 측정 대상**으로 둔다.
     점질량에서는 DeLaN이 내놓는 H(z) ≈ m·I, g(z) ≈ (0, m g)이므로 **m̂ = tr(H)/2 를 직접 읽어** 0.5–4 kg 전 구간에서 m̂ vs m 을 그린다. PCA보다 훨씬 직접적인 외삽 증거다.
- **주의할 선행 결과**: Franka 체크포인트 `ours_sl0`의 `3_latent/results/ours_s0/oodsep.log`를 보면 OOD(2–3 kg) z를 ID PC1에 투영했을 때 ρ = −0.20, AUC(3 vs 2 kg) = 0.29로 **연장되지 않았다**. 논문 본문(L4DC_v9.tex:712)의 "extend along the same direction"은 다른(최종) 체크포인트 기준. 즉 가설은 보장이 아니다. 깨지면 그대로 보고한다(제안서도 그렇게 썼다).

---

## 1. 기존 자원 → 재사용 지도

| 구성요소 | 위치 | 사용 방식 | 비고 |
|---|---|---|---|
| ContextEncoder (flatten window → μ, logvar, tanh bound) | `2027 L4DC/official/src/cdelan/models/context.py` | import | twolink 연구에서 DOF=2로 쓴 전례 |
| DeLaNCore + FiLMLayer (`scale = 1 + limit·T·tanh(γ(z)/T)`, zero-init) | `official/src/cdelan/models/delan.py` | import | **film_modulation_limit=1.0** 권장(twolink). Franka 설정 0.3은 외삽 폭을 구조적으로 제한 |
| InfoNCE(episode / mass positives), proportional RSA | `official/src/cdelan/training/context_losses.py` | import | 헤드라인은 label-free episode positives |
| RMA 어댑터 (Linear embed → Conv1d (4,2),(3,1) → Linear) | `picr/rma_baseline/rma_baseline/models/rma_pred.py` | import, head → R⁴ | Kumar et al. 공개 코드 구조 그대로 |
| 토이 벤치 템플릿 (Ours/BlackBox/Fixed/Rma rows, RK4 rollout, feature standardize + finite-diff qdd, RSA) | `picr/studies/twolink/{model,train,splice,evaluate}.py` | 복사 후 수정 | 가장 가까운 선행물. DESIGN/REPORT.md의 교훈(적분기 일치, 여기 참조) |
| 적응 프로토콜 (A 질량 윈도우에 B 프레임이 한 스텝씩 들어옴; junction은 시뮬로 연속) | `twolink/splice.py` | 복사 | 1→3 kg 점프 실험의 뼈대 |
| 적응 시간 정의 t_converge (z가 목표 cloud 2σ 안에 들어와 머무는 시각), stale-z 대조 | `cdelan/analysis/z_id_ood.py` | 재구현(30줄) | |
| PCA/Spearman/AUC, "OOD를 ID PC1에 투영 → 순서 유지?" | `cdelan/analysis/z_pca_mass.py`, `picr-l4dc2027/scripts/pid_goalhold/z_ood_sep.py` | 재구현 | 제안서의 "PCA of z against mass" 지표 |
| 논문 레시피 (latent 4, history 12, InfoNCE 0.1, KL 1e-4, EMA 0.999, cosine lr 3e-4) | `official/configs/ours_s0.yaml` | 참고 | |
| MPC 전문가 | casadi(ipopt) / cvxpy(OSQP) 설치됨 | 신규 | |
| Diffusion Policy | 없음 | 신규 ~300줄 | `lecun/LaDiWM`의 DiT는 과함; Chi et al. CNN 축소판을 쓴다 |

PYTHONPATH: `official/src` 와 `picr/rma_baseline` 두 개만 추가하면 된다 (`env.sh`로 고정).

---

## 2. 과제 설계: 질량이 "중요"하게

### 2.1 동역학과 환경 (초기값; G1 게이트로 확정)

| 항목 | 값 | 이유 |
|---|---|---|
| 상태 s | (x, y, ẋ, ẏ) ∈ R⁴, goal 고정 (0, 2.0) | 재현 실험의 양봉(bimodality)이 가장 깨끗함 |
| 동역학 | m ẍ = u − b ẋ − m g ŷ, g = 9.81, b = 0.5 | 제안서 그대로. b는 **알려진 상수**(숨겨진 건 m뿐) |
| dt / T | 0.05 s / 5 s (100 step) | 12-step 윈도우 = 0.6 s |
| 입력 포화 | **u_max = 50 N (성분별)** | 4 kg 중력 39.2 N → 여유 10.8 N, 0.5 kg → 여유 45 N. 무거우면 **더 일찍 감속, 더 넓게 회피**해야 함 → 질량이 경로 형태를 바꿈 |
| 장애물 | 원, 중심 (0, 1.0), 반지름 0.3 | 좌/우 두 모드 |
| 시작 | (0, 0) + N(0, 0.05²) | 모드 선택이 시작점에 결정되지 않도록 작게 |
| 관측 노이즈 | σ_pos 1 mm, σ_vel 1 cm/s | 무노이즈면 12-step 최소제곱이 "두 번째 oracle"이 됨(twolink 교훈). 작은 노이즈가 amortized 추정의 존재 이유 |
| 적분기 | 시뮬과 PICR rollout **동일**(선형계이므로 exact ZOH discretization 권장) | twolink에서 Euler/RK4 불일치가 실험을 먹었음 |
| 성공 | ‖p_T − goal‖ < 0.1 m ∧ ‖v_T‖ < 0.1 m/s ∧ 무충돌 | 충돌 = 장애물 중심 거리 < r |

### 2.2 질량 조건

| 조건 | m | 에피소드 |
|---|---|---|
| 학습 | U[0.5, 2] | 1,000 demo |
| ID 평가 | U[0.5, 2] | 100 |
| OOD 평가 | U[2, 4], bin별 보고(2–2.5 / 2.5–3 / 3–3.5 / 3.5–4) | 100 |
| 점프 | 1 → 3 kg at t = 1.0 s (장애물 통과 전; 계획이 바뀌어야 함) | 100 |
| (여유 시) 역점프 | 2 → 0.5 kg | 100 |

모든 변형은 **같은 에피소드 시드**(시작점, m, 노이즈)를 공유 → paired 비교, 에피소드 단위 bootstrap CI.

---

## 3. 전문가와 데이터

### 3.1 MPC 전문가 (m을 안다)
- casadi/ipopt NMPC, horizon N = 30 (1.5 s), 비용 = 목표 거리² + 속도² + 입력², 제약 = 입력 박스 + 원형 장애물 ‖p_k − c‖² ≥ (r + 0.05)².
- 모드: 에피소드마다 side ∈ {L, R} 50/50 추첨 → 그 쪽으로 돌아가는 초기 추정치를 warm-start (국소 최적이 그 쪽에 머묾).
- 비용: 100 step × 1,000 ep = 1e5 NLP(크기 30). ipopt 5–20 ms → 32 코어 병렬 10–30분.
- 대안(실패 시): side 고정 반평면 corridor 제약으로 QP화(cvxpy/OSQP). 보수적이지만 수 분.

### 3.2 데이터셋 세 가지
| 셋 | 용도 | 내용 |
|---|---|---|
| **demos** | DP/MSE-BC 학습, Oracle | 1,000 ep, (s, u, m, side, u_sat) 기록 |
| **excite** | PICR 사전학습 | 1,000 ep, 부드러운 랜덤 입력(OU/Fourier, 20 step마다 재샘플, twolink 방식), m ~ U[0.5, 2]. **전문가 행동 스타일로 m을 맞추는 지름길(policy shortcut) 차단** |
| **on-policy** | RMA phase 2 | phase-1(Oracle) DP를 true z로 굴린 rollouts + 액션 노이즈. RMA 원 논문의 방식 |

왜 셋을 나누나: 테스트 때 컨텍스트 윈도우는 **정책 자신의 u**로 채워진다. 전문가 u만으로 학습한 인코더는 분포 이동을 겪는다. PICR는 "동역학을 배운다"는 주장답게 excitation으로, RMA는 원 방식대로 on-policy로 각자 해결 → 이 차이 자체가 방법 차이의 일부이므로 보고서에 명시.

---

## 4. 모델

### 4.1 Diffusion Policy (재현; Chi et al. 2023 CNN)
- T_o = 2, T_p = 16, T_a = 8. 전역 조건 = flatten(s_{t−1}, s_t) (8-d) [+ z].
- ConditionalUnet1D: down dims (64, 128, 256), kernel 5, GroupNorm 8, step embedding 64 → 약 1.5–2.5 M 파라미터 (제안서 ~2M).
- DDPM 100 step, squaredcos_cap_v2, ε-prediction, EMA 0.999, AdamW 1e-4, batch 256, 액션 정규화 u/u_max ∈ [−1, 1].
- 학습 길이: 20분/run 목표로 step 수를 측정 후 고정(예상 50–60k step).
- 추론: DDIM 10 step, 8 step마다 재계획.
- **MSE-BC**: 같은 입력 → 16×2 액션 청크, MLP 3×512 (파라미터 수 보고). 재현 지표: 성공률, **모드 비율**(동일 시작점 100 ep 중 좌/우), 충돌률.

### 4.2 컨텍스트 변형 (z ∈ R⁴; 윈도우 = 최근 12 step의 (s, u) → 12×6 = 72-d, + 유한차분 가속도 채널 옵션)

| 변형 | z의 출처 | 주입 | 역할 |
|---|---|---|---|
| None | — | — | 하한 |
| Oracle | z = μ_ψ(m), μ는 DP와 공동학습되는 작은 MLP (RMA phase 1) | FiLM | 상한 |
| RMA | 어댑터 φ(window) → ẑ, **μ_ψ(m)에 MSE 회귀**(phase 2, on-policy 데이터), 동결 | concat (제안서) **+ FiLM(추가)** | 베이스라인 |
| PICR | E_φ(window) → z, FiLM-DeLaN(dof 2) + InfoNCE로 excite 데이터에서 사전학습, 동결, z = μ | FiLM (제안서) **+ concat(ablation)** | 제안 |

- 제안서의 RMA 표기 "regressed to privileged mass": m을 회귀한 뒤 μ(m)을 통과시키는 것과 동치. z를 R⁴로 맞추기 위해 μ(m) 회귀로 구현. Oracle run이 RMA phase 1을 겸하므로 추가 비용 없음.
- **그리드 = 출처 × 주입 2×2 + None + Oracle = 6 설정 × 3 seed = 18 run.** 제안서의 5 설정에 RMA-FiLM 하나만 더해 "출처와 주입의 교락"을 깨끗하게 끊는다. 4090에서 1 GPU-h 추가.

### 4.3 PICR 세부 (twolink `model.py` 기반)
- 인코더: ContextEncoder(72(+24), hidden 256–512, latent 4, depth 2–3), 입력 채널별 표준화.
- 코어: DeLaNCore(robot_dof=2, hidden 128, latent 4, use_film, film_depth 2, **film_modulation_limit 1.0**, T 1–3). 점질량이라 Coriolis c ≈ 0은 학습으로 나와야 함(확인 지표).
- 감쇠 b: 알려진 상수로 식에 고정 (`ẍ = H⁻¹(u − b ẋ − g(z))`). 대안: softplus 대각 D(z) 학습.
- 손실: 8-step rollout(정규화) + InfoNCE(episode positives, λ 0.1, τ 0.1, 두 view ≥ 12 프레임 간격) + KL 1e-4. **헤드라인은 label-free** — 그러면 PICR는 특권 정보 m을 전혀 안 쓰고 RMA는 쓴다는 비대칭이 "덤"이 된다. G3에서 실패하면 논문 레시피(mass positives, `infonce_positives: mass`)로 전환하고 그 사실을 보고.
- **점질량 전용 판독**: m̂_H = tr(H(z))/2, m̂_g = g_y(z)/9.81. 0.5–4 kg 전 구간 m̂ vs m 산점도 + 기울기(1.0 = 무편향). 이것이 "z가 질량 방향으로 연장되는가"의 1차 증거. PCA PC1 지표도 병행(제안서 지표).

### 4.4 U-Net 주입 방식 정의 (정확히)
- **FiLM**: 각 ConditionalResidualBlock1D에서 기존 obs-FiLM 뒤에 `h ← (1 + limit·tanh(γ_ℓ z)) ⊙ h + limit·tanh(β_ℓ z)`, γ,β zero-init → 모든 변형이 step 0에서 None과 동일.
- **concat**: z를 obs 조건 벡터에 이어붙여 공유 cond-MLP로.
- 주의: Chi의 U-Net은 전역 조건 자체를 이미 FiLM으로 주입하므로 이 ablation은 "z 전용 선형 FiLM 경로" vs "공유 비선형 cond 인코더에 혼합"의 비교다. 효과는 작을 것으로 예상 → 2차 결과.

### 4.5 공짜 진단
- **stale-z**: 점프 후 z를 점프 전 값으로 동결 → 재식별이 기여하는 양.
- **classical LS**: 같은 12-step 윈도우에서 최소제곱 m̂ (학습 없음). 노이즈 하에서 얼마나 깨지는지 = amortized 추정의 존재 이유 확인(twolink 교훈).

---

## 5. 평가 지표

| 지표 | 정의 |
|---|---|
| 성공률 / 최종 오차 / 충돌률 | §2.1 |
| 모드 비율 | 재현 실험, 좌:우 |
| 적응 시간 t_z | 점프 후 z(또는 m̂)가 3 kg cloud의 2σ 밴드에 들어와 머무는 첫 시각 (`z_id_ood` 정의) |
| 적응 시간 t_beh | 점프 후 위치 오차가 임계 아래로 회복되는 시각 / 회복 성공률 |
| z–질량 구조 (ID) | Spearman(PC1, m), AUC(최경 vs 최중) |
| z–질량 구조 (OOD) | OOD 윈도우를 ID PC1에 투영 → Spearman(2–4 kg), AUC(3 vs 2 kg) (`z_ood_sep` 정의) |
| PICR 외삽 | m̂_H 기울기와 R² on 2–4 kg |
| RMA 포화 | ‖ẑ − μ(m)‖ on 2–4 kg, ẑ의 clipping 여부 |
| 통계 | 100 ep × 3 seed, 에피소드 paired bootstrap CI(B = 2000), mean ± std over seeds |

---

## 6. 게이트 (이 순서로, 각각 수 분; 통과 전에는 18-run 스윕 금지)

| 게이트 | 검사 | 통과 기준 | 실패 시 |
|---|---|---|---|
| **G0 전문가** | ID/OOD 성공, 모드 비율 | ID ≥ 99 %, OOD(2–4) ≥ 95 %, 모드 50 ± 10 % | u_max/horizon 조정 |
| **G1 질량이 중요한가** | m = 1을 믿는 전문가로 m = 3 몸체 제어(및 2 → 0.5), 100 ep | 성공 < 30 % (목표 < 10 %) | u_max ↓, g ↑, 2차 항력 추가(제안서 fallback). **G1 통과 전엔 아래 전부 무의미** |
| **G2 식별 가능성** | 12-step 윈도우 LS m̂ | 무노이즈 R² > 0.99; 노이즈/정책-u 윈도우에서 R² 보고 | 윈도우 길이/노이즈 조정 |
| **G3 PICR 사전학습** | 8-step rollout 오차, m̂_H | fixed-core(no z) 대비 ≫ 개선; ID Spearman(m̂, m) > 0.95; OOD 기울기 **측정** | mass-positive InfoNCE로 전환, film limit ↑, BasisDeLaNCore(cdelan에 있음; z에 선형인 H) 검토 |
| **G4 RMA 어댑터** | ẑ MSE(ID), OOD ẑ 거동 | ID MSE 작음; OOD 포화 여부 기록 | 어댑터 폭 ↑ (twolink처럼 용량 매칭) |
| **G5 DP 재현** | Oracle/None DP | ID 성공 ≥ 90 %; 소수 모드 ≥ 30 %; MSE-BC 충돌률 ≫ DP | step 수/EMA/정규화 점검, DDIM 10 vs DDPM 100 비교 |

---

## 7. 컴퓨트

| 단계 | run 수 | run당 | 합계 |
|---|---|---|---|
| demos 1,000 (NMPC, 32 코어) | 1 | 10–30 min CPU | 0.5 h CPU |
| excite 1,000 + on-policy rollouts | 1 | 1–3 min | — |
| PICR 사전학습 | 3 seed | ~5 min | 0.25 GPU-h |
| RMA 어댑터 | 3 seed | ~3 min | 0.2 GPU-h |
| DP 18 run + MSE-BC 3 run | 21 | ~20 min | 7 GPU-h |
| 평가 21 × 3 조건 × 100 ep (DDIM 10, 배치) | — | ~1 min | 0.5 GPU-h |
| **합계** | | | **≈ 8 GPU-h**; 4090에서 3개 병렬 → 벽시계 ~3 h |

제안서 예산 7 GPU-h / 10 과 부합(6 설정으로 늘린 것 포함).

---

## 8. 디렉토리 제안

```
dp_picr/
  env.sh                      PYTHONPATH += official/src, picr/rma_baseline
  sim/pointmass.py            동역학, 장애물, 노이즈, exact ZOH 적분
  expert/nmpc.py              casadi NMPC (side warm-start)
  data/gen_demos.py  gen_excite.py  gen_onpolicy.py      → data/*.npz
  context/picr.py             twolink/model.py 기반 (Ours/Fixed/BlackBox + m̂ 판독)
  context/rma.py              RmaPredAdapter(head→R⁴) + μ_ψ
  context/train_picr.py  train_rma.py
  policy/unet1d.py  diffusion.py(DDPM/DDIM)  train_dp.py  bc_mse.py
  eval/rollout.py  metrics.py  latent.py  adapt.py(splice)  make_table.py
  gates/g0_expert.py … g5_dp.py
  runs/  results/  figs/  DESIGN.md  REPORT.md
```

## 9. 일정 (4일)

1. **D1** 환경·시뮬·NMPC·데이터 3종 → G0, G1, G2. (G1이 핵심 분기점)
2. **D2** PICR/RMA 사전학습 → G3, G4; DP + MSE-BC 재현 → G5.
3. **D3** 18-run 스윕(3 병렬) + 평가.
4. **D4** 분석(m̂ 외삽, PCA, 적응 곡선, stale-z), 표/그림, 보고서.

## 10. 위험 (솔직한 목록)

1. **가설이 틀릴 수 있다.** Franka에서도 체크포인트에 따라 OOD z가 연장되지 않았다(§0). 점질량의 m̂_H로 깨끗하게 판정되고, 틀리면 "왜 출처가 중요하지 않았는가"를 보고(제안서 fallback 문구와 일치).
2. **FiLM 게이트는 포화 구조다.** `1 + limit·tanh(·)`; 2배 질량 외삽은 H가 2배가 되어야 한다. limit 1.0부터 시작, 필요 시 BasisDeLaNCore 비교(단, RMA 쪽과의 공정성 주의).
3. **피드백이 질량 차이를 흡수**(None이 ID에서 잘 될 수 있음). 입력 포화로 막고 G1로 확인.
4. **policy shortcut / 분포 이동**(§3.2). 데이터 3종 분리로 대응, 보고서에 명시.
5. **DP 학습 불안정**: 정규화·EMA 필수, DDIM 10 step 품질을 DDPM 100과 한 번 대조.
6. **인접 변형 차이가 작을 수 있다**(lab의 "ties" 교훈). paired CI 없이는 순위 주장 금지.
7. **Python 3.8**: torch 2.4.1이 마지막 지원 버전. 새 패키지 설치는 피하고 자체 구현.
