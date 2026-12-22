# dppicr — Physics-grounded context for diffusion policies under unseen payload mass

430.758 Generative Diffusion Models (2026 가을) 미니프로젝트. Diffusion Policy [Chi et al., 2023]를 2-D 점질량 + 숨겨진 질량 과제에서 재현하고, 정책에 주는 컨텍스트 z를 **PICR**(FiLM-DeLaN + contrastive, 물리 구조)로 만들 때와 **RMA**식 회귀로 만들 때 보지 못한 질량(2–4 kg)으로 얼마나 연장되는지 비교했다.

**결과 보고서: [REPORT.pdf](REPORT.pdf)** (한국어, 그림 내장). 방법 상세는 [REPORT_methods.md](REPORT_methods.md), 실험 전 설계는 [deliverable/EXPERIMENT_DESIGN.md](deliverable/EXPERIMENT_DESIGN.md), 전체 표는 [results/tables.md](results/tables.md).

## 한 줄 요약

- 재현: Diffusion Policy는 좌/우 두 모드를 유지하고, MSE-BC는 모드를 평균해 92 %가 장애물에 충돌한다.
- ID 범위(0.5–2 kg)에서 PICR z 정책은 Oracle(참 질량)과 동급(95–100 %), 컨텍스트 없는 정책은 0 %.
- 제안서의 핵심 가설("PICR z는 질량 방향으로 계속 연장되고 회귀 z는 포화")은 기본 PICR(InfoNCE 포함)에 대해 기각. 원인은 InfoNCE 항이며, InfoNCE-off PICR은 4 kg까지 직선으로 연장된다. 다만 구조 없는 회귀기도 같은 정도로 연장되므로 "물리 구조 덕분"이라고는 말할 수 없다.
- 닫힌 루프 OOD 성공률: Oracle 46 % 〉 PICR(InfoNCE off) 35 % 〉 고정 회귀기 23 % 〉 기본 PICR / RMA 어댑터 0–1 % (3 seed × 100 episodes). 병목은 z가 아니라 정책이다.

## 구성

| 경로 | 내용 |
|---|---|
| `sim.py`, `expert.py` | 점질량 동역학(exact ZOH, 장애물, 노이즈), casadi NMPC 전문가 |
| `gen_demos.py`, `gen_excite.py`, `gates_g2.py` | 데모 / 가진(excitation) 데이터 생성, 식별 가능성 게이트 |
| `picr.py`, `train_picr.py`, `picr_variants.py` | PICR 컨텍스트 인코더 + FiLM-DeLaN 사전학습, 변형 비교 |
| `rma.py`, `train_rma.py`, `train_rmareg.py` | RMA 어댑터(Conv1d, Kumar et al. 2021)와 고정 회귀기 |
| `dp.py`, `train_dp.py`, `evaluate.py`, `sweep.sh` | Diffusion Policy / MSE-BC 학습, 평가, 실행 스크립트 |
| `analysis.py`, `make_report.py`, `paper_figs.py` | 표·그림·보고서 생성 |
| `data/` | 생성된 데모·가진 데이터 (14 MB, 재생성 가능) |
| `results/` | 평가 요약 `eval_*.json`, rollout `traj_*.npz`, `tables.md` |
| `figs/`, `deliverable/` | 그림, 제출용 묶음(보고서·표·JSON·논문용 벡터 그림) |
| `third_party/cdelan/` | PICR 코드 중 사용한 부분만 그대로 복사 (아래 참조) |

학습된 체크포인트(`runs/`, 625 MB)는 저장소에 넣지 않았다. 표·그림·보고서는 `results/`에 들어 있는 평가 결과만으로 다시 만들 수 있다.

## 설치

python 3.8, PyTorch 2.4.1 (CUDA)에서 테스트했다. RTX 4090 1장 기준 전체 실험 약 7 GPU-h.

```
pip install -r requirements.txt
source env.sh        # PYTHONPATH에 이 폴더와 third_party/ 추가
```

## 재현

```
source env.sh
python3 gen_demos.py 1000 ; python3 gen_excite.py ; python3 gen_excite.py ood ; python3 gates_g2.py
python3 train_picr.py --seed S [--infonce 0]        # PICR 사전학습 (S = 0,1,2)
bash sweep.sh A ; bash sweep.sh B                   # 정책 학습 (60k step, 4 병렬)
bash sweep.sh R ; bash sweep.sh E                   # RMA 어댑터, 평가 (wait_rma.sh / wait_eval.sh는 순차 대기 버전)
python3 picr_variants.py ; python3 analysis.py      # 표/그림
python3 make_report.py                              # REPORT.html/pdf, deliverable/, zip
python3 paper_figs.py                               # 논문용 벡터 PDF 그림 + table_main.tex
```

학습 없이 표와 그림만 다시 만들려면 마지막 세 줄만 실행하면 된다. 추가 실험 행(PICR InfoNCE-off 정책, 고정 회귀기 정책)의 정확한 명령은 REPORT.md §7.

## 외부 코드

- `third_party/cdelan/`: PICR(https://jungbbal.github.io/PICR/) 패키지에서 `models/context.py`, `models/delan.py`, `models/utils.py`, `training/context_losses.py` 네 파일을 수정 없이 복사했다. 인코더와 FiLM-DeLaN 코어는 이 코드의 클래스를 그대로 쓰고(robot_dof = 2), 재구현한 부분은 없다.
- `rma_baseline`: RMA 어댑터(`rma.py`)가 쓰는 `rma_baseline.models.rma_pred` / `config`는 연구실 내부 코드라 저장소에 포함하지 않았다. `train_rma.py`와 `evaluate.py --zsrc rma`를 돌리려면 해당 패키지를 `third_party/rma_baseline/`에 두면 된다. 나머지(PICR, Oracle, 고정 회귀기, BC 행)는 없이도 실행된다.

## 라이선스

MIT (third_party/ 아래 파일은 원 저작자의 조건을 따른다).
