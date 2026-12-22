# dppicr — Physics-grounded context for diffusion policies under unseen payload mass

430.758 (002) Topics in Signal Processing · Generative Diffusion Models, 2026 가을, 미니프로젝트 (Track F).
Diffusion Policy [Chi et al., 2023]를 2-D 점질량 + 숨겨진 질량 과제에서 재현하고, 정책에 주는 컨텍스트 z를 **PICR**(FiLM-DeLaN + contrastive, 물리 구조)로 만들 때와 **RMA**식 회귀로 만들 때 학습 범위 밖 질량(2–4 kg)으로 얼마나 연장되는지 비교했다.

**결과 보고서: [REPORT.pdf](REPORT.pdf)** (한국어, 그림 내장, 부록에 방법·전체 표). 방법 상세 [REPORT_methods.md](REPORT_methods.md), 실험 전 설계 [deliverable/EXPERIMENT_DESIGN.md](deliverable/EXPERIMENT_DESIGN.md), 전체 표 [results/tables.md](results/tables.md), 과제 보고서용 그림·표 [figs/paper/](figs/paper/).

## 한 줄 요약

- 재현: Diffusion Policy는 좌/우 두 모드를 유지하고, MSE-BC는 모드를 평균해 92 %가 장애물에 충돌한다.
- 학습 범위(0.5–2 kg)에서 PICR z 정책은 Oracle(참 질량)과 동급(95–100 %), 컨텍스트 없는 정책은 0 %.
- 제안서의 핵심 가설("PICR z는 질량 방향으로 계속 연장되고 회귀 z는 포화")은 기본 PICR(InfoNCE 포함)에 대해 기각. 원인은 InfoNCE 항이고, InfoNCE-off PICR은 4 kg까지 직선으로 연장된다. 다만 구조 없는 회귀기도 같은 정도로 연장되므로 "물리 구조 덕분"이라고는 말할 수 없다.
- 닫힌 루프 OOD 성공률: Oracle 46 % 〉 PICR(InfoNCE off) 35 % 〉 고정 회귀기 23 % 〉 기본 PICR / RMA 어댑터 0–1 % (3 seed × 100 episodes). 병목은 z가 아니라 정책이다.

## 설치

python 3.8, PyTorch 2.4.1 (CUDA 12.1), RTX 4090 1장에서 실행했다.

```
pip install -r requirements.txt
source env.sh                 # PYTHONPATH에 이 폴더와 third_party/ 추가
```

저장소에는 코드, 생성 데이터(`data/`, 14 MB), 모든 평가 결과(`results/eval_*.json`, `traj_*.npz`), 그림, 보고서가 들어 있다. 학습된 체크포인트(`runs/`, 625 MB)는 넣지 않았다. **아래 "그림별 명령"은 체크포인트 없이 `results/`만으로 실행된다.** 학습부터 다시 하려면 "전체 재현"을 따른다.

## 그림별 명령 (one command per figure)

모두 `source env.sh` 후 이 폴더에서 실행. 입력은 `results/eval_*.json`, `results/traj_*.npz`, `results/picr*/rma*/rmareg*.json`이고, 출력은 결정적이다(같은 입력이면 PNG가 byte 단위로 같다).

| 어디에 | 그림 / 표 | 파일 | 명령 |
|---|---|---|---|
| REPORT §2 | 질량 구간별 성공률 | `figs/fig_success_mass.png` | `python3 analysis.py --fig success_mass` |
| REPORT §2 | 재현: MSE-BC / DP / Oracle 궤적과 모드 | `figs/fig_modes.png` | `python3 analysis.py --fig modes` |
| REPORT §3 | 컨텍스트에서 읽은 m̂ vs 참 질량 | `figs/fig_mhat.png` | `python3 analysis.py --fig mhat` |
| REPORT §3 | z의 ID-PC1 투영 | `figs/fig_pca.png` | `python3 analysis.py --fig pca` |
| REPORT §4 | 1→3 kg 점프 후 컨텍스트와 거리 | `figs/fig_jump.png` | `python3 analysis.py --fig jump` |
| REPORT §1–3, 부록 B | Table 0–5, 게이트 | `results/tables.md` | `python3 analysis.py --tables` |
| REPORT 부록 C | PICR 사전학습 변형 비교 + 선택 | `results/picr_variants.md` | `python3 picr_variants.py` |
| 과제 보고서 Fig. 1 | OOD 궤적 3패널 (No context / RMA / PICR) | `figs/paper/fig_paths_course.pdf` | `python3 paper_figs.py --fig paths_course` |
| 과제 보고서 Fig. 2 | 성공률 vs 질량 + PC1 | `figs/paper/fig_success_pca_course.pdf` | `python3 paper_figs.py --fig success_pca_course` |
| 과제 보고서 Table 1 | 4행 요약표 | `figs/paper/table_course.tex` | `python3 paper_figs.py --table` |
| 보조 그림 | pca_course, ood_success, ood_success_course, summary_course, outcomes_course, jump | `figs/paper/fig_<NAME>.pdf` | `python3 paper_figs.py --fig <NAME>` |
| 전체 | 위 보고서 그림 5장 + 표 전부 | | `python3 analysis.py` |
| 전체 | 과제 보고서 세트 + 검증 로그 (Table 1·2의 모든 셀을 JSON에서 재계산해 `tables.md`와 대조) | `figs/paper/README.md` | `python3 paper_figs.py` |
| 보고서 | REPORT.html / REPORT.pdf / deliverable/ / zip | | `python3 make_report.py` (PDF는 headless Chrome 필요) |

## 고정 seed

| 단계 | seed | 비고 |
|---|---|---|
| 데모 1,000 에피소드 (`gen_demos.py`) | 에피소드 i의 환경 seed = i; 질량·좌우 추첨 rng 123 | 게이트 G0/G1 에피소드는 10000+i / 20000+i |
| 가진 데이터 (`gen_excite.py`) | 7 (ID, 1,000 ep) / 8 (OOD, 300 ep) | PICR·고정 회귀기 사전학습 전용 |
| PICR 사전학습, 정책 학습, 고정 회귀기 | 0, 1, 2 (`torch.manual_seed` + numpy) | seed마다 PICR → 정책 → 평가가 한 세트 |
| RMA 어댑터 (`train_rma.py`) | 0, 1, 2; phase-2 rollout 5000+s (ID), 6000+s (OOD) | |
| 평가 (`evaluate.py`) | 에피소드 seed 777, 조건당 100 에피소드 | 모든 행·seed에서 같은 에피소드 집합 |
| 과제 보고서 궤적 그림 | seed 0, 처음 40 에피소드 | |

## 모든 보고 수치의 config

- **행 → 명령.** Table 1–5와 모든 그림의 행은 아래 명령으로 만든 체크포인트와 평가 JSON에서 나온다 (S = 0, 1, 2; inj = concat | film). 실제로 실행한 명령 전문은 [logs/cmds_A.txt](logs/cmds_A.txt) (None, Oracle, BC), [cmds_B.txt](logs/cmds_B.txt) (PICR), [cmds_Bn.txt](logs/cmds_Bn.txt) (PICR InfoNCE-off), [cmds_reg.txt](logs/cmds_reg.txt) (고정 회귀기), [cmds_picr_var.txt](logs/cmds_picr_var.txt) (PICR 변형), [cmds_proj.txt](logs/cmds_proj.txt) (진단), 그리고 [wait_rma.sh](wait_rma.sh) / [wait_eval.sh](wait_eval.sh) (RMA 어댑터와 모든 평가).

| 행 | 학습 | 평가 (`results/eval_<tag>.json`) |
|---|---|---|
| MSE-BC (state only) | `train_dp.py --arch bc --z none --seed S --steps 15000` | `evaluate.py --policy runs/bc_none_na_sS.pt --conds id --tag bc_none_sS` |
| None (state only) | `train_dp.py --z none --seed S --steps 60000` | `evaluate.py --policy runs/dp_none_na_sS.pt --tag none_sS` |
| Oracle m, inj | `train_dp.py --z oracle --inject inj --seed S --steps 60000` | `evaluate.py --policy runs/dp_oracle_inj_sS.pt --tag oracle_inj_sS` |
| RMA z, inj | `train_rma.py --policy runs/dp_oracle_inj_sS.pt --seed S --tag inj_sS` | `evaluate.py --policy runs/dp_oracle_inj_sS.pt --zsrc rma --adapter runs/rma_inj_sS.pt --tag rma_inj_sS` |
| RMA-z frozen regressor, inj | `train_rmareg.py --seed S` → `train_dp.py --z rmareg --inject inj --seed S --steps 60000` | `evaluate.py --policy runs/dp_rmareg_inj_sS.pt --tag rmareg_inj_sS` |
| PICR z, inj | `train_picr.py --seed S` → `train_dp.py --z picr --inject inj --seed S --steps 60000` | `evaluate.py --policy runs/dp_picr_inj_sS.pt --tag picr_inj_sS` |
| PICR z (InfoNCE off), inj | `train_picr.py --seed S --infonce 0 --tag _nonce` → `train_dp.py --z picr --inject inj --seed S --steps 60000 --picr_ckpt runs/picr_nonce_sS.pt --tag _nonce` | `evaluate.py --policy runs/dp_picr_inj_nonce_sS.pt --tag picrnonce_inj_sS` |
| Table 3 stale-z 열 | 위 정책 그대로 | 같은 명령에 `--conds jump --stale --tag <row>_stale_sS` |
| Table 0 / 부록 C (PICR 변형, no-z 코어) | `train_picr.py --seed S [--film_limit 0.3|1.0 --film_T 3.0 --tag ...] [--no_z]` | `results/picr*_sS.json` (학습 스크립트가 기록) |
| 게이트 G0/G1, G2 | `EXPERT_W_DU=0.05 python3 gen_demos.py 1000`, `python3 gates_g2.py` | `results/gates_G0_G1.json`, `results/gates_G2.json` |
| §5 z 노이즈 민감도 (σ = 0.03 → 71 %) | Oracle FiLM s0 그대로 | `evaluate.py --policy runs/dp_oracle_film_s0.pt --zsrc oracle_noise:0.03 --tag oraclenoise0.03_film_s0` (σ 0.1, 0.3도 같은 식) |
| G5 사전점검 (10k step) | `train_dp.py --z oracle --inject film --seed 0 --steps 10000 --tag _g5d` (앞선 시도 _g5/_g5b 8k, _g5c 30k step; BC는 `--arch bc --z none --steps 15000 --tag _g5`) | `results/eval_g5d_oracle_film.json` 등 `eval_g5*.json` |

- **하이퍼파라미터**는 각 스크립트의 argparse 기본값이고 명령에 적힌 것만 바꿨다. 정책: 60k step, batch 256, AdamW 1e-4, DDPM 100 / DDIM 10, T_o 2 · T_p 16 · T_a 8, EMA 0.999 (`dp.py`, `train_dp.py`). PICR: 30 epoch, batch 512, lr 1e-3, InfoNCE 0.1 (off 행은 0), KL 1e-4, FiLM limit 1 · T 1 (`train_picr.py`). RMA 어댑터: 1,000 on-policy 에피소드, 행동 노이즈 σ 2, 30 epoch (`train_rma.py`). 고정 회귀기: 30 epoch (`train_rmareg.py`). 전문가: Δu 페널티 0.05 (`EXPERT_W_DU`), 상수는 `common.py`.
- **기계가 뽑은 기록.** 모든 체크포인트는 학습 시 argparse 전체를 저장하고(`args`), 모든 평가 JSON은 `_meta`(정책 파일, z 출처, 어댑터, stale 여부, 에피소드 수, seed)를 저장한다. `python3 dump_configs.py`가 이를 모아 [results/run_configs.md](results/run_configs.md)로 쓴다 (60개 체크포인트, 77개 평가 JSON, 저장소에 포함).

## 전체 재현 (학습부터)

```
source env.sh
EXPERT_W_DU=0.05 python3 gen_demos.py 1000 ; python3 gen_excite.py ; python3 gen_excite.py ood ; python3 gates_g2.py
for S in 0 1 2; do python3 train_picr.py --seed $S; python3 train_picr.py --seed $S --infonce 0 --tag _nonce; done
bash sweep.sh A ; bash sweep.sh B                   # 정책 학습 (60k step, 4개 병렬)
bash wait_rma.sh ; bash wait_eval.sh                # RMA 어댑터, 모든 평가 (또는 sweep.sh R ; sweep.sh E)
bash -c "$(cat logs/cmds_Bn.txt logs/cmds_reg.txt | tr '\n' ';')"   # 추가 행: InfoNCE-off 정책, 고정 회귀기 정책
python3 picr_variants.py ; python3 analysis.py ; python3 paper_figs.py ; python3 dump_configs.py
python3 make_report.py
```

컴퓨트: RTX 4090 1장. 본 실험 2026-12-20 22:40 → 12-21 01:28, 추가 행 09:47 → 11:00, GPU 벽시계 합계 약 4 h (동시 실행 job 시간을 합산하면 약 7 GPU-h, REPORT §7). 수업 예산 10 GPU-h 이내. 사전학습 모델은 쓰지 않았고 데이터는 모두 시뮬레이터에서 생성했다.

## 생성형 AI 사용 선언

- **도구.** Claude Code (Anthropic의 에이전트형 코딩 CLI), 모델 Claude Fable 5.1. 사용 기간 2026-12-20 ~ 12-22.
- **어떻게 썼나.** 사용자가 제안서(연구 질문, 가설, 비교할 행, 게이트, 10 GPU-h 예산)를 정하고 Claude Code에 다음을 지시했다: (1) 제안서에 따른 실험 설계 문서 작성, (2) 시뮬레이터·전문가·PICR/RMA/DP 학습·평가·분석 코드 작성, (3) 설계대로 실험을 밤새 자율 실행하고 아침까지 결과 보고서 작성, (4) 결과 검토 후 사용자가 결정한 추가 실험(InfoNCE-off 정책, 고정 회귀기 정책) 실행과 보고서 갱신, (5) 과제 보고서용 그림·표 생성, (6) 이 저장소 정리(README, 재현 명령, config 기록). 변형 선택 규칙과 게이트는 실행 전에 문서로 고정했다(REPORT_methods.md 마지막 절). 설계와 결과의 판단, 추가 실험 결정, 최종 검토는 사용자가 했다.
- **무엇을 만들었나.** `EXPERIMENT_DESIGN.md`, 이 저장소의 모든 `.py`/`.sh`, `REPORT.md`·`REPORT_methods.md` 본문 초안, 표·그림 생성 코드, 이 README. 보고서의 모든 수치는 코드가 `results/`의 JSON에서 계산한 것이고, 과제 보고서 Table 1·2의 모든 셀은 `paper_figs.py`가 JSON에서 독립적으로 재계산해 `tables.md`와 대조했다(검증 로그: `figs/paper/README.md`). AI가 본문에 직접 써넣은 수치는 없다.
- **사람이 쓴 외부 코드.** `third_party/cdelan/`(PICR 공개 코드)과 RMA 어댑터(`rma_baseline`, 아래 참조)는 생성형 AI가 아닌 기존 코드를 그대로 가져왔다.

## 외부 코드

- `third_party/cdelan/`: PICR(https://jungbbal.github.io/PICR/) 패키지에서 `models/context.py`, `models/delan.py`, `models/utils.py`, `training/context_losses.py` 네 파일을 수정 없이 복사했다. 인코더와 FiLM-DeLaN 코어는 이 코드의 클래스를 그대로 쓰고(robot_dof = 2), 재구현한 부분은 없다.
- `rma_baseline`: RMA 어댑터(`rma.py`)가 쓰는 `rma_baseline.models.rma_pred` / `config`는 연구실 내부 코드라 저장소에 포함하지 않았다. `train_rma.py`와 `evaluate.py --zsrc rma`를 돌리려면 해당 패키지를 `third_party/rma_baseline/`에 두면 된다. 나머지(PICR, Oracle, 고정 회귀기, BC 행)와 모든 그림·표 명령은 없이도 실행된다.

## 라이선스

MIT (third_party/ 아래 파일은 원 저작자의 조건을 따른다).
