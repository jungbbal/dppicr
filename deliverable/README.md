# dp_picr 결과 묶음 (2026-12-22)

| 파일 | 내용 |
|---|---|
| REPORT.pdf / REPORT.html | 결과 보고서 (그림 내장, 부록에 방법·전체 표). 읽기 시작점 |
| REPORT.md | 같은 보고서의 마크다운 원본 (그림은 figs/ 참조) |
| REPORT_methods.md | 실제로 돌린 방법 + 사전 등록 선택 규칙 |
| EXPERIMENT_DESIGN.md | 실험 전 설계 문서 (게이트, 그리드, 자원 계획) |
| tables.md | analysis.py가 생성한 전체 표 (Table 0–5, 게이트 JSON) |
| picr_variants.md | PICR 사전학습 변형 비교표 + 선택 결과 |
| figs/ | fig_success_mass, fig_modes, fig_mhat, fig_pca, fig_jump |
| results_json/ | 모든 수치의 원본: eval_*.json (행×seed), picr*/rma*/rmareg*.json (컨텍스트 추정기), gates_*.json |
| paper/ | 논문용 벡터 PDF 그림 5장 + table_main.tex + README.md (집계 규칙, seed, 검증 로그). `python3 paper_figs.py`로 재생성 |

코드·데이터·평가 결과: https://github.com/jungbbal/dppicr (README에 그림별 명령, seed, 행별 config). 체크포인트(runs/)는 로컬 `2027/dp_picr/`에만 있다. 재현 절차는 REPORT.md §7.
