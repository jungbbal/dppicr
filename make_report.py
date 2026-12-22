"""Build the deliverable: REPORT.html (figures embedded as base64, tables + methods as
appendices), REPORT.pdf (headless Chrome), a flat deliverable/ folder and a zip next to it.
Usage: python3 make_report.py            (re-run after every REPORT.md / analysis.py update)
"""
import base64, datetime, pathlib, re, shutil, subprocess, sys, zipfile
import markdown

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "deliverable"
STAMP = datetime.date.today().isoformat()

CSS = """
body{font-family:"Noto Sans CJK KR","Noto Sans KR","Noto Sans",sans-serif;max-width:1100px;margin:28px auto;padding:0 20px;
     line-height:1.55;color:#222;font-size:14px;word-break:keep-all}
h1{font-size:22px;border-bottom:2px solid #333;padding-bottom:6px} h2{font-size:18px;margin-top:34px;border-bottom:1px solid #bbb;padding-bottom:3px}
h3{font-size:15px;margin-top:24px}
table{border-collapse:collapse;margin:10px 0 16px;font-size:12px;width:100%}
th,td{border:1px solid #ccc;padding:3px 6px;text-align:right;vertical-align:top} th{background:#f1f1f1} td:first-child,th:first-child{text-align:left}
img{max-width:100%;display:block;margin:14px auto 4px} p>img+em, .cap{display:block;text-align:center;font-size:12px;color:#555;margin-bottom:16px}
code{background:#f4f4f4;padding:1px 4px;border-radius:3px;font-size:12px} pre{background:#f4f4f4;padding:10px;overflow-x:auto;font-size:11.5px}
pre code{background:none;padding:0}
.appendix h2{page-break-before:always}
@media print{ body{font-size:11.5px;max-width:none;margin:0} table{font-size:9.5px} pre{font-size:9px} h2{page-break-after:avoid} img{page-break-inside:avoid;max-height:95vh} }
@page{size:A4;margin:14mm 12mm}
"""

def embed_images(md_text: str, base: pathlib.Path) -> str:
    def rep(m):
        alt, src = m.group(1), m.group(2)
        f = (base / src)
        if not f.exists():
            return m.group(0)
        b64 = base64.b64encode(f.read_bytes()).decode()
        return f'<img src="data:image/png;base64,{b64}" alt="{alt}"><span class="cap">{alt}</span>'
    return re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", rep, md_text)

def md2html(text: str) -> str:
    return markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])

def build_html():
    report = (HERE / "REPORT.md").read_text()
    tables = (HERE / "results" / "tables.md").read_text()
    variants = (HERE / "results" / "picr_variants.md").read_text()
    methods = (HERE / "REPORT_methods.md").read_text()
    body = md2html(embed_images(report, HERE))
    app = ('<div class="appendix">'
           + md2html("## 부록 A. 방법 상세 (REPORT_methods.md)\n\n" + re.sub(r"^# .*\n", "", methods).replace("\n## ", "\n### "))
           + md2html("## 부록 B. 전체 표 (results/tables.md)\n\n" + re.sub(r"^# .*\n", "", tables).replace("\n## ", "\n### "))
           + md2html("## 부록 C. PICR 사전학습 변형 (results/picr_variants.md)\n\n" + variants.replace("\n## ", "\n### ").replace("## PICR", "### PICR"))
           + "</div>")
    title = re.search(r"^# (.*)$", report, re.M).group(1)
    html = f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body>{body}{app}</body></html>'
    (HERE / "REPORT.html").write_text(html)
    return HERE / "REPORT.html"

def build_pdf(html: pathlib.Path):
    pdf = HERE / "REPORT.pdf"
    for exe in ("google-chrome", "chromium", "chromium-browser"):
        if shutil.which(exe):
            cmd = [exe, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                   f"--print-to-pdf={pdf}", f"file://{html}"]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if pdf.exists() and pdf.stat().st_size > 10_000:
                return pdf
            print(f"[{exe}] rc={r.returncode}\n{r.stderr[-800:]}", file=sys.stderr)
    print("PDF not produced", file=sys.stderr)
    return None

def build_bundle(pdf):
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "figs").mkdir(parents=True)
    (OUT / "results_json").mkdir()
    for f in ["REPORT.md", "REPORT.html", "REPORT_methods.md"]:
        shutil.copy(HERE / f, OUT / f)
    if pdf:
        shutil.copy(pdf, OUT / "REPORT.pdf")
    shutil.copy(ROOT / "EXPERIMENT_DESIGN.md", OUT / "EXPERIMENT_DESIGN.md")
    shutil.copy(HERE / "results" / "tables.md", OUT / "tables.md")
    shutil.copy(HERE / "results" / "picr_variants.md", OUT / "picr_variants.md")
    for f in sorted((HERE / "figs").glob("fig_*.png")):
        shutil.copy(f, OUT / "figs" / f.name)
    for f in sorted((HERE / "results").glob("*.json")):
        shutil.copy(f, OUT / "results_json" / f.name)
    paper = HERE / "figs" / "paper"
    if paper.exists():
        (OUT / "paper").mkdir()
        for f in sorted(paper.iterdir()):
            if f.suffix in (".pdf", ".tex", ".md") and not f.name.startswith("preview"):
                shutil.copy(f, OUT / "paper" / f.name)
    readme = f"""# dp_picr 결과 묶음 ({STAMP})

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
"""
    (OUT / "README.md").write_text(readme)
    zpath = ROOT / f"dp_picr_results_{STAMP}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                z.write(f, f"dp_picr_results/{f.relative_to(OUT)}")
    return zpath

if __name__ == "__main__":
    html = build_html()
    pdf = build_pdf(html)
    zpath = build_bundle(pdf)
    print("html", html, html.stat().st_size // 1024, "KB")
    print("pdf ", pdf, (pdf.stat().st_size // 1024 if pdf else 0), "KB")
    print("zip ", zpath, zpath.stat().st_size // 1024, "KB")
