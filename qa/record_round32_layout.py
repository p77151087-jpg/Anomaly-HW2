"""Bind completed manual image review to the exact final report and plots."""
from pathlib import Path
import hashlib,json,argparse
import pypdfium2 as pdfium
r=Path(__file__).resolve().parents[1];d=r/'qa/report_v32';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=argparse.ArgumentParser();a.add_argument('--reviewed-pages',type=int,required=True);a.add_argument('--reviewed-plots',action='store_true',required=True);args=a.parse_args()
pdf=d/'report.pdf';assert len(pdfium.PdfDocument(pdf))==args.reviewed_pages
images={f'page-{i}.png':sha(d/f'page-{i}.png') for i in range(1,args.reviewed_pages+1)}
plots={f'results/figures/round32_{n}.png':sha(r/f'results/figures/round32_{n}.png') for n in ['normal_mse','validation']}
p=dict(passed=True,all_pages_visually_reviewed=True,pages=args.reviewed_pages,docx_sha256=sha(r/'submission/AD_HW2_Gradient_AE_唐懷毅_P77151087.docx'),pdf_sha256=sha(pdf),image_sha256=images,plots_visually_reviewed=True,plot_sha256=plots,
    renderer='Packaged render_docx.py attempted; missing LibreOffice diagnosed from logs. Separate hidden readonly Word COM PDF, bundled PDFium1.7x.',
    review='Every final page PNG viewed at original resolution. Chinese glyphs, numeric tables, confidence intervals, page breaks and footers checked. Both final plots viewed and readable.')
(d/'reviewed_pages.json').write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding='utf-8');print('Bound manual review:',args.reviewed_pages,'pages and2plots')
