"""Render the task-owned Round24 PDF supplement with bundled PDFium."""
from pathlib import Path
import pypdfium2 as pdfium
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'qa/report_v24'
pdf=pdfium.PdfDocument(OUT/'report.pdf');texts=[]
for i,page in enumerate(pdf):
    page.render(scale=1.7).to_pil().save(OUT/f'page-{i+1}.png');texts.append(f'PAGE {i+1}\n'+page.get_textpage().get_text_range())
(OUT/'extracted.txt').write_text('\n\n'.join(texts),encoding='utf-8');print('Rendered Round24 supplement pages:',len(pdf))
