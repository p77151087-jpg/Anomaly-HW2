"""Render the task-owned Test supplement PDF for visual review."""
from pathlib import Path
import pypdfium2 as pdfium
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'qa/report_cwssim_test'
pdf=pdfium.PdfDocument(OUT/'report.pdf');texts=[]
for i,page in enumerate(pdf):
    page.render(scale=1.7).to_pil().save(OUT/f'page-{i+1}.png')
    texts.append(f'PAGE {i+1}\n'+page.get_textpage().get_text_range())
(OUT/'extracted.txt').write_text('\n\n'.join(texts),encoding='utf-8')
print('Rendered Test supplement pages:',len(pdf))
