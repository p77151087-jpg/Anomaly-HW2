"""Rasterize every page of the final homework report for visual QA."""
from pathlib import Path
import pypdfium2 as pdfium

out = Path(__file__).resolve().parent / 'report_final'
pdf = pdfium.PdfDocument(out / 'report.pdf')
texts = []
for i, page in enumerate(pdf):
    page.render(scale=1.7).to_pil().save(out / f'page-{i+1}.png')
    texts.append(f'PAGE {i+1}\n' + page.get_textpage().get_text_range())
(out / 'extracted.txt').write_text('\n\n'.join(texts), encoding='utf-8')
print('Rendered final report pages:', len(pdf))
