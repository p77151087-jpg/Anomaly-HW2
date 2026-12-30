"""Render task-owned PDF pages using bundled PDFium."""
from pathlib import Path
import pypdfium2 as pdfium
ROOT=Path(__file__).resolve().parents[1]
directory=ROOT/'qa/report_v22'
document=pdfium.PdfDocument(directory/'report.pdf');texts=[]
for i,page in enumerate(document):
    page.render(scale=1.7).to_pil().save(directory/f'page-{i+1}.png')
    texts.append(f'PAGE {i+1}\n'+page.get_textpage().get_text_range())
# A repair can reduce pagination; remove only stale task-owned page images.
for image in directory.glob('page-*.png'):
    number=int(image.stem.split('-')[-1])
    if number>len(document):
        resolved=image.resolve()
        assert resolved.parent==directory.resolve() and ROOT.resolve() in resolved.parents
        image.unlink()
(directory/'extracted.txt').write_text('\n\n'.join(texts),encoding='utf-8')
print('Rendered',len(document),'pages')
