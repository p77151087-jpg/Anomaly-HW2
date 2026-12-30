"""Render every task-owned Round31 PDF page with bundled PDFium."""
from pathlib import Path
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'qa/report_v31'


def main():
    pdf = pdfium.PdfDocument(OUT / 'report.pdf')
    texts = []
    for index, page in enumerate(pdf):
        page.render(scale=1.7).to_pil().save(OUT / f'page-{index + 1}.png')
        texts.append(f'PAGE {index + 1}\n' + page.get_textpage().get_text_range())
    (OUT / 'extracted.txt').write_text('\n\n'.join(texts), encoding='utf-8')
    print('Rendered Round31 supplement pages:', len(pdf))


if __name__ == '__main__':
    main()
