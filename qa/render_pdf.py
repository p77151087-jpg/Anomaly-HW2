from pathlib import Path
import pypdfium2 as pdfium

directory = Path(__file__).resolve().parent / 'report_v18'
document = pdfium.PdfDocument(directory / 'report.pdf')
for stale in directory.glob('page-*.png'):
    number = int(stale.stem.split('-')[-1])
    if number > len(document):
        assert stale.resolve().parent == directory.resolve()
        stale.unlink()
texts = []
for i, page in enumerate(document):
    page.render(scale=1.7).to_pil().save(directory / f'page-{i+1}.png')
    texts.append(f'PAGE {i+1}\n' + page.get_textpage().get_text_range())
(directory / 'extracted.txt').write_text('\n\n'.join(texts), encoding='utf-8')
print('Rendered', len(document), 'pages')
