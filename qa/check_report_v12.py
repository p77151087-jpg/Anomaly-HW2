"""Identify new pages and preserve visual QA of pixel-identical prior pages."""
from pathlib import Path
import json
from PIL import Image, ImageChops
ROOT = Path(__file__).resolve().parents[1]
current = ROOT / 'qa/report_v12'; old = ROOT / 'qa/report_v11'
pages = sorted(current.glob('page-*.png'), key=lambda p: int(p.stem.split('-')[-1]))
assert len(pages) >= 31
unchanged = []; changed = []
for page in pages:
    number = int(page.stem.split('-')[-1]); earlier = old / page.name
    if number <= 28 and earlier.exists():
        a = Image.open(page).convert('RGB'); b = Image.open(earlier).convert('RGB')
        if a.size == b.size and ImageChops.difference(a, b).getbbox() is None:
            unchanged.append(number); continue
    changed.append(number)
result = dict(pages=len(pages), pixel_identical_to_previously_inspected_pages=unchanged,
              pages_requiring_visual_review=changed, visually_reviewed=False)
(current / 'layout_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result))
