"""Identify changed report pages for visual review; preserve earlier page QA."""
from pathlib import Path
import json
from PIL import Image,ImageChops
ROOT=Path(__file__).resolve().parents[1]
current=ROOT/'qa/report_v9'
old=ROOT/'qa/report_v8'
pages=sorted(current.glob('page-*.png'),key=lambda p:int(p.stem.split('-')[-1]))
assert len(pages)>=25
unchanged=[];changed=[]
for page in pages:
    number=int(page.stem.split('-')[-1])
    earlier=old/page.name
    if number<=22 and earlier.exists():
        a=Image.open(page).convert('RGB');b=Image.open(earlier).convert('RGB')
        identical=a.size==b.size and ImageChops.difference(a,b).getbbox() is None
        if identical:unchanged.append(number);continue
    changed.append(number)
result={'pages':len(pages),'pixel_identical_to_previously_inspected_pages':unchanged,
        'pages_requiring_visual_review':changed,'visually_reviewed':False}
(current/'layout_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
