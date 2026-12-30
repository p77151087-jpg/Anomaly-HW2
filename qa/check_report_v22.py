"""Compare existing pages with visually reviewed round21; gate changed pages."""
from pathlib import Path
import json,hashlib
from PIL import Image,ImageChops
ROOT=Path(__file__).resolve().parents[1];current=ROOT/'qa/report_v22';old=ROOT/'qa/report_v21'
pages=sorted(current.glob('page-*.png'),key=lambda p:int(p.stem.split('-')[-1]));assert len(pages)>=55
unchanged=[];changed=[]
for page in pages:
    number=int(page.stem.split('-')[-1]);earlier=old/page.name
    if number<=52 and earlier.exists():
        a=Image.open(page).convert('RGB');b=Image.open(earlier).convert('RGB')
        if a.size==b.size and ImageChops.difference(a,b).getbbox() is None:unchanged.append(number);continue
    changed.append(number)
result=dict(pages=len(pages),pixel_identical_to_previously_inspected_pages=unchanged,pages_requiring_visual_review=changed,visually_reviewed=False,
    page_png_sha256={str(i):hashlib.sha256(p.read_bytes()).hexdigest() for i,p in enumerate(pages,1)})
(current/'layout_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
