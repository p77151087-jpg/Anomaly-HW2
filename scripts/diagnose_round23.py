"""Post-experiment component diagnostics; never used for fitting or selection."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import cwssim_v23 as new

new.guard();p=new.prepare();v=new.v2.read(new.OUT/'verification.json');assert v['passed']
rows=[]
for j,w in enumerate(new.WEIGHTS):
    entries=new.v2.read(new.OUT/f'components_{j}.json');raw=new.v2.read(new.OUT/f'raw_{j}.json')
    matched=0;offset=[];short=[];long=[];normal_raw=0
    for e in entries:
        if not e['defective']:
            normal_raw+=bool(e['components']);continue
        k=e.get('diagnostic_nearest_component')
        if k is None:continue
        c=e['components'][k];label=e['label_geometry'];distance=float(np.linalg.norm(np.asarray(c['center'])-label['center']))
        if distance<=10:
            matched+=1;offset.append(distance)
            if label['axes'][0]>0:short.append(c['axes'][0]/label['axes'][0])
            if label['axes'][1]>0:long.append(c['axes'][1]/label['axes'][1])
    rows.append(dict(weight=w,raw_pixel_f1=raw['pixel_metrics']['f1'],normal_images_with_raw_components=normal_raw,
        matched_defective_images_within10=matched,total_defective=150,median_center_offset=float(np.median(offset)) if offset else None,
        median_raw_short_over_weak_label=float(np.median(short)) if short else None,median_raw_long_over_weak_label=float(np.median(long)) if long else None,
        zero_label_axis_ratios_excluded=matched-min(len(short),len(long))))
new.hw2.write_json(new.OUT/'diagnosis.json',dict(passed=True,source_sha256=new.sha(__file__),rows=rows,
    diagnosis_only_not_selection=True,weak_label_geometry_not_precise_defect_boundary=True,official_test_loaded=False))
print(json.dumps(rows),flush=True)
