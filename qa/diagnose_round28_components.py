"""Post-hoc candidate localization only; no fitting, selection or parameter changes."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/optimization_v28'
rows=[]
for seed in [42,123]:
    for arm in [0,1,2,3]:
        entries=json.loads((OUT/f'components_{seed}_{arm}.json').read_text(encoding='utf-8'))
        distances=[];matched=eligible=normal_candidates=normal_images=0
        for entry in entries:
            candidates=[c for c in entry['components'] if c['area']>=12 and c['elongation']>=1.5];eligible+=len(candidates)
            if not entry['defective']:
                normal_candidates+=len(candidates);normal_images+=bool(candidates);continue
            if candidates:
                distance=min(float(np.linalg.norm(np.asarray(c['center'])-entry['label_geometry']['center'])) for c in candidates)
                distances.append(distance);matched+=int(distance<=10)
        rows.append(dict(training_seed=seed,arm=arm,eligible_components=eligible,normal_eligible_components=normal_candidates,normal_images_with_eligible_candidate=normal_images,
            defects_matched_within10=matched,out_of_defects=150,median_nearest_distance=float(np.median(distances)) if distances else None,p90_nearest_distance=float(np.quantile(distances,.9)) if distances else None))
proof=dict(purpose='Post-hoc diagnosis only; not used for calibration, selection or any parameter change. Eligible area>=12 and elongation>=1.5; nearest candidate center within10px of weak label center.',rows=rows,official_test_loaded=False)
(OUT/'posthoc_component_diagnosis.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(proof,ensure_ascii=False))
