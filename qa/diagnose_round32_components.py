"""Descriptive candidate-center support; never used to select loss or model."""
from pathlib import Path
import json,math,statistics
r=Path(__file__).resolve().parents[1];d=r/'results/optimization_v32';rows=[]
for seed in [42,123]:
    for arm in [0,1,2]:
        entries=json.loads((d/f'components_{seed}_{arm}.json').read_text(encoding='utf-8'));distances=[];normal_candidates=0
        for e in entries:
            if not e['defective']:normal_candidates+=len(e['components']);continue
            center=e['label_geometry']['center']
            distances.append(min((math.dist(c['center'],center) for c in e['components']),default=math.inf))
        finite=[x for x in distances if math.isfinite(x)]
        rows.append(dict(seed=seed,arm=arm,defects_with_candidate_within10=sum(x<=10 for x in distances),out_of_defects=150,median_nearest_center_distance=statistics.median(finite) if finite else None,defects_without_candidates=sum(not math.isfinite(x) for x in distances),raw_candidates_on200_normals=normal_candidates))
proof=dict(diagnostic_only=True,not_used_for_selection=True,official_test_loaded=False,rows=rows,limitation='Candidate center proximity to Train weak ellipse labels,not a pixel segmentation score or independent evaluation. Raw normal candidates can be rejected by the fixed geometry classifier.')
(d/'candidate_diagnostics.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(proof,ensure_ascii=False))
