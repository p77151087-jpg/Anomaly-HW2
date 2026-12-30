from pathlib import Path
import json,sys,zipfile,xml.etree.ElementTree as ET
sys.stdout.reconfigure(encoding='utf-8')
r=Path(__file__).resolve().parents[1];read=lambda p:json.loads(p.read_text(encoding='utf-8'))
with zipfile.ZipFile('C:/成大專案/AI 異常偵測作業/2026_AD_Homework.pptx') as z:
    requirements=[]
    for i in range(7,12):
        root=ET.fromstring(z.read(f'ppt/slides/slide{i}.xml'));paragraphs=[''.join(x.text or '' for x in p.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}t')) for p in root.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}p')]
        requirements.append(dict(slide=i,text='\n'.join(paragraphs)))
    (r/'qa/final_hw2_requirements.json').write_text(json.dumps(requirements,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(requirements,ensure_ascii=False,indent=2))
for name in ['compact_fullres/test.json','optimization_v3/test.json','optimization_v4/test.json','multiscale_v4/nested_cv.json','multiscale_v4/nested_repeat.json']:
    v=read(r/'results'/name);print(name,list(v))
    for k,x in v.items():
        if any(t in k for t in ['reconstruct','loss','metric','out_of_fold']):print(k,x)
for config in ['sample_baseline','compact_mse','compact_lower_lr','compact_wider','compact_l1','compact_relu','compact_shallower','compact_fullres','sample_fullres','sample_fullres_sigmoid']:
    v=read(r/f'results/{config}/result.json');print(config,v['config'],v['parameters'],v['best_epoch'],v['validation_normal_metrics'],v['calibration']['selected']['f1'])
print('MODEL SOURCES',list(read(r/'results/optimization_v4/frozen_selection.json')['source_sha256']))
for path in [r/'reference/AITCM_F1score_Accuracy.ipynb',r/'reference/AITCM_Loss.ipynb']:
    nb=read(path);print('SAMPLE',path.name)
    for c in nb['cells']:
        for out in c.get('outputs',[]):
            text=''.join(out.get('text',[]))
            if any(s in text.lower() for s in ['f1','accuracy','loss','test_error']):print(text[-1800:])
