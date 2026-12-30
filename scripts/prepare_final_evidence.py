"""Curate measured evidence and the adopted model for the two-file submission."""
from pathlib import Path
import json,hashlib,shutil
r=Path(__file__).resolve().parents[1];d=r/'qa/final_assets';d.mkdir(parents=True,exist_ok=True)
read=lambda p:json.loads(p.read_text(encoding='utf-8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
frozen=read(r/'results/optimization_v4/frozen_selection.json')
for n,h in frozen['source_sha256'].items():assert sha(r/n)==h,n
for n,h in frozen['checkpoint_sha256'].items():assert sha(r/'results'/n)==h,n
names=['sample_baseline','compact_mse','compact_lower_lr','compact_wider','compact_l1','compact_relu','compact_shallower','compact_fullres','sample_fullres','sample_fullres_sigmoid']
experiments=[]
for name in names:
    v=read(r/f'results/{name}/result.json')
    experiments.append({k:v[k] for k in ['config','parameters','best_epoch','train_metrics','validation_normal_metrics']}|dict(validation_pixel_metrics=v['calibration']['selected']))
denoising={}
for seed in [42,123]:
    v=read(r/f'results/denoise_seed{seed}/training_result.json');denoising[str(seed)]={k:v[k] for k in ['settings','best_epoch','parameters','validation_normal','train_normal','criterion']}
v3=read(r/'results/optimization_v3/test.json');v4=read(r/'results/optimization_v4/test.json')
stages=[dict(name='Compact AE 與像素門檻',f1=read(r/'results/compact_fullres/test.json')['pixel_metrics']['f1']),dict(name='區域與橢圓後處理',f1=read(r/'results/optimization_v2/test.json')['pixel_metrics']['f1']),dict(name='三 AE 與幾何校正',f1=v3['pixel_metrics']['f1']),dict(name='尺寸正規化與候選篩選',f1=v4['pixel_metrics']['f1'])]
later={}
for version in [30,31,32]:
    v=read(r/f'results/optimization_v{version}/verification.json');assert v['passed'] and not v['adopt_candidate']
    later[str(version)]=dict(adopt_candidate=False,official_test_loaded=False,primary=[x for x in v['rows'] if x['arm']=='primary'])
evidence=dict(author='唐懷毅',student_id='P77151087',dataset='DAGM Class8',date='2026-10-16',
    assignment=dict(source='2026_AD_Homework.pptx',sha256=sha(Path('C:/成大專案/AI 異常偵測作業/2026_AD_Homework.pptx')),slides=read(r/'qa/final_hw2_requirements.json'),target_pixel_f1=.96,required_formats=['docx','ipynb or py']),
    split=dict(neural_training_normal=800,validation_normal=200,validation_defective=150,test_normal=1000,test_defective=150,image_size=512,seed=42),
    experiments=experiments,denoising=denoising,formal_config=frozen['config'],formal_test=v4,
    test_reconstruction=dict(each_model=v3['reconstruction_each_model'],mean_output_diagnostic=v3['reconstruction_mean_output'],disclosure='Same3neural checkpoints in rounds3and4. Mean reconstruction is a diagnostic,not the RMS3 anomaly detector.'),
    stages=stages,cross_validation={name:read(r/f'results/multiscale_v4/{name}.json') for name in ['nested_cv','nested_repeat']},
    recent_experiments=later,official_test_evaluation_rounds=5,original_sample_output=dict(pixel_f1=.06940302081655222,accuracy=.9945644887288412,limitation='Original Sample saved output; different data loading/split/threshold conventions,not a controlled head-to-head comparison.'),
    environment=read(r/'results/environment.json'),checkpoint_sha256=frozen['checkpoint_sha256'],source_sha256=frozen['source_sha256'],
    limitations='Repeated Train validation and5official Test comparisons; not an untouched independent benchmark. Weak Train ellipse labels supervise geometry/filter. Pixel F1 .885501 is below.96. No new training or Test evaluation during final packaging.')
(d/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
(d/'fixed_config.json').write_text(json.dumps(frozen['config'],indent=2),encoding='utf-8')
shutil.copy2(r/'qa/final_hw2_requirements.json',d/'requirements.json')
shutil.copy2(r/'results/optimization_v4/test_per_image.json',d/'test_per_image.json')
splits=read(r/'results/splits.json');rows=splits['validation_normal']+splits['validation_defective'];samples=[]
for index in [0,200,201]:
    record=rows[index];image=d/f'sample_{index}.png';shutil.copy2(r/record['image'],image)
    mask=None
    if record['mask']:
        mask=f'sample_{index}_mask.png';shutil.copy2(r/record['mask'],d/mask)
    samples.append(dict(validation_index=index,original_image=record['image'],defective=record['defective'],image=image.name,mask=mask,split='official Train reserved validation example,not Test'))
(d/'samples.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2),encoding='utf-8')
print('Curated recorded evidence,3frozen checkpoints and3Train demo images. No Test evaluated.')
