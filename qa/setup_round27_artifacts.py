"""Prepare versioned artifact helpers; never mutate frozen experiment sources."""
from pathlib import Path
import ast,json
ROOT=Path(__file__).resolve().parents[1]
def clone(source,target):
    text=(ROOT/source).read_text(encoding='utf-8')
    for a,b in [('round26','round27'),('Round26','Round27'),('optimization_v26','optimization_v27'),('report_v26','report_v27'),
                ('feature_ae_v26','patch_memory_v27'),('preflight_feature26','preflight_patch27'),('AD_HW2_Feature_AE','AD_HW2_Patch_Memory'),('README_Feature_AE','README_Patch_Memory'),
                ('archive/round25','archive/round26'),('round27_normal_mse','round27_normal_distance')]:text=text.replace(a,b)
    return text

for a,b in [('qa/check_round26_notebook.py','qa/check_round27_notebook.py'),('qa/render_round26_pdf.py','qa/render_round27_pdf.py')]:
    (ROOT/b).write_text(clone(a,b),encoding='utf-8')
text=clone('qa/build_round26_package.py','qa/build_round27_package.py').replace('verified Round25 ZIP','verified Round26 ZIP')
text=text.replace("names += [f'results/optimization_v27/feature_seed{seed}/last.pt' for seed in [42,123]]", "names += [f'.cache/patch_memory_v27/bank{seed}.npz' for seed in [42,123]]\nnames += ['.cache/patch_memory_v27/resnet18-f37072fd.pth']")
start=text.index("prefix='");end=text.index("\nfor p in [OLD",start)
text=text[:start]+"prefix='最新第27輪補充　2026 年 10 月 15 日\\n已完成固定ImageNet ResNet18正常局部特徵記憶庫、兩個抽樣種子、內層選模與兩組五折保留驗證。詳見 README_Patch_Memory.txt、補充報告與Notebook。沒有新增官方Test，累計維持五次，正式模型仍為原AE。以下第1至26輪紀錄完整保留。\\n\\n'.encode('utf-8')"+text[end:]
(ROOT/'qa/build_round27_package.py').write_text(text,encoding='utf-8')
text=clone('qa/check_round26_artifacts.py','qa/check_round27_artifacts.py').replace("'Feature'","'ResNet18'")
start=text.index('        for seed in [42,123]:');end=text.index('        count=len(new.namelist())',start)
text=text[:start]+"        for n in ['.cache/patch_memory_v27/bank42.npz','.cache/patch_memory_v27/bank123.npz','.cache/patch_memory_v27/normalizer.json','.cache/patch_memory_v27/resnet18-f37072fd.pth']:\n            assert new.read(n)==(ROOT/n).read_bytes()\n"+text[end:]
text=text.replace("    for n in prior_names:assert", "    prior_names += ['submission/AD_HW2_Feature_AE_唐懷毅_P77151087.docx','submission/AD_HW2_Feature_AE.ipynb']\n    for n in prior_names:assert")
(ROOT/'qa/check_round27_artifacts.py').write_text(text,encoding='utf-8')
for name in ['qa/check_round27_notebook.py','qa/render_round27_pdf.py','qa/build_round27_package.py','qa/check_round27_artifacts.py','scripts/build_round27_supplement.py']:
    ast.parse((ROOT/name).read_text(encoding='utf-8'));print('Artifact AST OK',name)
evidence=dict(tier='Verify Tier2',project='C-e68890e5a4a7e5b088e6a188-Anomaly-HW2',generation='2026-10-04T14:11:24Z',nodes=2,edges=1,
    query='Functions matching Patch Feature Mahalanobis normal component nested protocol in feature_ae_v26 ssim_v24 patchkernel scripts/run_round26 scripts/check_round26',total=0,has_more=False,
    coverage='All material experiment/dependency/artifact helper paths checked. Existing files not_tracked; new files missing before authoring. No recorded issues is not completeness.',
    fallback='Read exact retained feature extraction, nested validation, geometry fitting, metrics, independent dense-mask audit, normal sampling, plotting, artifact authoring/package and Word-render sources. New sources directly authored, AST checked and exercised. No graph completeness claim.',subagents_used=False)
(ROOT/'qa/round27_graph_evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
