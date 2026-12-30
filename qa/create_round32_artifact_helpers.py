"""Prepare new artifact helpers, keeping prior rounds and controls unchanged."""
from pathlib import Path
import json
r=Path(__file__).resolve().parents[1]
for source,target in [('scripts/make_round31_plots.py','scripts/make_round32_plots.py'),('qa/check_round31_notebook.py','qa/check_round32_notebook.py'),('qa/render_round31_pdf.py','qa/render_round32_pdf.py'),('qa/record_round31_layout.py','qa/record_round32_layout.py'),('qa/build_round31_package.py','qa/build_round32_package.py'),('qa/check_round31_artifacts.py','qa/check_round32_artifacts.py'),('qa/evaluate_round31_seed42.py','qa/evaluate_round32_seed42.py')]:
    s=(r/source).read_text(encoding='utf-8').replace('round31','round32').replace('Round31','Round32').replace('optimization_v31','optimization_v32').replace('report_v31','report_v32').replace('archive/round30','archive/round31').replace('Round30 ZIP','Round31 ZIP')
    s=s.replace('vae_v31','gradient_v32').replace('preflight_vae31','preflight_gradient32').replace('AD_HW2_VAE','AD_HW2_Gradient_AE').replace('README_VAE','README_Gradient_AE')
    if 'plots' in source:
        s=s.replace("NAMES=['Spatial AE','Weak KL VAE','Strong KL VAE'];DIRS=['spatial_ae','vae_weak','vae_strong']","NAMES=['FP32 MSE','Weak gradient','Strong gradient'];DIRS=['fp32_mse','gradient_weak','gradient_strong']")
        s=s.replace("history=read(DATA/f'{DIRS[j]}_seed{seed}/history.json')", "history=read((ROOT/'results/optimization_v30' if j==0 else DATA)/f'{DIRS[j]}_seed{seed}/history.json')")
        s=s.replace('Round 31 normal','Round 32 normal')
    if 'package' in source:
        start=s.index("names += ['qa/archive_round32_preflight_attempt.py'");end=s.index('names += [p.relative',start)
        s=s[:start]+"names += ['qa/evaluate_round32_seed42.py','qa/record_round32_layout.py']\n"+s[end:]
        s=s.replace('==6','==4').replace('最新第31輪','最新第32輪').replace('同架構AE、弱KL及強KL小型VAE共六個新模型','四個多尺度梯度AE新模型，沿用第30輪兩個FP32 MSE對照').replace('第1至30輪','第1至31輪')
        s=s.replace('six audited new AE models','four audited new AE models')
    if 'artifacts' in source:
        start=s.index("    attempt=ROOT/'qa/round32_preflight_attempt1'");end=s.index("    for n,h in {**p['source_sha256']",start)
        s=s[:start]+s[end:]
        s=s.replace("['spatial_ae','vae_weak','vae_strong']","['gradient_weak','gradient_strong']").replace("'VAE'","'梯度'")
        start=s.index("    nb=read(")
        s=s[:start]+'''    for seed in [42,123]:
        folder=ROOT/f'results/optimization_v30/fp32_mse_seed{seed}';result=read(folder/'training_result.json')
        assert result['checkpoint_sha256']==sha(folder/'last.pt') and result['history_sha256']==sha(folder/'history.json')
        checkpoint_sha256[(folder/'last.pt').relative_to(ROOT).as_posix()]=sha(folder/'last.pt')
''' +s[start:]
        s=s.replace('==6','==4')
        s=s.replace('neural_training=True,\n', 'neural_training=True,new_neural_models=4,retained_controls=2,\n')
    (r/target).write_text(s,encoding='utf-8')
evidence=dict(tier='Tier2 Verify with source fallback',project='C-e68890e5a4a7e5b088e6a188-Anomaly-HW2',generation='2026-10-04T14:11:24Z',nodes=2,edges=1,
    graph_search=dict(pattern='.*(train|loss|Student|teacher|residual|geometry|quantile|wavelet|swa).*',total=0,has_more=False),coverage='Evidence paths no_recorded_issue but freshness not_tracked; root scope0entries. Not evidence of complete source coverage.',
    source_fallback='Exact retained experiment/evaluator/auditor sources read. Active Python/config literals searched for Sobel,Scharr,gradient matching,Charbonnier,Laplacian,heteroscedastic,whitening and averaging,excluding archive/submission/reference. No exhaustive project-wide absence claim.',
    bounded_scope='New normal-only Compact AE Sobel loss,retained FP32 controls,nested geometry validation,independent dense-mask audit and task-specific artifacts.',
    new_sources=['gradient_v32.py','qa/preflight_gradient32.py','scripts/check_round32.py','scripts/run_round32.py'],
    retained_sources=['contractive_v30.py','hw2.py','ssim_v24.py','scripts/check_round25.py','scripts/check_round31.py','ae_dropout_v12.py','multiscale_hw2.py','patchkernel_hw2.py','roi_residual_hw2.py'],
    limitation='Tiny stale/untracked graph cannot establish call-chain completeness. Material evidence is direct source plus frozen hashes and independent numerical/mask recomputation. No subagents used.')
(r/'qa/round32_graph_evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
print('Created new Round32 artifact helpers.')
