"""Create new artifact helpers without touching prior outputs."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
for source,target in [('scripts/make_round30_plots.py','scripts/make_round31_plots.py'),('qa/check_round30_notebook.py','qa/check_round31_notebook.py'),('qa/render_round30_pdf.py','qa/render_round31_pdf.py'),('qa/build_round30_package.py','qa/build_round31_package.py'),('qa/check_round30_artifacts.py','qa/check_round31_artifacts.py')]:
    s=(ROOT/source).read_text(encoding='utf-8')
    s=s.replace('round29','round30').replace('Round29','Round30').replace('round30','round31').replace('Round30','Round31') if False else s.replace('round30','round31').replace('Round30','Round31').replace('round29','round30').replace('Round29','Round30')
    s=s.replace('optimization_v30','optimization_v31').replace('report_v30','report_v31').replace('Contractive_AE','VAE').replace('contractive_v30','vae_v31').replace('preflight_contractive30','preflight_vae31')
    s=s.replace("['FP32 MSE','Weak contractive','Strong contractive']","['Spatial AE','Weak KL VAE','Strong KL VAE']")
    s=s.replace("['fp32_mse','contractive_weak','contractive_strong']","['spatial_ae','vae_weak','vae_strong']").replace('Round 30 normal','Round 31 normal').replace('Contractive AE','Spatial VAE')
    if 'package' in source:
        start=s.index("names += ['scripts/check_round31_numerics.py'");end=s.index("names += [p.relative",start)
        s=s[:start]+"names += ['qa/archive_round31_preflight_attempt.py','qa/round31_preflight_attempt1/input_protocol.json','qa/round31_preflight_attempt1/note.json','qa/round31_preflight_attempt1/round31_training.log']\n"+s[end:]
        s=s.replace('最新第30輪','最新第31輪').replace('同精度MSE、較弱及較強Contractive AE','同架構AE、弱KL及強KL VAE').replace('第1至29輪','第1至30輪')
    if 'artifacts' in source:
        start=s.index('    amendment=');end=s.index("    for n,h in {**p['source_sha256']",start)
        s=s[:start]+s[end:]
        s=s.replace(",'收縮'",",'VAE'")
        s=s.replace(",'scripts/check_round31_numerics.py','scripts/run_round31_verified.py'",'')
    (ROOT/target).write_text(s,encoding='utf-8')
evidence=dict(tier='Verify with direct-source fallback',project='C-e68890e5a4a7e5b088e6a188-Anomaly-HW2',date='2026-10-16',
    graph_attempts=['index_status','search_graph Autoencoder/train/validate/vae/VAE limit50','check_index_coverage all reused evidence paths'],
    current_result='All three graph calls returned Transport closed. No current generation or coverage could be confirmed.',
    prior_known_generation='2026-10-04T14:11:24Z,2nodes1edge,not current evidence',
    direct_source_fallback=['contractive_v30.py entire file','scripts/check_round30_numerics.py entire file','hw2.py Compact architecture retained evidence','ssim_v24.py shared frozen dependency','scripts/check_round25.py independent metrics and dense-mask audit','qa/archive_before_round30.py','scripts/build_round30_supplement.py','scripts/make_round30_plots.py','qa/build_round30_package.py','qa/check_round30_artifacts.py','qa/check_round30_notebook.py','qa/render_round30_pdf.py','scripts/render_with_word.ps1'],
    new_files=['vae_v31.py','qa/preflight_vae31.py','scripts/check_round31.py','scripts/run_round31.py'],
    limitations='Graph unavailable; new and reused source inspected directly. No exhaustive codebase or absence claims. Frozen source/input hashes and independent run audit supply task-local evidence.')
(ROOT/'qa/round31_graph_evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
print('Created Round31 artifact helpers.')
