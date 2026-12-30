"""Prepare Round23 artifact updates without altering frozen experiment sources."""
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]

def replace_once(s,a,b):
    assert s.count(a)==1,(a[:90],s.count(a));return s.replace(a,b)

path=ROOT/'scripts/build_report.py';s=(ROOT/'archive/round22/scripts/build_report.py').read_text(encoding='utf-8')
s=s.replace('第五至二十二輪','第五至二十三輪')
s=replace_once(s,'    heading=doc.add_heading("五十五　重現方式與提交內容", level=1)',
    '    from build_report_round23 import append_round23\n    append_round23(doc, RESULTS, table, paragraph, picture)\n    heading=doc.add_heading("五十七　重現方式與提交內容", level=1)')
s=s.replace('第三至二十二輪為 scripts/run_round3.py 至 scripts/run_round22.py','第三至二十三輪為 scripts/run_round3.py 至 scripts/run_round23.py')
s=replace_once(s,'    ]\n    for text in references:',
    '        "[14] Bionda, A., Frittoli, L., & Boracchi, G. (2022). Deep Autoencoders for Anomaly Detection in Textured Images using CW-SSIM. https://arxiv.org/abs/2208.14045",\n    ]\n    for text in references:')
ast.parse(s);path.write_text(s,encoding='utf-8')

path=ROOT/'scripts/build_package.py';s=(ROOT/'archive/round22/scripts/build_package.py').read_text(encoding='utf-8')
s=replace_once(s,"    assert twentysecond['passed'] and not twentysecond['official_test_loaded']",
    "    assert twentysecond['passed'] and not twentysecond['official_test_loaded']\n    twentythird=json.loads((ROOT/'results/optimization_v23/verification.json').read_text(encoding='utf-8'))\n    assert twentythird['passed'] and not twentythird['official_test_loaded']")
insert='''    extra.append(markdown("## 30 第二十三輪 固定 AE 加 CW-SSIM 分數\\n\\n"
        "固定原有三個AE，複數金字塔三層六方向、20頻帶與7×7視窗，反射填補32像素；異常分數為1-CWSSIM，平均三個AE結果。"
        "只用原800張AE訓練正常圖中的前128張，以第99.9百分位比例校正尺度。CW融合比例固定0、.1、.25、.5、1。"
        "外層280/70、內層210/70選融合比例，幾何配適只讀相應訓練群組弱標註。兩組五折均保留原分數對照。\\n\\n"+
        '\\n'.join(f"- 分折{r['fold_seed']}：內層選模保留pixel F1 {r['held_out']['f1']:.6f}；原AE {r['baseline_f1']:.6f}；差值{r['difference']:+.6f}；正常誤報{r['normal_false_images']}/200。" for r in twentythird['primary'])+
        f"\\n\\n通過內部採用條件：{twentythird['adopt_candidate']}。沒有重新訓練AE或新增Test；不是原論文改用CW-SSIM損失訓練的完整重現。"
        "原始分數、模型雜湊、內層選擇、外層逐圖計數、獨立遮罩繪製與正常尺度校正均核對。"
        "單一訓練類別的候選過濾器使用該類別固定機率；兩類仍用原邏輯迴歸。此修正在第一個外層F1前完成，原錯誤來源與日誌另存。"
        "同一驗證池仍有歷史重用風險，不能保证没有overfitting。\\n\\n"
        "提交包含第23輪程式與完整JSON，不含CW圖快取或Windows套件；使用下格安裝固定pyrtools。"
        "由提交包重跑前，先備份 results/optimization_v23 與 .cache/cwssim_v23；跨平台的套件與快取雜湊可能不同，原紀錄不能冒充新環境結果。"
        "原AE訓練快取及第13輪baseline需先建立。參考：https://arxiv.org/abs/2208.14045 。"))
    for name in ['cwssim_v23.py','qa/preflight_cwssim23.py','scripts/check_round23.py','scripts/run_round23.py','scripts/diagnose_round23.py']:
        extra.append(code('%%writefile '+name+'\\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(exact_source_line_endings(cells+extra))
    extra.append(code("subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target','.vendor/cwssim23','pyrtools==1.0.10'],check=True)\\n"
        "subprocess.run([sys.executable,'-m','pip','install','opencv-python-headless'],check=True)\\n"
        "subprocess.run([sys.executable,'scripts/run_round23.py'],check=True)\\n"
        "subprocess.run([sys.executable,'scripts/diagnose_round23.py'],check=True)\\n"
        "print(Path('results/optimization_v23/verification.json').read_text())\\n"))
'''.replace('不能保证没有','不能保證沒有')
s=replace_once(s,'    cells[-1:-1] = extra',insert+'    cells[-1:-1] = extra')
s=replace_once(s,"    for path in (ROOT/'reference/draem_official').iterdir():",
    "    repair=ROOT/'qa/round23_pre_metric_repair'\n    for path in sorted(repair.rglob('*')):\n        if path.is_file():\n            destination=OUT/path.relative_to(ROOT);destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,destination)\n    for path in (ROOT/'reference/draem_official').iterdir():")
s=replace_once(s,"'axis_v22.py','scripts/check_round22.py','scripts/run_round22.py','qa/preflight_axis22.py']:\n        destination = OUT / name",
    "'axis_v22.py','scripts/check_round22.py','scripts/run_round22.py','qa/preflight_axis22.py',\n                 'cwssim_v23.py','scripts/check_round23.py','scripts/run_round23.py','qa/preflight_cwssim23.py','scripts/diagnose_round23.py']:\n        destination = OUT / name")
s=replace_once(s,'        "由ZIP重新訓練第17／18輪前，',
    '        "第二十三輪執行 python scripts/run_round23.py，再 python scripts/diagnose_round23.py；先安裝 pyrtools==1.0.10 至 .vendor/cwssim23，以及 opencv-python-headless。固定AE，只比較CW-SSIM融合分數，正常尺度用原訓練正常圖校正。第23輪完整JSON已封裝，CW快取與Windows套件未封裝；重跑前備份第23輪結果與快取，先建立AE及第13輪baseline。沒有新增Test，驗證池重用仍有過擬合風險。\\n"\n        "由ZIP重新訓練第17／18輪前，')
ast.parse(s);path.write_text(s,encoding='utf-8')

s=(ROOT/'qa/check_notebook_round22.py').read_text(encoding='utf-8').replace('five byte-restoration','six byte-restoration').replace('==108','==113').replace('==5','==6').replace('round22_bytes','round23_bytes')
(ROOT/'qa/check_notebook_round23.py').write_text(s,encoding='utf-8')
s=(ROOT/'qa/render_report22_pdf.py').read_text(encoding='utf-8').replace('report_v22','report_v23')
(ROOT/'qa/render_report23_pdf.py').write_text(s,encoding='utf-8')
s=(ROOT/'qa/check_report_v22.py').read_text(encoding='utf-8').replace('round21','round22').replace('report_v22','report_v23').replace('report_v21','report_v22').replace('>=55','>=57').replace('number<=52','number<=54')
(ROOT/'qa/check_report_v23.py').write_text(s,encoding='utf-8')

path=ROOT/'qa/verify_submission.py';s=(ROOT/'archive/round22/qa/verify_submission.py').read_text(encoding='utf-8').replace('line_ending_checks == 5','line_ending_checks == 6')
a=s.index("bytes22=read(root/'qa/notebook_round22_bytes_verified.json')");b=s.index('archive = next(',a)
s=s[:a]+'''twentythird=read(root/'results/optimization_v23/verification.json')
assert twentythird['passed'] and not twentythird['official_test_loaded']
assert twentythird['baseline_exactly_preserved'] and twentythird['label_independence_verified'] and twentythird['selection_refit_verified']
assert twentythird['independent_dense_masks'] and twentythird['normalizer_recomputed_from_original_AE_fit_normals_only']
partitions23=len(twentythird['primary'])//2
assert twentythird['held_image_predictions_verified']==3500*partitions23 and twentythird['inner_candidate_image_predictions_verified']==3500*partitions23
assert twentythird['fitting_image_predictions_verified']==14000*partitions23
protocol23=read(root/'results/optimization_v23/input_protocol.json')
repair23=root/'qa/round23_pre_metric_repair'
assert protocol23['pre_metric_repair']['scoring_function_ast_unchanged'] and protocol23['pre_metric_repair']['no_outer_results_before_repair']
assert protocol23['pre_metric_repair']['manifest_sha256']==hashlib.sha256((repair23/'manifest.json').read_bytes()).hexdigest()
for name,value in read(repair23/'manifest.json')['sha256'].items():assert hashlib.sha256((repair23/name).read_bytes()).hexdigest()==value
for name,value in {**protocol23['source_sha256'],**protocol23['dependency_sha256']}.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in protocol23['checkpoint_sha256'].items():assert hashlib.sha256((root/'results'/name).read_bytes()).hexdigest()==value
bytes23=read(root/'qa/notebook_round23_bytes_verified.json')
assert bytes23['passed'] and bytes23['embedded_sources']==113 and bytes23['lf_and_crlf_cases_verified']==226
assert bytes23['notebook_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
layout=read(root/'qa/report_v23/layout_verification.json')
assert layout['passed'] and layout['visually_reviewed'] and not layout['pages_requiring_visual_review']
assert sorted(layout['pixel_identical_to_previously_inspected_pages']+layout['new_or_changed_pages_visually_inspected'])==list(range(1,layout['pages']+1))
report_path=root/'submission/AD_HW2_Report_唐懷毅_P77151087.docx'
assert layout['docx_sha256']==hashlib.sha256(report_path.read_bytes()).hexdigest()
assert layout['pdf_sha256']==hashlib.sha256((root/'qa/report_v23/report.pdf').read_bytes()).hexdigest()
for number,value in layout['page_png_sha256'].items():
    assert hashlib.sha256((root/f'qa/report_v23/page-{number}.png').read_bytes()).hexdigest()==value
''' +s[b:]
s=s.replace('for verified in [twentieth,twentyfirst,twentysecond]:','for verified in [twentieth,twentyfirst,twentysecond,twentythird]:')
s=s.replace("['optimization_v20','optimization_v21','optimization_v22']","['optimization_v20','optimization_v21','optimization_v22','optimization_v23']")
s=replace_once(s,'    assert bundle.testzip() is None','    assert bundle.testzip() is None\n    for item in repair23.rglob(\'*\'):\n        if item.is_file():assert bundle.read(item.relative_to(root).as_posix())==item.read_bytes()')
s=s.replace("'notebook_round22_source_bytes_verified':True","'notebook_round23_source_bytes_verified':True,\n               'round23_adopted':twentythird['adopt_candidate'],'round23_primary':twentythird['primary'],\n               'round23_held_predictions_verified':twentythird['held_image_predictions_verified'],'round23_normalizer_and_fixed_weights_verified':True")
s=s.replace('qa/report_v22/extracted.txt','qa/report_v23/extracted.txt')
ast.parse(s);path.write_text(s,encoding='utf-8')
print('Prepared Round23 artifact builders and QA helpers.')
