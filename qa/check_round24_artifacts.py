"""Bind frozen experiment evidence, inspected report, result Notebook and prior ZIP."""
from pathlib import Path
import json,hashlib,zipfile
from docx import Document
ROOT=Path(__file__).resolve().parents[1];SUB=ROOT/'submission';DATA=ROOT/'results/optimization_v24'
read=lambda p:json.loads(p.read_text(encoding='utf-8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    v=read(DATA/'verification.json');p=read(DATA/'input_protocol.json');assert v['passed'] and v['input_protocol_sha256']==sha(DATA/'input_protocol.json')
    for n,h in p['source_sha256'].items():assert sha(ROOT/n)==h
    nb=read(ROOT/'qa/round24_notebook_verification.json');assert nb['passed'] and nb['notebook_sha256']==sha(SUB/'AD_HW2_SSIM_AE.ipynb') and not nb['official_test_loaded']
    report=SUB/'AD_HW2_SSIM_AE_唐懷毅_P77151087.docx';d=Document(report);text='\n'.join(x.text for x in d.paragraphs)+'\n'+'\n'.join(c.text for t in d.tables for row in t.rows for c in row.cells)
    for x in v['rows']:assert f"{x['held_out']['f1']:.6f}" in text
    for token in ['P77151087','800','第 20 epoch','五次','過擬合','0.885501','SSIM']:assert token in text,token
    review=read(ROOT/'qa/report_v24/reviewed_pages.json');assert review['passed'] and review['all_pages_visually_reviewed'] and review['docx_sha256']==sha(report)
    for n,h in review['image_sha256'].items():assert sha(ROOT/'qa/report_v24'/n)==h
    saved=read(ROOT/'archive/round23_test/manifest.json')
    for n,h in saved.items():assert sha(ROOT/'archive/round23_test'/n)==h
    old_names=['submission/AD_HW2_Report_唐懷毅_P77151087.docx','submission/AD_HW2.ipynb','submission/AD_HW2_CWSSIM_Test_唐懷毅_P77151087.docx','submission/AD_HW2_CWSSIM_Test.ipynb']
    for n in old_names:assert sha(ROOT/n)==saved[n]
    package=read(ROOT/'qa/round24_package_manifest.json');archive=ROOT/'AD_HW2_唐懷毅_P77151087.zip';assert package['zip_sha256']==sha(archive)
    with zipfile.ZipFile(archive) as new,zipfile.ZipFile(ROOT/'archive/round23_test'/archive.name) as old:
        assert new.testzip() is None and len(new.namelist())==len(set(new.namelist()))
        for name in old.namelist():
            if name=='README.txt':assert new.read(name).endswith(old.read(name))
            else:assert new.read(name)==old.read(name),name
        for n,h in package['added_or_updated'].items():assert hashlib.sha256(new.read(n)).hexdigest()==h,n
        for seed in [42,123]:
            name=f'results/optimization_v24/ssim_seed{seed}/last.pt';assert new.read(name)==(ROOT/name).read_bytes()
        count=len(new.namelist())
    source_names=['scripts/build_round24_supplement.py','scripts/make_round24_plots.py','qa/archive_before_round24.py','qa/check_round24_notebook.py','qa/render_round24_pdf.py','qa/build_round24_package.py','qa/check_round24_artifacts.py']
    proof=dict(passed=True,state='Completed',adopt_candidate=v['adopt_candidate'],official_test_loaded=False,official_test_evaluation_rounds=5,
        experiment_verification_sha256=sha(DATA/'verification.json'),input_protocol_sha256=sha(DATA/'input_protocol.json'),source_sha256={n:sha(ROOT/n) for n in source_names},
        graph_evidence_sha256=sha(ROOT/'qa/round24_graph_evidence.json'),all_prior_zip_members_preserved=True,prior_reports_and_notebooks_unchanged=True,
        zip_member_count=count,artifact_sha256={x.relative_to(ROOT).as_posix():sha(x) for x in [report,SUB/'AD_HW2_SSIM_AE.ipynb',archive]},
        notebook_verification_sha256=sha(ROOT/'qa/round24_notebook_verification.json'),layout_verification_sha256=sha(ROOT/'qa/report_v24/reviewed_pages.json'))
    (ROOT/'qa/round24_artifacts_verification.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(proof,ensure_ascii=False))
if __name__=='__main__':main()
