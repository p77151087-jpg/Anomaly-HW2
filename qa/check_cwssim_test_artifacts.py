"""Bind the audited frozen Test evidence, inspected report, Notebook and preserved ZIP."""
from pathlib import Path
import json,hashlib,zipfile
from docx import Document
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/optimization_v23_test'
SUB=ROOT/'submission'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    r=read(DATA/'test.json');p=read(DATA/'frozen_selection.json');v=read(DATA/'verification.json')
    assert v['passed'] and v['test_sha256']==sha(DATA/'test.json') and v['per_image_sha256']==sha(DATA/'test_per_image.json')
    assert r['freeze_sha256']==sha(DATA/'frozen_selection.json') and not r['adopt_candidate'] and p['weight']==.1
    for name,digest in p['source_sha256'].items():assert sha(ROOT/name)==digest,name
    nb=read(ROOT/'qa/cwssim_test_notebook_verification.json')
    assert nb['passed'] and nb['notebook_sha256']==sha(SUB/'AD_HW2_CWSSIM_Test.ipynb') and not nb['test_images_opened']
    report=SUB/'AD_HW2_CWSSIM_Test_唐懷毅_P77151087.docx';d=Document(report)
    text='\n'.join(x.text for x in d.paragraphs)+'\n'+'\n'.join(c.text for t in d.tables for row in t.rows for c in row.cells)
    a,b=r['arms'];lo,hi=r['paired_difference_95']
    for token in [f"{a['pixel_metrics']['f1']:.6f}",f"{b['pixel_metrics']['f1']:.6f}",f"{r['difference_pixel_f1']:+.6f}",f'{lo:+.6f}',f'{hi:+.6f}',
                  '第五次','過擬合','未通過採用條件','57 頁','P77151087']:assert token in text,token
    review=read(ROOT/'qa/report_cwssim_test/reviewed_pages.json')
    assert review['passed'] and review['docx_sha256']==sha(report) and review['all_pages_visually_reviewed']
    for name,digest in review['image_sha256'].items():assert sha(ROOT/'qa/report_cwssim_test'/name)==digest
    preservation=read(ROOT/'archive/round23/manifest.json')
    for name,digest in preservation.items():assert sha(ROOT/'archive/round23'/name)==digest,name
    for name in ['submission/AD_HW2_Report_唐懷毅_P77151087.docx','submission/AD_HW2.ipynb']:
        assert sha(ROOT/name)==preservation[name],name
    package=read(ROOT/'qa/cwssim_test_package_manifest.json');zip_path=ROOT/'AD_HW2_唐懷毅_P77151087.zip'
    assert package['zip_sha256']==sha(zip_path)
    with zipfile.ZipFile(zip_path) as new,zipfile.ZipFile(ROOT/'archive/round23'/zip_path.name) as old:
        assert new.testzip() is None and len(new.namelist())==len(set(new.namelist()))
        for info in old.infolist():
            if info.filename!='README.txt':assert new.read(info.filename)==old.read(info.filename),info.filename
            else:assert new.read('README.txt').endswith(old.read('README.txt'))
        for name,digest in package['added_or_updated'].items():assert hashlib.sha256(new.read(name)).hexdigest()==digest,name
        for name in p['source_sha256']:assert new.read(name)==(ROOT/name).read_bytes()
        for name in ['test','test_per_image','frozen_selection','verification']:
            path=f'results/optimization_v23_test/{name}.json';assert new.read(path)==(ROOT/path).read_bytes()
        count=len(new.namelist())
    sources=['qa/archive_round23.py','scripts/build_cwssim_test_appendix.py','qa/render_cwssim_test_pdf.py','qa/check_cwssim_test_notebook.py',
             'qa/build_cwssim_test_package.py','qa/check_cwssim_test_artifacts.py','scripts/render_with_word.ps1']
    proof=dict(passed=True,state='Completed',official_test_evaluation_rounds=5,adopt_candidate=False,
        frozen_test_sha256=sha(DATA/'frozen_selection.json'),test_verification_sha256=sha(DATA/'verification.json'),
        source_sha256={name:sha(ROOT/name) for name in sources},notebook_verification_sha256=sha(ROOT/'qa/cwssim_test_notebook_verification.json'),
        prior_validation_proof_preserved=True,original_report_and_notebook_unchanged=True,zip_member_count=count,
        artifact_sha256={x.relative_to(ROOT).as_posix():sha(x) for x in [report,SUB/'AD_HW2_CWSSIM_Test.ipynb',zip_path]},
        layout_verification_sha256=sha(ROOT/'qa/report_cwssim_test/reviewed_pages.json'),
        graph_evidence_sha256=sha(ROOT/'qa/cwssim_test_graph_evidence.json'),limitations=r['limitations'])
    (ROOT/'qa/cwssim_test_artifacts_verification.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(proof,ensure_ascii=False))
if __name__=='__main__':main()
