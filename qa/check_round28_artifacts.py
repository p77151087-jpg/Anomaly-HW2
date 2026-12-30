"""Verify the inspected inpainting report, executed result Notebook, ZIP and history."""
from pathlib import Path
import hashlib,json,zipfile
from docx import Document
import pypdfium2 as pdfium
ROOT=Path(__file__).resolve().parents[1];SUB=ROOT/'submission';DATA=ROOT/'results/optimization_v28'
read=lambda p:json.loads(p.read_text(encoding='utf-8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    v=read(DATA/'verification.json');p=read(DATA/'input_protocol.json');assert v['passed'] and not v['official_test_loaded']
    assert v['input_protocol_sha256']==sha(DATA/'input_protocol.json')
    for n,h in {**p['source_sha256'],**p['dependency_sha256']}.items():assert sha(ROOT/n)==h,n
    nb=read(ROOT/'qa/round28_notebook_verification.json')
    assert nb['passed'] and not nb['official_test_loaded'] and not nb['neural_training']
    assert nb['notebook_sha256']==sha(SUB/'AD_HW2_Inpaint_AE.ipynb') and nb['experiment_verification_sha256']==sha(DATA/'verification.json')
    report=SUB/'AD_HW2_Inpaint_AE_唐懷毅_P77151087.docx';doc=Document(report)
    text='\n'.join(x.text for x in doc.paragraphs)+'\n'+'\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
    for x in v['rows']:assert f"{x['held_out']['f1']:.6f}" in text
    for token in ['P77151087','800','20','五次','過擬合','0.885501','遮罩']:assert token in text,token
    review=read(ROOT/'qa/report_v28/reviewed_pages.json');folder=ROOT/'qa/report_v28'
    assert review['passed'] and review['all_pages_visually_reviewed'] and review['docx_sha256']==sha(report)
    assert review['pdf_sha256']==sha(folder/'report.pdf') and review['pages']==len(pdfium.PdfDocument(folder/'report.pdf'))
    assert set(review['image_sha256'])=={f'page-{i}.png' for i in range(1,review['pages']+1)}
    for n,h in review['image_sha256'].items():assert sha(folder/n)==h,n
    saved=read(ROOT/'archive/round27/manifest.json')
    for n,h in saved.items():assert sha(ROOT/'archive/round27'/n)==h,n
    prior_names=['submission/AD_HW2_Report_唐懷毅_P77151087.docx','submission/AD_HW2.ipynb',
                 'submission/AD_HW2_CWSSIM_Test_唐懷毅_P77151087.docx','submission/AD_HW2_CWSSIM_Test.ipynb',
                 'submission/AD_HW2_SSIM_AE_唐懷毅_P77151087.docx','submission/AD_HW2_SSIM_AE.ipynb']
    prior_names += ['submission/AD_HW2_FFL_AE_唐懷毅_P77151087.docx','submission/AD_HW2_FFL_AE.ipynb']
    prior_names=[n for n in saved if n.startswith('submission/') and n.endswith(('.docx','.ipynb'))]
    for n in prior_names:assert sha(ROOT/n)==saved[n],n
    package=read(ROOT/'qa/round28_package_manifest.json');archive=ROOT/'AD_HW2_唐懷毅_P77151087.zip'
    assert package['zip_sha256']==sha(archive) and package['prior_zip_sha256']==saved[archive.name]
    with zipfile.ZipFile(archive) as new,zipfile.ZipFile(ROOT/'archive/round27'/archive.name) as old:
        assert new.testzip() is None and len(new.namelist())==len(set(new.namelist()))
        for n in old.namelist():
            if n=='README.txt':assert new.read(n).endswith(old.read(n))
            else:assert new.read(n)==old.read(n),n
        for n,h in package['added_or_updated'].items():assert hashlib.sha256(new.read(n)).hexdigest()==h,n
        for seed in [42,123]:
            n=f'results/optimization_v28/inpaint_seed{seed}/last.pt';assert new.read(n)==(ROOT/n).read_bytes()
        count=len(new.namelist())
    helper_names=['scripts/build_round28_supplement.py','scripts/make_round28_plots.py','qa/archive_before_round28.py',
                  'qa/check_round28_notebook.py','qa/render_round28_pdf.py','qa/build_round28_package.py','qa/check_round28_artifacts.py','qa/diagnose_round28_components.py']
    proof=dict(passed=True,state='Completed',adopt_candidate=v['adopt_candidate'],official_test_loaded=False,official_test_evaluation_rounds=5,
        experiment_verification_sha256=sha(DATA/'verification.json'),input_protocol_sha256=sha(DATA/'input_protocol.json'),source_sha256={n:sha(ROOT/n) for n in helper_names},
        graph_evidence_sha256=sha(ROOT/'qa/round28_graph_evidence.json'),all_prior_zip_members_preserved=True,prior_reports_and_notebooks_unchanged=True,
        zip_member_count=count,artifact_sha256={x.relative_to(ROOT).as_posix():sha(x) for x in [report,SUB/'AD_HW2_Inpaint_AE.ipynb',archive]},
        notebook_verification_sha256=sha(ROOT/'qa/round28_notebook_verification.json'),layout_verification_sha256=sha(folder/'reviewed_pages.json'))
    (ROOT/'qa/round28_artifacts_verification.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(proof,ensure_ascii=False))
if __name__=='__main__':main()
