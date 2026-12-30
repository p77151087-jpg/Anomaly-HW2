"""Bind reviewed report, executed Notebook, audited experiment, ZIP and history."""
from pathlib import Path
import hashlib,json,zipfile
from docx import Document
import pypdfium2 as pdfium
ROOT=Path(__file__).resolve().parents[1];SUB=ROOT/'submission';DATA=ROOT/'results/optimization_v30'
read=lambda p:json.loads(p.read_text(encoding='utf-8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    v=read(DATA/'verification.json');p=read(DATA/'input_protocol.json')
    assert v['passed'] and not v['official_test_loaded'] and v['neural_training']
    assert v['input_protocol_sha256']==sha(DATA/'input_protocol.json')
    amendment=read(ROOT/'qa/round30_numeric_audit_amendment.json')
    assert amendment['original_auditor_sha256']==sha(ROOT/'scripts/check_round30.py')
    assert amendment['corrected_auditor_sha256']==v['numerical_auditor_sha256']==sha(ROOT/'scripts/check_round30_numerics.py')
    assert v['numerical_amendment_sha256']==sha(ROOT/'qa/round30_numeric_audit_amendment.json')
    assert amendment['input_protocol_sha256']==sha(DATA/'input_protocol.json') and not amendment['trained_artifacts_rewritten']
    assert amendment['diagnosis_sha256']==sha(ROOT/'qa/round30_numeric_audit_diagnosis.json')
    assert amendment['relative_tolerance']==3e-6 and amendment['absolute_tolerance']==0
    original=(ROOT/'scripts/check_round30.py').read_text(encoding='utf-8')
    expected=original.replace('    '+amendment['old_comparison'],'    '+amendment['new_comparison'])
    # Indentation in recorded replacement keeps the second statement at function scope.
    extra="    proof['numerical_auditor_sha256']=new.sha(Path(__file__))\n    proof['numerical_amendment_sha256']=new.sha(new.ROOT/'qa/round30_numeric_audit_amendment.json')\n"
    expected=expected.replace("    new.hw2.write_json(new.OUT/'verification.json',proof);",extra+"    new.hw2.write_json(new.OUT/'verification.json',proof);")
    assert expected==(ROOT/'scripts/check_round30_numerics.py').read_text(encoding='utf-8')
    for n,h in {**p['source_sha256'],**p['dependency_sha256'],**p['input_sha256']}.items():assert sha(ROOT/n)==h,n
    checkpoint_sha256={}
    for seed in [42,123]:
        for name in ['fp32_mse','contractive_weak','contractive_strong']:
            folder=DATA/f'{name}_seed{seed}';result=read(folder/'training_result.json')
            assert result['input_protocol_sha256']==sha(DATA/'input_protocol.json') and result['selected_epoch']==20
            assert result['checkpoint_sha256']==sha(folder/'last.pt') and result['history_sha256']==sha(folder/'history.json')
            checkpoint_sha256[(folder/'last.pt').relative_to(ROOT).as_posix()]=sha(folder/'last.pt')
    nb=read(ROOT/'qa/round30_notebook_verification.json')
    assert nb['passed'] and not nb['official_test_loaded'] and not nb['neural_training']
    assert nb['notebook_sha256']==sha(SUB/'AD_HW2_Contractive_AE.ipynb') and nb['experiment_verification_sha256']==sha(DATA/'verification.json')
    report=SUB/'AD_HW2_Contractive_AE_唐懷毅_P77151087.docx';doc=Document(report)
    text='\n'.join(x.text for x in doc.paragraphs)+'\n'+'\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
    for x in v['rows']:assert f"{x['held_out']['f1']:.6f}" in text
    for token in ['P77151087','350','800','20','五次','過擬合','0.885501','收縮']:assert token in text,token
    review=read(ROOT/'qa/report_v30/reviewed_pages.json');folder=ROOT/'qa/report_v30'
    assert review['passed'] and review['all_pages_visually_reviewed'] and review['docx_sha256']==sha(report)
    assert review['pdf_sha256']==sha(folder/'report.pdf') and review['pages']==len(pdfium.PdfDocument(folder/'report.pdf'))
    assert set(review['image_sha256'])=={f'page-{i}.png' for i in range(1,review['pages']+1)}
    for n,h in review['image_sha256'].items():assert sha(folder/n)==h,n
    assert review['plots_visually_reviewed']
    for n,h in review['plot_sha256'].items():assert sha(ROOT/n)==h,n
    saved=read(ROOT/'archive/round29/manifest.json')
    for n,h in saved.items():assert sha(ROOT/'archive/round29'/n)==h,n
    prior_names=[n for n in saved if n.startswith('submission/') and n.endswith(('.docx','.ipynb'))]
    for n in prior_names:assert sha(ROOT/n)==saved[n],n
    package=read(ROOT/'qa/round30_package_manifest.json');archive=ROOT/'AD_HW2_唐懷毅_P77151087.zip'
    assert package['zip_sha256']==sha(archive) and package['prior_zip_sha256']==saved[archive.name]
    with zipfile.ZipFile(archive) as new,zipfile.ZipFile(ROOT/'archive/round29'/archive.name) as old:
        assert new.testzip() is None and len(new.namelist())==len(set(new.namelist()))
        for n in old.namelist():
            if n=='README.txt':assert new.read(n).endswith(old.read(n))
            else:assert new.read(n)==old.read(n),n
        for n,h in package['added_or_updated'].items():
            assert hashlib.sha256(new.read(n)).hexdigest()==h,n
            assert hashlib.sha256((SUB/n).read_bytes()).hexdigest()==h,n
        assert sum(n.endswith('.pt') for n in set(new.namelist())-set(old.namelist()))==6
        for n,h in checkpoint_sha256.items():assert hashlib.sha256(new.read(n)).hexdigest()==h,n
        count=len(new.namelist())
    helper_names=['scripts/build_round30_supplement.py','scripts/make_round30_plots.py','qa/archive_before_round30.py',
                  'qa/check_round30_notebook.py','qa/render_round30_pdf.py','qa/build_round30_package.py','qa/check_round30_artifacts.py','scripts/check_round30_numerics.py','scripts/run_round30_verified.py']
    proof=dict(passed=True,state='Completed',adopt_candidate=v['adopt_candidate'],official_test_loaded=False,official_test_evaluation_rounds=5,neural_training=True,
        experiment_verification_sha256=sha(DATA/'verification.json'),input_protocol_sha256=sha(DATA/'input_protocol.json'),source_sha256={n:sha(ROOT/n) for n in helper_names},
        graph_evidence_sha256=sha(ROOT/'qa/round30_graph_evidence.json'),all_prior_zip_members_preserved=True,prior_reports_and_notebooks_unchanged=True,
        zip_member_count=count,checkpoint_sha256=checkpoint_sha256,artifact_sha256={x.relative_to(ROOT).as_posix():sha(x) for x in [report,SUB/'AD_HW2_Contractive_AE.ipynb',archive]},
        notebook_verification_sha256=sha(ROOT/'qa/round30_notebook_verification.json'),layout_verification_sha256=sha(folder/'reviewed_pages.json'))
    (ROOT/'qa/round30_artifacts_verification.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(proof,ensure_ascii=False))


if __name__=='__main__':main()
