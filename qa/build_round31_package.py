"""Extend the verified Round30 ZIP with six audited new AE models and results."""
from pathlib import Path
import hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1];SUB=ROOT/'submission';DATA=ROOT/'results/optimization_v31'
OLD=ROOT/'archive/round30/AD_HW2_唐懷毅_P77151087.zip';DEST=ROOT/OLD.name;TEMP=ROOT/'round31_packaging.tmp.zip'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
saved=json.loads((ROOT/'archive/round30/manifest.json').read_text(encoding='utf-8'));assert sha(OLD)==saved[DEST.name]
v=json.loads((DATA/'verification.json').read_text(encoding='utf-8'));assert v['passed'] and not v['official_test_loaded'] and v['neural_training']
names=['vae_v31.py','qa/preflight_vae31.py','scripts/check_round31.py','scripts/run_round31.py',
       'scripts/build_round31_supplement.py','scripts/make_round31_plots.py','qa/archive_before_round31.py','qa/check_round31_notebook.py',
       'qa/render_round31_pdf.py','qa/build_round31_package.py','qa/check_round31_artifacts.py','qa/round31_graph_evidence.json']
names += ['qa/archive_round31_preflight_attempt.py','qa/round31_preflight_attempt1/input_protocol.json','qa/round31_preflight_attempt1/note.json','qa/round31_preflight_attempt1/round31_training.log']
names += ['qa/restore_round31_preflight_evidence.py','qa/round31_preflight_attempt1/original_preflight.py','qa/round31_preflight_attempt1/amendment_verification.json','qa/evaluate_round31_seed42.py']
names += ['qa/record_round31_layout.py']
names += [p.relative_to(ROOT).as_posix() for p in sorted(DATA.rglob('*.json')) if not p.name.startswith('progress_')]
names += [p.relative_to(ROOT).as_posix() for p in sorted(DATA.glob('*/last.pt'))]
assert sum(n.endswith('.pt') for n in names)==6
names += ['results/figures/round31_normal_mse.png','results/figures/round31_validation.png']
files={}
for n in names:
    target=SUB/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,target);files[n]=target.read_bytes()
for n in ['AD_HW2_VAE_唐懷毅_P77151087.docx','AD_HW2_VAE.ipynb','README_VAE.txt']:files[n]=(SUB/n).read_bytes()
decision='通過內部採用條件，仍需新資料確認。' if v['adopt_candidate'] else '未通過採用條件，正式模型維持原AE。'
prefix=('最新第31輪補充　2026 年 10 月 16 日\n已完成同架構AE、弱KL及強KL小型VAE共六個新模型，固定20epochs、兩個種子、內層選模及兩組五折保留驗證。'+decision+'本輪未讀Test，累計維持五次。詳見 README_VAE.txt。以下第1至30輪紀錄完整保留。\n\n').encode('utf-8')
for p in [OLD,DEST,TEMP]:assert ROOT.resolve() in p.resolve().parents
with zipfile.ZipFile(OLD) as old:
    assert not set(files).intersection(old.namelist());files['README.txt']=prefix+old.read('README.txt');(SUB/'README.txt').write_bytes(files['README.txt'])
    with zipfile.ZipFile(TEMP,'w',compression=zipfile.ZIP_DEFLATED) as out:
        for info in old.infolist():out.writestr(info,files['README.txt'] if info.filename=='README.txt' else old.read(info.filename))
        for n,value in sorted(files.items()):
            if n!='README.txt':out.writestr(n,value)
with zipfile.ZipFile(TEMP) as a:assert a.testzip() is None
TEMP.replace(DEST)
(ROOT/'qa/round31_package_manifest.json').write_text(json.dumps(dict(prior_zip_sha256=sha(OLD),zip_sha256=sha(DEST),added_or_updated={n:hashlib.sha256(x).hexdigest() for n,x in files.items()}),ensure_ascii=False,indent=2),encoding='utf-8')
print('Packaged independently verified Round31 supplement.')
