"""Add the separate Test evidence to an exact preserved copy of the validation ZIP."""
from pathlib import Path
import zipfile,json,hashlib,shutil
ROOT=Path(__file__).resolve().parents[1]
SUB=ROOT/'submission'
OLD=ROOT/'archive/round23/AD_HW2_唐懷毅_P77151087.zip'
DEST=ROOT/'AD_HW2_唐懷毅_P77151087.zip'
TEMP=ROOT/'AD_HW2_CWSSIM_Test_packaging.tmp.zip'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
manifest=json.loads((ROOT/'archive/round23/manifest.json').read_text(encoding='utf-8'))
assert sha(OLD)==manifest[DEST.name]
assert json.loads((ROOT/'results/optimization_v23_test/verification.json').read_text(encoding='utf-8'))['passed']
names=['cwssim_test.py','scripts/check_cwssim_test.py','scripts/run_cwssim_test.py','scripts/build_cwssim_test_appendix.py',
       'qa/archive_round23.py','qa/render_cwssim_test_pdf.py','qa/check_cwssim_test_notebook.py','qa/build_cwssim_test_package.py','qa/check_cwssim_test_artifacts.py']
names += [f'results/optimization_v23_test/{x}.json' for x in ['frozen_selection','test','test_per_image','verification']]
for name in names:
    target=SUB/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
files={name:(SUB/name).read_bytes() for name in names}
for name in ['AD_HW2_CWSSIM_Test_唐懷毅_P77151087.docx','AD_HW2_CWSSIM_Test.ipynb','README_CWSSIM_Test.txt']:files[name]=(SUB/name).read_bytes()
prefix=('最新 Test 補充　2026 年 10 月 13 日\n固定原 AE 加 10% CW-SSIM 已完成一次官方 Test 比較，同一 Test 累計第五次 benchmark。'
        '前輪驗證未通過採用条件，原正式模型保留。請先看 README_CWSSIM_Test.txt 及 Test 補充報告／Notebook。'
        '下列原始紀錄保留截至第23輪驗證完成時的敘述。\n\n'.replace('条件','條件')).encode('utf-8')
for path in [OLD,DEST,TEMP]:assert path.resolve().parent==ROOT.resolve() or ROOT.resolve() in path.resolve().parents
with zipfile.ZipFile(OLD) as old:
    assert not set(files).intersection(old.namelist())
    files['README.txt']=prefix+old.read('README.txt')
    (SUB/'README.txt').write_bytes(files['README.txt'])
    with zipfile.ZipFile(TEMP,'w',compression=zipfile.ZIP_DEFLATED) as out:
        for info in old.infolist():out.writestr(info,files['README.txt'] if info.filename=='README.txt' else old.read(info.filename))
        for name,value in sorted(files.items()):
            if name!='README.txt':out.writestr(name,value)
with zipfile.ZipFile(TEMP) as archive:assert archive.testzip() is None
TEMP.replace(DEST)
(ROOT/'qa/cwssim_test_package_manifest.json').write_text(json.dumps({'prior_zip_sha256':sha(OLD),'zip_sha256':sha(DEST),
    'added_or_updated':{name:hashlib.sha256(value).hexdigest() for name,value in files.items()}},ensure_ascii=False,indent=2),encoding='utf-8')
print('Packaged separate Test supplement:',DEST)
