"""One self-contained code Notebook with genuine executable source and3weights."""
from pathlib import Path
import json,hashlib,zipfile,io,base64
r=Path(__file__).resolve().parents[1];assets=r/'qa/final_assets';out=r/'final_submission';out.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text(encoding='utf-8'));sha=lambda b:hashlib.sha256(b).hexdigest()
e=read(assets/'evidence.json');frozen=read(r/'results/optimization_v4/frozen_selection.json')
names=list(frozen['source_sha256'])+['final_runtime.py','scripts/prepare_data.py','LICENSE_SAMPLE.txt'];manifest={};normalized={};newlines={};sources={}
for name in names:
    raw=(r/name).read_bytes();normal=raw.replace(b'\r\n',b'\n');crlf=(b'\r\n' in raw)
    assert raw==(normal.replace(b'\n',b'\r\n') if crlf else normal),name
    manifest[name]=sha(raw);normalized[name]=sha(normal);newlines[name]=crlf;sources[name]=normal.decode('utf-8')
files={f'results/{n}':(r/'results'/n).read_bytes() for n in frozen['checkpoint_sha256']}
files['results/optimization_v4/frozen_selection.json']=(r/'results/optimization_v4/frozen_selection.json').read_bytes()
files['results/splits.json']=(r/'results/splits.json').read_bytes()
for p in assets.iterdir():
    if p.is_file():files[('figures/' if p.suffix=='.png' and not p.name.startswith('sample_') else 'delivery/')+p.name]=p.read_bytes()
files['figures/cross_validation.png']=(r/'results/figures/round4_cross_validation.png').read_bytes()
files['figures/recorded_test_examples.png']=(r/'results/figures/round4_test_crops.png').read_bytes()
files['delivery/asset_manifest.json']=json.dumps({n:sha(b) for n,b in files.items()},ensure_ascii=False,indent=2).encode('utf-8')
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
    for name,b in sorted(files.items()):z.writestr(name,b)
payload=buffer.getvalue();cells=[]
def cell(kind,text,tags=None):
    c=dict(cell_type=kind,id=f'hw2-final-{len(cells):02d}',metadata={},source=text.splitlines(keepends=True))
    if kind=='code':c.update(execution_count=None,outputs=[])
    if tags:c['metadata']['tags']=tags
    cells.append(c)

cell('markdown','# AD HW2 自動編碼器異常偵測\n\n唐懷毅 P77151087　DAGM Class8\n\n本 Notebook 合併 Loss 與 F1／Accuracy，內含完整正式推論與訓練程式、三個已訓練權重及歷史實測結果。正式方法是 Compact AE、兩個去雜訊 AE 與 Train 弱標註幾何校正，整個流程為半監督方法。\n\n**正式 Test pixel F1 為 0.885501，未達 0.96；image F1 0.993333 是另一指標。**\n\n預設 Run All 會還原檔案、驗證權重、重新計算既有 Test 計數的指標，並對三張內建的 **Train 保留影像**執行真正推論。預設不下載資料、不重訓，也不重新評估 Test。完整資料與重訓／Test 開關在最後幾格。原始程式以 `%%writefile` 明確列出，可直接閱讀。')
setup='''from pathlib import Path
import os, sys, json, hashlib, importlib.util
RUN_DOWNLOAD = False
RUN_RETRAIN = False
RETRAIN_ALL_ABLATIONS = False
RUN_TEST = False
EVALUATE_RETRAINED = False
def default_test_guard(event, args):
    if event == 'open' and not (RUN_DOWNLOAD or RUN_RETRAIN or RUN_TEST) and args and isinstance(args[0], (str, bytes)):
        name = args[0].decode(errors='ignore') if isinstance(args[0], bytes) else args[0]
        name = name.replace(chr(92), '/').lower()
        if '/data/class8/test/' in name or name.startswith('data/class8/test/'):
            raise RuntimeError('預設執行禁止開啟官方 Test 資料。')
sys.addaudithook(default_test_guard)
missing = [name for name in ['numpy', 'PIL', 'scipy', 'sklearn', 'matplotlib', 'torch', 'IPython'] if importlib.util.find_spec(name) is None]
if missing:
    raise RuntimeError('缺少套件 ' + str(missing) + '，請使用 Colab，或先安裝 numpy pillow scipy scikit-learn matplotlib torch ipython。')
WORKSPACE = (Path.cwd() / 'hw2_final_workspace').resolve()
WORKSPACE.mkdir(exist_ok=True)
SOURCE_SHA256 = __MANIFEST__
NORMALIZED_SHA256 = __NORMALIZED__
CRLF_SOURCE = __NEWLINES__
digest = lambda b: hashlib.sha256(b).hexdigest()
marker = WORKSPACE / '.hw2_final_workspace.json'
if any(WORKSPACE.iterdir()) and not marker.exists():
    raise RuntimeError('請使用空白工作目錄，避免覆寫既有檔案。')
for name, expected in SOURCE_SHA256.items():
    p = WORKSPACE / name
    if p.exists() and digest(p.read_bytes()) != expected:
        raise RuntimeError('既有原始程式已變更，請先保留並換一個空白工作目錄：' + name)
marker.write_text(json.dumps({'assignment': 'AD HW2', 'student_id': 'P77151087'}), encoding='utf-8')
os.chdir(WORKSPACE)
Path('scripts').mkdir(exist_ok=True)
print('工作目錄已建立。預設不重訓、不重新評估 Test。')
'''.replace('__MANIFEST__',repr(manifest)).replace('__NORMALIZED__',repr(normalized)).replace('__NEWLINES__',repr(newlines))
cell('code',setup)
cell('markdown','## 模型與完整原始程式\n\n`hw2.py` 包含範例形式與 Compact 架構、MSE／L1、十組參數設定和訓練流程；`denoise_hw2.py` 包含合成曲線修復與正常圖訓練。其餘模組負責殘差、橢圓候選、正規化幾何與固定模型推論。幾何配適會用 Train 弱標註，推論函式不接收標註。')
for name in names:cell('code',f'%%writefile {name}\n'+sources[name],['source-module'])
cell('code',"""# Restore exact historical source bytes across Windows and Colab.
for name, expected in SOURCE_SHA256.items():
    p = Path(name)
    normalized = p.read_bytes().replace(b'\\r\\n', b'\\n')
    assert digest(normalized) == NORMALIZED_SHA256[name], name
    raw = normalized.replace(b'\\n', b'\\r\\n') if CRLF_SOURCE[name] else normalized
    p.write_bytes(raw)
    assert digest(p.read_bytes()) == expected, name
print('完整模型與訓練程式的 SHA256 已核對。')
""")
cell('markdown','## 內建正式權重與已完成結果\n\n下一格是壓縮後的權重、結果、圖表與三張 Train 保留範例，不需要另傳檔案。這些結果來自先前完成的實驗；讀取結果不算新增 Test 評估。')
code="import base64, zipfile, io\nBUNDLE_SHA256 = "+repr(sha(payload))+"\nBUNDLE_BASE64 = '''"+base64.b64encode(payload).decode('ascii')+"'''\n"
code+='''bundle = base64.b64decode(BUNDLE_BASE64)
assert digest(bundle) == BUNDLE_SHA256
ASSET_SHA256 = __ASSET_MANIFEST__
with zipfile.ZipFile(io.BytesIO(bundle)) as z:
    assert z.testzip() is None
    for info in z.infolist():
        target = (WORKSPACE / info.filename).resolve()
        assert WORKSPACE in target.parents
        data = z.read(info.filename)
        assert digest(data) == ASSET_SHA256[info.filename]
        if target.exists():
            assert digest(target.read_bytes()) == digest(data), info.filename
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
print('已核對並還原', len(ASSET_SHA256), '個內建檔案，含三個正式權重。')
'''.replace('__ASSET_MANIFEST__',repr({n:sha(b) for n,b in files.items()}))
cell('code',code,['embedded-model-assets','hide-input']);cells[-1]['metadata']['jupyter']=dict(source_hidden=True)
cell('code',"""import numpy as np
import torch
import matplotlib.pyplot as plt
from IPython.display import Image as NotebookImage, display
sys.path.insert(0, str(WORKSPACE))
import final_runtime as runtime
assert Path(runtime.__file__).resolve().parent == WORKSPACE
evidence = json.loads(Path('delivery/evidence.json').read_text(encoding='utf-8'))
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
networks, geometry, config, device = runtime.load_frozen()
print('載入正式模型：', {name: sum(p.numel() for p in model.parameters()) for name, model in networks.items()})
print('幾何設定：', config)
""")
cell('markdown','## 參數與函式比較\n\n以下是同一份切分下已完成的初始實驗。F1 是原始 AE 像素門檻方法的 Train 驗證結果，尚未加入正式幾何校正；不是原 Sample Notebook 儲存的成績。512 設定也同時更改 batch，不能把差異完全歸因解析度。')
cell('code',"""for row in evidence['experiments']:
    c = row['config']
    print(c['name'], 'size=', c['image_size'], 'width=', c['width'], 'depth=', c['depth'],
          'lr=', c['learning_rate'], 'batch=', c['batch_size'], 'loss=', c['loss'],
          'best_epoch=', row['best_epoch'], 'normal_MSE=', row['validation_normal_metrics']['mse'],
          'validation_pixel_F1=', row['validation_pixel_metrics']['f1'])
display(NotebookImage(filename='figures/loss_curves.png'))
""")
cell('markdown','## 最終 Loss 與 F1 Accuracy\n\n以下以原先 1,150 張 Test 的逐張計數重新加總計算，不重新讀取 Test 影像。三個網路的 Test 重建誤差沿用相同 checkpoint 的既有紀錄；幾何後處理不改變神經網路輸出。三網路平均重建的 MSE 只是診斷，實際偵測使用 RMS3 殘差一致性分數。')
cell('code',"""def metrics_from_counts(counts):
    tp, fp, fn, tn = [int(x) for x in counts]
    div = lambda a, b: a / b if b else 0.0
    return {'precision': div(tp, tp + fp), 'recall': div(tp, tp + fn),
            'f1': div(2 * tp, 2 * tp + fp + fn), 'accuracy': div(tp + tn, tp + fp + fn + tn)}
recorded_rows = json.loads(Path('delivery/test_per_image.json').read_text(encoding='utf-8'))
recorded_counts = np.asarray([r['counts'] for r in recorded_rows], dtype=np.int64).sum(0)
measured = metrics_from_counts(recorded_counts)
expected = evidence['formal_test']['pixel_metrics']
assert len(recorded_rows) == 1150
assert recorded_counts.tolist() == [expected[k] for k in ['tp', 'fp', 'fn', 'tn']]
for key in measured:
    assert np.isclose(measured[key], expected[key], rtol=1e-12, atol=1e-12)
print('既有完整 Test 計數 TP FP FN TN:', recorded_counts.tolist())
print('重新加總既有計數:', json.dumps(measured, indent=2))
print('Test 每個模型的重建誤差:', json.dumps(evidence['test_reconstruction']['each_model'], indent=2))
print('平均重建診斷:', evidence['test_reconstruction']['mean_output_diagnostic'])
print('Image F1（另一指標）:', evidence['formal_test']['image_metrics_separate']['f1'])
print('Pixel F1 是否達0.96:', measured['f1'] >= 0.96)
print('歷史官方 Test 比較次數:', evidence['official_test_evaluation_rounds'])
display(NotebookImage(filename='figures/test_progress.png'))
display(NotebookImage(filename='figures/recorded_test_examples.png'))
""")
cell('markdown','## 過擬合與後續探索\n\n網路只使用 800 張正常圖訓練，正常保留圖作 checkpoint 選擇；幾何與篩選使用配適折的弱標註。兩組五折都來自已反覆使用的 350 張驗證圖，並非獨立資料；官方 Test 累計比較五次，不能宣稱全無過擬合。近期收縮式 AE、小型 VAE 和梯度損失皆未通過各輪固定採用條件，因此正式模型維持原設定。下列是已完成的探索摘要，完整歷史訓練快取不在這份精簡 Notebook；正式模型的程式與權重已完整內建。')
cell('code',"""for name, report in evidence['cross_validation'].items():
    print(name, 'OOF pixel F1:', report['out_of_fold']['f1'])
for version, report in evidence['recent_experiments'].items():
    print('Round', version, 'adopt:', report['adopt_candidate'])
    for row in report['primary']:
        print(row['training_seed'], row['fold_seed'], 'F1=', row['held_out']['f1'],
              'delta matched=', row['difference_matched'], 'paired95=', row['paired_matched_95'],
              'normal false images=', row['normal_false_images'])
display(NotebookImage(filename='figures/cross_validation.png'))
""")
cell('markdown','## 實際推論核對\n\n這格會真的執行三個網路與固定幾何模型。內建影像來自官方 **Train 保留組**，沒有拿這三張結果當作 Test 或新泛化成績。預測函式只接收影像；遮罩僅用於顯示。')
cell('code',"""from PIL import Image as PILImage
samples = json.loads(Path('delivery/samples.json').read_text(encoding='utf-8'))
demo_images = np.stack([np.asarray(PILImage.open('delivery/' + s['image']).convert('L'), dtype=np.float32) / 255.0 for s in samples])[:, None]
demo_prediction = runtime.predict_batch(demo_images, networks, geometry, config, device)
assert demo_prediction.shape == (3, 512, 512) and demo_prediction.dtype == bool
np.savez_compressed('delivery/demo_inference.npz', predictions=demo_prediction)
fig, axes = plt.subplots(3, 3, figsize=(8, 7))
for i, sample in enumerate(samples):
    label = np.zeros((512, 512), dtype=bool) if sample['mask'] is None else np.asarray(PILImage.open('delivery/' + sample['mask']).convert('L')) > 0
    for j, values in enumerate([demo_images[i, 0], label, demo_prediction[i]]):
        axes[i, j].imshow(values, cmap='gray', vmin=0, vmax=1)
        axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
    axes[i, 0].set_ylabel('Train validation ' + str(sample['validation_index']))
for ax, title in zip(axes[0], ['Input', 'Weak label (display only)', 'Frozen prediction']):
    ax.set_title(title)
fig.tight_layout(); plt.show(); plt.close(fig)
print('已完成三張 Train 保留影像的實際推論；未新增 Test 評估。')
""")
cell('markdown','## 完整資料下載與重訓選項\n\n預設旗標皆為 False。需要重跑時先在第一格改開關，再重新執行相關格。下載的是作業指定 Class8，會核對 MD5。重訓會另建工作目錄，依正式設定訓練 Compact AE 與兩個去雜訊 AE，再以固定設定配適 Train 幾何模型、執行兩組五折；不會覆寫內建權重或自動評估 Test。`RETRAIN_ALL_ABLATIONS=True` 另重跑初始十組設定。不同硬體與套件版本可能造成數值差異，應將新結果與歷史紀錄分開。')
cell('code',"""import subprocess, shutil, time
if RUN_DOWNLOAD:
    subprocess.run([sys.executable, 'scripts/prepare_data.py'], check=True)
else:
    print('資料下載未啟動。')
if RUN_RETRAIN:
    data = WORKSPACE / 'data/Class8'
    if not data.exists():
        raise RuntimeError('請先啟用 RUN_DOWNLOAD 下載完整資料。')
    TRAINED_WORKSPACE = WORKSPACE.parent / ('hw2_retrain_' + time.strftime('%Y%m%d_%H%M%S'))
    TRAINED_WORKSPACE.mkdir(exist_ok=False)
    for name in SOURCE_SHA256:
        target = TRAINED_WORKSPACE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WORKSPACE / name, target)
    (TRAINED_WORKSPACE / 'delivery').mkdir()
    shutil.copy2('delivery/fixed_config.json', TRAINED_WORKSPACE / 'delivery/fixed_config.json')
    shutil.copytree(data, TRAINED_WORKSPACE / 'data/Class8')
    args = [sys.executable, str(TRAINED_WORKSPACE / 'final_runtime.py'), 'train']
    if RETRAIN_ALL_ABLATIONS:
        args.append('--all-ablations')
    subprocess.run(args, cwd=TRAINED_WORKSPACE, check=True)
    subprocess.run([sys.executable, 'final_runtime.py', 'cross-validate'], cwd=TRAINED_WORKSPACE, check=True)
    print('新重訓結果:', TRAINED_WORKSPACE)
else:
    print('重訓未啟動；使用內建正式權重。')
""")
cell('markdown','## 完整 Test 評估選項\n\n只有自行設定 `RUN_TEST=True` 才讀取完整 Test。預設評估內建正式權重，需先下載完整資料。若同時完成重訓，可設 `EVALUATE_RETRAINED=True` 評估新重訓模型。新評估寫入獨立 JSON，不改動原來 0.885501 的紀錄。Test 僅計分，不能拿來改門檻或選參數。')
cell('code',"""if RUN_TEST:
    if EVALUATE_RETRAINED:
        if 'TRAINED_WORKSPACE' not in globals():
            raise RuntimeError('請先完成獨立重訓。')
        subprocess.run([sys.executable, 'final_runtime.py', 'evaluate-test', '--retrained'], cwd=TRAINED_WORKSPACE, check=True)
    else:
        if not (WORKSPACE / 'data/Class8/Test').exists():
            raise RuntimeError('請先下載完整資料。')
        recomputed_test = runtime.evaluate_official_test()
else:
    print('完整 Test 未重新評估。上方成績來自既有 Test 計數與紀錄。')
""")
cell('markdown','## 參考與授權\n\n- 課程 `2026_AD_Homework.pptx` 第 7 至 11 頁。\n- [指定 DAGM 資料集](https://zenodo.org/records/8086136)。\n- [Semi-supervised Anomaly Detection using AutoEncoders](https://arxiv.org/abs/2001.03674)。\n- [範例架構原始程式](https://github.com/msminhas93/anomaly-detection-using-autoencoders)，MIT 授權已內嵌為 `LICENSE_SAMPLE.txt`。\n\n本次只選 DAGMC8，未實作 RSDDsI。')
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11'),colab=dict(provenance=[])),cells=cells)
path=out/'AD_HW2_唐懷毅_P77151087.ipynb';path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
(r/'qa/final_notebook_manifest.json').write_text(json.dumps(dict(source_sha256=manifest,asset_sha256={n:sha(b) for n,b in files.items()},bundle_sha256=sha(payload),cells=len(cells),code_cells=sum(c['cell_type']=='code' for c in cells),notebook_bytes=path.stat().st_size),ensure_ascii=False,indent=2),encoding='utf-8')
print('Created self-contained final Notebook:',len(cells),'cells',round(path.stat().st_size/1024/1024,2),'MiB')
