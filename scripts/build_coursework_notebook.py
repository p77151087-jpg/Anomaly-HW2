"""Replace the packaging-oriented notebook with a readable homework notebook."""
from pathlib import Path
import ast,json,shutil,zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'final_submission/AD_HW2_唐懷毅_P77151087.ipynb'
BACKUP=ROOT/'archive/final_before_readable_20261022'
BACKUP.mkdir(parents=True,exist_ok=True)
if not (BACKUP/OUT.name).exists():shutil.copy2(OUT,BACKUP/OUT.name)
for name in ['final_delivery_verification.json','final_notebook_execution_verification.json','final_notebook_manifest.json']:
    if not (BACKUP/name).exists():shutil.copy2(ROOT/'qa'/name,BACKUP/name)

def source(file,name):
    text=(ROOT/file).read_text(encoding='utf-8')
    node=next(n for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
    start=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])-1
    return '\n'.join(text.splitlines()[start:node.end_lineno])+'\n'

cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.strip()+'\n',id=f'coursework-{len(cells):02d}'))
def code(s,fold=False):
    metadata={'jupyter':{'source_hidden':True},'colab':{'cellView':'form'}} if fold else {}
    cells.append(dict(cell_type='code',metadata=metadata,source=s.strip()+'\n',outputs=[],execution_count=None,id=f'coursework-{len(cells):02d}'))

md('''# 作業二 Autoencoder 異常偵測

**姓名：唐懷毅　學號：P77151087**  
**資料集：DAGM Class8（DAGMC8）**

本作業以正常影像訓練 Autoencoder，再由「原圖與重建圖的差異」找出缺陷。
最後使用一個 Compact AE、兩個去雜訊 AE，並用 Train 的橢圓標註校正預測形狀。
因此，神經網路只用正常圖訓練，整個流程則是半監督學習。

內容依序為：資料準備 → 模型 → 訓練 → Loss 與參數比較 → 缺陷預測 → Accuracy 和 F1-score。

**執行方式**：將解壓縮的 Class8 放在 `data/Class8`。
若要載入這次已訓練的模型，先將另附的「HW2 模型與結果」壓縮檔解壓縮到 Notebook 所在資料夾；若要自行訓練，將下方 `TRAIN_AGAIN` 改為 `True`。
預設載入已完成的模型，呈現既有結果；完整 Test 重新計分另有開關。
''')
md('## 1 匯入套件與設定參數')
code('''from pathlib import Path
import json
import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge, LogisticRegression
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

# 在本專案或解壓縮後的資料夾執行，通常不需要更改路徑。
PROJECT_DIR = Path.cwd()
if not (PROJECT_DIR / 'results').exists() and (PROJECT_DIR.parent / 'results').exists():
    PROJECT_DIR = PROJECT_DIR.parent
DATA_DIR = PROJECT_DIR / 'data' / 'Class8'
MODEL_DIR = PROJECT_DIR / 'results'
ASSET_DIR = PROJECT_DIR / 'coursework_assets'

TRAIN_AGAIN = False           # True：重新訓練，結果另存 hw2_retraining
RECALCULATE_TEST = False      # True：重新讀取完整 Test 計分
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False

set_seed()
print('使用裝置：', DEVICE)
''')
md('''## 2 讀取資料與切分

所有影像都是 512 × 512 灰階圖，像素除以 255，縮放到 0～1。
原圖只從 Train、Test 根目錄讀取，`Label` 資料夾內的遮罩用於標註。

| 用途 | 正常影像 | 缺陷影像 |
|---|---:|---:|
| AE 訓練 | 800 | 0 |
| 正常驗證 | 200 | 0 |
| 幾何校正 | 上述 200 | 150 |
| 官方 Test | 1000 | 150 |

正常驗證的 200 張也是幾何校正組的一部分。資料下載：[課程指定的 DAGM Class8](https://zenodo.org/records/8086136)。
''')
code('''def read_records(folder):
    masks = {p.name.split('_')[0]: p for p in (folder / 'Label').glob('*.PNG')}
    return [{'image': p, 'mask': masks.get(p.stem)} for p in sorted(folder.glob('*.PNG'))]

def read_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('L'), dtype=np.float32) / 255.0

def read_mask(record):
    if record['mask'] is None:
        return np.zeros((512, 512), dtype=bool)
    with Image.open(record['mask']) as image:
        return np.asarray(image.convert('L')) > 0

def load_images(records):
    return np.stack([read_image(r['image']) for r in records])[:, None]

train_records = read_records(DATA_DIR / 'Train')
if train_records:
    normal = [r for r in train_records if r['mask'] is None]
    defective = [r for r in train_records if r['mask'] is not None]
    order = np.random.default_rng(42).permutation(len(normal))
    train_normal = [normal[i] for i in order[:800]]
    validation_normal = [normal[i] for i in order[800:]]
    calibration_records = validation_normal + defective
    print('AE 訓練正常圖：', len(train_normal))
    print('正常驗證圖：', len(validation_normal), '；校正組缺陷圖：', len(defective))
else:
    train_normal, validation_normal, calibration_records = [], [], []
    print('尚未放入完整 Class8；先載入已訓練模型與附帶的 Train 範例。')
''')
md('''## 3 Autoencoder 模型

### 3.1 Compact AE

編碼器將影像縮小，通道數依序為 16、32、64、128；解碼器再還原成原尺寸。
這個模型沒有直接把輸入傳到輸出的跳接，必須透過瓶頸學習正常紋理。
活化使用 LeakyReLU，輸出使用 Sigmoid。
''')
compact=source('hw2.py','activation')+'\n'+source('hw2.py','CompactAutoencoder')
compact=compact.replace('width: int, depth: int, activation_name: str','width: int = 16, depth: int = 4, activation_name: str = "leaky_relu"')
compact=compact.replace('"""A bottleneck autoencoder with no input-to-output skip connections."""','"""透過瓶頸重建影像，不使用輸入到輸出的跳接。"""')
code(compact)
md('''### 3.2 去雜訊 AE

訓練時在正常圖上加入合成線條與微量雜訊，讓模型學習還原乾淨圖。
使用兩個相同架構、不同種子（42、123）的模型，減少單一訓練結果的影響。
此架構保留編碼與解碼之間的跳接，輸出的是修復後影像。
''')
code(source('denoise_hw2.py','DenoisingAutoencoder').replace('# Residual reconstruction permits the model to preserve normal fine texture.','# 將修復殘差加回輸入，以保留正常紋理。'))
md('''## 4 訓練設定與程式

| 設定 | Compact AE | 去雜訊 AE |
|---|---|---|
| 輸入尺寸 | 512 × 512 | 隨機裁切 256 × 256 |
| Batch size | 4 | 8 |
| Learning rate | 0.001 | 0.001 |
| Optimizer | Adam | AdamW |
| Epoch 上限 | 20 | 50 |
| Loss | MSE | MSE ＋ 0.2 × 合成區域 MSE |
| 最佳模型選擇 | 正常驗證 MSE 最低 | 正常圖的合成修復 Loss 最低 |

去雜訊 AE 使用 Cosine 學習率調整與 patience 12 的提前停止。
三個 AE 的訓練和選擇 checkpoint 都不使用真實缺陷圖。
''')
code('''def make_loader(images, batch_size, shuffle=False):
    return DataLoader(TensorDataset(torch.from_numpy(images)), batch_size=batch_size,
                      shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(42))

@torch.inference_mode()
def normal_mse(model, images):
    model.eval()
    total, pixels = 0.0, 0
    for (x,) in make_loader(images, 4):
        x = x.to(DEVICE)
        total += F.mse_loss(model(x), x, reduction='sum').item()
        pixels += x.numel()
    return total / pixels

def train_compact(training, validation, directory):
    set_seed(42)
    model = CompactAutoencoder().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE.type == 'cuda')
    loader = make_loader(training, 4, shuffle=True)
    history, best = [], float('inf')
    directory.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, 21):
        model.train()
        total = 0.0
        for (x,) in loader:
            x = x.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16,
                                enabled=DEVICE.type == 'cuda'):
                loss = F.mse_loss(model(x), x)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(x)
        val_loss = normal_mse(model, validation)
        history.append({'epoch': epoch, 'train_objective': total / len(training),
                        'validation_mse': val_loss})
        if val_loss < best:
            best = val_loss
            torch.save({'state_dict': model.state_dict(), 'epoch': epoch}, directory / 'best.pt')
        print(f'Compact epoch {epoch:2d}  train={total / len(training):.6f}  val={val_loss:.6f}')
    (directory / 'history.json').write_text(json.dumps(history), encoding='utf-8')
''')
md('''### 合成異常與去雜訊 Loss

以下函式在正常圖上產生隨機彎曲線條，正負亮度皆可能出現。
`mask` 是程式產生的合成線條位置，不是真實缺陷標註。
Loss 除了全圖 MSE，也加強線條區域的修復。
''')
code(source('denoise_hw2.py','corrupt').replace('"""Random signed, curved Gaussian strokes; samples use no real defect masks."""','"""在正常圖上合成彎曲線條與雜訊。"""')+'\n'+source('denoise_hw2.py','objective')+'\n'+source('denoise_hw2.py','crops'))
code('''@torch.inference_mode()
def validate_denoising(model, images):
    model.eval()
    generator = torch.Generator(device=DEVICE).manual_seed(20261006)
    rng = np.random.default_rng(20261006)
    total = 0.0
    for start in range(0, len(images), 8):
        indices = np.arange(start, min(start + 8, len(images)))
        clean = crops(images, indices, 256, rng, False).to(DEVICE)
        noisy, mask = corrupt(clean, generator)
        total += objective(model(noisy), clean, mask, 0.2).item() * len(indices)
    return total / len(images)

def train_denoising(seed, training, validation, directory):
    set_seed(seed)
    model = DenoisingAutoencoder().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 50, eta_min=5e-5)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE.type == 'cuda')
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    history, best, stale = [], float('inf'), 0
    directory.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, 51):
        model.train()
        indices = rng.permutation(len(training))
        total = 0.0
        for start in range(0, len(indices), 8):
            batch = indices[start:start + 8]
            clean = crops(training, batch, 256, rng, True).to(DEVICE)
            noisy, mask = corrupt(clean, generator)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16,
                                enabled=DEVICE.type == 'cuda'):
                loss = objective(model(noisy), clean, mask, 0.2)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(batch)
        val_loss = validate_denoising(model, validation)
        history.append({'epoch': epoch, 'training_objective': total / len(training),
                        'validation': {'objective': val_loss}})
        if val_loss < best:
            best, stale = val_loss, 0
            torch.save({'state_dict': model.state_dict(), 'epoch': epoch}, directory / 'best.pt')
        else:
            stale += 1
        scheduler.step()
        print(f'Denoising seed {seed} epoch {epoch:2d}  val={val_loss:.6f}')
        if stale >= 12:
            break
    (directory / 'history.json').write_text(json.dumps(history), encoding='utf-8')
''')
md('''### 載入或重新訓練

下方預設載入已訓練的模型；若開啟 `TRAIN_AGAIN`，新模型另存到 `hw2_retraining`，保留原來的結果。
''')
code('''if TRAIN_AGAIN:
    if len(train_normal) != 800 or len(validation_normal) != 200:
        raise ValueError('重新訓練前，請先放入完整的 Class8 資料。')
    MODEL_DIR = PROJECT_DIR / 'hw2_retraining'
    if MODEL_DIR.exists() and any(MODEL_DIR.iterdir()):
        raise FileExistsError('hw2_retraining 已有結果，請先保留或改用其他資料夾。')
    training_images = load_images(train_normal)
    validation_images = load_images(validation_normal)
    train_compact(training_images, validation_images, MODEL_DIR / 'compact_fullres')
    for seed in [42, 123]:
        train_denoising(seed, training_images, validation_images, MODEL_DIR / f'denoise_seed{seed}')
    del training_images, validation_images

models = {'compact_fullres': CompactAutoencoder(),
          'denoise_seed42': DenoisingAutoencoder(),
          'denoise_seed123': DenoisingAutoencoder()}
for name, model in models.items():
    path = MODEL_DIR / name / 'best.pt'
    if not path.exists():
        raise FileNotFoundError('請先解壓縮模型檔，或開啟 TRAIN_AGAIN 自行訓練：' + str(path))
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    model.to(DEVICE).eval()
    print(name, '最佳 epoch：', checkpoint['epoch'], '參數量：', sum(p.numel() for p in model.parameters()))
''')
md('''## 5 Loss 曲線與參數比較

下圖為實際訓練紀錄。Compact 的驗證線是正常影像 MSE；去雜訊 AE 的驗證線包含合成區域修復項，兩種 Loss 不直接比較大小。
''')
code('''fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, name in zip(axes, models):
    history = json.loads((MODEL_DIR / name / 'history.json').read_text(encoding='utf-8'))
    if name == 'compact_fullres':
        train_loss = [r['train_objective'] for r in history]
        val_loss = [r['validation_mse'] for r in history]
    else:
        train_loss = [r['training_objective'] for r in history]
        val_loss = [r['validation']['objective'] for r in history]
    epochs = [r['epoch'] for r in history]
    ax.plot(epochs, train_loss, label='Train')
    ax.plot(epochs, val_loss, label='Validation')
    ax.set(title=name, xlabel='Epoch', ylabel='Loss', yscale='log')
    ax.legend()
fig.tight_layout()
plt.show()
''')
e=json.loads((ROOT/'qa/final_assets/evidence.json').read_text(encoding='utf-8'))
experiments={r['config']['name']:r for r in e['experiments']}
table='''### 參數調整

以下是初始 AE 的驗證比較，尚未加入最終橢圓校正。
除最後一列外，皆為 128 × 128、batch 16、20 epochs。

| 設定 | Learning rate | 寬度 | 深度 | Loss | 活化函式 | 驗證 MSE | 驗證 F1 |
|---|---:|---:|---:|---|---|---:|---:|
'''
for name,label in [('compact_mse','基準'),('compact_lower_lr','降低學習率'),('compact_wider','增加通道'),('compact_l1','L1 Loss'),('compact_relu','ReLU'),('compact_shallower','減少深度'),('compact_fullres','512 × 512、batch 4')]:
    row=experiments[name];c=row['config'];table+=f"| {label} | {c['learning_rate']} | {c['width']} | {c['depth']} | {c['loss']} | {c['activation']} | {row['validation_normal_metrics']['mse']:.6f} | {row['validation_pixel_metrics']['f1']:.6f} |\n"
table+='''
降低 learning rate 沒有改善這次重建結果。加寬或減少深度雖降低部分重建誤差，分割 F1 卻沒有同步增加。
保留 512 × 512 後，細裂痕資訊較完整，驗證 F1 改善最多；該列也同時改了 batch，不能把差異全部歸因於解析度。

### Test 重建 Loss

同一批正式權重的既有 Test 記錄如下，這裡呈現的是影像重建誤差。

| 模型 | Test MSE |
|---|---:|
| Compact AE | 0.0010371310 |
| 去雜訊 AE seed 42 | 0.0000059881 |
| 去雜訊 AE seed 123 | 0.0000064448 |

正常重建 Loss 低，不代表每個缺陷都能被正確分割。偵測時仍需要比較重建殘差與缺陷標註。
'''
md(table)
md('''## 6 從重建誤差產生缺陷遮罩

處理順序如下：

1. 三個 AE 分別計算「重建圖－原圖」。
2. 將 Compact 殘差與兩個去雜訊殘差合併，保留一致的異常位置。
3. 平滑異常分數，以門檻找出連通區域。
4. 校正候選區域的橢圓大小與位置，並過濾誤報。

幾何校正使用 200 張正常圖及 150 張 Train 缺陷圖的弱橢圓標註。
預測一張影像時，模型不會讀取它的真實遮罩。

### 6.1 候選區域
''')
code(source('optimize_hw2.py','extract_components').replace('# Closing joins short gaps within a crack without expanding all predictions.','# Closing 連接裂痕中的小間隙。')+'\n'+source('optimize_hw2.py','ellipse_prediction'))
md('''### 6.2 橢圓校正用的特徵

這部分計算候選區域的長短軸、彎曲程度，以及不同門檻下的形狀。
長短軸使用 Kernel Ridge 回歸，位置與角度使用 Ridge 回歸，誤報篩選使用 Logistic Regression。
下格是較細的特徵計算函式，可先略讀，再接著看 6.3 的主要預測流程。
''')
features=source('geometry_hw2.py','curve_features')+'\n'+source('multiscale_hw2.py','feature_block')+'\n'+source('multiscale_hw2.py','polarity_features')
features=features.replace('"""Local connected support at four fixed levels; receives no labels or paths."""','"""比較四個門檻下的局部形狀，不使用標註。"""')
code('#@title 橢圓校正的特徵計算\nLEVELS = (.025, .04, .06, .09)\n\n'+features,fold=True)
code('''def axis_features(c):
    short, long = c['axes']
    scale = max(long, 1.0)
    values = np.array([short, *c['curve_features'][:4], *c['polarity'][:2]]) / scale
    return [*values.tolist(), 1 / scale]

def shape_features(c):
    multi = c['multiscale']
    return list(c['axes']) + [multi[i * 19 + j] for i in range(4) for j in (3, 4, 5, 6, 9, 10, 16)]

def pose_features(c):
    short, long = c['axes']
    return [short, long, short**2, long**2, short * long, *c['curve_features']]

@torch.inference_mode()
def reconstruction_residuals(images):
    x = torch.from_numpy(images).to(DEVICE)
    return [(model(x) - x)[:, 0].cpu().numpy() for model in models.values()]

def anomaly_components(residuals):
    compact, denoise42, denoise123 = residuals
    agreement = np.sqrt(np.abs(compact) * (np.abs(denoise42) + np.abs(denoise123)) / 2)
    score = np.sqrt(np.maximum(ndi.uniform_filter(agreement**2, size=3, mode='mirror'), 0))
    score[:8] = score[-8:] = 0
    score[:, :8] = score[:, -8:] = 0
    components = extract_components(score, threshold=0.06)
    for c in components:
        c['curve_features'] = curve_features(score, c)
        c['multiscale'] = feature_block(score, c)
        c['polarity'] = polarity_features((denoise42 + denoise123) / 2, c)
    return score, components
''')
md('''### 6.3 載入校正模型與預測

已訓練的回歸模型以 JSON 保存係數與標準化參數。以下只還原這些模型，再把候選區域轉成預測橢圓。
''')
frozenclass=source('round4_hw2.py','FrozenEstimator').replace('FrozenEstimator','SavedRegression')
code(frozenclass+'\n'+'''def predict_components(components, geometry):
    axes_model, filter_model, pose_model = geometry
    corrected = []
    for c in components:
        if c['area'] < 12 or c['elongation'] < 1.5:
            continue
        if filter_model.predict_proba([shape_features(c)])[0, 1] < 0.5:
            continue
        axes = axes_model.predict([axis_features(c)])[0] * max(c['axes'][1], 1.0)
        pose = pose_model.predict([pose_features(c)])[0]
        current = dict(c)
        current['axes'] = np.clip(axes, [2, 4], [50, 120])
        current['center'] = c['center'] + np.clip(pose[2:4], -10, 10) @ c['vectors'].T
        angle = np.clip(pose[4], -0.4, 0.4)
        rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        current['vectors'] = c['vectors'] @ rotation
        corrected.append(current)
    return ellipse_prediction(corrected, 12, 0, 0, 1.5)

def predict_images(images, geometry):
    residuals = reconstruction_residuals(images)
    predictions, scores = [], []
    for i in range(len(images)):
        score, components = anomaly_components([r[i] for r in residuals])
        predictions.append(predict_components(components, geometry))
        scores.append(score)
    return np.stack(predictions), np.stack(scores)
''')
md('''### 6.4 重新訓練時的幾何配適

只有開啟 `TRAIN_AGAIN` 才執行配適。軸長和位置回歸只使用能配對到 Train 缺陷標註的候選；篩選器也使用正常候選學習減少誤報。
''')
code('''def fit_geometry(records):
    axis_x, axis_y, pose_x, pose_y, filter_x, filter_y = [], [], [], [], [], []
    for start in range(0, len(records), 4):
        batch = records[start:start + 4]
        residuals = reconstruction_residuals(load_images(batch))
        for i, record in enumerate(batch):
            _, components = anomaly_components([r[i] for r in residuals])
            matched = None
            if record['mask'] is not None and components:
                points = np.argwhere(read_mask(record))
                center = points.mean(0)
                eigenvalues, vectors = np.linalg.eigh(np.cov(points - center, rowvar=False))
                axes = np.sqrt(eigenvalues) * 2
                nearest = int(np.argmin([np.linalg.norm(c['center'] - center) for c in components]))
                c = components[nearest]
                if np.linalg.norm(c['center'] - center) <= 10:
                    matched = nearest
                    direction = vectors[:, 1] @ c['vectors']
                    if direction[1] < 0:
                        direction *= -1
                    shift = (center - c['center']) @ c['vectors']
                    axis_x.append(axis_features(c))
                    axis_y.append(axes / max(c['axes'][1], 1.0))
                    pose_x.append(pose_features(c))
                    pose_y.append([*axes, *shift, float(np.arctan2(direction[0], direction[1]))])
            for j, c in enumerate(components):
                if c['area'] >= 12 and c['elongation'] >= 1.5:
                    filter_x.append(shape_features(c))
                    filter_y.append(int(j == matched))
    axes_model = make_pipeline(StandardScaler(), KernelRidge(alpha=0.001, kernel='rbf', gamma=0.03125)).fit(axis_x, axis_y)
    filter_model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000, random_state=42)).fit(filter_x, filter_y)
    pose_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(pose_x, pose_y)
    return axes_model, filter_model, pose_model

if TRAIN_AGAIN:
    import joblib
    geometry = fit_geometry(calibration_records)
    joblib.dump(geometry, MODEL_DIR / 'geometry.joblib')
else:
    saved_geometry = json.loads((ASSET_DIR / 'geometry_model.json').read_text(encoding='utf-8'))
    geometry = tuple(SavedRegression(s) for s in saved_geometry['models'])
print('幾何校正模型已載入。')
''')
md('''## 7 預測範例與過擬合觀察

以下使用一張正常與兩張缺陷的 **Train 保留影像**，顯示原圖、異常分數、弱橢圓標註與預測結果。
為看清楚細裂痕，圖片只顯示局部；模型仍接收完整 512 × 512 影像。
''')
code('''if calibration_records:
    examples = [calibration_records[i] for i in [0, 200, 201]]
else:
    sample_info = json.loads((ASSET_DIR / 'examples.json').read_text(encoding='utf-8'))
    examples = [{'image': ASSET_DIR / row['image'],
                 'mask': ASSET_DIR / row['mask'] if row['mask'] else None} for row in sample_info]

example_images = load_images(examples)
example_predictions, example_scores = predict_images(example_images, geometry)
fig, axes = plt.subplots(3, 4, figsize=(10, 7))
for i, record in enumerate(examples):
    truth = read_mask(record)
    center = np.argwhere(truth).mean(0).astype(int) if truth.any() else np.array([256, 256])
    y, x = np.clip(center, 64, 448)
    crop = np.s_[y-64:y+64, x-64:x+64]
    values = [example_images[i, 0], example_scores[i], truth, example_predictions[i]]
    for j, value in enumerate(values):
        axes[i, j].imshow(value[crop], cmap='magma' if j == 1 else 'gray')
        axes[i, j].axis('off')
for ax, title in zip(axes[0], ['Input', 'Anomaly score', 'Weak label', 'Prediction']):
    ax.set_title(title)
fig.tight_layout()
plt.show()
''')
md('''訓練以正常保留圖的 Loss 選最佳模型，幾何校正則在 Train 的標註上學習。
先前兩組五折幾何驗證的 F1 分別為 0.898244、0.901805，但這批驗證資料曾被反覆使用，不能保證完全沒有選模過擬合。
因此沒有繼續根據同一批資料的小幅差異更換正式模型。

## 8 Accuracy 與 F1-score

以下以**缺陷像素為正類**計算。整張圖的正常背景很多，因此 Accuracy 與 F1-score 需要一起看。

- TP：正確找出的缺陷像素。
- FP：正常像素被誤判成缺陷。
- FN：漏掉的缺陷像素。
- TN：正確判斷的正常像素。

Accuracy = (TP + TN) / (TP + FP + FN + TN)  
F1-score = 2 × TP / (2 × TP + FP + FN)
''')
code('''def pixel_counts(prediction, truth):
    tp = np.count_nonzero(prediction & truth)
    fp = np.count_nonzero(prediction & ~truth)
    fn = np.count_nonzero(~prediction & truth)
    tn = np.count_nonzero(~prediction & ~truth)
    return np.array([tp, fp, fn, tn], dtype=np.int64)

def accuracy_and_f1(counts):
    tp, fp, fn, tn = [int(n) for n in counts]
    accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return accuracy, f1

if RECALCULATE_TEST:
    test_records = read_records(DATA_DIR / 'Test')
    if len(test_records) != 1150:
        raise ValueError('完整 Test 應有 1150 張影像。')
    counts = np.zeros(4, dtype=np.int64)
    for start in range(0, len(test_records), 4):
        batch = test_records[start:start + 4]
        predictions, _ = predict_images(load_images(batch), geometry)
        for prediction, record in zip(predictions, batch):
            counts += pixel_counts(prediction, read_mask(record))
    print('本次重新計算的完整 Test 結果：')
else:
    # 先前已完成的 1150 張 Test 計數；這格只換算指標，不重新預測 Test。
    counts = np.array([186785, 27574, 20730, 301230511], dtype=np.int64)
    print('先前正式模型的完整 Test 結果：')
    if TRAIN_AGAIN:
        print('這是原正式模型的紀錄；新重訓模型須開啟 RECALCULATE_TEST 才能另行計分。')

accuracy, f1 = accuracy_and_f1(counts)
print(f'Accuracy：{accuracy:.9f}（{accuracy:.6%}）')
print(f'F1-score：{f1:.9f}')
''')
md('''### 結果說明

正式模型的 **Accuracy 為 99.983977%，F1-score 為 0.885501**。

Accuracy 表示全部像素中有多少判斷正確，包含正常背景與缺陷。
F1-score 同時考慮缺陷偵測的 Precision 和 Recall，反映誤報與漏檢的平衡。
由於正常背景占大多數，Accuracy 很高仍可能漏掉部分缺陷，因此本作業同時報告兩者。
''')
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),cells=cells)
OUT.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')

# Ordinary external files replace the long encoded checkpoint cell.
assets=ROOT/'coursework_assets';assets.mkdir(exist_ok=True)
frozen=json.loads((ROOT/'results/optimization_v4/frozen_selection.json').read_text(encoding='utf-8'))
(assets/'geometry_model.json').write_text(json.dumps({'models':frozen['models']},indent=2),encoding='utf-8')
sample_info=json.loads((ROOT/'qa/final_assets/samples.json').read_text(encoding='utf-8'))
examples=[]
for row in sample_info:
    for name in [row['image'],row['mask']]:
        if name:shutil.copy2(ROOT/'qa/final_assets'/name,assets/name)
    examples.append({'image':row['image'],'mask':row['mask']})
(assets/'examples.json').write_text(json.dumps(examples,indent=2),encoding='utf-8')
support=ROOT/'delivery_resources';support.mkdir(exist_ok=True)
package=support/'HW2_模型與結果.zip'
with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
    for name in ['compact_fullres','denoise_seed42','denoise_seed123']:
        for filename in ['best.pt','history.json']:
            p=ROOT/'results'/name/filename;z.write(p,p.relative_to(ROOT).as_posix())
    for p in sorted(assets.iterdir()):z.write(p,p.relative_to(ROOT).as_posix())
print('Readable Notebook:',len(cells),'cells,',OUT.stat().st_size,'bytes')
print('Optional model resources:',package.stat().st_size,'bytes')
