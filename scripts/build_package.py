"""Package a self-contained Colab notebook and measured evidence for review."""

from pathlib import Path
import base64
import hashlib
import json
import shutil
import uuid
import zipfile
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission"


def markdown(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}


def exact_source_line_endings(cells):
    """Restore frozen bytes after IPython's platform-dependent text writing."""
    hashes = {}
    for cell in cells:
        text = ''.join(cell['source'])
        if cell['cell_type'] != 'code' or not text.startswith('%%writefile '):
            continue
        name = text.split('\n', 1)[0].split(' ', 1)[1]
        path = ROOT / name
        raw = path.read_bytes()
        normalized = path.read_text(encoding='utf-8')
        assert raw in (normalized.encode('utf-8'), normalized.replace('\n', '\r\n').encode('utf-8')), name
        hashes[name] = hashlib.sha256(raw).hexdigest()
    return code('# Restore exact source bytes after %%writefile on Windows or Linux.\n'
        'from pathlib import Path\nimport hashlib\n'
        'source_byte_hashes = ' + json.dumps(hashes, indent=2, ensure_ascii=False) + '\n'
        'for name, expected in source_byte_hashes.items():\n'
        "    path = Path(name)\n    text = path.read_text(encoding='utf-8')\n"
        "    candidates = (text.encode('utf-8'), text.replace('\\n', '\\r\\n').encode('utf-8'))\n"
        '    exact = next((raw for raw in candidates if hashlib.sha256(raw).hexdigest() == expected), None)\n'
        "    if exact is None:\n        raise RuntimeError('Embedded source differs from frozen bytes: ' + name)\n"
        '    path.write_bytes(exact)\n')


def main():
    OUT.mkdir(exist_ok=True)
    selection = json.loads((ROOT / "results" / "selection.json").read_text(encoding="utf-8"))
    final = json.loads((ROOT / "results" / "optimization_v2" / "test.json").read_text(encoding="utf-8"))
    third = json.loads((ROOT / "results" / "optimization_v3" / "test.json").read_text(encoding="utf-8"))
    fourth = json.loads((ROOT / 'results/optimization_v4/test.json').read_text(encoding='utf-8'))
    eighth = json.loads((ROOT / 'results/optimization_v8/verification.json').read_text(encoding='utf-8'))
    assert eighth['passed'] and not eighth['adopt_candidate']
    ninth = json.loads((ROOT / 'results/optimization_v9/verification.json').read_text(encoding='utf-8'))
    assert ninth['passed'] and not ninth['adopt_candidate']
    tenth = json.loads((ROOT / 'results/optimization_v10/verification.json').read_text(encoding='utf-8'))
    assert tenth['passed'] and not tenth['adopt_candidate']
    eleventh = json.loads((ROOT / 'results/optimization_v11/verification.json').read_text(encoding='utf-8'))
    assert eleventh['passed'] and not eleventh['adopt_candidate']
    twelfth = json.loads((ROOT / 'results/optimization_v12/verification.json').read_text(encoding='utf-8'))
    assert twelfth['passed'] and not twelfth['adopt_candidate']
    thirteenth = json.loads((ROOT / 'results/optimization_v13/verification.json').read_text(encoding='utf-8'))
    assert thirteenth['passed'] and not thirteenth['adopt_candidate']
    fourteenth = json.loads((ROOT / 'results/optimization_v14/verification.json').read_text(encoding='utf-8'))
    assert fourteenth['passed'] and not fourteenth['adopt_candidate']
    fifteenth = json.loads((ROOT / 'results/optimization_v15/verification.json').read_text(encoding='utf-8'))
    assert fifteenth['passed'] and not fifteenth['adopt_candidate']
    sixteenth = json.loads((ROOT / 'results/optimization_v16/verification.json').read_text(encoding='utf-8'))
    assert sixteenth['passed'] and not sixteenth['adopt_candidate']
    seventeenth = json.loads((ROOT / 'results/optimization_v17/verification.json').read_text(encoding='utf-8'))
    assert seventeenth['passed']
    expanded17 = json.loads((ROOT / 'results/optimization_v17/expanded_calibration.json').read_text(encoding='utf-8'))
    synthetic17 = json.loads((ROOT / 'results/optimization_v17/synthetic_diagnosis.json').read_text(encoding='utf-8'))
    assert expanded17['passed'] and synthetic17['passed']
    eighteenth=json.loads((ROOT/'results/optimization_v18/verification.json').read_text(encoding='utf-8'))
    assert eighteenth['passed'] and not eighteenth['official_test_loaded']
    nineteenth=json.loads((ROOT/'results/optimization_v19/verification.json').read_text(encoding='utf-8'))
    assert nineteenth['passed'] and not nineteenth['official_test_loaded']
    twentieth=json.loads((ROOT/'results/optimization_v20/verification.json').read_text(encoding='utf-8'))
    twentyfirst=json.loads((ROOT/'results/optimization_v21/verification.json').read_text(encoding='utf-8'))
    assert twentieth['passed'] and twentyfirst['passed']
    twentysecond=json.loads((ROOT/'results/optimization_v22/verification.json').read_text(encoding='utf-8'))
    assert twentysecond['passed'] and not twentysecond['official_test_loaded']
    twentythird=json.loads((ROOT/'results/optimization_v23/verification.json').read_text(encoding='utf-8'))
    assert twentythird['passed'] and not twentythird['official_test_loaded']
    cells = [
        markdown("# AD HW2 自動編碼器異常偵測\n\n唐懷毅 P77151087\n\n"
                 "本 Notebook 提供 DAGM Class8 的完整重現流程。AE 只用正常影像訓練，使用官方 Train 留出的驗證資料選擇模型與門檻，再評估官方 Test。第三輪起的後處理使用 Train 缺陷弱遮罩，第六輪另實驗有監督小型區域網路，整個流程並非完全無監督。\n\n"
                 "請先在 Google Colab 的「執行階段 → 變更執行階段類型」選擇 GPU，再依序執行。資料約 393 MB，程式會檢查官方 MD5。"),
        markdown("## 本機實測結果\n\n以下數字由同份程式在 RTX 5060 Laptop GPU 實際執行取得，這些 Markdown 是實驗紀錄，並非假裝 Notebook 已逐格執行的輸出。\n\n"
                 f"- 第一輪 Test pixel F1：0.470246；第二輪：{final['pixel_metrics']['f1']:.6f}\n"
                 f"- 第三輪選定：`{third['frozen_selection']['selected']['name']}`\n"
                 f"- 第三輪 Test pixel F1：**{third['pixel_metrics']['f1']:.6f}**，尚未超過 0.96\n"
                 f"- 第四輪 Test pixel F1：**{fourth['pixel_metrics']['f1']:.6f}**；像素目標是否達標：{fourth['goal_achieved_pixel_f1_over_096']}\n"
                 f"- 第四輪 Image F1 另列：**{fourth['image_metrics_separate']['f1']:.6f}**，不可當作像素 F1\n"
                 f"- 第四輪誤報圖：{fourth['image_metrics_separate']['fp']}；漏檢圖：{fourth['image_metrics_separate']['fn']}\n"
                 f"- 第四輪 Pixel Precision：{fourth['pixel_metrics']['precision']:.6f}；Recall：{fourth['pixel_metrics']['recall']:.6f}\n"
                 "- 第四輪保留折 F1：0.898244；更換分折種子：0.901805\n"
                 "- 第五輪新候選的保留折 F1：0.898599、0.900789，未穩定改善，保留第四輪模型；沒有第五次 Test 評估。\n\n"
                 "- 第六輪 CNN Dice 保留折 0.862904；原模型 Dice 微調 0.899070、0.904892，未穩定改善，仍保留第四輪；Test 評估次數維持四次。\n\n"
                 "- 第七輪 192×192 寬度修正保留折 0.899903、0.903973，未穩定勝過相同分折基準。20 張記憶診斷 0.996429 不是泛化成績；目前最佳 Test 仍為第四輪。\n\n"
                 "- 第八輪實作合成裂痕預訓練，並以兩組真實影像分折比較微調、凍結及相同隨機對照，未取得穩定收益；Test 評估次數維持四次。\n\n"
                 "- 第九輪將同批合成裂痕改用各擬合折估計的弱橢圓預訓練；核對兩組五折與精確遮罩對照後，未達採用條件，保留第四輪。\n\n"
                 "- 第十輪以擬合折的輸入特徵匹配合成資料抽樣，保留前一輪的真實訓練程式；兩組五折仍未達採用條件，保留第四輪。\n\n"
                 "- 第十一輪比較 0、0.15、0.30、0.50 的 CNN 修正層 Dropout；固定資料、預訓練與增強亂數，兩組五折未見穩定收益，保留第四輪。\n\n"
                 "- 第十二輪在 Autoencoder 瓶頸比較 0、0.05、0.10、0.20 的 Dropout2d；從頭訓練兩種種子、固定第 20 epoch，核對正常重建差距與兩組五折，未達採用條件。\n\n"
                 "- 第十三輪固定三個 AE，比較四種推論時翻轉／旋轉整合；原座標還原後的兩組五折未穩定改善，保留第四輪。\n\n"
                 "- 第十四輪比較原圖與原圖加三個 AE 殘差的小型 U-Net 分割；內層選 epoch 與門檻、外層評分，未達採用條件，保留第四輪。\n\n"
                 "- 第十五輪比較 U-Net 門檻重新校正、重疊裁切推論及全圖訓練；保留逐折泛化差距與第二初始化驗證的預先計算條件，正式模型仍為第四輪。\n\n"
                 "- 第十六輪固定全圖 U-Net 權重，內層選像素位置或機率加權的橢圓後處理；核對兩組五折、逐圖計數及正常誤報，正式模型仍為第四輪。\n\n"
                 "評估包含 1,000 張正常圖與 150 張缺陷圖，將全部 512×512 像素合併計算 F1。第四輪先固定參數和係數再測試，但先前已看過前三輪 Test，屬同一測試集的第四次評估，不能宣稱全新 holdout 或保證沒有過擬合。第三輪誤報 20 張，第四輪降至 1 張。完整分析見 Word 報告。"),
        markdown("## 1 環境\n\n使用 Colab 已安裝的 PyTorch，不強制覆蓋其 CUDA 版本。"),
        code("import sys, subprocess\nfrom pathlib import Path\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'numpy', 'pillow', 'scipy', 'matplotlib', 'scikit-learn'], check=True)\nimport torch\nprint('PyTorch:', torch.__version__)\nprint('CUDA:', torch.cuda.is_available())\nif not torch.cuda.is_available():\n    raise RuntimeError('請先切換為 GPU 執行階段，再重新執行。')\nPath('scripts').mkdir(exist_ok=True)\n"),
        markdown("## 2 資料準備\n\n此程式下載指定版本的 Class8，核對 MD5，再解壓。原圖位於 Train／Test 根目錄，Label 子資料夾存放標註遮罩。"),
        code("%%writefile scripts/prepare_data.py\n" + (ROOT / "scripts" / "prepare_data.py").read_text(encoding="utf-8")),
        code("subprocess.run([sys.executable, 'scripts/prepare_data.py'], check=True)\n"),
        markdown("## 3 模型與實驗程式\n\n下列程式含範例形式的 Autoencoder、Compact Autoencoder、固定資料切分、訓練、驗證門檻搜尋和測試。\n\n"
                 "原範例 `ImageFolder` 會把 Label 內的遮罩當成輸入，本版本改用原圖清單和 Labels.txt 配對。"
                 "E0～E6 是 128×128 的參數比較，E7～E9 保留 512×512 細裂痕。"),
        code("%%writefile hw2.py\n" + (ROOT / "hw2.py").read_text(encoding="utf-8")),
        code("%%writefile LICENSE_SAMPLE.txt\n" + (ROOT / "LICENSE_SAMPLE.txt").read_text(encoding="utf-8")),
        markdown("## 4 訓練與模型選擇\n\n執行全部設定，依正常驗證 loss 儲存每組最佳權重，再依驗證像素 F1 選定最終模型。"
                 "此步驟不使用 Test 影像調整模型或門檻。已存在完整結果的設定會略過；完整重跑請使用新的空白工作目錄。"),
        code("subprocess.run([sys.executable, 'hw2.py', 'train'], check=True)\n"),
        code("import json\nselection = json.loads(Path('results/selection.json').read_text())\nprint(json.dumps(selection, indent=2, ensure_ascii=False))\n"),
        markdown("## 5 第一輪測試\n\n只在模型與門檻固定後執行。結果包含 E0 初步對照與第一輪選定的模型。第二輪只用 Train 驗證資料搜尋參數。"),
        code("subprocess.run([sys.executable, 'hw2.py', 'evaluate'], check=True)\nfinal = json.loads((Path('results') / selection['selected'] / 'test.json').read_text())\nprint(json.dumps(final, indent=2, ensure_ascii=False))\n"),
        markdown("## 6 圖表\n\n以實際結果繪製驗證 F1、loss 曲線與固定測試範例。"),
        code("%%writefile scripts/make_figures.py\n" + (ROOT / "scripts" / "make_figures.py").read_text(encoding="utf-8")),
        code("subprocess.run([sys.executable, 'scripts/make_figures.py'], check=True)\nfrom IPython.display import Image, display\nfor filename in ['validation_comparison.png', 'learning_curves.png', 'test_examples.png']:\n    display(Image(filename=str(Path('results/figures') / filename)))\n"),
        markdown("## 7 第二輪優化\n\n固定 E7 權重，依序比较 60 組殘差分數設定、96 組區域設定、72 組細調設定。350 張原有驗證圖分成兩組，每組 100 張正常、75 張缺陷；只按第一組 F1 排名，第二組檢查穩定性。這些資料都曾用於第一輪驗證，不稱為全新保留資料。\n\n暫存驗證影像與殘差約 0.83 GB，完整程式不讀取 Test 來選參數。"),
        code("%%writefile optimize_hw2.py\n" + (ROOT / "optimize_hw2.py").read_text(encoding="utf-8")),
        code("for command in ['search', 'regions', 'refine']:\n    subprocess.run([sys.executable, 'optimize_hw2.py', command], check=True)\n"),
        code("%%writefile scripts/check_optimization.py\n" + (ROOT / "scripts" / "check_optimization.py").read_text(encoding="utf-8")),
        code("subprocess.run([sys.executable, 'scripts/check_optimization.py'], check=True)\nsubprocess.run([sys.executable, 'optimize_hw2.py', 'freeze'], check=True)\n"),
        markdown("## 8 優化後測試\n\n在設定與程式雜湊固定後，對完整 1,150 張 Test 圖評估。舊版預測會同時重算以核對一致性。測試遮罩只用於計分，預測函數不接收遮罩。\n\nRMS、連通元件及橢圓擬合改善的是偵測區域；權重固定，因此重建 MSE 不會因此下降。"),
        code("subprocess.run([sys.executable, 'optimize_hw2.py', 'evaluate'], check=True)\nfinal_v2 = json.loads(Path('results/optimization_v2/test.json').read_text())\nprint(json.dumps(final_v2['pixel_metrics'], indent=2))\n"),
        code("%%writefile scripts/make_optimization_figures.py\n" + (ROOT / "scripts" / "make_optimization_figures.py").read_text(encoding="utf-8")),
        code("subprocess.run([sys.executable, 'scripts/make_optimization_figures.py'], check=True)\nfor filename in ['optimization_validation.png', 'optimization_test_examples.png']:\n    display(Image(filename=str(Path('results/figures') / filename)))\n"),
        markdown("## 參考來源\n\n- [課程指定 DAGM 資料集](https://zenodo.org/records/8086136)\n"
                 "- [Semi-supervised Anomaly Detection using AutoEncoders](https://arxiv.org/abs/2001.03674)\n"
                 "- [原始架構程式與 MIT License](https://github.com/msminhas93/anomaly-detection-using-autoencoders)\n\n"
                 "RSDDsI 未包含在本 Notebook 的實驗範圍。"),
    ]
    extra = [markdown("## 9 第三輪與過擬合檢查\n\n800 張真實正常影像訓練兩個去雜訊 AE，seed 42、123，合成細曲線作修復目標。用正常驗證修復 loss 選 checkpoint。"
                      "\n\n幾何校正另使用 Train 缺陷遮罩，採五個外層 fold、三個內層 fold 選擇形式。任一折擬合減保留 F1 大於 0.10 的候選被排除；這是診斷規則，不能保證完全沒有過擬合。"
                      "\n\n同一批驗證資料已參與先前模型開發；分折驗證不能消除先前選模偏差。完整程序約需數 GB 驗證快取，GPU 執行時間依設備而異。")]
    third_sources = ['denoise_hw2.py', 'geometry_hw2.py', 'ensemble_hw2.py', 'round3_hw2.py',
                     'scripts/audit_round3.py', 'scripts/check_round3.py', 'scripts/run_round3.py',
                     'scripts/make_round3_figures.py']
    for name in third_sources:
        extra.append(code('%%writefile ' + name + '\n' + (ROOT / name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round3.py'], check=True)\nthird = json.loads(Path('results/optimization_v3/test.json').read_text())\nfor name in ['pixel_metrics', 'image_metrics_separate', 'pixel_bootstrap_95_interval', 'goal_achieved_pixel_f1_over_096']:\n    print(name, third[name])\n"))
    extra.append(code("for filename in ['round3_learning_curves.png', 'round3_validation.png', 'round3_test_examples.png']:\n    display(Image(filename=str(Path('results/figures') / filename)))\n"))
    extra.append(markdown("## 10 結果限制\n\n像素 F1 仍未超過 0.96。以 image F1、Accuracy 或正常類別占優勢的 weighted F1 代替，都不能算像素目標達標。"
                          "本輪只用 Train 驗證選參數，但官方 Test 已重複評估；應以另一批未接觸資料進一步確認泛化。"
                          "若課程要求所有學習元件只用正常資料，第三輪有監督幾何校正應列為延伸實驗。"))
    extra.append(markdown("## 11 第四輪尺寸正規化與誤報篩選\n\n保留三個 AE 權重，比較多門檻特徵、尺寸校正、長度正規化與規則化強度。"
                          "8 個尺寸正規化特徵經 RBF kernel ridge 預測長短軸比例，Ridge 校正姿態，Logistic regression 排除紋理誤報。"
                          "兩次五外折三內折驗證 F1 為 0.898244、0.901805；資料都曾用於開發，不是新的獨立保留資料。"
                          "\n\n下一步重現全部驗證階段，可能需要數分鐘以上。更改門檻與 closing 的敏感度比較未勝過原設定。標註只用於各擬合折學習與計分，不進入預測函數。"))
    fourth_sources = ['multiscale_hw2.py', 'extraction_hw2.py', 'round4_hw2.py', 'scripts/check_round4.py',
                      'scripts/run_round4.py', 'scripts/make_round4_figures.py']
    for name in fourth_sources:
        extra.append(code('%%writefile ' + name + '\n' + (ROOT / name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round4.py'], check=True)\nfourth = json.loads(Path('results/optimization_v4/test.json').read_text())\nfor key in ['pixel_metrics', 'image_metrics_separate', 'paired_improvement_95_interval', 'goal_achieved_pixel_f1_over_096']:\n    print(key, fourth[key])\n"))
    extra.append(code("for filename in ['round4_cross_validation.png', 'round4_test_crops.png']:\n    display(Image(filename=str(Path('results/figures') / filename)))\n"))
    extra.append(markdown("## 12 第五輪瓶頸診斷與未採用的優化\n\n本輪只讀 Train 驗證資料。第四輪的 150 張驗證缺陷皆找到候選，主要誤差是橢圓寬度。"
                          "用保留折答案置換寬度的 oracle 分數為 0.9466；這只是診斷，不是實際模型成績。"
                          "\n\n比較目標中心化、放寬裁切、明暗兩側曲線特徵、區域加權與模型平均。完整新特徵的擬合 F1 可達 0.9517，保留折卻降至 0.8668，呈現過擬合。"
                          "內外層交叉驗證為 0.898599、0.900789；兩次與第四輪的配對差值區間均含 0，因此保留第四輪，不增加 Test 評估次數。"
                          "\n\n資料量曲線使用固定外層切分，減少擬合缺陷圖後重新訓練幾何模型；它支持資料量限制，不能推算保證達標所需張數。"))
    fifth_sources=['bottleneck_hw2.py','signedcurve_hw2.py','scripts/probe_weighting_v5.py',
                   'scripts/summarize_bottleneck_v5.py','scripts/run_round5.py']
    for name in fifth_sources:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round5.py'], check=True)\nfifth = json.loads(Path('results/bottleneck_v5/verification.json').read_text())\nprint(json.dumps(fifth, indent=2, ensure_ascii=False))\nfor filename in ['bottleneck_v5.png', 'bottleneck_examples_v5.png']:\n    display(Image(filename=str(Path('results/figures') / filename)))\n"))
    extra.append(markdown("## 13 第六輪區域網路與 Dice 微調\n\n本輪實際訓練 CNN、MLP 與有限幅度的殘差 CNN，並比較原 kernel 尺寸模型的 Dice 微調、PCA 局部殘差影像特徵。三個 AE 權重固定；新增網路使用真實 Train 缺陷弱遮罩作梯度訓練，屬有監督延伸。\n\n"
                          "先分影像再增強；內層 25% 保留資料選訓練輪數，外層五折評估。殘差 CNN 的老師預測也在擬合資料內交叉擬合。CNN Dice、MLP Dice、尺寸損失為主 CNN 的保留折 F1 依序為 0.862904、0.859150、0.870685。有限幅度殘差 CNN 为 0.899277，四折選零更新。\n\n"
                          "kernel Dice 兩次分折為 0.899070、0.904892，與固定基準的配對差值區間均含零。PCA 特徵七組探索的最佳值 0.902127 已參與選方法，不是獨立驗證成績。保留第四輪，不再讀官方 Test。所有分折仍使用反覆開發的 Train 驗證資料，不能保證沒有選模偏差。\n\n"
                          "以下完整訓練會花較長時間，取決於 GPU。原始 epoch 紀錄、fold 權重與逐圖混淆計數保存在提交包；Notebook 未偽裝成已執行的输出。"))
    sixth_sources=['roi_hw2.py','overlap_hw2.py','roi_residual_hw2.py','patchkernel_hw2.py','scripts/check_round6.py','scripts/run_round6.py']
    for name in sixth_sources:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round6.py'], check=True)\nsixth=json.loads(Path('results/optimization_v6/verification.json').read_text())\nprint(json.dumps(sixth,indent=2,ensure_ascii=False))\ndisplay(Image(filename='results/figures/round6_validation.png'))\n"))
    extra.append(markdown("## 14 第七輪學習診斷與解析度調整\n\n固定 20 張 Train 缺陷圖，關閉增強、Dropout 與 weight decay，原 CNN 可以記憶到 F1 0.996429。這是訓練能力診斷，不能當成保留折或 Test 成績。弱遮罩往返取樣在 96、192、256 像素網格的 F1 為 0.996844、0.999220、0.999236；這不代表輸入裂痕訊號沒有損失。\n\n"
                          "新模型只修正原 kernel 預測的寬度，比較 96、192、256 局部解析度；另測 256 加角度。保留折 F1 依序為 0.899215、0.899903、0.898829、0.899021。稍高的 192 版本換分折後 0.903973，低於同折基準 0.905067，沒有穩定改善。\n\n"
                          "另外保持第六輪 CNN 的其餘設定，只關閉資料增強，保留分數由 0.862904 降到 0.830206；其中一折擬合 0.9492、保留 0.7896，支持增強有助抑制過擬合。\n\n"
                          "已核對影像分組、內層選 epoch、老師交叉擬合及全部 2,100 張還原預測。保留第四輪，沒有新增 Test 評估。所有分折資料仍曾用於方法開發；本輪尚未實作合成缺陷預訓練。"))
    seventh_sources=['diagnose_v7.py','refine_v7.py','augmentation_v7.py','scripts/check_round7.py','scripts/run_round7.py']
    for name in seventh_sources:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round7.py'], check=True)\nseventh=json.loads(Path('results/optimization_v7/verification.json').read_text())\nprint(json.dumps(seventh,indent=2,ensure_ascii=False))\ndisplay(Image(filename='results/figures/round7_validation.png'))\n"))
    extra.append(markdown("## 15 第八輪合成裂痕預訓練與真實微調\n\n只用原有 800 張 AE 訓練正常背景產生合成明、暗與成對曲線，接受 1,507 個缺陷及 190 個正常裁切。依背景影像分為 720 擬合、80 保留，避免同背景的合成變體跨組。這只隔離新編碼器；三個既有 AE 已用過全部 800 背景。\n\n"
                          f"因候選被拒絕，接受裁切實際涵蓋 {eighth['synthetic_pretraining']['fitting_backgrounds_with_accepted_crops']} 個擬合及 {eighth['synthetic_pretraining']['validation_backgrounds_with_accepted_crops']} 個保留背景。\n\n"
                          f"192×192 分割預訓練的最佳 epoch 為 {eighth['synthetic_pretraining']['best_epoch']}，合成精確標註的擬合 F1 {eighth['synthetic_pretraining']['fitting']['precise_synthetic_pixel_f1']:.6f}、保留 F1 {eighth['synthetic_pretraining']['validation']['precise_synthetic_pixel_f1']:.6f}；此分數不可當成真實 DAGM 作業成績。\n\n"
                          "再以真實 Train 橢圓弱遮罩微調寬度修正頭，比較有無預訓練及是否凍結編碼器四種設定，兩組完全相同外折各做五折。每對的修正頭學習率、編碼器學習率、初始化種子、增強、損失、內層選 epoch 均一致。零更新初始輸出保持老師預測；老師在擬合資料內交叉擬合。\n\n"
                          "以下為實際腳本的保留折數值；許多折選零更新，表示未支持新增修正，並不表示沒有執行內層訓練。\n\n"+
                          '\n'.join(f"- {r['name']}：F1 {r['held_out']['f1']:.6f}；固定基準 {r['baseline_f1']:.6f}；選定 epochs {r['selected_epochs']}" for r in eighth['experiments'])+
                          "\n\n預訓練沒有穩定勝過相同隨機對照或原固定基準，因此保留第四輪，不讀官方 Test。合成細裂痕與真實弱橢圓的目標差異可能限制轉移；結果只適用本設定。所有真實驗證圖已反覆開發，抽樣區間未包含選模不確定性，不能保證沒有過擬合。\n\n"
                          "本方法參考以合成異常學習特徵的方向，是自訂實驗，不是完整 DRAEM 重現。來源：https://arxiv.org/abs/2108.07610 。"))
    eighth_sources=['synthetic_v8.py','transfer_v8.py','scripts/check_round8.py','scripts/run_round8.py']
    for name in eighth_sources:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round8.py'], check=True)\neighth=json.loads(Path('results/optimization_v8/verification.json').read_text())\nprint(json.dumps(eighth,indent=2,ensure_ascii=False))\nfor filename in ['round8_examples.png','round8_validation.png']:\n    display(Image(filename=str(Path('results/figures') / filename)))\n"))
    extra.append(markdown("## 16 第九輪弱橢圓目標預訓練\n\n逐筆重播第八輪合成器，確認 1,697 個輸入裁切及精確遮罩完全一致。將精確裂痕遮罩改為既有幾何老師產生的近似橢圓；正常裁切維持全零。老師只用允許的真實 Train 擬合折學習，內層選 epoch 及外層重訓分別估計，共 20 個編碼器。這是使用真實弱標註的有監督轉移實驗，近似橢圓會保留老師的偏差，不能當成官方標註規則。\n\n"
                          "兩種方法使用相同背景、裁切、預訓練初始化、最多 40 epochs、損失、增強與學習率。真實轉移設定沿用第八輪，分別比較微調和凍結；以下列出兩組五折的實測數值。\n\n"+
                          '\n'.join(f"- {r['name']}：弱橢圓 F1 {r['held_out']['f1']:.6f}；精確遮罩對照 {r['precise_control_f1']:.6f}；固定基準 {r['baseline_f1']:.6f}；epochs {r['selected_epochs']}" for r in ninth['experiments'])+
                          f"\n\n核對 {ninth['fold_encoders_verified']} 個編碼器與橢圓規則，只用各自擬合折；還原 {ninth['restored_predictions_verified']:,} 張真實保留預測，並移除答案、檔名與配對資訊，混淆計數一致。未達兩組分折均可靠勝過基準的事前條件，因此保留第四輪，不再次評估官方 Test。\n\n"
                          f"依各擬合階段的特徵標準化與真實樣本留一近鄰距離第 95 百分位設定門檻，超出門檻的合成缺陷比例中位數為 {median(p['synthetic_fraction_above_real_fitting_distance_95'] for p in ninth['pretraining']):.1%}。第一折內層的候選半長中位數為真實約 16.8 pixels、合成約 35.5 pixels；彎曲與明暗排列的帶符號特徵中位數為 +0.111／−0.016。這是資料差異的診斷，不能單獨證明改善受限的因果。\n\n"
                          "合成橢圓 F1 是代理目標的成績，不能與精確裂痕或官方真實弱遮罩 F1 直接比較。合成與真實的特徵差異、老師的偏差、反覆使用驗證資料與抽樣未計入選模的不確定性，均限制結果解讀。"))
    for name in ['weak_synthetic_v9.py','weak_transfer_v9.py','weak_replay_v9.py','scripts/check_round9.py','scripts/run_round9.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round9.py'], check=True)\nninth=json.loads(Path('results/optimization_v9/verification.json').read_text())\nprint(json.dumps(ninth,indent=2,ensure_ascii=False))\nfor filename in ['round9_examples.png','round9_validation.png']:\n    display(Image(filename=str(Path('results/figures') / filename)))\n"))
    extra.append(markdown("## 17 第十輪合成輸入抽樣匹配\n\n使用固定的第九輪合成影像庫，調整長度、彎曲與明暗關係的抽樣分布。"
                          "每個內層與外層只用其真實擬合折的老師輸入列，依擬合均值與標準差計算八維距離。"
                          "拒絕超過真實擬合樣本留一近鄰距離第 95 百分位的候選；每個有支援的真實樣本，均分機率給最多 5 個門檻內最近的合成正例。"
                          "沒有匹配者另行揭露，不用保留影像補足。合成擬合與保留背景分開抽樣，但規則均來自同一個真實擬合折。\n\n"
                          "每個 epoch 放回抽樣與前一輪相同數量正例，全部原正常裁切用一次；計分抽樣由 seed 818 固定。"
                          "影像與近似遮罩建構、初始化、最多 40 epochs、增強、損失及學習率相同。真實階段直接呼叫第九輪原訓練函式，分別微調與凍結編碼器，兩組五折索引完全匹配。\n\n"+
                          '\n'.join(f"- {r['name']}：重抽樣 F1 {r['held_out']['f1']:.6f}；第九輪對照 {r['weak_control_f1']:.6f}；固定基準 {r['baseline_f1']:.6f}；epochs {r['selected_epochs']}" for r in tenth['experiments'])+
                          f"\n\n20 個階段的合成擬合候選半長中位數再取中位數，原影像庫 {median(p['sampling_groups']['fitting']['original_median_component_half_length_px'] for p in tenth['pretraining']):.2f} pixels，"
                          f"重抽樣 {median(p['sampling_groups']['fitting']['evaluation_median_component_half_length_px'] for p in tenth['pretraining']):.2f} pixels，真實擬合 {median(p['real_median_component_half_length_px'] for p in tenth['pretraining']):.2f} pixels。"
                          f"非零機率正例數中位數 {median(p['sampling_groups']['fitting']['unique_supported_synthetic_positives'] for p in tenth['pretraining']):.0f}，機率有效樣本數 1/Σp² 中位數 {median(p['sampling_groups']['fitting']['effective_positive_sample_size'] for p in tenth['pretraining']):.1f}。"
                          f"合成擬合減保留 F1 中位數 {median(p['synthetic_fit_minus_held'] for p in tenth['pretraining']):+.4f}，最大值 {max(p['synthetic_fit_minus_held'] for p in tenth['pretraining']):+.4f}。\n\n"
                          "採用條件在訓練前固定：兩組都比固定基準提高 >0.003、配對差值區間下界 >0、每折真實擬合差距 <0.10，並可靠勝過相同第九輪對照；各合成預訓練擬合差距也須 <0.10。本輪未達條件，沒有再次評估 Test。\n\n"
                          f"已還原 {tenth['restored_predictions_verified']:,} 張真實預測與 {tenth['fold_encoders_verified']} 個編碼器。移除擬合折外全部真實資料後，老師、抽樣機率與固定計分索引仍可重建；合成背景隔離，預測輸入不含標註、檔名或答案配對。\n\n"
                          "門檻外機率為零是建構規則的結果，不能作因果或泛化改善證明。有限庫重抽樣會降低多樣性，代理標註保留老師偏差；AE 曾用過合成保留背景，同批真實驗證仍反覆開發。抽樣區間未包含外折相依與選模偏差，不能保證沒有過擬合。"))
    for name in ['aligned_synthetic_v10.py','aligned_transfer_v10.py','scripts/check_round10.py','scripts/run_round10.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round10.py'], check=True)\ntenth=json.loads(Path('results/optimization_v10/verification.json').read_text())\nprint(json.dumps(tenth,indent=2,ensure_ascii=False))\nfor filename in ['round10_alignment.png','round10_validation.png']:\n    display(Image(filename=str(Path('results/figures') / filename)))\n"))
    extra.append(markdown("## 18 第十一輪 Dropout 對照\n\n本輪沿用第九輪各擬合折專屬的弱橢圓預訓練編碼器，"
                          "只比較寬度修正 CNN 全連接層的 Dropout 比例，未在 AE 或卷積層新增 Dropout。"
                          "其他設定與初始參數相同，Dropout 使用獨立亂數流，讓各比例的批次與影像增強一致。"
                          "內層選 epoch 包含零；外層保留影像只計分。\n\n"+
                          '\n'.join(f"- p={r['probability']:.2f}，seed {r['seed']}：保留 pixel F1 {r['held_out']['f1']:.6f}；"
                                    f"最大逐折擬合減保留差距 {r['maximum_fold_fit_minus_held']:.6f}；"
                                    f"相對重新訓練 p=0.15 差值 {r['difference_from_dropout_015']:+.6f}，"
                                    f"配對 95% 區間 {r['paired_dropout_difference_95']}" for r in eleventh['experiments'])+
                          "\n\n訓練前保存最低採用條件：兩組相對固定 kernel 提高 >0.003、配對差值區間下界 >0、"
                          "最大逐折擬合差距 <0.10。核對時另比較新 p=0.15 與歷史第九輪。"
                          "本輪未達條件，較大 Dropout 並未穩定改善；不採用候選。\n\n"
                          f"已核對 {eleventh['held_predictions_restored']:,} 張保留預測、{eleventh['fitting_predictions_restored']:,} 張擬合預測、"
                          f"40 個修正權重、20 個既有編碼器及 {eleventh['matched_sampling_signatures_verified']} 個抽樣簽章。"
                          "預測移除標註與答案配對後，混淆計數一致。Dropout 在 eval 模式停用。\n\n"
                          "驗證資料已反覆使用，差值區間沒有包含分折相依或適應性選模偏差；不能保證沒有過擬合。"
                          "結果只適用此修正層，不能推論所有架構的 Dropout 都無效。沒有新的 Test 評估，正式 pixel F1 仍為 0.885501。"
                          "Dropout 原論文：https://jmlr.org/papers/v15/srivastava14a.html 。"))
    for name in ['dropout_v11.py', 'scripts/check_round11.py', 'scripts/run_round11.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round11.py'], check=True)\neleventh=json.loads(Path('results/optimization_v11/verification.json').read_text())\nprint(json.dumps(eleventh,indent=2,ensure_ascii=False))\ndisplay(Image(filename='results/figures/round11_dropout.png'))\n"))
    extra.append(markdown("## 19 第十二輪 Autoencoder bottleneck Dropout\n\n"
                          "實際修改 E7 Compact AE 的 encoder 輸出，加入通道 Dropout2d；兩個去雜訊 AE 保持固定。"
                          "比例 0、0.05、0.10、0.20，各以訓練 seed 42、123 從頭訓練，共八個 AE。"
                          "同種子的初始權重、800 張正常圖與批次順序完全相同，Dropout RNG 獨立。"
                          "固定 512 解析度、batch 4、Adam 0.001、MSE、最後第 20 epoch；不以缺陷 F1 或正常驗證最低點選權重。\n\n"+
                          '\n'.join(f"- AE seed {r['training_seed']}，p={r['probability']:.2f}，fold seed {r['fold_seed']}："
                                    f"pixel F1 {r['held_out']['f1']:.6f}；相對 p=0 {r['difference_from_no_dropout']:+.6f}，"
                                    f"配對 95% 區間 {r['paired_no_dropout_difference_95']}" for r in twelfth['experiments'])+
                          "\n\n各新殘差保持第四輪 detector 與固定幾何 policy，僅用外層擬合折弱標註重新擬合幾何模型。"
                          "訓練前要求四種訓練／分折種子組合全部提升 >0.003，對 p=0 與原 AE 的配對區間下界 >0，"
                          "幾何擬合差距 <0.10、正常重建驗證相對訓練 MSE 差距 <10%；本輪未達採用條件。\n\n"+
                          '\n'.join(f"- AE seed {r['seed']}，p={r['probability']:.2f}：clean train MSE "
                                    f"{r['result']['clean_eval_training']['mse']:.8f}；clean val MSE "
                                    f"{r['result']['clean_eval_validation_normal']['mse']:.8f}；相對差距 "
                                    f"{r['result']['eval_normal_mse_gap_ratio']*100:+.2f}%" for r in twelfth['training'])+
                          "\n\n訓練／驗證重建均關閉 Dropout 計分；最終訓練 MSE 核對全部 800 張，曲線 probe 為固定 200 張。"
                          "已還原全部八個 AE 的 2,800 張殘差、5,600 張保留及 22,400 張擬合預測，核對固定 epoch、"
                          "160 個批次簽章、初始化與僅用擬合折標註。正常重建差距小不能保證分割沒有過擬合。"
                          "還原殘差存在極小 FP32 差異，重新提取特徵後的全部 5,600 張保留遮罩與 F1 完全一致。"
                          "原 E7 選第 19 epoch，故同時比較匹配的固定 20 epoch p=0 及原 E7。"
                          "驗證資料已反覆使用，配對抽樣未包括分折相依／適應性選模偏差；沒有新的 Test 評估。"))
    for name in ['ae_dropout_v12.py', 'scripts/check_round12.py', 'scripts/run_round12.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round12.py'], check=True)\ntwelfth=json.loads(Path('results/optimization_v12/verification.json').read_text())\nprint(json.dumps(twelfth,indent=2,ensure_ascii=False))\nfor name in ['round12_ae_dropout.png','round12_normal_losses.png']:\n    display(Image(filename='results/figures/'+name))\n"))
    extra.append(markdown("## 20 第十三輪多方向重建整合 TTA\n\n"
                          "固定原 E7 與兩個去雜訊 AE；不重訓、不重新選 checkpoint。"
                          "八種翻轉／90° 旋轉為精確像素排列，重建圖先逆轉換回原座標，再計算整合殘差。"
                          "比較四方向平均、八方向平均、八方向中央兩項平均的中位數，以及只整合去雜訊 AE。"
                          "保持 RMS3、0.06 門檻與已固定幾何 policy，只用每折擬合弱標註重新擬合。"
                          "原方法也在相同固定設定與分折重算，不能直接與歷史 nested CV 成績混用。\n\n"+
                          '\n'.join(f"- {r['variant']}，fold seed {r['fold_seed']}：pixel F1 {r['held_out']['f1']:.6f}；"
                                    f"相對原方法 {r['difference_from_baseline']:+.6f}，配對 95% 差值 {r['paired_baseline_difference_95']}；"
                                    f"最大逐折擬合差距 {r['maximum_geometry_fit_minus_held']:.6f}" for r in thirteenth['experiments'])+
                          "\n\n各候選未在兩組穩定提高 >0.003 且配對區間下界 >0，未採用。"
                          "所有來源與既有權重雜湊核對，還原 3,150 張整合殘差、3,500 張保留及 14,000 張擬合預測。"
                          "另重新核對全部 800 正常訓練與 200 正常驗證的 24 組重建統計。"
                          "神經權重固定不代表幾何模型與方法選擇沒有過擬合；驗證池已反覆使用，"
                          "配對抽樣未包含分折相依與適應性選擇。TTA 增加推論成本，沒有新的 Test 評估。"
                          "方法參考：https://albumentations.ai/docs/4-advanced-guides/test-time-augmentation/ 。"))
    for name in ['tta_v13.py', 'scripts/check_round13.py', 'scripts/run_round13.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round13.py'], check=True)\nthirteenth=json.loads(Path('results/optimization_v13/verification.json').read_text())\nprint(json.dumps(thirteenth,indent=2,ensure_ascii=False))\ndisplay(Image(filename='results/figures/round13_tta.png'))\n"))
    extra.append(markdown("## 21 第十四輪原圖與 AE 殘差的小型 U-Net\n\n"
                          "固定三個 AE，使用原圖與三個 signed residual 共四通道直接預測弱橢圓像素遮罩；"
                          "對照只輸入原圖。這是有監督弱標註分割，不是完全無監督方法。"
                          "U-Net 通道 8/16/32/64、GroupNorm、SiLU、bottleneck dropout 0.10，約 12.3 萬參數。"
                          "256 裁切、正常／缺陷各半、水平與垂直翻轉、加權 BCE 與 Dice，最多 40 epoch。"
                          "每個外層擬合折另切 25% 內部驗證選 epoch 與門檻，再由相同初始化重訓完整擬合折。"
                          "所有裁切依原圖分折、正規化只用擬合正常圖與 800 輔助正常訓練圖，完整 512 圖評分。\n\n"+
                          '\n'.join(f"- {r['variant']}，fold seed {r['fold_seed']}：pixel F1 {r['held_out']['f1']:.6f}；"
                                    f"合併擬合 {r['pooled_fitting']['f1']:.6f}，最大逐折差距 {r['maximum_fold_fit_minus_held']:.6f}；"
                                    f"200 正常圖誤報 {r['image_metrics_separate']['fp']} 張。" for r in fourteenth['experiments'])+
                          "\n\n兩組均未達採用條件，保留第四輪正式 Test pixel F1 0.885501。"
                          "核對 40 個權重、1,400 張保留、5,600 張擬合、1,400 張內部預測與 16,000 張輔助正常圖推論。"
                          "兩組是分折種子，初始化固定 seed 42。驗證池已反覆使用、bootstrap 未涵蓋重疊訓練折相依；"
                          "輸入對照的第一層形狀不同，同種子不會匹配所有初始權重，因此不能單獨歸因於殘差。"
                          "這個固定架構與訓練預算的結果不能推論所有 U-Net。沒有新的 Test 評估。"
                          "架構參考：https://arxiv.org/abs/1505.04597 。"))
    for name in ['unet_v14.py', 'scripts/check_round14.py', 'scripts/run_round14.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round14.py'], check=True)\nfourteenth=json.loads(Path('results/optimization_v14/verification.json').read_text())\nprint(json.dumps(fourteenth,indent=2,ensure_ascii=False))\ndisplay(Image(filename='results/figures/round14_unet.png'))\n"))
    extra.append(markdown("## 22 第十五輪 U-Net 推論與全圖訓練調整\n\n"
                          "沿用四通道原圖與固定 AE 殘差，預先固定三種候選。"
                          "前兩種不改神經權重，只以內部驗證選七個門檻，分別用完整 512 推論與 256/stride128 重疊裁切。"
                          "裁切機率以 Hann 權重平均、再轉遮罩；沿用先前以全圖選出的 epoch。"
                          "第三種重訓相同 122,537 參數網路，完整 512 圖、batch4、LR0.0003、正像素權重5、"
                          "BCE與缺陷圖 Dice 各半，正常圖仍由 BCE 約束。最多80 epoch，內部選 epoch／門檻後重訓擬合折。"
                          "種子42初始參數完全匹配第十四輪四通道網路。這組同時改變尺度、損失、LR與預算，不能單獨作因果歸因。\n\n"+
                          '\n'.join(f"- {r['variant']}，fold seed {r['fold_seed']}：pixel F1 {r['held_out']['f1']:.6f}；"
                                    f"最大逐折擬合減保留差距 {r['maximum_fold_fit_minus_held']:.6f}，200正常圖誤報 {r['image_metrics_separate']['fp']}張。"
                                    for r in fifteenth['experiments'])+
                          f"\n\n新增權重 {fifteenth['new_checkpoint_count']} 個；還原保留 {fifteenth['held_predictions_restored']:,} 張、"
                          f"擬合 {fifteenth['fitting_predictions_restored']:,} 張與內部 {fifteenth['inner_predictions_restored']:,} 張預測，計數完全一致。"
                          f"第二初始化 seed123 是否執行：{fifteenth['robustness_seed123_performed']}。"
                          "這個重複驗證的預先條件是種子42兩組都較舊U-Net提高>0.02且最大逐折差距<0.10。"
                          "未執行時不可宣稱初始化穩定；正式替換還須優於原AE幾何方法及配對區間下界>0。"
                          "驗證池已反覆使用、bootstrap未含分折相依與適應性選模；新舊loss定義不同，不可直接比較loss數值。"
                          "本輪未達正式採用條件，不新增Test評估。"))
    for name in ['unet_opt_v15.py', 'scripts/check_round15.py', 'scripts/run_round15.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round15.py'], check=True)\nfifteenth=json.loads(Path('results/optimization_v15/verification.json').read_text())\nprint(json.dumps(fifteenth,indent=2,ensure_ascii=False))\nfor name in ['round15_unet.png','round15_learning.png']:\n    display(Image(filename='results/figures/'+name))\n"))
    extra.append(markdown("## 23 第十六輪固定 U-Net 機率圖與橢圓後處理\n\n"
                          "固定第十五輪 full_precision_s42 的20個內外層權重，沒有神經重訓。"
                          "機率圖經原 border8、closing3、area12，再用二維共變異數的二階矩擬合橢圓。"
                          "比較像素位置與機率加權；只保留機率總量最大的元件或合併所有元件。"
                          "七個原有門檻、兩種元件策略、五組長短軸縮放，各70候選；主要方法只按內層F1在140候選選擇。"
                          "固定每個既有epoch，將內層選擇套用到相同外層模型；預測不接收弱標註或影像身分。\n\n"+
                          '\n'.join(f"- {r['variant']}，fold seed {r['fold_seed']}：pixel F1 {r['held_out']['f1']:.6f}；"
                                    f"最大逐折擬合減保留差距 {r['maximum_fold_fit_minus_held']:.6f}；200正常圖誤報{r['image_metrics_separate']['fp']}張。"
                                    for r in sixteenth['experiments'])+
                          f"\n\n主要方法兩組是否都提高>0.003且區間下界>0：{sixteenth['primary_improves_f1_both_splits']}；"
                          f"是否通過包含過擬合差距的下一階段條件：{sixteenth['primary_passes_unet_advance_gate']}。"
                          f"還原保留{sixteenth['held_predictions_restored']:,}、擬合{sixteenth['fitting_predictions_restored']:,}、"
                          f"內部{sixteenth['inner_predictions_restored']:,}張選定預測及{sixteenth['inner_candidate_tables_verified']:,}個完整候選紀錄；"
                          "完整影像獨立繪製也核對所選橢圓逐圖計數。60個既有U-Net與3個AE的權重雜湊不變。"
                          "沒有第二神經初始化驗證，兩組分折仍共用歷史驗證池；bootstrap未含分折相依與適應性選模。"
                          "弱橢圓F1不是裂痕邊界精度，差距門檻不能證明沒有過擬合。正式模型仍為第四輪，沒有新增Test評估。"))
    for name in ['unet_ellipse_v16.py', 'scripts/check_round16.py', 'scripts/run_round16.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(code("subprocess.run([sys.executable, 'scripts/run_round16.py'], check=True)\nsixteenth=json.loads(Path('results/optimization_v16/verification.json').read_text())\nprint(json.dumps(sixteenth,indent=2,ensure_ascii=False))\nfor name in ['round16_ellipse.png','round16_examples.png']:\n    display(Image(filename='results/figures/'+name))\n"))
    extra.append(markdown("## 24 第十七輪完整 DRAEM 聯合訓練\n\n"
        "使用原作者完整寬度的重建與分割網路，約9,742萬參數；MSE + SSIM + Focal loss共同更新，"
        "分割梯度通過重建結果。與第八輪編碼器轉移不同。800張正常圖作梯度訓練，"
        "真實弱遮罩只在內層選epoch/門檻；350張驗證圖不參與梯度。"
        "各折共用相同正常訓練軌跡，校正池F1並不是訓練F1。\n\n"
        "固定256訓練、batch8、Adam LR0.0001、100epochs×32steps=3200次聯合更新，"
        "第80/90epoch降LR。BF16卷積、FP32loss與推論；機率放大到原512遮罩評分。"
        "原作者範例700epochs，本輪預算受限，不能宣稱精確重現論文。"
        "採DTD5,640張外部紋理與原版Perlin異常合成，Class8灰階複製為3通道。\n\n"+
        '\n'.join(f"- {r['variant']}，初始化{r['training_seed']}、分折{r['fold_seed']}：保留pixel F1 {r['held_out']['f1']:.6f}；"
                  f"相對AE幾何 {r['difference']:+.6f}；最大校正減保留差距 {r['maximum_calibration_minus_held']:.6f}，"
                  f"正常誤報{r['normal_false_images']}/200張。" for r in seventeenth['experiments'])+
        f"\n\n第二初始化是否執行：{seventeenth['neural_seed_replication_performed']}；正式採用：{seventeenth['adopt_candidate']}。"
        "主要方法由內層在原始遮罩/固定單位軸橢圓、9門檻與10檢查點中選擇；不得按外層挑最好的方法。"
        "核對所有新權重、完整候選表及原始512像素逐圖計數；既有AE與U-Net權重不變。"
        "驗證池歷史重用、共用正常模型及校正折相依仍有選模偏差；bootstrap不含這些不確定性。"
        "弱橢圓F1不是裂痕邊界精度，沒有新的Test評估，正式Test F1仍為0.885501。"
        "DRAEM權重較大，保留於本機results/optimization_v17；主提交ZIP附程式、雜湊、計數、圖表，"
        "保留作業所需AE權重，DRAEM可由以下流程從頭重訓。"))
    extra.append(markdown("原論文DAGM Table4報影像分類AUROC/TPR/TNR/Accuracy，因橢圓標註粗略沒有量化像素定位。"
        "因此論文高分不能當成本作業pixel F1，也不保證能超過0.96。來源：https://arxiv.org/abs/2108.07610 。"))
    syn=synthetic17['results'][0]['groups']
    extra.append(markdown(f"固定第100epoch、門檻0.5，正常訓練池與正常保留池各64個合成樣本、相同合成遮罩："
        f"合成pixel F1 {syn[0]['synthetic_pixel_metrics']['f1']:.6f} / {syn[1]['synthetic_pixel_metrics']['f1']:.6f}。"
        "這不能当成真實Class8弱橢圓F1或目標達標；合成與真實的外觀、標註差異仍需檢查。"
        f"最後正常重建MSE的保留減訓練相對差距為{seventeenth['normal_reconstruction'][0]['relative_gap']*100:.3f}%，不能宣稱沒有過擬合。\n\n"
        "原內層各折都選到最低0.05，追加探索性的低門檻0.0001/0.0003/0.001/0.003/0.01/0.03；"
        "固定已選epoch，只在同一內層重選門檻與原始/橢圓規則，外層再評分。"
        "這項設計在原結果已知後提出，不能當成獨立確認實驗，原主要方法紀錄保持原樣。\n\n"+
        '\n'.join(f"- 分折{r['fold_seed']}：補充F1 {r['held_out']['f1']:.6f}，相對原主要方法{r['difference_from_original_draem']:+.6f}，"
                  f"正常誤報{r['normal_false_images']}/200。" for r in expanded17['experiments'])))
    extra.append(code("# DRAEM相容依賴隔離於workspace，不覆蓋既有環境。需Python3.10至3.12。\n"
        "if not (3,10) <= sys.version_info[:2] <= (3,12):\n    raise RuntimeError('DRAEM原版imgaug需要Python3.10至3.12及numpy1.26相容环境。')\n"
        "if not torch.cuda.is_bf16_supported():\n    raise RuntimeError('這次DRAEM使用BF16卷積，請選擇支援BF16的GPU以保持相同設定。')\n"
        "subprocess.run([sys.executable,'-m','pip','install','--target','.cache/draem17deps','--no-deps',"
        "'numpy==1.26.4','imgaug==0.4.0','scikit-image==0.24.0','imageio==2.36.0','shapely==2.0.6',"
        "'networkx==3.4.2','tifffile==2024.9.20','lazy-loader==0.4'],check=True)\n"
        "subprocess.run([sys.executable,'-m','pip','install','opencv-python','six','packaging'],check=True)\n"
        "Path('reference/draem_official').mkdir(parents=True,exist_ok=True)\n"))
    for path in sorted((ROOT/'reference/draem_official').iterdir()):
        if path.is_file():extra.append(code('%%writefile reference/draem_official/'+path.name+'\n'+path.read_text(encoding='utf-8')))
    for name in ['draem_v17.py','scripts/prepare_draem17.py','scripts/check_round17.py','scripts/run_round17.py','scripts/diagnose_round17.py','scripts/audit_round17.py','scripts/recalibrate_round17.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(exact_source_line_endings(cells + extra))
    extra.append(markdown('重新訓練說明：若在解壓提交包的目錄執行，先將 `results/optimization_v17` 與 `results/optimization_v18` 移到備份目錄。'
        '其中 JSON 是原實測紀錄，ZIP 未附大型聯合權重；保留第1至16輪參考結果與 AE／U-Net 權重。'
        '程式會拒絕靜默覆寫中斷的實驗，需先備份該輪結果後整組重跑。上述換行核對會保留固定原始碼雜湊。'))
    extra.append(code("subprocess.run([sys.executable,'scripts/prepare_draem17.py'],check=True)\n"
        "subprocess.run([sys.executable,'scripts/run_round17.py'],check=True)\n"
        "subprocess.run([sys.executable,'scripts/diagnose_round17.py'],check=True)\n"
        "subprocess.run([sys.executable,'scripts/audit_round17.py'],check=True)\n"
        "subprocess.run([sys.executable,'scripts/recalibrate_round17.py'],check=True)\n"
        "seventeenth=json.loads(Path('results/optimization_v17/verification.json').read_text())\n"
        "print(json.dumps(seventeenth,indent=2,ensure_ascii=False))\n"
        "for name in ['round17_draem.png','round17_learning.png','round17_examples.png']:\n    display(Image(filename='results/figures/'+name))\n"))
    extra.append(markdown("## 25 第十八輪 DRAEM 合成外觀與目標四組對照\n\n"
        "固定完整聯合網路、800正常圖、初始化、每組3200次更新，對照Perlin／細裂痕外觀，以及精確支撐／代理橢圓目標。"
        "四組全部從頭訓練100epochs，stateless樣本種子使正常圖、DTD、增強、beta與正常比例逐筆匹配；"
        "精確／橢圓成對的實際受擾輸入完全相同。細裂痕長24～144、線寬1～5（256尺度）；"
        "每個合成元件的PCA包覆橢圓固定軸向加2像素。代理規則不讀真實弱遮罩，不是真實DAGM標註生成器。\n\n"
        "主要方法只用各折70張內層資料，同時選四組、十個檢查點、原始／固定橢圓後處理與九門檻，外層只評分。"
        "不能看外層成績再挑最好的組。前輪worker持續亂數不同，本輪新Perlin精確組才是匹配對照。\n\n"+
        '\n'.join(f"- {r['arm']}，初始化{r['training_seed']}、分折{r['fold_seed']}：保留F1 {r['held_out']['f1']:.6f}；"
            f"相對AE {r['difference']:+.6f}；最大校正差距{r['maximum_calibration_minus_held']:.5f}；"
            f"正常誤報{r['normal_false_images']}/200。" for r in eighteenth['experiments'])+
        f"\n\n初始化{eighteenth['neural_initializations']}；採用準則通過：{eighteenth['adopt_candidate']}。"
        "未新增Test評估，既有正式Test F1仍0.885501。候選需先在兩組勝出且正常誤報不增，才重複seed123。"
        "正常重建與固定合成診斷另附JSON；合成F1不等於真實作業F1，不同合成目標的分數也不能直接排序。"
        "驗證池歷史重用、重疊折與適應性設計仍限制推論，不能宣稱完全沒有overfitting或證實唯一原因。"
        "大型DRAEM權重／機率快取保留本機，ZIP附程式、設定、完整候選計數及核對記錄，可由下面流程重訓。"))
    extra.append(code("Path('qa').mkdir(exist_ok=True)\n"))
    for name in ['draem_v18.py','scripts/check_round18.py','scripts/run_round18.py','qa/preflight_draem18.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(exact_source_line_endings(cells + extra))
    extra.append(code("subprocess.run([sys.executable,'qa/preflight_draem18.py'],check=True)\n"
        "subprocess.run([sys.executable,'scripts/run_round18.py'],check=True)\n"
        "eighteenth=json.loads(Path('results/optimization_v18/verification.json').read_text())\n"
        "print(json.dumps(eighteenth,indent=2,ensure_ascii=False))\n"
        "display(Image(filename='results/figures/round18_ablation.png'))\n"))
    extra.append(markdown("## 26 第十九輪 DRAEM 彩色與灰階對照\n\n"
        "固定前輪Perlin＋代理橢圓設定，所有增強及混合後把受擾區域作BGR亮度投影，再複製成三通道；"
        "正常背景、缺陷支撐、目標、初始化與完整抽樣雜湊一致。seed42彩色對照沿用第十八輪已還原權重，灰階從頭訓練100epochs／3200次更新。\n\n"
        "主要候選預先固定為灰階；各版本只在內層選epoch、門檻與後處理，外層只評分。\n\n"+
        '\n'.join(f"- {r['arm']}，初始化{r['training_seed']}、分折{r['fold_seed']}：保留pixel F1 {r['held_out']['f1']:.6f}；"
            f"相對AE {r['difference']:+.6f}；最大校正差距{r['maximum_calibration_minus_held']:.5f}；正常誤報{r['normal_false_images']}/200。" for r in nineteenth['experiments'])+
        f"\n\n初始化{nineteenth['neural_initializations']}；採用條件通過：{nineteenth['adopt_candidate']}。"
        "只有第一初始化通過原AE增益、配對區間、校正差距及正常誤報門檻，才重訓seed123彩色／灰階。"
        "固定第100epoch、門檻0.5的換色合成診斷不參與選模，也不是作業F1。"
        "驗證池歷史重用與重疊分折仍限制推論，不能宣稱已排除overfitting或證實顏色捷徑。沒有新增Test，正式Test F1仍0.885501。\n\n"
        "重跑此輪需要先完成第十八輪，以取得匹配彩色權重、候選表與機率快取；主ZIP未附大型DRAEM權重。"
        "若由提交包重訓，先備份第17、18、19輪JSON紀錄，依序重訓17、18，再執行19，保留第1至16輪參考。"))
    for name in ['draem_v19.py','scripts/check_round19.py','scripts/run_round19.py','qa/preflight_draem19.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(exact_source_line_endings(cells+extra))
    extra.append(code("subprocess.run([sys.executable,'scripts/run_round19.py'],check=True)\n"
        "nineteenth=json.loads(Path('results/optimization_v19/verification.json').read_text())\n"
        "print(json.dumps(nineteenth,indent=2,ensure_ascii=False))\n"))
    extra.append(markdown("## 27 第二十輪 原始像素與 Class8 合成素材\n\n"
        "完整DRAEM比較縮圖DTD、原圖256裁切DTD、縮圖Class8素材及原圖裁切Class8素材。三個新設定各100epochs／3200更新，"
        "同一初始化、原始抽樣與Perlin代理橢圓目標。九個重疊區塊以正三角權重拼回512；裁切也改變視野，不能只歸因於解析度。\n\n"
        "Class8素材只取800張訓練正常圖，固定gamma、對比、亮度與雜訊擾動；不讀保留正常圖作訓練素材。"
        "材料、灰階與增強一起改變，屬整套合成外觀介入。\n\n"+
        '\n'.join(f"- {r['arm']}，初始化{r['training_seed']}、分折{r['fold_seed']}：保留pixel F1 {r['held_out']['f1']:.6f}；相對AE {r['difference']:+.6f}；正常誤報{r['normal_false_images']}/200。" for r in twentieth['experiments'])+
        f"\n\n採用條件通過：{twentieth['adopt_candidate']}。內層選新設定、epoch、門檻及後處理，外層只評分。"
        "seed42未通過固定AE增益、CI、校正差距與誤報門檻就不啟動seed123。驗證池重用限制推論，沒有新增Test。"
        "由提交包重訓前先備份optimization_v20的JSON；需先完整重訓第18輪，取得不可覆寫的DTD對照權重及候選表。\n\n"
        "稽核曾因np.array與np.stack形成不同張量排列而失敗。修正版只匹配記憶體排列，仍要求機率圖逐位元相同，沒有放寬容許誤差。"
        "原稽核與開發時的失敗紀錄保持原樣，重現入口改用scripts/run_round20_layout.py；附上的失敗紀錄是歷史證據，不是本次執行紀錄。"))
    for name in ['draem_v20.py','scripts/check_round20.py','scripts/run_round20.py','qa/preflight_draem20.py',
                 'scripts/check_round20_layout.py','scripts/run_round20_layout.py','qa/round20_stitch_probe.py','qa/round20_independent_audit.log']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(markdown("## 28 第二十一輪 殘差剖面寬度修正\n\n"
        "固定三個AE與既有幾何教師，取預測橢圓座標的殘差剖面，標準化Ridge估計短軸對數修正，範圍0.8至1.25倍。"
        "內層候選含不修正與六個regularization／shrinkage設定，教師在各訓練群組內三折交叉配適，外層只評分。\n\n"+
        '\n'.join(f"- 分折{r['fold_seed']}：保留pixel F1 {r['held_out']['f1']:.6f}；匹配AE {r['baseline']['f1']:.6f}；差值{r['difference']:+.6f}；正常誤報{r['normal_false_images']}/200。" for r in twentyfirst['experiments'])+
        f"\n\n採用條件通過：{twentyfirst['adopt_candidate']}。推論只使用殘差與預測區域，改動標註不改變預測。"
        "弱標註只用於訓練折的幾何修正學習，因此不是完全無監督。新的教師分折重跑只檢查穩定性，不代表新增獨立資料。"
        "由提交包重訓前先備份optimization_v21的JSON及joblib模型。正式Test紀錄仍0.885501。"))
    for name in ['width_v21.py','scripts/check_round21.py','scripts/run_round21.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(exact_source_line_endings(cells+extra))
    extra.append(code("subprocess.run([sys.executable,'scripts/run_round20_layout.py'],check=True)\n"
        "subprocess.run([sys.executable,'scripts/run_round21.py'],check=True)\n"
        "for round_number in [20,21]:\n"
        "    result=json.loads(Path(f'results/optimization_v{round_number}/verification.json').read_text())\n"
        "    print(json.dumps(result,indent=2,ensure_ascii=False))\n"))
    extra.append(markdown("## 29 第二十二輪 雙軸殘差與淺層提升樹\n\n"
        "固定AE及幾何教師，以24個橫向與15個縱向殘差特徵，預測短／長軸對數修正。候選包含不修正、兩個Ridge強度及四個淺層提升樹設定；"
        "樹深度2、葉節點至少20或30樣本、L2至少10，兩軸各限制0.8至1.25倍。教師於各訓練群組內三折交叉配適。\n\n"+
        '\n'.join(f"- {r['family']}，教師分折{r['partition_seed']}、影像分折{r['fold_seed']}：保留pixel F1 {r['held_out']['f1']:.6f}；匹配AE {r['baseline']['f1']:.6f}；差值{r['difference']:+.6f}；正常誤報{r['normal_false_images']}/200。" for r in twentysecond['experiments'])+
        f"\n\n採用條件通過：{twentysecond['adopt_candidate']}。主要方法只由內層70張選全部七個設定，兩類分別選模另列診斷。"
        "核對所有內層候選、交叉配適目標、還原模型與獨立像素繪製；外層只評分。使用真實Train弱標註的有監督後處理，神經權重固定。"
        "驗證池歷史重用與重疊分折仍限制推論，不能保證沒有overfitting。沒有新增Test，正式Test F1仍0.885501。"
        "提交包附30個尺寸模型與全部JSON；完整重訓前先備份optimization_v22的JSON與joblib模型。"
        "技術參考：https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html"))
    for name in ['axis_v22.py','scripts/check_round22.py','scripts/run_round22.py','qa/preflight_axis22.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(exact_source_line_endings(cells+extra))
    extra.append(code("subprocess.run([sys.executable,'scripts/run_round22.py'],check=True)\n"
        "twentysecond=json.loads(Path('results/optimization_v22/verification.json').read_text())\n"
        "print(json.dumps(twentysecond,indent=2,ensure_ascii=False))\n"))
    extra.append(markdown("## 30 第二十三輪 固定 AE 加 CW-SSIM 分數\n\n"
        "固定原有三個AE，複數金字塔三層六方向、20頻帶與7×7視窗，反射填補32像素；異常分數為1-CWSSIM，平均三個AE結果。"
        "只用原800張AE訓練正常圖中的前128張，以第99.9百分位比例校正尺度。CW融合比例固定0、.1、.25、.5、1。"
        "外層280/70、內層210/70選融合比例，幾何配適只讀相應訓練群組弱標註。兩組五折均保留原分數對照。\n\n"+
        '\n'.join(f"- 分折{r['fold_seed']}：內層選模保留pixel F1 {r['held_out']['f1']:.6f}；原AE {r['baseline_f1']:.6f}；差值{r['difference']:+.6f}；正常誤報{r['normal_false_images']}/200。" for r in twentythird['primary'])+
        f"\n\n通過內部採用條件：{twentythird['adopt_candidate']}。沒有重新訓練AE或新增Test；不是原論文改用CW-SSIM損失訓練的完整重現。"
        "原始分數、模型雜湊、內層選擇、外層逐圖計數、獨立遮罩繪製與正常尺度校正均核對。"
        "單一訓練類別的候選過濾器使用該類別固定機率；兩類仍用原邏輯迴歸。此修正在第一個外層F1前完成，原錯誤來源與日誌另存。"
        "同一驗證池仍有歷史重用風險，不能保證沒有overfitting。\n\n"
        "提交包含第23輪程式與完整JSON，不含CW圖快取或Windows套件；使用下格安裝固定pyrtools。"
        "由提交包重跑前，先備份 results/optimization_v23 與 .cache/cwssim_v23；跨平台的套件與快取雜湊可能不同，原紀錄不能冒充新環境結果。"
        "原AE訓練快取及第13輪baseline需先建立。參考：https://arxiv.org/abs/2208.14045 。"))
    for name in ['cwssim_v23.py','qa/preflight_cwssim23.py','scripts/check_round23.py','scripts/run_round23.py','scripts/diagnose_round23.py']:
        extra.append(code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')))
    extra.append(exact_source_line_endings(cells+extra))
    extra.append(code("subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target','.vendor/cwssim23','pyrtools==1.0.10'],check=True)\n"
        "subprocess.run([sys.executable,'-m','pip','install','opencv-python-headless'],check=True)\n"
        "subprocess.run([sys.executable,'scripts/run_round23.py'],check=True)\n"
        "subprocess.run([sys.executable,'scripts/diagnose_round23.py'],check=True)\n"
        "print(Path('results/optimization_v23/verification.json').read_text())\n"))
    cells[-1:-1] = extra
    snapshot = markdown("## 本機實測圖表紀錄\n\n![validation](attachment:round4_cross_validation.png)")
    snapshot["attachments"] = {"round4_cross_validation.png": {"image/png": base64.b64encode(
        (ROOT / "results" / "figures" / "round4_cross_validation.png").read_bytes()).decode("ascii")}}
    cells.insert(2, snapshot)
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}, "colab": {"name": "AD_HW2.ipynb"}, "accelerator": "GPU"}, "cells": cells}
    (OUT / "AD_HW2.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    for name in ["hw2.py", "optimize_hw2.py", "denoise_hw2.py", "geometry_hw2.py", "ensemble_hw2.py", "round3_hw2.py", "multiscale_hw2.py", "extraction_hw2.py", "round4_hw2.py", "bottleneck_hw2.py", "signedcurve_hw2.py", "roi_hw2.py", "overlap_hw2.py", "roi_residual_hw2.py", "patchkernel_hw2.py", "diagnose_v7.py", "refine_v7.py", "augmentation_v7.py", "synthetic_v8.py", "transfer_v8.py", "weak_synthetic_v9.py", "weak_transfer_v9.py", "weak_replay_v9.py", "aligned_synthetic_v10.py", "aligned_transfer_v10.py", "requirements.txt", "LICENSE_SAMPLE.txt"]:
        shutil.copy2(ROOT / name, OUT / name)
    for name in ["prepare_data.py", "make_figures.py", "check_data_and_metrics.py", "make_optimization_figures.py", "check_optimization.py",
                 "audit_round3.py", "check_round3.py", "run_round3.py", "make_round3_figures.py", "check_round4.py", "run_round4.py", "make_round4_figures.py",
                 "probe_weighting_v5.py", "summarize_bottleneck_v5.py", "run_round5.py", "check_round6.py", "run_round6.py", "check_round7.py", "run_round7.py", "check_round8.py", "run_round8.py", "check_round9.py", "run_round9.py", "check_round10.py", "run_round10.py"]:
        (OUT / "scripts").mkdir(exist_ok=True)
        shutil.copy2(ROOT / "scripts" / name, OUT / "scripts" / name)
    for name in ['dropout_v11.py', 'scripts/check_round11.py', 'scripts/run_round11.py',
                 'ae_dropout_v12.py', 'scripts/check_round12.py', 'scripts/run_round12.py',
                 'tta_v13.py', 'scripts/check_round13.py', 'scripts/run_round13.py',
                 'unet_v14.py', 'scripts/check_round14.py', 'scripts/run_round14.py',
                 'unet_opt_v15.py', 'scripts/check_round15.py', 'scripts/run_round15.py',
                 'unet_ellipse_v16.py', 'scripts/check_round16.py', 'scripts/run_round16.py',
                 'draem_v17.py', 'scripts/check_round17.py', 'scripts/run_round17.py',
                 'scripts/prepare_draem17.py', 'scripts/diagnose_round17.py', 'scripts/audit_round17.py', 'scripts/recalibrate_round17.py',
                 'draem_v18.py','scripts/check_round18.py','scripts/run_round18.py','qa/preflight_draem18.py',
                 'draem_v19.py','scripts/check_round19.py','scripts/run_round19.py','qa/preflight_draem19.py',
                 'draem_v20.py','scripts/check_round20.py','scripts/run_round20.py','qa/preflight_draem20.py',
                 'scripts/check_round20_layout.py','scripts/run_round20_layout.py','qa/round20_stitch_probe.py','qa/round20_independent_audit.log','qa/round20_stitch_diagnostic.json',
                 'width_v21.py','scripts/check_round21.py','scripts/run_round21.py',
                 'axis_v22.py','scripts/check_round22.py','scripts/run_round22.py','qa/preflight_axis22.py',
                 'cwssim_v23.py','scripts/check_round23.py','scripts/run_round23.py','qa/preflight_cwssim23.py','scripts/diagnose_round23.py']:
        destination = OUT / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    repair=ROOT/'qa/round23_pre_metric_repair'
    for path in sorted(repair.rglob('*')):
        if path.is_file():
            destination=OUT/path.relative_to(ROOT);destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,destination)
    for path in (ROOT/'reference/draem_official').iterdir():
        if path.is_file():
            destination=OUT/'reference/draem_official'/path.name
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,destination)
    evidence = OUT / "results"
    evidence.mkdir(exist_ok=True)
    for path in (ROOT / "results").glob("*.json"):
        shutil.copy2(path, evidence / path.name)
    for directory in (ROOT / "results").iterdir():
        if not directory.is_dir() or directory.name == "figures":
            continue
        target = evidence / directory.name
        target.mkdir(exist_ok=True)
        for path in directory.rglob("*.json"):
            destination=target/path.relative_to(directory)
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,destination)
        if directory.name.endswith(('_v6','_v7','_v8','_v9','_v10','_v11','_v12','_v14','_v15')):
            for path in directory.rglob('*.pt'):
                destination=target/path.relative_to(directory)
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(path,destination)
        if directory.name in ['optimization_v21','optimization_v22']:
            for path in directory.rglob('*.joblib'):
                destination=target/path.relative_to(directory);destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(path,destination)
        if directory.name in ["sample_baseline", selection["selected"], "denoise_seed42", "denoise_seed123"]:
            shutil.copy2(directory / "best.pt", target / "best.pt")
        if (directory / "test_examples.npz").exists():
            shutil.copy2(directory / "test_examples.npz", target / "test_examples.npz")
        if (directory / "synthetic_examples.npz").exists():
            shutil.copy2(directory / "synthetic_examples.npz", target / "synthetic_examples.npz")
    (evidence / "figures").mkdir(exist_ok=True)
    for path in (ROOT / "results" / "figures").glob("*.png"):
        shutil.copy2(path, evidence / "figures" / path.name)
    (OUT / "README.txt").write_text(
        "AD HW2 — 唐懷毅 P77151087\n\n"
        "主要提交檔案：AD_HW2_Report_唐懷毅_P77151087.docx、AD_HW2.ipynb。\n"
        "hw2.py 為第一輪訓練程式，optimize_hw2.py 為第二輪區域優化，第三輪由 scripts/run_round3.py 執行；results 保存實測紀錄。\n"
        "範圍：DAGM Class8，未包含 RSDDsI。\n\n"
        "Colab：上傳 AD_HW2.ipynb，選 GPU 執行階段，依序執行。Notebook 本身包含所需程式，不需另行上傳 .py。\n"
        "本機：安裝相容 CUDA 的 PyTorch，執行 pip install -r requirements.txt。\n"
        "依序執行 python scripts/prepare_data.py、python hw2.py train、python hw2.py evaluate。\n"
        "第二輪依序執行 python optimize_hw2.py search、regions、refine、freeze、evaluate。\n"
        "第三輪執行 python scripts/run_round3.py，訓練兩個去雜訊 AE、分折幾何校正、固定設定後評估。\n"
        "第四輪執行 python scripts/run_round4.py，比較尺寸正規化、規則化強度與誤報篩選，再鎖定設定測試。\n"
        "第五輪執行 python scripts/run_round5.py，重現誤差歸因、資料量、新特徵、區域加權及模型平均比較。\n"
        "第五輪新候選沒有穩定改善，保留第四輪 Test pixel F1 0.885501，不進行第五次 Test 評估。Oracle 分數只作誤差診斷，不能作實際成績。\n"
        "第六輪執行 python scripts/run_round6.py。新增區域 CNN、MLP、殘差 CNN、kernel Dice 與局部 PCA 特徵；新網路使用真實 Train 弱遮罩進行有監督梯度訓練，AE 權重固定。\n"
        "第六輪没有穩定提升，仍保留第四輪，Test 評估次數維持四次。fold 權重、內層選 epoch 紀錄、逐圖混淆計數與驗證腳本均已封裝。\n"
        "第七輪執行 python scripts/run_round7.py，包含 20 張學習診斷、96/192/256 裁切比較、寬度與角度修正、資料增強對照。20 張記憶 F1 0.996429 不是泛化成績。\n"
        "第七輪 192 寬度修正的兩次保留折為 0.899903、0.903973，沒有穩定改善，仍保留第四輪。\n"
        "第八輪執行 python scripts/run_round8.py，實際完成合成裂痕預訓練、真實弱遮罩微調及四組匹配對照的兩次分折驗證。\n"
        "第八輪沒有可靠收益，仍保留第四輪。合成精確遮罩 F1 不能當成真實弱橢圓成績；附預訓練權重、每折權重、紀錄與例圖。\n"
        "第九輪執行 python scripts/run_round9.py，在同批合成裁切上改用擬合折估計的近似弱橢圓預訓練，比較微調與凍結的兩組五折。\n"
        "第九輪未達採用條件；附 20 個分折編碼器、代理橢圓規則、真實預測權重及核對紀錄，Test 評估次數仍為四次。\n"
        "第九輪重播入口依該次第八輪合成清單核對數量；接受數量可能隨獨立重訓改變，但裁切必須與同次參考逐筆相同。本機實測仍為 1,697 個。\n"
        "第十輪執行 python scripts/run_round10.py，在各擬合折匹配合成輸入抽樣，直接沿用第九輪真實轉移訓練；兩組五折未達採用條件，保留第四輪。\n"
        "第十輪附 20 個編碼器、老師與抽樣規則、每折真實權重、內層選 epoch 紀錄及逐圖混淆計數。重抽樣降低多樣性，另核對合成與真實擬合差距；仍未新增 Test 評估。\n"
        "第十一輪執行 python scripts/run_round11.py，比較四種 CNN 修正層 Dropout；相同批次與增強亂數的兩組五折沒有穩定收益，仍保留第四輪。\n"
        "第十一輪附 40 個修正權重、逐圖混淆計數、內層選 epoch 與過擬合核對；不重新訓練既有 20 個合成編碼器，不新增 Test 評估。\n"
        "第十二輪執行 python scripts/run_round12.py，從頭訓練 0、0.05、0.10、0.20 bottleneck Dropout2d 的兩種種子 AE；固定正常圖、批次順序與第 20 epoch。\n"
        "第十二輪附八個 AE 最終權重、loss 曲線、兩組五折的 5,600 張保留預測與正常重建核對。未達採用條件，維持第四輪正式結果，Test 評估仍四次。\n"
        "第十三輪執行 python scripts/run_round13.py，固定三個 AE 的四種推論時翻轉／旋轉整合；兩組五折無穩定收益，保留第四輪。\n"
        "第十三輪附 3,500 張保留及 14,000 張擬合預測、逐圖混淆計數、正常重建統計及權重／逆轉換核對；沒有新增 Test 評估。\n"
        "第十四輪執行 python scripts/run_round14.py，比較原圖與原圖加三個固定 AE 殘差的小型 U-Net 像素分割；以內部驗證選 epoch／門檻，再外層評分。\n"
        "第十四輪附 40 個 U-Net 內外層權重與兩組五折紀錄，核對分折、正規化、裁切亂數及逐圖計數；未達採用條件，仍保留第四輪，不新增 Test 評估。\n"
        "第十五輪執行 python scripts/run_round15.py，比較U-Net擴展門檻、重疊裁切推論與全圖訓練；只以內部驗證選門檻及epoch，外層評分。\n"
        "第十五輪附新增內外層權重、內部門檻表、第二初始化的預先計算條件與逐圖計數；未達正式採用條件，保留第四輪，不新增Test評估。\n"
        "第十六輪執行 python scripts/run_round16.py，固定全圖U-Net的20個內外層權重，內層選橢圓後處理，外層評分；沒有神經重訓或新增Test評估。\n"
        "第十六輪附140候選的內層選擇、兩組五折逐圖計數、固定例圖及獨立繪製核對；正式模型仍為第四輪，弱橢圓F1不等於裂痕邊界精度。\n"
        "第十七輪先執行 python scripts/prepare_draem17.py，再執行 python scripts/run_round17.py，最後可執行 python scripts/diagnose_round17.py。\n"
        "第十七輪使用原版完整寬度DRAEM，重建與分割以MSE+SSIM+Focal共同更新；800正常圖訓練，真實弱遮罩只作內層校正。\n"
        "固定100epochs及3200次更新，不是原作者700epochs的精確重現；結果與限制另見Word與Notebook。仍無新的Test評估。\n"
        "DRAEM需要Python3.10至3.12、numpy1.26.4、imgaug0.4.0及影像依賴；Notebook附隔離安裝步驟。\n"
        "主提交ZIP保留既有AE/U-Net權重與DRAEM程式、雜湊、候選表和圖表；大型DRAEM權重及機率快取保留在本機results/optimization_v17，不重複封裝，可從頭重訓。\n"
        "第十八輪執行 python qa/preflight_draem18.py，再執行 python scripts/run_round18.py。四組完整聯合DRAEM比較Perlin/細裂痕與精確/代理橢圓目標；匹配初始化、抽樣與100epochs預算。\n"
        "第十八輪主要方法內層選四組與epoch/門檻，外層只評分；所有新權重、逐圖候選計數與抽樣雜湊均核對，沒有新增Test評估。代理橢圓由合成支撐產生，不讀真實標註；大型權重與機率快取留在本機results/optimization_v18，可從頭重訓。\n"
        "第十九輪執行 python scripts/run_round19.py，先自動檢查配對樣本與共同梯度，再訓練增強後灰階的完整DRAEM；固定前輪Perlin＋代理橢圓，逐epoch核對彩色輸入、目標與抽樣。\n"
        "第十九輪彩色seed42對照沿用第十八輪完整權重與機率快取；由ZIP重現需依序重訓第17、18輪，再執行19。請先備份results/optimization_v19的已完成JSON，不把它當成已有權重的訓練目錄。主ZIP附新程式與完整JSON；大型DRAEM權重及機率快取留在本機。\n"
        "第二十輪執行 python scripts/run_round20_layout.py，測原始像素裁切、Class8正常紋理合成及兩者組合；維持完整DRAEM與100epochs預算。由ZIP重現需先備份第20輪JSON，完整重訓第18輪取得匹配DTD對照；大型第20輪權重與機率快取留在本機。\n"
        "原 scripts/check_round20.py 的區塊稽核因 np.array 與 np.stack 張量記憶體排列不同而失敗；修正版只匹配排列，原有逐位元一致與全部驗證條件不變。原始來源、失敗日誌及診斷另存，Notebook包含歷史日誌以保留證據；使用 run_round20_layout.py 重現。\n"
        "第二十一輪執行 python scripts/run_round21.py，以固定AE殘差橫向剖面作小幅短軸修正；教師在訓練群組內三折交叉配適，內層選零修正或六個Ridge設定。由ZIP重現需先備份第21輪JSON與joblib模型。沒有新增正式Test；驗證池仍反覆使用。\n"
        "第二十二輪執行 python scripts/run_round22.py，以39個橫向／縱向殘差特徵修正雙軸，內層選不修正、Ridge或深度2的梯度提升樹；外層只評分。附30個尺寸模型，重訓前先備份第22輪JSON與joblib。未通過採用條件，正式模型維持第四輪；沒有新增Test，不能保證完全沒有過擬合。\n"
        "第二十三輪執行 python scripts/run_round23.py，再 python scripts/diagnose_round23.py；先安裝 pyrtools==1.0.10 至 .vendor/cwssim23，以及 opencv-python-headless。固定AE，只比較CW-SSIM融合分數，正常尺度用原訓練正常圖校正。第23輪完整JSON已封裝，CW快取與Windows套件未封裝；重跑前備份第23輪結果與快取，先建立AE及第13輪baseline。沒有新增Test，驗證池重用仍有過擬合風險。\n"
        "由ZIP重新訓練第17／18輪前，請先把results/optimization_v17與results/optimization_v18移至備份目錄，再執行流程；ZIP中的JSON是既有實測紀錄，沒有對應的大型聯合權重。保留第1至16輪的參考結果與AE／U-Net權重。未完成實驗也不會被程式靜默覆寫，需先備份該輪結果後整組重跑。Notebook在DRAEM步驟前核對並還原原始程式換行，避免Windows／Linux文字寫入使固定雜湊失效。\n"
        "參數由 Train 驗證資料選出，但同一 Test 已看過前三輪結果，屬重複 benchmark，並非全新保留資料。\n"
        f"第一輪 Test pixel F1 0.470246；第二輪 {final['pixel_metrics']['f1']:.6f}。模型權重相同，重建 MSE 維持 {final['reconstruction']['mse']:.8f}。\n"
        f"第三輪 Test pixel F1 {third['pixel_metrics']['f1']:.6f}，尚未超過 0.96；另列 image F1 {third['image_metrics_separate']['f1']:.6f}。\n"
        f"第四輪 Test pixel F1 {fourth['pixel_metrics']['f1']:.6f}；另列 image F1 {fourth['image_metrics_separate']['f1']:.6f}，不能用 image F1 代替像素目標。\n"
        "第三輪神經網路以真實正常圖訓練，但幾何迴歸使用 Train 缺陷弱遮罩，不能宣稱整個系統完全無監督。\n"
        "已有 result.json 的實驗會略過；要完整重跑，請把程式放在新的空白工作目錄，勿一起複製 results。\n"
        "封裝附 E0、E7 及兩個去雜訊模型權重；全部第一輪模型權重保留在原始工作目錄 results。\n"
        "資料集約 393 MB，會由官方下載並核對 MD5，未塞入提交壓縮檔。\n"
        "第一輪 seed 42，新增去雜訊模型 seed 42、123；不同 GPU／套件版本仍可能產生數值差異。\n",
        encoding="utf-8")
    archive = ROOT / "AD_HW2_唐懷毅_P77151087.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                output.write(path, path.relative_to(OUT))
    print(archive)


if __name__ == "__main__":
    main()
