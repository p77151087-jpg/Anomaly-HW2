"""Append measured fourth-round optimization and generalization limits."""
import json


def append_round4(doc, results, table, paragraph, picture):
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    result = read(results / 'optimization_v4/test.json')
    frozen = read(results / 'optimization_v4/frozen_selection.json')
    previous = read(results / 'optimization_v3/test.json')
    doc.add_heading('十三　第四輪尺寸正規化與規則化校正', level=1)
    paragraph(doc, '第四輪保留三個 Autoencoder 的權重，改善預測區域的尺寸與誤報。驗證影像的診斷顯示，橢圓長短軸比中心位置更容易估錯。'
              '我先比較多門檻形狀特徵，再將裂痕寬度、彎曲程度、亮暗方向等特徵除以候選區域長度，使不同尺寸的裂痕可以使用相近的形狀表示。')
    paragraph(doc, '以 8 個尺寸正規化特徵輸入 RBF kernel ridge，預測橢圓長短軸相對長度；中心與角度另由 Ridge 校正。'
              'Logistic regression 篩除疑似紋理誤報。這些可學習的後處理使用官方 Train 缺陷標註；外層保留折及 Test 的標註只計分，不進入該折擬合或預測函數。')
    stages = [('多門檻與誤報篩選', 'nested_multiscale_pose.json'), ('尺寸特徵校正', 'nested_axes.json'),
              ('依長度正規化', 'nested_ratios.json'), ('正規化強度與姿態', 'nested_cv.json'), ('更換分折種子重驗', 'nested_repeat.json')]
    rows = []
    for label, name in stages:
        data = read(results / 'multiscale_v4' / name)
        pooled = [sum(f['fitting'][k] for f in data['folds']) for k in ('tp', 'fp', 'fn')]
        fit_f1 = 2*pooled[0]/(2*pooled[0]+pooled[1]+pooled[2])
        gap = max(f['fitting']['f1']-f['held_out']['f1'] for f in data['folds'])
        rows.append([label, f'{fit_f1:.4f}', f"{data['out_of_fold']['f1']:.4f}", f'{gap:.4f}'])
    table(doc, ['驗證階段', '擬合 F1', '保留折 F1', '最大折差距'], rows, [6.6, 3.3, 3.3, 3.3])
    config = frozen['config']
    paragraph(doc, f"每階段使用五個外層 fold，內層三折選參數。最後再以完整驗證資料的三折選定 alpha={config['alpha']}、"
              f"gamma={config.get('gamma_factor', 1)/8:.5f}；Logistic regression 的 C 固定 0.1。"
              'RMS 視窗 3、門檻 0.06、closing 3、外圈 8、最小區域 12、伸長比 1.5 維持原設定。'
              '另測門檻 0.045、0.075 與 closing 5，固定校正設定下的保留折 F1 都沒有超過原設定，因此不採用。')
    picture(doc, 'round4_cross_validation.png', '圖 8　兩個外層分折種子的擬合與保留 F1。分折仍來自同一批曾用於開發的資料，不能視為新增獨立資料。')

    doc.add_page_break()
    doc.add_heading('十四　第四輪完整測試與限制', level=1)
    a, b = previous['pixel_metrics'], result['pixel_metrics']
    ia, ib = previous['image_metrics_separate'], result['image_metrics_separate']
    table(doc, ['指標', '第三輪', '第四輪'], [
        ['Pixel F1', f"{a['f1']:.6f}", f"{b['f1']:.6f}"],
        ['Pixel Precision', f"{a['precision']:.6f}", f"{b['precision']:.6f}"],
        ['Pixel Recall', f"{a['recall']:.6f}", f"{b['recall']:.6f}"],
        ['Pixel IoU', f"{a['iou']:.6f}", f"{b['iou']:.6f}"],
        ['Image F1 另列', f"{ia['f1']:.6f}", f"{ib['f1']:.6f}"],
        ['誤報圖／漏檢圖', f"{ia['fp']}／{ia['fn']}", f"{ib['fp']}／{ib['fn']}"],
    ], [6.5, 5.0, 5.0])
    paragraph(doc, f"完整 1,150 張 Test 的像素 TP={b['tp']:,}、FP={b['fp']:,}、FN={b['fn']:,}、TN={b['tn']:,}。"
              f"像素 F1 的影像 bootstrap 95% 區間為 {result['pixel_bootstrap_95_interval'][0]:.4f}～{result['pixel_bootstrap_95_interval'][1]:.4f}；"
              f"與第三輪的配對改善區間為 {result['paired_improvement_95_interval'][0]:.4f}～{result['paired_improvement_95_interval'][1]:.4f}。"
              '抽樣 1,000 次，沒有涵蓋反覆選模的不確定性。')
    picture(doc, 'round4_test_crops.png', '圖 9　固定展示 Test 前兩張缺陷圖的局部放大。標註中心只用來選顯示範圍，不參與推論；所有分數都以完整影像計算。', width=16.0)
    status = '超過' if b['f1'] > .96 else '尚未超過'
    paragraph(doc, f"第四輪像素 F1 為 {b['f1']:.4f}，{status} 0.96。Image F1 衡量整張圖有無缺陷，不能拿來替代像素 F1。"
              '神經網路權重、輸入與重建輸出相同，MSE／MAE 沿用第三輪；本輪提升來自幾何校正與區域篩選。')
    paragraph(doc, '多個分折都改善，降低了只對單一次切分有效的疑慮；但四輪持續使用同一驗證資料，階段間仍有選擇偏差。'
              'Test 亦已在前三輪看過，第四輪是鎖定設定後的再次評估，不能宣稱完全沒有過擬合。幾何校正使用真實弱標註，'
              '若課程要求所有可學習元件只能使用正常資料，第三、四輪應列為延伸實驗。')
