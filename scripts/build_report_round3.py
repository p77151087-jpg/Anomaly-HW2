"""Measured round-three report pages, including failed target and overfit evidence."""
import json


def append_round3(doc, results, table, paragraph, picture):
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    final = read(results / 'optimization_v3/test.json')
    selection = final['frozen_selection']
    metric = final['pixel_metrics']
    image = final['image_metrics_separate']
    doc.add_heading('九　第三輪去雜訊模型與區域校正', level=1)
    paragraph(doc, '第三輪目標為像素 F1 超過 0.96，並檢查過擬合。我新增兩個不同 seed 的去雜訊 Autoencoder，'
              '在正常影像中合成細長彎曲缺陷，再要求模型重建未加缺陷的正常影像。這是自行實作的去雜訊模型，並非完整重現其他論文的模型。')
    paragraph(doc, '每次從 512×512 正常圖隨機裁出 256×256 patch，搭配水平與垂直翻轉。合成缺陷使用正負強度的細長曲線，'
              '另加入小量雜訊；15% 樣本不加曲線。loss 為全圖 MSE 加上 0.2 倍合成缺陷區域 MSE。真實缺陷影像不參與神經網路梯度更新。')
    table(doc, ['項目', '第三輪去雜訊 Autoencoder'], [
        ['結構', '16→32→64→128 通道，三次平均池化；解碼以雙線性放大與特徵拼接'],
        ['卷積與輸出', '共 15 層 Conv2d，LeakyReLU 0.2；最後 1×1 Conv 預測修正量，輸出限制 0～1'],
        ['規模', '487,009 個參數；256×256 訓練，512×512 推論'],
        ['訓練', 'AdamW，batch 8，50 epochs，weight decay 0.00001，梯度裁切 5'],
        ['學習率', 'Cosine schedule，0.001 降至 0.00005'],
        ['權重選擇', '正常驗證影像的固定合成修復 loss；patience 12'],
    ], [3.6, 12.9])
    rows = []
    for seed in (42, 123):
        r = read(results / f'denoise_seed{seed}/training_result.json')
        rows.append([seed, r['best_epoch'], f"{r['train_normal']['objective']:.7f}", f"{r['validation_normal']['objective']:.7f}"])
    table(doc, ['Seed', '最佳 epoch', '正常訓練固定修復 loss', '正常驗證固定修復 loss'], rows, [2.0, 3.0, 5.75, 5.75])
    picture(doc, 'round3_learning_curves.png', '圖 5　曲線使用隨機訓練 patch 與固定驗證 patch。表中固定修復 loss 則分別以 200 張正常訓練、200 張正常驗證影像計算。')

    doc.add_page_break()
    doc.add_heading('十　分折驗證與過擬合檢查', level=1)
    paragraph(doc, '350 張 Train 驗證資料分成五個外層 fold，每次用 280 張擬合、70 張保留；每個外層擬合集再分三折選擇校正形式。'
              '比較線性、二次特徵、曲線特徵，以及校正位置與角度的 Ridge regression，正規化後 alpha 固定為 10。'
              '幾何校正會使用擬合折的真實 Train 弱遮罩學習橢圓長短軸，因此這一階段屬於有監督後處理。')
    paragraph(doc, '三個模型的異常分數以固定規則組合：先平均兩個去雜訊模型的絕對殘差，再與 E7 絕對殘差取幾何平均。'
              '以 3×3 RMS 平滑、門檻 0.06、外圈 8 像素抑制、最小區域 12 像素、伸長比至少 1.5 找出候選區域。'
              '最後依驗證資料校正橢圓範圍、中心與方向，預測函數不讀取真實遮罩或檔名。')
    labels = ['E7 幾何校正', '去雜訊 seed 42', '去雜訊 seed 123', '去雜訊加姿態', 'E7 加樹模型', '去雜訊加樹模型', '固定權重組合']
    rows = []
    for label, row in zip(labels, selection['candidates']):
        rows.append([label, f"{row['pooled_fit']['f1']:.4f}", f"{row['out_of_fold']['f1']:.4f}",
                     f"{row['maximum_fold_gap']:.4f}", '保留' if row['eligible'] else '排除'])
    table(doc, ['候選方案', '擬合 F1', '保留折 F1', '最大折差距', '判斷'], rows, [5.0, 2.7, 3.0, 3.3, 2.5])
    paragraph(doc, '擬合 F1 是外層擬合資料的合併統計，同一張圖會出現四次；保留折 F1 則每張圖只計一次。'
              '本輪以任一折擬合 F1 減保留 F1 大於 0.10 作為排除訊號，再依保留折分數選方案；0.10 是本次診斷規則，並非保證沒有過擬合的統計界線。'
              '樹模型方案曾出現擬合 0.8770、保留 0.7259，因而排除。')
    picture(doc, 'round3_validation.png', '圖 6　各候選的擬合與保留折像素 F1。資料曾用於前兩輪，這是有先前選模影響的條件式驗證，不能視為全新驗證集。')

    doc.add_page_break()
    doc.add_heading('十一　第三輪固定設定測試', level=1)
    old = read(results / 'optimization_v2/test.json')
    table(doc, ['指標', '第二輪', '第三輪'], [
        ['Pixel F1', f"{old['pixel_metrics']['f1']:.6f}", f"{metric['f1']:.6f}"],
        ['Pixel Precision', f"{old['pixel_metrics']['precision']:.6f}", f"{metric['precision']:.6f}"],
        ['Pixel Recall', f"{old['pixel_metrics']['recall']:.6f}", f"{metric['recall']:.6f}"],
        ['Pixel IoU', f"{old['pixel_metrics']['iou']:.6f}", f"{metric['iou']:.6f}"],
        ['Image F1 另列', f"{old['image_classification_metrics_separate']['f1']:.6f}", f"{image['f1']:.6f}"],
    ], [6.5, 5.0, 5.0])
    paragraph(doc, f"第三輪像素 TP={metric['tp']:,}、FP={metric['fp']:,}、FN={metric['fn']:,}、TN={metric['tn']:,}。"
              f"以影像為抽樣單位、1,000 次 bootstrap 得到像素 F1 的 95% 區間為 {final['pixel_bootstrap_95_interval'][0]:.4f}～{final['pixel_bootstrap_95_interval'][1]:.4f}。"
              '這個區間未包含重複選模造成的不確定性。')
    paragraph(doc, f"整張影像只要有任何預測區域就判為缺陷，得到 TP={image['tp']}、FP={image['fp']}、FN={image['fn']}、TN={image['tn']}。"
              f"影像 F1 為 {image['f1']:.6f}，衡量有沒有缺陷；像素 F1 衡量區域重合，兩者不能互換。"
              f"本次像素 F1 {metric['f1']:.6f}，尚未超過 0.96。")
    paragraph(doc, '第三輪改善了像素區域重合，但影像 F1 反而下降：誤報圖由 8 張增加至 20 張，漏檢由 6 張降至 1 張。'
              '本次按像素 F1 選模，不能將它稱為所有指標都更好的模型。')
    picture(doc, 'round3_test_examples.png', '圖 7　沿用同一組固定 Test 圖例，比較弱標註與第二、三輪預測。圖例不代表整體分布；表中統計涵蓋完整 1,150 張影像。', width=15.6)

    doc.add_page_break()
    doc.add_heading('十二　第三輪結論與可信度限制', level=1)
    paragraph(doc, f"第三輪將像素 F1 由 {old['pixel_metrics']['f1']:.4f} 提升至 {metric['f1']:.4f}，仍未達 0.96。"
              f"選定組合的擬合 F1 為 {selection['selected']['pooled_fit']['f1']:.4f}、保留折 F1 為 {selection['selected']['out_of_fold']['f1']:.4f}。"
              '差距比被排除的樹模型小，但不能據此宣稱完全沒有過擬合。官方 Test 已在前兩輪看過，這次屬於第三次重複評估。')
    paragraph(doc, '本輪先以 Train 驗證資料鎖定模型、Ridge 係數、門檻與程式雜湊，之後才對全部 Test 計分，未依第三輪 Test 分數再調參。'
              '檔案 SHA256 檢查未發現訓練、驗證、Test 之間的完全相同影像，但沒有據此排除近似影像。'
              '五折驗證可診斷新增校正的差距，無法消除之前反覆使用驗證資料帶來的選擇偏差；需要另一批未接觸資料才能進一步確認泛化。')
    paragraph(doc, '去雜訊模型在正常影像上的修復 loss 相近，沒有看到明顯的訓練記憶化跡象，但合成曲線與真實缺陷仍存在差異。'
              '橢圓校正學到的是弱標註的形狀，可能改善 F1 而不代表裂痕邊界更準；也不能說整個流程僅用正常資料學習。'
              '如果課程要求所有可學習元件都只能使用正常資料，應將第三輪有監督幾何校正列為延伸實驗，第二輪則保留作為主要比較。')
    paragraph(doc, '課程引用的論文未完整交代 F1 聚合、門檻選擇與弱標註處理，不能只靠同名 F1 就認定測試設定一致。[2]'
              '本報告保留像素與影像兩套明確定義，不改用正常類別占優勢的 Accuracy 或加權 F1 來宣稱達標。實驗範圍僅 DAGM Class8。')
    doc.add_heading('重建誤差與偵測分數', level=2)
    rows = [[name, f"{value['mse']:.8f}", f"{value['mae']:.8f}"] for name, value in final['reconstruction_each_model'].items()]
    value = final['reconstruction_mean_output']
    rows.append(['三模型平均重建圖', f"{value['mse']:.8f}", f"{value['mae']:.8f}"])
    table(doc, ['模型', 'Test MSE', 'Test MAE'], rows, [7.0, 4.75, 4.75])
    paragraph(doc, '上表以重建輸出計算 MSE 與 MAE；異常偵測使用殘差的幾何平均，兩者是不同運算。'
              '正常紋理重建得更準，仍可能同時把裂痕重建出來，因此重建 loss 不是偵測能力的充分證據。')
