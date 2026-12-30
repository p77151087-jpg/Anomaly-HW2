"""Append actual AE bottleneck dropout results and comparable normal losses."""
import json


def append_round12(doc, results, table, paragraph, picture):
    verified = json.loads((results / 'optimization_v12/verification.json').read_text(encoding='utf-8'))
    assert verified['passed'] and not verified['adopt_candidate']
    rows = verified['experiments']; training = verified['training']
    lookup = {(r['probability'], r['training_seed'], r['fold_seed']): r for r in rows}
    heading = doc.add_heading('二十九　第十二輪 Autoencoder Dropout', level=1)
    heading.paragraph_format.page_break_before = True
    paragraph(doc, '本輪實際改動 E7 Compact Autoencoder：在完整 encoder 輸出的 32×32×128 瓶頸加入 Dropout2d，'
              '以通道為單位丟棄特徵，比例為 0、0.05、0.10、0.20。[7] '
              '每組使用 seed 42、123 從頭訓練，共八個 AE；固定 800 張正常圖、512 解析度、batch 4、Adam 0.001、MSE、20 epochs。')
    paragraph(doc, '各比例在同種子下具有相同初始化與批次順序；Dropout 使用獨立亂數流。'
              '固定最後第 20 epoch，正常驗證曲線只作診斷，不以缺陷 F1 或最低正常 loss 選權重。'
              '保留兩個去雜訊 AE、殘差組合、門檻與第四輪已固定的幾何形式／規則化設定，'
              '每個新 AE 以兩組五折重新擬合幾何校正；每折只使用擬合資料的弱橢圓標註。')
    values = []
    for seed in (42, 123):
        for p in (0., .05, .10, .20):
            values.append([seed, f'{p:.2f}', f"{lookup[p, seed, 20261006]['held_out']['f1']:.6f}",
                           f"{lookup[p, seed, 20261016]['held_out']['f1']:.6f}"])
    table(doc, ['AE 種子', 'Dropout', '分折 20261006 pixel F1', '分折 20261016 pixel F1'], values, [2.2, 2.2, 6.0, 6.1])
    paragraph(doc, 'F1 由每組 350 張外層保留影像的像素計數合併計算。'
              '原 E7 以正常驗證選第 19 epoch；本輪固定第 20 epoch，因此使用重新訓練的 p=0 作主要匹配對照，並另比較原 E7。')
    picture(doc, 'round12_ae_dropout.png', '圖 15　實際 AE bottleneck Dropout 的兩種訓練種子、兩組五折結果。此圖是驗證 pixel F1。', width=14.7)

    heading = doc.add_heading('三十　AE 重建與過擬合核對', level=1)
    heading.paragraph_format.page_break_before = True
    values = []
    for row in training:
        r = row['result']
        values.append([row['seed'], f"{row['probability']:.2f}", f"{r['clean_eval_training']['mse']:.7f}",
                       f"{r['clean_eval_validation_normal']['mse']:.7f}", f"{r['eval_normal_mse_gap_ratio']*100:+.2f}%"])
    table(doc, ['AE 種子', 'Dropout', '800 正常訓練 MSE', '200 正常驗證 MSE', '相對差距'], values, [1.8, 1.9, 4.3, 4.3, 4.2])
    paragraph(doc, '表中訓練與驗證都使用 eval 模式、關閉 Dropout 後的乾淨影像重建誤差。'
              '相對差距=(驗證 MSE−訓練 MSE)/訓練 MSE。訓練時開啟 Dropout 的目標損失另存 history，不混用兩種模式。'
              '曲線的訓練 probe 是固定前 200 張，最終表格則核對全部 800 張。')
    picture(doc, 'round12_normal_losses.png', '圖 16　實線為正常驗證、虛線為正常訓練 probe；均關閉 Dropout 計分，最後權重固定為第 20 epoch。', width=14.7)
    differences = [r['difference_from_no_dropout'] for r in rows if r['probability'] > 0]
    gaps = [r['maximum_geometry_fit_minus_held'] for r in rows]
    averages = {r['probability']: r['mean_validation_f1'] for r in verified['probability_summary']}
    paragraph(doc, f"四組驗證 F1 的算術平均：p=0 為 {averages[0.]:.6f}，p=0.20 為 {averages[.20]:.6f}；"
              '平均不是單一保留集分數。p=0.20 的四組配對差值區間都含零，未證實可靠收益。'
              f"相對匹配 p=0 的 F1 差值介於 {min(differences):+.6f}～{max(differences):+.6f}；"
              f"各模型／分折的最大幾何擬合減保留 F1 介於 {min(gaps):.6f}～{max(gaps):.6f}。"
              '訓練前條件要求四種種子組合都提高 >0.003、相對 p=0 與原 E7 的配對 95% 差值下界 >0、'
              '幾何差距 <0.10、正常 MSE 相對差距 <10%。本輪未達採用條件，保留第四輪 Test pixel F1 0.885501。')
    paragraph(doc, f"已還原八個 AE 的 {verified['residual_images_restored']:,} 張殘差、"
              f"{verified['held_predictions_restored']:,} 張保留與 {verified['fitting_predictions_restored']:,} 張擬合預測；"
              '核對正常 loss、初始化、160 個批次簽章及擬合折標註。FP32 殘差微差未改變任何保留遮罩與 F1。'
              '正常 loss 差距小不保證分割無過擬合；反覆驗證有選模偏差，配對抽樣未含分折相依。'
              '官方 Test 未讀，評估仍四次；結論僅適用本設定。')
