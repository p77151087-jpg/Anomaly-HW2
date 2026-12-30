"""Append the measured fixed-weight TTA comparison and overfitting audit."""
import json

LABELS = {'baseline':'原方法', 'flips_mean':'四方向平均', 'd4_mean':'八方向平均',
          'd4_median':'八方向中位數', 'd4_denoisers_mean':'僅去雜訊 AE 八方向平均'}


def append_round13(doc, results, table, paragraph, picture):
    verified=json.loads((results/'optimization_v13/verification.json').read_text(encoding='utf-8'))
    assert verified['passed'] and not verified['adopt_candidate']
    rows=verified['experiments'];lookup={(r['variant'],r['fold_seed']):r for r in rows}
    heading=doc.add_heading('三十一　第十三輪多方向重建整合',level=1)
    heading.paragraph_format.page_break_before=True
    paragraph(doc, '本輪測試推論時增強 TTA：將影像翻轉或旋轉，經既有 AE 重建後精確轉回原座標，再整合殘差。[8] '
              '四種候選都未在兩組分折穩定提升，因此保留第四輪正式 Test pixel F1 0.885501。'
              '本輪未訓練新神經權重，也未新增 Test 評估。')
    paragraph(doc, '固定 E7 與兩個去雜訊 AE、512 解析度、FP32 eval、殘差組合、RMS3、0.06 門檻及第四輪幾何設定。'
              '比較四種翻轉的平均、八種旋轉／翻轉的平均、中位數，以及只整合去雜訊 AE。'
              '90° 旋轉與翻轉不需插值；預測先逆轉換再合併。偶數中位數使用排序中央兩項的平均。'
              '每個候選均用兩組五折重新擬合幾何校正，只使用外層擬合資料的弱標註。')
    values=[]
    for variant,label in LABELS.items():
        a,b=lookup[variant,20261006],lookup[variant,20261016]
        values.append([label,f"{a['held_out']['f1']:.6f}",f"{b['held_out']['f1']:.6f}"])
    table(doc,['方法','分折 20261006 pixel F1','分折 20261016 pixel F1'],values,[5.8,5.3,5.4])
    paragraph(doc,'各欄合併 350 張外層保留影像的像素計數計算 F1。對照也在本輪相同分折與固定幾何設定下重算，'
              '不與歷史內層選參數的分折成績混用。四方向與僅去雜訊 AE 的候選一升一降；全部 AE 八方向平均與中位數兩組均下降。')
    picture(doc,'round13_tta.png','圖 17　TTA 候選的擬合與保留 pixel F1。更多方向沒有帶來穩定收益。',width=14.7)

    heading=doc.add_heading('三十二　多方向整合的泛化檢查',level=1)
    heading.paragraph_format.page_break_before=True
    values=[]
    for variant,label in LABELS.items():
        a,b=lookup[variant,20261006],lookup[variant,20261016]
        values.append([label,f"{a['maximum_geometry_fit_minus_held']:.5f}",f"{b['maximum_geometry_fit_minus_held']:.5f}",
                       f"{a['maximum_normal_mse_gap_ratio']*100:.2f}%"])
    table(doc,['方法','第一組最大 F1 差距','第二組最大 F1 差距','最大正常 MSE 相對差距'],values,[5.2,3.6,3.6,4.1])
    paragraph(doc,'F1 差距為逐折擬合減保留；正常 MSE 相對差距為 (200 張正常驗證 MSE−800 張正常訓練 MSE)/訓練 MSE，'
              '表中取三個 AE 的最大值。神經權重固定，但幾何模型與方法選擇仍可能過擬合。'
              '採用條件在計分前固定：兩組都提高 >0.003、配對 95% 差值下界 >0、幾何差距 <0.10、正常相對差距 <10%。')
    normal=json.loads((results/'optimization_v13/normal_reconstruction.json').read_text(encoding='utf-8'))
    losses={(r['model'],r['aggregation'],r['split']):r['mse'] for r in normal['records']}
    values=[]
    for agg,label in [('identity','原方法'),('flips_mean','四方向平均'),('d4_mean','八方向平均'),('d4_median','八方向中位數')]:
        values.append([label,*[f"{losses[m,agg,'validation']:.8f}" for m in ('compact_fullres','denoise_seed42','denoise_seed123')]])
    table(doc,['正常驗證 MSE','E7 AE','去雜訊 AE seed 42','去雜訊 AE seed 123'],values,[4.7,3.9,3.95,3.95])
    ratio42=losses['denoise_seed42','d4_mean','validation']/losses['denoise_seed42','identity','validation']
    ratio123=losses['denoise_seed123','d4_mean','validation']/losses['denoise_seed123','identity','validation']
    paragraph(doc,f"八方向平均使兩個去雜訊 AE 的正常驗證 MSE 增為原方法約 {ratio42:.2f}、{ratio123:.2f} 倍。"
              '200 張正常圖出現候選的張數由原方法 6 張增至八方向平均 56 張、中位數 62 張，這是幾何篩選前的數字。'
              '原去雜訊訓練使用裁切及水平／垂直翻轉，未加入 90° 旋轉；結果與新增方向不適合既有權重的可能性一致，尚非獨立因果證明。'
              '四方向平均雖降低正常重建 MSE，缺陷 F1 仍未穩定增加，重建 loss 不能替代像素偵測指標。')
    paragraph(doc,f"已還原 {verified['signed_residual_maps_restored']:,} 張整合殘差、{verified['held_predictions_restored']:,} 張保留與 "
              f"{verified['fitting_predictions_restored']:,} 張擬合預測；另核對全部 1,000 張正常圖的 24 組重建統計。"
              f"新殘差推論的保留遮罩像素差異為 {verified['held_mask_drift_pixels']}，最大 F1 差異 {verified['maximum_f1_drift']:.8f}。"
              '檢查包含轉換逆運算、權重雜湊、只用擬合折標註及不含答案的預測輸入。')
    paragraph(doc,'同一驗證池已反覆使用，仍有選模偏差；逐圖配對抽樣未納入分折相依與適應性選擇。'
              '本輪只檢查這些固定權重與 TTA 組合，不能推論所有推論增強都無效。官方 Test 評估仍為四次，像素 F1 尚未超過 0.96。')
