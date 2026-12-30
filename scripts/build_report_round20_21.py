"""Append measured native-scale/source and residual-width experiments."""
import json

LABELS={'resize_dtd':'縮圖 外部 DTD','patch_dtd':'原圖裁切 外部 DTD','resize_class8':'縮圖 Class8 紋理','patch_class8':'原圖裁切 Class8 紋理','inner_selected':'內層選出的新候選'}


def append_round20_21(doc,results,table,paragraph,picture):
    v=json.loads((results/'optimization_v20/verification.json').read_text(encoding='utf-8'))
    w=json.loads((results/'optimization_v21/verification.json').read_text(encoding='utf-8'))
    assert v['passed'] and w['passed']
    seeds=(20261006,20261016);lookup={(r['arm'],r['fold_seed']):r for r in v['experiments'] if r['training_seed']==42}
    h=doc.add_heading('五十　第二十輪原始像素與合成素材',level=1);h.paragraph_format.page_break_before=True
    primary='／'.join(f"{lookup['inner_selected',s]['held_out']['f1']:.6f}" for s in seeds)
    decision='通過固定採用門檻，候選驗證與正式 Test 紀錄仍分開呈現。' if v['adopt_candidate'] else '未通過固定採用條件，正式模型保留原 AE 與幾何估計。'
    paragraph(doc,f'完整 DRAEM 新候選的內層選模保留 pixel F1 為 {primary}。{decision}')
    native_effects=[e for e in v['paired_intervention_effects'] if e['seed']==42 and e['before']=='resize_dtd' and e['after']=='patch_dtd']
    gains='／'.join(f"{e['difference']:+.6f}" for e in native_effects)
    intervals='；'.join(' 至 '.join(f'{x:+.5f}' for x in e['paired_95']) for e in native_effects)
    paragraph(doc,f'原圖裁切相對縮圖 DTD 的 F1 差值為 {gains}，配對 95% 區間為 {intervals}。'
        '這是在既有驗證池的局部改善；仍低於 AE 幾何校正，不能當成新資料的泛化證據。')
    rows=[['原 AE 與幾何',*[f"{lookup['inner_selected',s]['baseline_f1']:.6f}" for s in seeds]]]
    for name in LABELS:rows.append([LABELS[name],*[f"{lookup[name,s]['held_out']['f1']:.6f}" for s in seeds]])
    table(doc,['方法','第一組保留 F1','第二組保留 F1'],rows,[7,5,4.5])
    paragraph(doc,'原圖裁切使用 512 影像的 256 區塊，保留原始像素；推論以九個重疊區塊加權拼回 512。'
        '模型寬度、batch size 8 與合成遮罩保持一致，但裁切也改變視野和異常的相對尺度，因此不是解析度單一因果效果。')
    paragraph(doc,'Class8 合成素材只取自 800 張正常訓練圖，施加固定範圍的灰階對比、gamma、亮度與雜訊擾動。'
        '驗證正常圖不作訓練素材；這項同時改變素材、外觀增強與色差，不能把效果單獨歸因於素材。')
    picture(doc,'round20_21_comparison.png','圖 29　兩組保留 pixel F1，並列 DRAEM 改動及 AE 寬度修正。',width=15)
    h=doc.add_heading('五十一　第二十輪配對與泛化檢查',level=1);h.paragraph_format.page_break_before=True
    paragraph(doc,'三個新設定各從同一 seed42 初始化訓練 100 epochs、3,200 次更新，共 25,600 次取樣。'
        '縮圖 DTD 對照沿用第十八輪已還原的完整權重；每個 epoch 的原始抽樣與目標雜湊均匹配。')
    paragraph(doc,'每折 70 張內層資料選新設定、十個檢查點、原始或橢圓後處理及九個門檻；外層 70 張只評分。'
        '主要候選不含舊 DTD 對照，另列各設定成績以觀察介入效果。350 張驗證圖全部排除神經網路梯度訓練。')
    table(doc,['分折','相對 AE 差值','配對 95% 差值區間','最大校正差距','正常誤報'],[
        [str(s),f"{lookup['inner_selected',s]['difference']:+.5f}",
         ' 至 '.join(f'{x:+.5f}' for x in lookup['inner_selected',s]['paired_baseline_difference_95']),
         f"{lookup['inner_selected',s]['maximum_calibration_minus_held']:.5f}",f"{lookup['inner_selected',s]['normal_false_images']}/200"] for s in seeds],[3,3.1,5.2,3,2.2])
    paragraph(doc,'兩組均需比 AE 提高 >0.003、配對區間下界 >0、最大校正差距 <0.10，且正常誤報不增加，才啟動 seed123 重訓所有設定。'
        f"本輪第二初始化{'已啟動' if v['repeat_gate']['repeat_seed123'] else '未啟動'}；沒有新增正式 Test 評估。")
    table(doc,['第 100 epoch 新設定','正常訓練 MSE','正常保留 MSE','相對差距'],[
        [LABELS[n['arm']],f"{n['train_mean']:.6f}",f"{n['held_mean']:.6f}",f"{n['relative_gap']:.2%}"] for n in v['normal_reconstruction'] if n['seed']==42],[6.1,3.6,3.6,3.2])
    paragraph(doc,'MSE 只衡量正常背景的重建，不能代替缺陷 F1；原圖裁切和縮圖的訊號尺度不同，也不能直接用 MSE 比較優劣。'
        '第 100 epoch 的固定合成診斷只更換背景池，仍使用訓練素材與生成器，不是新異常類別的泛化證據。')
    paragraph(doc,f"已還原 {v['new_checkpoints_restored']} 個新檢查點，核對 {v['candidate_image_predictions_verified']:,} 次候選預測，"
        '並獨立核對區塊拼接及橢圓混淆計數。稽核修正版只匹配張量排列，仍逐位元比對；原程式與失敗紀錄保留。'
        '兩組分折重疊、驗證池多輪重用，配對區間未包含整段調整歷史，不能宣稱已排除 overfitting。')
    h=doc.add_heading('五十二　第二十一輪殘差剖面寬度修正',level=1);h.paragraph_format.page_break_before=True
    wl={r['fold_seed']:r for r in w['experiments'] if r['partition_seed']==2120}
    text='／'.join(f"{wl[s]['held_out']['f1']:.6f}" for s in seeds)
    paragraph(doc,f"短軸寬度修正的保留 pixel F1 為 {text}。"
        +('通過固定門檻；仍需區分驗證表現與既有正式 Test 紀錄。' if w['adopt_candidate'] else '未通過採用條件，正式幾何估計保持原設定。'))
    table(doc,['分折','原 AE 幾何 F1','寬度修正 F1','差值','正常誤報'],[
        [str(s),f"{wl[s]['baseline']['f1']:.6f}",f"{wl[s]['held_out']['f1']:.6f}",f"{wl[s]['difference']:+.6f}",f"{wl[s]['normal_false_images']}/200"] for s in seeds],[3,3.5,3.5,3.5,3])
    paragraph(doc,'在預測橢圓座標取 49×65 個殘差樣本，計算正負訊號的橫向能量寬度、中心線變化與尾端比例。'
        '以標準化 Ridge 學習弱標註短軸與教師短軸的對數比，修正限制為原寬度的 0.8 至 1.25 倍；中心、方向及長軸固定。')
    paragraph(doc,'候選含不修正及六個 regularization／shrinkage 組合。每折 210 張內層訓練部分再作三折教師交叉配適，'
        '寬度目標使用教師未見過該圖的預測；內層 70 張選設定，外層 280 張重新配適，外層 70 張只評分。')
    table(doc,['分折','配對 95% 差值區間','最大配適減保留 F1','選擇不修正折數'],[
        [str(s),' 至 '.join(f'{x:+.5f}' for x in wl[s]['paired_95']),f"{wl[s]['maximum_fitting_minus_held']:.5f}",
         f"{sum(x['strength']==0 for x in wl[s]['selections'])}/5"] for s in seeds],[3,5.7,4.8,3])
    paragraph(doc,f"已還原十個幾何模型並獨立核對 {w['held_image_predictions_verified']} 次保留影像預測。"
        '推論只讀預測區域與殘差，改動或移除標註不改變輸出；原 AE 幾何對照逐圖計數與既有參考完全一致。')
    paragraph(doc,'這個修正器使用訓練折的真實弱標註，因此整體流程不是完全無監督。'
        '正常誤報不增加也不能單獨證明沒有過擬合；驗證池反覆使用仍是主要限制。正式 Test pixel F1 紀錄仍為 0.885501。')
