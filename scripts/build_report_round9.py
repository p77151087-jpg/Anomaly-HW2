"""Append measured fold-only proxy ellipse pretraining and transfer evidence."""
import json
import statistics


def append_round9(doc,results,table,paragraph,picture):
    verified=json.loads((results/'optimization_v9/verification.json').read_text(encoding='utf-8'))
    assert verified['passed'] and not verified['adopt_candidate']
    rows=verified['experiments'];pretraining=verified['pretraining']
    held=[p['synthetic_held_f1'] for p in pretraining]
    gap=[p['synthetic_fitting_f1']-p['synthetic_held_f1'] for p in pretraining]
    shift=[p['synthetic_fraction_above_real_fitting_distance_95'] for p in pretraining]
    heading=doc.add_heading('二十三　第九輪弱橢圓預訓練',level=1)
    heading.paragraph_format.page_break_before=True
    paragraph(doc,'本輪將合成裂痕的預訓練目標改為近似弱橢圓，檢查標註形式對轉移的影響。'
              '兩組分折未達事前採用條件，因此保留第四輪；沒有再次評估官方 Test。'
              '逐筆重播第八輪合成器，確認 1,697 個裁切的四通道影像與原精確遮罩完全一致。'
              '預訓練初始化、背景分組、最多 40 epochs、增強、Dice 加 BCE 與學習率均相同。')
    paragraph(doc,'近似橢圓由既有固定 kernel 幾何老師產生，軸長與位置映射只用該次擬合折的真實 Train 弱遮罩估計。'
              '內層選 epoch 用 210 張的擬合部分，外層重訓用 280 張，分別估計規則及預訓練編碼器；'
              '兩組五折共 20 個編碼器。正常合成裁切仍用全零遮罩。'
              '這是使用真實弱標註的有監督轉移實驗；近似標註保留老師的誤差，並非已知的官方標註程序。')
    table(doc,['近似合成目標的診斷','20 個編碼器的結果'],[
        ['背景隔離的合成保留 F1 範圍',f'{min(held):.4f} ～ {max(held):.4f}'],
        ['合成擬合減保留 F1 中位數',f'{statistics.median(gap):+.4f}'],
        ['超出真實擬合近鄰距離門檻的合成比例中位數',f'{statistics.median(shift):.1%}']],[10.6,5.9])
    paragraph(doc,'近鄰距離以老師輸入的八個特徵，依擬合折均值與標準差計算；門檻為真實擬合樣本留一近鄰距離的第 95 百分位。'
              '此比例只診斷合成與真實特徵的差異，不是泛化上限或過擬合判定。'
              '合成保留 F1 衡量老師產生的橢圓，不能直接與第八輪精確裂痕 F1 或官方 DAGM F1 比高低。')
    picture(doc,'round9_examples.png','圖 12　固定展示首兩個合成候選。左為殘差，中為原精確裂痕遮罩，右為第一折內層擬合規則產生的近似橢圓。',width=15.4)
    doc.paragraphs[-2].alignment=1

    heading=doc.add_heading('二十四　第九輪轉移結果與限制',level=1)
    heading.paragraph_format.page_break_before=True
    paragraph(doc,'真實影像沿用第八輪寬度修正頭，分別微調或凍結編碼器；老師、分折、初始化、學習率、增強及內層選 epoch 設定均匹配。'
              '可選零更新，表示執行內層訓練後仍保留老師。下表以全部 350 張保留預測合併混淆計數，計算真實弱遮罩的 pixel F1。')
    lookup={(r['variant'],r['seed']):r for r in rows}
    a,b=lookup['weak_finetune',20261006],lookup['weak_finetune',20261016]
    values=[['固定 kernel 基準',f"{a['baseline_f1']:.6f}",f"{b['baseline_f1']:.6f}"]]
    for variant,label in [('weak_finetune','編碼器微調'),('weak_frozen','編碼器凍結')]:
        a,b=lookup[variant,20261006],lookup[variant,20261016]
        values.extend([[label+'　精確遮罩',f"{a['precise_control_f1']:.6f}",f"{b['precise_control_f1']:.6f}"],
                       [label+'　弱橢圓',f"{a['held_out']['f1']:.6f}",f"{b['held_out']['f1']:.6f}"]])
    table(doc,['匹配方法比較','seed 20261006','seed 20261016'],values,[8.1,4.2,4.2])
    values=[]
    for r in rows:
        lo,hi=r['paired_target_alignment_difference_95']
        values.append(['微調' if r['variant']=='weak_finetune' else '凍結',r['seed'],
            f"{r['difference_from_precise_control']:+.6f}",f'{lo:+.4f} ～ {hi:+.4f}'])
    table(doc,['編碼器','分折種子','弱橢圓減精確 F1','配對差值 95% 區間'],values,[2.5,3.5,4.4,6.1])
    paragraph(doc,'採用規則在本輪訓練前保存：兩組分折均須比固定基準提高超過 0.003，配對抽樣差值區間下界大於零，'
              '每折擬合減保留 F1 小於 0.10，並可靠勝過相同精確遮罩預訓練對照。本輪未滿足，不能以某一折的小幅提升宣稱達到 0.96。'
              f"四組的最大逐折擬合差距介於 {min(r['maximum_fold_fit_minus_held'] for r in rows):.4f}～"
              f"{max(r['maximum_fold_fit_minus_held'] for r in rows):.4f}；這項檢查仍不足以證明沒有過擬合。")
    paragraph(doc,f"已核對 {verified['fold_encoders_verified']} 個預訓練權重與各自的擬合索引；移除其餘影像的標註後仍可重建相同橢圓規則。"
              f"還原四組共 {verified['restored_predictions_verified']:,} 張保留預測，移除答案、檔名及配對欄位後，混淆計數完全一致。"
              '合成背景曾用於既有 AE 訓練，近似橢圓亦保留老師偏差。同批真實影像反覆開發，'
              '配對抽樣未納入外折相依與選模不確定性。本輪僅檢驗這種老師橢圓方案，不能判定其他方法都無效。'
              '正式保留第四輪 Test pixel F1 0.885501，官方 Test 評估次數仍為四次。')
    paragraph(doc,'資料差異的具體例子：第一折內層的候選半長中位數，真實約 16.8 pixels、合成約 35.5 pixels；'
              '反映彎曲與明暗排列的帶符號特徵，中位數為真實 +0.111、合成 −0.016。'
              '這支持後續檢查生成器的長度及明暗與彎曲關係，仍不是單一因果證明。')
