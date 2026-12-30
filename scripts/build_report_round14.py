"""Append the measured original/residual dense U-Net comparison."""
import json

LABELS={'baseline':'原 AE 與幾何校正','original_only':'僅原圖 U-Net','original_ae':'原圖與 AE 殘差 U-Net'}


def append_round14(doc,results,table,paragraph,picture):
    verified=json.loads((results/'optimization_v14/verification.json').read_text(encoding='utf-8'))
    protocol=json.loads((results/'optimization_v14/input_protocol.json').read_text(encoding='utf-8'))
    assert verified['passed'] and not verified['adopt_candidate']
    lookup={(r['variant'],r['fold_seed']):r for r in verified['experiments']}
    h=doc.add_heading('三十三　第十四輪原圖與殘差 U Net 分割',level=1)
    h.paragraph_format.page_break_before=True
    paragraph(doc,'本輪直接訓練小型 U-Net 預測每個像素的弱標註遮罩。[9] 比較僅原圖與原圖加三個固定 AE 殘差的輸入；'
              '兩種輸入都未達採用條件，因此正式模型與 Test pixel F1 0.885501 保留。這是使用 Train 缺陷弱標註的有監督分割實驗，'
              '不能宣稱整個系統完全無監督。本輪沒有新增 Test 評估。')
    paragraph(doc,f"網路通道為 8、16、32、64，含跳接、GroupNorm、SiLU 與瓶頸 Dropout2d 0.10。"
              f"原圖與殘差模型有 {protocol['parameter_counts']['original_ae']:,} 個參數；原圖對照 "
              f"{protocol['parameter_counts']['original_only']:,} 個。殘差為重建減原圖，固定 E7 與 seed 42、123 去雜訊 AE。"
              '每通道平均與標準差只由擬合折正常圖及 800 張輔助正常訓練圖計算。')
    paragraph(doc,'保留原圖 512 解析度，訓練使用 256 裁切、batch 8、每 epoch 16 批，最多 40 epoch。'
              'AdamW 0.001、weight decay 0.001、加權 BCE 與 soft Dice 各半、正像素權重 20；訓練 AMP、評分 FP32。'
              '每批正常與缺陷各半，缺陷裁切 75% 取自擬合弱遮罩附近；輸入與目標同步水平／垂直翻轉，不做 90° 旋轉。')
    values=[]
    for v,name in LABELS.items():
        values.append([name,*[f"{lookup[v,s]['held_out']['f1']:.6f}" for s in (20261006,20261016)]])
    table(doc,['方法','分折 20261006 pixel F1','分折 20261016 pixel F1'],values,[5.8,5.3,5.4])
    paragraph(doc,'每個外層擬合折再切出 25% 內部驗證；每 5 epoch 比較 0.20、0.35、0.50、0.65、0.80 門檻，'
              '10 epoch 未改善即停止。只用內部 F1 選 epoch 與門檻，再從相同初始化重訓外層完整擬合折至指定 epoch。'
              '最後固定門檻、border 8、closing 3、最小面積 12，在外層保留圖評分。所有裁切依原圖分組。')
    picture(doc,'round14_unet.png','圖 18　小型 U-Net 輸入對照的擬合與保留像素 F1。',width=14.7)

    h=doc.add_heading('三十四　U Net 的誤差與過擬合檢查',level=1)
    h.paragraph_format.page_break_before=True
    values=[]
    for v,name in LABELS.items():
        for seed in (20261006,20261016):
            r=lookup[v,seed]
            values.append([name,str(seed),f"{r['pooled_fitting']['f1']:.5f}",f"{r['maximum_fold_fit_minus_held']:.5f}",
                           str(r['image_metrics_separate']['fp'])])
    table(doc,['方法','分折種子','合併擬合 F1','最大逐折 F1 差距','200 正常圖誤報張數'],values,[4.7,2.8,2.8,3.1,3.1])
    paragraph(doc,'逐折差距為擬合減保留，正常誤報依最終像素遮罩是否非空計算。原方法使用本輪相同外層分折與第四輪固定幾何 policy，'
              '不與歷史內層選參數的 CV 分數混用。採用條件在評分前固定：兩組 F1 都提高 >0.003、配對 95% 差值下界 >0、最大逐折差距 <0.10。')
    for v in ['original_only','original_ae']:
        a,b=lookup[v,20261006],lookup[v,20261016]
        paragraph(doc,f"{LABELS[v]}：相對原方法的 F1 差值為 {a['difference_from_baseline']:+.6f}、{b['difference_from_baseline']:+.6f}；"
                  f"配對 95% 差值區間為 [{a['paired_baseline_difference_95'][0]:+.5f}, {a['paired_baseline_difference_95'][1]:+.5f}] 與 "
                  f"[{b['paired_baseline_difference_95'][0]:+.5f}, {b['paired_baseline_difference_95'][1]:+.5f}]。")
    a,b=lookup['original_ae',20261006],lookup['original_ae',20261016]
    defect_fp_ratios=[]
    for seed in (20261006,20261016):
        report=json.loads((results/f'optimization_v14/original_ae/validation_{seed}.json').read_text(encoding='utf-8'))
        normal_fp=sum(c[1] for f in report['folds'] for i,c in zip(f['held_out_indices'],f['held_out_counts']) if i<200)
        defect_fp_ratios.append(100*(1-normal_fp/report['out_of_fold']['fp']))
    paragraph(doc,f"原圖與殘差模型的保留 Precision 為 {a['held_out']['precision']:.5f}、{b['held_out']['precision']:.5f}，"
              f"Recall 為 {a['held_out']['recall']:.5f}、{b['held_out']['recall']:.5f}。"
              f"兩組 150 張缺陷圖均有輸出區域，{defect_fp_ratios[0]:.2f}%、{defect_fp_ratios[1]:.2f}% 的誤判像素位於缺陷圖的標註範圍外。"
              '它的擬合分數也未達原方法，不能將下降全部歸因於過擬合；模型、損失、裁切至全圖推論與弱橢圓目標的適配仍可能限制表現。'
              '同時，部分折的擬合與保留差距顯示泛化仍有問題。這是目前固定設定的證據，沒有逐項證明各因素的因果影響。')
    extras=[q['false_positive_rate'] for r in verified['experiments'] if r['variant']=='original_ae' for q in r['auxiliary_training_normal']]
    paragraph(doc,f"另外對每個外層模型核對全部 800 張輔助正常訓練圖，原圖與殘差模型的正常圖誤報率範圍為 "
              f"{min(extras)*100:.2f}% 至 {max(extras)*100:.2f}%。"
              f"已還原 {verified['held_predictions_restored']:,} 張保留、{verified['fitting_predictions_restored']:,} 張擬合、"
              f"{verified['inner_predictions_restored']:,} 張內部選模預測，逐圖計數完全一致。"
              '40 個內／外層權重、匹配裁切亂數、擬合限定的正規化、epoch 與門檻來源，以及 AE 權重雜湊均通過核對。')
    paragraph(doc,'兩組種子是不同分折，並非兩份獨立資料或兩個初始化種子；這輪只測一個固定架構、損失與訓練預算。'
              '兩種輸入的第一層形狀不同，同一種子不會完全匹配其餘初始化；輸入對照不能單獨排除初始化影響。'
              '驗證池及 AE 設計已反覆使用，仍有適應性選模偏差；逐圖 bootstrap 未涵蓋重疊訓練折的相依性。'
              '不能據此宣稱所有 U-Net 都無效，也不能宣稱沒有過擬合。')
