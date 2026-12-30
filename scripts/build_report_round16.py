"""Append measured frozen-U-Net ellipse postprocessing and its limitations."""
import json

LABELS={'ae_geometry':'原 AE 與幾何校正','plain_unet':'第十五輪全圖 U-Net 對照',
        'binary_moments':'預測像素位置擬合橢圓','probability_moments':'機率加權擬合橢圓',
        'ellipse_inner_selected':'內層選擇橢圓方法'}


def append_round16(doc,results,table,paragraph,picture):
    v=json.loads((results/'optimization_v16/verification.json').read_text(encoding='utf-8'))
    assert v['passed'] and not v['adopt_candidate']
    lookup={(r['variant'],r['fold_seed']):r for r in v['experiments']}
    seeds=(20261006,20261016)
    h=doc.add_heading('三十八　第十六輪 U Net 機率圖與橢圓後處理',level=1);h.paragraph_format.page_break_before=True
    paragraph(doc,'本輪固定第十五輪全圖 seed 42 U-Net 的 20 個內外層權重，檢查橢圓形狀約束是否能改善弱標註的重合程度。'
              '沒有重新訓練神經網路，也沒有新增 Test 評估；正式結果仍為第四輪 Test pixel F1 0.885501。')
    paragraph(doc,'每張機率圖先套用固定 border 8、closing 3 與最小面積 12。以保留像素的位置或機率加權位置計算中心、'
              '二維共變異數及方向；半長短軸為共變異數特徵值平方根的兩倍。這來自均勻橢圓的二階矩，'
              '不表示不規則區域一定能被橢圓正確近似。只保留機率總量最大的元件或合併所有保留元件，最後繪出單一橢圓。')
    paragraph(doc,'門檻為 0.20、0.35、0.50、0.65、0.80、0.90、0.95；長短軸縮放為 (0.8,0.8)、(1,1)、(1.2,1.2)、'
              '(1,0.8)、(1,1.2)。兩種擬合各 70 個候選，主要方法在全部 140 個候選中只按內層 F1 選擇。'
              '原 U-Net 對照也重算相同七個內層門檻，逐圖計數與第十五輪完全一致。')
    table(doc,['方法','分折 20261006 pixel F1','分折 20261016 pixel F1'],
          [[label,*[f"{lookup[name,s]['held_out']['f1']:.6f}" for s in seeds]] for name,label in LABELS.items()],
          [6.5,5.0,5.0])
    paragraph(doc,'沿用兩組五折與各折 25% 內部驗證，所有碎片、門檻、加權方式與軸縮放只由內層選擇。'
              '再把所選規則套到固定外層模型，對 200 張正常與 150 張缺陷圖計分；預測函數只接收機率圖與候選設定。')
    picture(doc,'round16_ellipse_report.png','圖 21　固定 U-Net 的橢圓後處理與相同分折對照，分列擬合及保留 pixel F1。',width=14.0)

    h=doc.add_heading('三十九　橢圓後處理的收益與過擬合核對',level=1);h.paragraph_format.page_break_before=True
    table(doc,['方法','第一組最大逐折差距','第二組最大逐折差距','正常圖誤報張數'],
          [[label,f"{lookup[name,seeds[0]]['maximum_fold_fit_minus_held']:.5f}",
            f"{lookup[name,seeds[1]]['maximum_fold_fit_minus_held']:.5f}",
            f"{lookup[name,seeds[0]]['image_metrics_separate']['fp']} / {lookup[name,seeds[1]]['image_metrics_separate']['fp']}"]
           for name,label in LABELS.items()],[6.2,3.4,3.4,3.5])
    for name in ('binary_moments','probability_moments','ellipse_inner_selected'):
        a,b=lookup[name,seeds[0]],lookup[name,seeds[1]]
        paragraph(doc,f"{LABELS[name]}相對原全圖 U-Net 的 F1 差值為 {a['difference_from_plain_unet']:+.6f}、"
                  f"{b['difference_from_plain_unet']:+.6f}；逐圖配對 95% 差值區間為 "
                  f"[{a['paired_plain_unet_difference_95'][0]:+.5f}, {a['paired_plain_unet_difference_95'][1]:+.5f}]、"
                  f"[{b['paired_plain_unet_difference_95'][0]:+.5f}, {b['paired_plain_unet_difference_95'][1]:+.5f}]。")
    a,b=lookup['ellipse_inner_selected',seeds[0]],lookup['ellipse_inner_selected',seeds[1]]
    paragraph(doc,f"主要方法的 Precision 為 {a['held_out']['precision']:.5f}、{b['held_out']['precision']:.5f}；"
              f"Recall 為 {a['held_out']['recall']:.5f}、{b['held_out']['recall']:.5f}。"
              f"誤報像素為 {a['held_out']['fp']:,}、{b['held_out']['fp']:,}；漏報像素為 {a['held_out']['fn']:,}、{b['held_out']['fn']:,}。"
              '第一組主要方法的配對區間全為正，第二組仍包含零，尚無穩定改善的證據。'
              '必須同時考慮誤報與漏報，不能只看區域變平滑或 Accuracy 很高。')
    paragraph(doc,'預先固定的下一階段條件為兩組相對原 U-Net 都提高 >0.003、配對區間下界 >0、最大逐折擬合減保留差距 <0.10，'
              '且正常圖誤報不增加。'
              f"主要方法兩組都提高 >0.003 且區間下界 >0 的條件：{'通過' if v['primary_improves_f1_both_splits'] else '未通過'}；"
              f"全部下一階段條件：{'通過' if v['primary_passes_unet_advance_gate'] else '未通過'}。"
              '差距門檻是篩選準則，不能證明沒有過擬合。正式取代 AE 幾何方法還需要勝過該基準及不同神經初始化驗證。')
    paragraph(doc,f"已還原 {v['held_predictions_restored']:,} 張保留、{v['fitting_predictions_restored']:,} 張擬合及 "
              f"{v['inner_predictions_restored']:,} 張選定內部預測，核對 {v['inner_candidate_tables_verified']:,} 個內部候選紀錄。"
              f"另外用完整影像的獨立橢圓繪製核對 {v['independent_dense_selected_masks_verified']:,} 個所選外層遮罩；"
              '25 個獨立幾何測例確認邊界框、完整遮罩與混淆計數一致。60 個既有 U-Net 與三個 AE 權重雜湊均保持不變。')
    paragraph(doc,'本輪沒有神經重訓，僅驗證固定 seed 42 的後處理；兩個分折種子共用影像，不能當成兩個獨立資料集或初始化。'
              '140 個候選只在內層選擇，但歷輪反覆使用驗證池的選模偏差仍存在。逐圖 bootstrap 未涵蓋訓練折相依與適應性選模。'
              '原 epoch 是以未投影的遮罩選定，不是專門為橢圓重新選定。')

    h=doc.add_heading('四十　固定保留影像的遮罩比較',level=1);h.paragraph_format.page_break_before=True
    picture(doc,'round16_examples.png','圖 22　第一組分折的固定保留索引 0、3、200、225、300，列出原圖、弱橢圓、原 U-Net 與內層所選橢圓。',width=13.5)
    paragraph(doc,'展示索引在評分前固定，沒有挑選表現最好的影像。每張都是該圖所屬外層保留折的預測；'
              '正常圖標註與預測皆空白時顯示黑色。例圖只是觀察，採用判斷依全部保留像素與兩組分折。')
    paragraph(doc,'DAGM 的橢圓是缺陷範圍弱標註，與真實裂痕邊界不同。投影後的 pixel F1 若提高，代表更符合這套弱標註，'
              '不能直接解讀為真實裂痕邊界更準確。本輪候選沒有正式採用，最佳 Test 結果與四次歷史測試紀錄保持原樣。')
