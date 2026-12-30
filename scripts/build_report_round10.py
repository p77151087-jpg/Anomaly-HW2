"""Append measured input matching and unchanged real transfer comparisons."""
import json
from statistics import median


def append_round10(doc,results,table,paragraph,picture):
    verified=json.loads((results/'optimization_v10/verification.json').read_text(encoding='utf-8'))
    assert verified['passed'] and not verified['adopt_candidate']
    rows=verified['experiments'];stages=verified['pretraining']
    groups=[s['sampling_groups']['fitting'] for s in stages]
    heading=doc.add_heading('二十五　第十輪合成輸入抽樣調整',level=1)
    heading.paragraph_format.page_break_before=True
    paragraph(doc,'本輪針對合成裂痕與真實裂痕的輸入差異，調整合成資料的抽樣分布。'
              '使用第九輪已核對的固定影像庫，依各擬合折的八個輸入特徵拒絕與重抽樣；'
              '像素內容、近似橢圓產生方式、網路與真實階段訓練程式均保留。'
              '兩組五折驗證未達事前採用條件，仍保留第四輪正式結果，本輪沒有再次評估 Test。')
    paragraph(doc,'每個內層或外層擬合階段，先用允許的真實 Train 樣本估計固定幾何老師，'
              '只取老師擬合使用的輸入特徵列，依擬合均值與標準差標準化。'
              '距離門檻為真實擬合樣本留一近鄰距離的第 95 百分位；每個有支援的真實樣本，'
              '最多選 5 個門檻內最近的合成正例，均分抽樣機率。沒有匹配的真實樣本另行記錄，'
              '不放寬門檻或讀取真實保留影像來補足。')
    paragraph(doc,'合成擬合與保留背景分開匹配，規則均來自同一個真實擬合折。'
              '每個 epoch 以放回方式抽取與第九輪相同數量的正例，正常裁切每張用一次；'
              '擬合與保留計分使用 seed 818 固定抽樣。最多 40 epochs、初始化、增強、'
              'Dice 加 BCE、學習率與提早停止設定相同。兩組分折共有 20 個獨立預訓練編碼器。')
    table(doc,['合成擬合抽樣診斷','20 個階段的中位數'],[
        ['原影像庫候選半長',f"{median(g['original_median_component_half_length_px'] for g in groups):.2f} pixels"],
        ['重抽樣候選半長',f"{median(g['evaluation_median_component_half_length_px'] for g in groups):.2f} pixels"],
        ['真實擬合候選半長',f"{median(s['real_median_component_half_length_px'] for s in stages):.2f} pixels"],
        ['具非零抽樣機率的合成正例數',f"{median(g['unique_supported_synthetic_positives'] for g in groups):.0f}"],
        ['機率分布的有效正例樣本數',f"{median(g['effective_positive_sample_size'] for g in groups):.1f}"]],[10.2,6.3])
    paragraph(doc,'有效樣本數為 1／Σp²，衡量抽樣機率集中程度；它不是新增資料量。'
              '門檻外樣本的抽樣機率為零是規則本身造成的結果，不能當成泛化改善或因果證明。'
              '重抽樣沒有產生新的裂痕，也不能補足影像庫缺少的樣態。'
              f"合成保留計分實際涵蓋的背景數中位數為 {median(s['sampling_groups']['validation']['evaluation_unique_backgrounds'] for s in stages):.0f}，"
              '低於原定的 80 個保留背景。')
    picture(doc,'round10_alignment.png','圖 13　各階段中位數再取中位數的抽樣診斷。輸入特徵較接近真實擬合資料，仍須以真實保留預測檢查轉移。',width=15.8)

    heading=doc.add_heading('二十六　第十輪轉移與過擬合檢查',level=1)
    heading.paragraph_format.page_break_before=True
    paragraph(doc,'真實階段直接呼叫第九輪原訓練函式，比較微調與凍結編碼器。'
              '分折、交叉擬合老師、初始化、增強、學習率與選 epoch 程序均匹配；'
              '下表合併 350 張真實保留影像的混淆計數，計算 pixel F1。')
    lookup={(r['variant'],r['seed']):r for r in rows}
    a,b=lookup['aligned_finetune',20261006],lookup['aligned_finetune',20261016]
    values=[['固定 kernel 基準',f"{a['baseline_f1']:.6f}",f"{b['baseline_f1']:.6f}"]]
    for variant,label in [('aligned_finetune','編碼器微調'),('aligned_frozen','編碼器凍結')]:
        a,b=lookup[variant,20261006],lookup[variant,20261016]
        values.extend([[label+'　第九輪',f"{a['weak_control_f1']:.6f}",f"{b['weak_control_f1']:.6f}"],
                       [label+'　重抽樣',f"{a['held_out']['f1']:.6f}",f"{b['held_out']['f1']:.6f}"]])
    table(doc,['相同分折與訓練比較','seed 20261006','seed 20261016'],values,[8.1,4.2,4.2])
    values=[]
    for r in rows:
        lo,hi=r['paired_alignment_difference_95']
        values.append(['微調' if r['variant']=='aligned_finetune' else '凍結',r['seed'],
            f"{r['difference_from_weak_control']:+.6f}",f'{lo:+.4f} ～ {hi:+.4f}'])
    table(doc,['編碼器','分折種子','重抽樣減第九輪 F1','配對差值 95% 區間'],values,[2.4,3.3,4.7,6.1])
    paragraph(doc,'採用規則在訓練前保存：兩組都須比固定基準提高超過 0.003，且對基準與第九輪匹配對照的'
              '配對差值區間下界均大於零；每折真實及各階段合成的擬合減保留 F1 均須小於 0.10。'
              '本輪未達條件，像素目標仍未超過 0.96。')
    gaps=[s['synthetic_fit_minus_held'] for s in stages]
    held=[s['synthetic_held_f1'] for s in stages]
    paragraph(doc,f"四組真實最大逐折擬合差距為 {min(r['maximum_fold_fit_minus_held'] for r in rows):.4f}～"
              f"{max(r['maximum_fold_fit_minus_held'] for r in rows):.4f}；合成擬合減保留 F1 中位數 {median(gaps):+.4f}，"
              f"最大值 {max(gaps):+.4f}。合成保留 F1 範圍 {min(held):.4f}～{max(held):.4f}。"
              '這些合成分數受重抽樣分布影響，不能直接與第九輪未加權資料或官方 DAGM 成績比較。')
    paragraph(doc,f"已還原 {verified['restored_predictions_verified']:,} 張真實保留預測與 {verified['fold_encoders_verified']} 個編碼器。"
              '移除擬合折外的真實資料，仍可重建相同老師、抽樣機率與計分索引。'
              '合成背景分組隔離；預測輸入移除標註、檔名及答案配對後，混淆計數一致。')
    paragraph(doc,'有限庫匹配降低資料多樣性，近似標註保留老師偏差；合成保留背景曾用於 AE 訓練。'
              '反覆使用真實驗證資料的選模偏差仍存在，不能證明沒有過擬合。'
              '本結果只適用這套抽樣方案，不能排除其他方法。'
              '正式保留第四輪 Test pixel F1 0.885501，Test 評估次數仍為四次；像素目標尚未超過 0.96。')
