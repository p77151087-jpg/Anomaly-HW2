"""Append measured full joint DRAEM adaptation and explicit budget limits."""
import json
def append_round17(doc,results,table,paragraph,picture):
    v=json.loads((results/'optimization_v17/verification.json').read_text(encoding='utf-8'));assert v['passed']
    rows=[r for r in v['experiments'] if r['training_seed']==42]
    lookup={(r['variant'],r['fold_seed']):r for r in rows};seeds=(20261006,20261016)
    h=doc.add_heading('四十一　第十七輪 DRAEM 完整聯合訓練',level=1);h.paragraph_format.page_break_before=True
    paragraph(doc,'使用原作者完整網路：重建 69,048,579、分割 28,374,146 個參數。重建結果與受擾圖拼接，'
        'MSE＋SSIM＋Focal 共同更新；沒有 detach，分割梯度也更新重建網路。[5]')
    paragraph(doc,'只訓練 800 張正常圖，真實弱遮罩不參與梯度。沿用 5,640 張 DTD 紋理、隨機三種增強與旋轉 Perlin 合成；'
        '約一半樣本正常。官方版本與逐檔雜湊、MIT 授權均隨附件保留。[11–12]')
    paragraph(doc,'灰階複製三通道，256 訓練與推論、512 評分。batch 8、Adam LR 0.0001，100 epochs 共 3,200 次更新；'
        '80／90 epoch 降 LR，卷積 BF16、損失與推論 FP32。作者範例 700 個完整 epochs，本輪預算受限，不能宣稱精確重現。')
    table(doc,['方法','第一組保留 pixel F1','第二組保留 pixel F1'],[
        ['原 AE 與幾何校正',*[f"{lookup['draem_raw',s]['baseline_f1']:.6f}" for s in seeds]],
        *[[label,*[f"{lookup[name,s]['held_out']['f1']:.6f}" for s in seeds]] for name,label in
          [('draem_raw','DRAEM 原始機率遮罩'),('draem_ellipse','DRAEM 固定橢圓後處理'),('draem_inner_selected','內層選原始或橢圓')]]],[6.5,5,5])
    paragraph(doc,'主要方法只按內層 F1 選原始／橢圓規則、九個門檻與十個檢查點。橢圓沿用 border8、closing3、area12，'
        '取機率總量最大的元件，以二階矩擬合，軸縮放 1。完整設定與官方版本見 Notebook。')
    picture(doc,'round17_draem_report.png','圖 23　完整聯合 DRAEM 與相同分折的原 AE 幾何方法。',width=12.5)

    h=doc.add_heading('四十二　DRAEM 過擬合與驗證限制',level=1);h.paragraph_format.page_break_before=True
    paragraph(doc,'兩組五折均以原圖劃分。每個 280 張校正池再切 70 張內部驗證選 epoch 與門檻，外層 70 張只用於評分。'
        '神經網路只接觸另外 800 張正常訓練圖，所以各折共用相同訓練軌跡，不需外層重訓。'
        '這裡的校正池 F1 不是梯度訓練 F1；其落差只能檢查校正與選擇的穩定性。')
    table(doc,['方法','第一組最大校正差距','第二組最大校正差距','正常誤報張數'],[
        [label,f"{lookup[name,seeds[0]]['maximum_calibration_minus_held']:.5f}",
         f"{lookup[name,seeds[1]]['maximum_calibration_minus_held']:.5f}",
         f"{lookup[name,seeds[0]]['normal_false_images']} / {lookup[name,seeds[1]]['normal_false_images']}"]
        for name,label in [('draem_raw','DRAEM 原始'),('draem_ellipse','DRAEM 橢圓'),('draem_inner_selected','內層選擇')]],
        [5.8,3.6,3.6,3.5])
    for s in seeds:
        r=lookup['draem_inner_selected',s];ci=r['paired_baseline_difference_95']
        paragraph(doc,f"分折 {s}：主要方法相對原 AE 幾何 F1 差值 {r['difference']:+.6f}，逐圖配對 95% 差值區間 "
            f"[{ci[0]:+.5f}, {ci[1]:+.5f}]；Precision {r['held_out']['precision']:.5f}、Recall {r['held_out']['recall']:.5f}。"
            f"五折所選 epoch 為 {r['selected_epochs']}。")
    normal=v['normal_reconstruction'][0]
    paragraph(doc,f"最後第 100 epoch 正常重建 MSE：800 張訓練平均 {normal['train_mean']:.7f}，"
        f"200 張正常保留平均 {normal['validation_mean']:.7f}，相對差距 {normal['relative_gap']*100:+.3f}%。"
        '這是正常重建診斷，不能直接當成缺陷 F1 的泛化證明；各折可能選擇較早的 epoch。')
    paragraph(doc,'只有 seed42 在兩組均比原 AE 幾何提高 >0.003、配對區間下界 >0、最大校正差距 <0.10，且正常誤報不增加，'
        '才會執行獨立初始化 seed123。'
        f"本輪是否執行第二初始化：{'是' if v['neural_seed_replication_performed'] else '否'}；"
        f"正式採用條件：{'通過' if v['adopt_candidate'] else '未通過'}。"
        '未重複初始化不能宣稱結果對初始化穩定。')
    paragraph(doc,f"獨立還原 {v['checkpoint_count']} 組重建加分割權重，核對 {v['candidate_tables_verified']} 個候選表、"
        f"{v['candidate_predictions_restored']:,} 張候選逐圖預測；所有內層檢查點及門檻選擇均重算。"
        '預先檢查證實分割 loss 的梯度通過重建結果，所有參數梯度有限；官方 Focal loss 與獨立公式一致。'
        '108 個數值測例確認獨立全圖橢圓與正式預測完全相同，既有 AE 與 U-Net 雜湊不變。')
    paragraph(doc,'歷輪已反覆使用同一驗證池，兩個分折種子仍共用影像；共用正常模型與重疊校正池造成相依。'
        '逐圖 bootstrap 沒有涵蓋適應性選模、檢查點選擇與分折相依。差距門檻只是篩選準則，不能證明沒有過擬合。'
        '本輪沒有新增 Test 評估，正式 Test pixel F1 仍為第四輪 0.885501。')

    h=doc.add_heading('四十三　DRAEM 學習曲線與合成診斷',level=1);h.paragraph_format.page_break_before=True
    picture(doc,'round17_learning_report.png','圖 24　正常加合成異常的 MSE、SSIM 與 Focal 訓練損失，採對數刻度；不是保留 F1。',width=14.4)
    syn=json.loads((results/'optimization_v17/synthetic_diagnosis.json').read_text(encoding='utf-8'))
    diagnostic=syn['results'][0];a,b=diagnostic['groups']
    table(doc,['正常圖來源','合成 pixel F1','合成重建 MSE'],[
        ['800張梯度訓練正常池',f"{a['synthetic_pixel_metrics']['f1']:.6f}",f"{a['synthetic_reconstruction_mse']:.7f}"],
        ['200張保留正常池',f"{b['synthetic_pixel_metrics']['f1']:.6f}",f"{b['synthetic_reconstruction_mse']:.7f}"]],[7,4.5,5])
    paragraph(doc,f"固定第100epoch及門檻0.5，兩個正常池各合成64張，以相同遮罩與增強種子檢查紋理轉移。"
        f"合成F1訓練減保留差距為 {diagnostic['synthetic_fit_minus_held_f1']:+.5f}。"
        'DTD來源與訓練相同，不能證明新異常種類的泛化，也不參與選模。')
    paragraph(doc,'合成精確遮罩與真實弱橢圓是不同目標，合成 F1 不能當作業成績。'
        '原始圖另附全部150張缺陷的最佳門檻診斷，只是上界，不能當外層保留 F1。')
    expanded=json.loads((results/'optimization_v17/expanded_calibration.json').read_text(encoding='utf-8'));assert expanded['passed']
    paragraph(doc,'原內層主要方法均選到最低門檻0.05，因此追加探索性的低門檻核對：0.0001、0.0003、0.001、0.003、0.01、0.03。'
        '固定各折原已選定的epoch，只用相同內層重新選原始／橢圓規則與門檻，再評外層。'
        '這項設計是在原結果已知後提出，不是獨立預先規劃的確認實驗；主要方法紀錄保持原樣。')
    table(doc,['低門檻補充','保留 pixel F1','較原主要方法差值','正常誤報張數'],[
        [str(r['fold_seed']),f"{r['held_out']['f1']:.6f}",f"{r['difference_from_original_draem']:+.6f}",r['normal_false_images']]
        for r in expanded['experiments']],[4.7,4.1,4.4,3.3])
    paragraph(doc,f"獨立核對 {expanded['lower_candidate_predictions_independently_verified']:,} 張低門檻候選遮罩，權重與機率圖不變。"
        '探索性門檻擴展不能消除歷史驗證重用與後續設計偏差。')
    h=doc.add_heading('四十四　DRAEM 固定保留影像',level=1);h.paragraph_format.page_break_before=True
    picture(doc,'round17_examples_report.png','圖 25　第一組分折預先固定索引 0、3、200、225、300 的外層保留預測。',width=13.5)
    paragraph(doc,'例圖沒有依 F1 挑選。DRAEM 學到的合成異常區域與 Class8 真實裂痕、粗略橢圓標註可能不同；'
        '若真實 pixel F1 較低，可能涉及合成與真實的差異、256 縮小、弱標註或訓練不足。'
        '本輪沒有逐項因果消融，不能把結果單獨歸因於其中一項，也不能推論所有 DRAEM 設定都無效。')
    paragraph(doc,'原論文 DAGM 的 Table 4 報告影像分類 AUROC、TPR、TNR 與分類正確率；'
        '作者因橢圓標註粗略，沒有量化該資料集的像素定位分數。論文高分不能當成這份作業的 pixel F1；'
        '更貼近真實裂痕的遮罩也可能與粗橢圓重合較少。[5]')
