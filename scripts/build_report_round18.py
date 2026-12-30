"""Append only independently verified four-arm joint DRAEM measurements."""
import json

def append_round18(doc,results,table,paragraph,picture):
    v=json.loads((results/'optimization_v18/verification.json').read_text(encoding='utf-8'));assert v['passed']
    seeds=(20261006,20261016);arms=['perlin_exact','perlin_ellipse','crack_exact','crack_ellipse','inner_selected']
    labels=['Perlin＋精確遮罩','Perlin＋代理橢圓','細裂痕＋精確遮罩','細裂痕＋代理橢圓','內層選四組與檢查點']
    lookup={(r['arm'],r['fold_seed']):r for r in v['experiments'] if r['training_seed']==42}
    h=doc.add_heading('四十五　第十八輪 DRAEM 合成與目標對照',level=1);h.paragraph_format.page_break_before=True
    primary='／'.join(f"{lookup['inner_selected',s]['held_out']['f1']:.6f}" for s in seeds)
    baseline='／'.join(f"{lookup['inner_selected',s]['baseline_f1']:.6f}" for s in seeds)
    decision='通過固定採用條件，仍未新增正式 Test 評估。' if v['adopt_candidate'] else '未通過採用條件，保留原 AE＋幾何方法。'
    paragraph(doc,f'主要保留 pixel F1 為 {primary}，原 AE＋幾何為 {baseline}。{decision}'
        '四組固定完整聯合網路與 MSE＋SSIM＋Focal 梯度，各從頭訓練 100 epochs、3,200 次更新。')
    paragraph(doc,'四組的初始化、正常圖／DTD 抽樣、增強、beta 與正常比例逐筆匹配；精確／橢圓成對輸入相同。'
        '前輪 worker 亂數方式不同，本輪新 Perlin 精確組才是匹配對照，不能把前輪差值視為單一因素效果。')
    table(doc,['方法','第一組保留 pixel F1','第二組保留 pixel F1'],[
        ['原 AE＋幾何',*[f"{lookup['inner_selected',s]['baseline_f1']:.6f}" for s in seeds]],
        *[[label,*[f"{lookup[arm,s]['held_out']['f1']:.6f}" for s in seeds]] for arm,label in zip(arms,labels)]],[6.5,5,5])
    paragraph(doc,'主要方法只用每折 70 張內層資料，一起選四組、十個 epoch 檢查點、原始／固定橢圓後處理與九個門檻。'
        '外層 70 張只評分；不能看完外層再挑最佳組。四組皆以另外 800 張正常圖作梯度訓練。')
    picture(doc,'round18_ablation_report.png','圖 26　相同預算與原圖分折的四組對照；虛線為固定 AE＋幾何參考。',width=15)

    h=doc.add_heading('四十六　第十八輪泛化與採用判斷',level=1);h.paragraph_format.page_break_before=True
    for fs in seeds:
        r=lookup['inner_selected',fs];ci=r['paired_baseline_difference_95']
        paragraph(doc,f"分折 {fs}：主要保留 F1 {r['held_out']['f1']:.6f}，相對原 AE {r['difference']:+.6f}，"
            f"逐圖配對 95% 差值區間 [{ci[0]:+.5f}, {ci[1]:+.5f}]。最大校正減保留差距 {r['maximum_calibration_minus_held']:.5f}；"
            f"正常誤報 {r['normal_false_images']}/200，原 AE 為 {r['baseline_normal_false_images']}/200。")
    normal={r['arm']:r for r in v['normal_reconstruction'] if r['seed']==42}
    syn={r['arm']:r for r in v['synthetic_diagnosis'] if r['seed']==42}
    table(doc,['固定第100epoch','正常訓練 MSE','正常保留 MSE','相對差距','合成訓練／保留 F1'],[
        [label,f"{normal[arm]['train_mean']:.6f}",f"{normal[arm]['held_mean']:.6f}",f"{normal[arm]['relative_gap']*100:+.2f}%",
         ' / '.join(f"{g['metrics']['f1']:.4f}" for g in syn[arm]['groups'])] for arm,label in zip(arms[:4],labels[:4])],[5.1,2.7,2.7,2.3,3.7])
    paragraph(doc,'細裂痕為 256 尺度旋轉曲線，長度 24～144、線寬 1～5。代理目標以合成元件做 PCA 包覆橢圓，'
        '軸向固定加 2 像素，不讀真實遮罩或用驗證折估形狀；尚未證明等同 DAGM 標註。樣本種子固定，Windows 多工作程序可逐像素重現。')
    paragraph(doc,'合成診斷固定 epoch100、門檻0.5，正常訓練／保留池各 64 張；兩池使用相同合成遮罩。'
        'DTD 來源仍與訓練重疊，只檢查正常背景轉移。各組合成目標不同，不能直接用其合成 F1 排名；也不能替代真實弱橢圓 F1。'
        '最後權重可能不同於內層選定 epoch，正常重建差距同樣不是沒有過擬合的證明。')
    paragraph(doc,f"已獨立還原 {v['checkpoint_count']} 組聯合權重、核對 {v['candidate_tables_verified']} 個完整候選表與 "
        f"{v['candidate_predictions_restored']:,} 個 512 尺寸候選遮罩的逐圖計數（350 張原圖在不同模型與門檻下重複評分）。"
        '分折、內層全部候選選擇、初始化與完整抽樣／輸入雜湊均核對。'
        '合成代理橢圓另以全圖繪製驗證；既有 AE／U-Net 與官方程式雜湊不變。')
    paragraph(doc,'只有第一初始化的主要方法在兩組均比原 AE 提高 >0.003、配對區間下界 >0、最大校正差距 <0.10 且正常誤報不增加，'
        '才做 seed123 的四組完整重複。'
        f"本輪初始化：{v['neural_initializations']}；採用條件：{'通過' if v['adopt_candidate'] else '未通過'}。"
        '方法間差值與信賴區間另存 paired_factor_comparisons，仍有選模相依，不能把診斷差異宣稱為已證實的唯一原因。')
    paragraph(doc,'本輪設計受先前驗證結果啟發，同一驗證池已多輪使用，兩個分折種子也共用影像；bootstrap 未含適應性設計與分折相依。'
        '沒有新增 Test 評估，原正式 Test pixel F1 0.885501 保留。這次 100×32 預算、單一 Class8 與固定代理規則不能建立所有 DRAEM 的性能上限。')

    h=doc.add_heading('四十七　第十八輪固定保留例圖',level=1);h.paragraph_format.page_break_before=True
    picture(doc,'round18_examples_report.png','圖 27　第一組分折固定索引 0、3、200、225、300；只依內層選出的模型產生外層預測。',width=13.5)
    paragraph(doc,'例圖沿用預先固定索引，沒有依本輪 F1 或改善幅度挑選。機率圖來自各影像所在折的主要內層選擇；'
        '原始／橢圓後處理同樣由內層決定。原圖、真實弱標註、機率與最終遮罩並列，便於檢查正常誤報與邊界差異。')
    paragraph(doc,'四組對照固定初始化及訓練預算，能幫助判斷這套合成／目標設定的影響；'
        '仍不能把沒有改善解釋為細裂痕合成或弱標註方法普遍無效。代理橢圓不是真實標註生成器，合成外觀也仍使用 DTD 紋理。')
    def difference(after,before):
        return '／'.join(f"{lookup[after,s]['held_out']['f1']-lookup[before,s]['held_out']['f1']:+.4f}" for s in seeds)
    paragraph(doc,f"代理橢圓相對精確目標：Perlin 組 {difference('perlin_ellipse','perlin_exact')}，"
        f"細裂痕組 {difference('crack_ellipse','crack_exact')}；細裂痕相對 Perlin："
        f"精確目標 {difference('crack_exact','perlin_exact')}，代理目標 {difference('crack_ellipse','perlin_ellipse')}。"
        '這些是兩種分折的描述性對照差值，顯示因素效果相互依賴，不能當成已證實的唯一原因。')
