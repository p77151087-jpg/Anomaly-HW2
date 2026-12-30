"""Append U-Net inference/training optimization and generalization evidence."""
import json

LABELS={'ae_geometry':'原 AE 與幾何校正','old_unet':'第十四輪原圖與殘差 U-Net',
        'recalibrated_full':'固定 U-Net 重選門檻','matched_tiles':'固定 U-Net 重疊裁切推論',
        'full_precision_s42':'全圖訓練 seed 42','full_precision_s123':'全圖訓練 seed 123'}


def append_round15(doc,results,table,paragraph,picture):
    v=json.loads((results/'optimization_v15/verification.json').read_text(encoding='utf-8'))
    assert v['passed'] and not v['adopt_candidate']
    lookup={(r['variant'],r['fold_seed']):r for r in v['experiments']}
    names=[name for name in LABELS if (name,20261006) in lookup]
    h=doc.add_heading('三十五　第十五輪 U Net 推論與全圖訓練',level=1);h.paragraph_format.page_break_before=True
    paragraph(doc,'本輪針對上一輪誤判像素偏多，以及 256 裁切訓練至 512 全圖推論的尺度差異，預先固定三種調整。'
              '各候選都與相同分折的舊 U-Net、第四輪 AE 與幾何校正對照；正式模型仍保留第四輪 Test pixel F1 0.885501。'
              '本輪沒有新增 Test 評估。')
    paragraph(doc,'前兩種使用既有內／外層 U-Net 權重：一種保留全圖推論，只將內部門檻搜尋擴為 0.20、0.35、0.50、0.65、'
              '0.80、0.90、0.95；另一種以 256 裁切、stride 128 覆蓋九個位置，將機率用 Hann 權重重疊平均，之後才轉成遮罩。'
              'Hann 一維權重下限 0.05，所有像素都有有效權重。兩種都只以內部驗證選門檻，沿用舊版已選的 epoch。')
    paragraph(doc,'第三種重訓相同 122,537 參數的四通道 U-Net：完整 512 原圖與三個固定 AE 殘差、batch 4、正常與缺陷各半，'
              'AdamW 0.0003、weight decay 0.001、正像素權重 5、BCE 與 Dice 各半。Dice 只對有標註的缺陷圖計算，'
              '正常圖仍由 BCE 約束；同步水平／垂直翻轉。最多 80 epoch、每 epoch 16 批、每 10 epoch 評估，20 epoch 未改善停止。'
              '這組同時調整尺度、損失、學習率與預算，不是逐項因果消融。')
    values=[[LABELS[name],*[f"{lookup[name,s]['held_out']['f1']:.6f}" for s in (20261006,20261016)]] for name in names]
    table(doc,['方法','分折 20261006 pixel F1','分折 20261016 pixel F1'],values,[6.5,5.0,5.0])
    paragraph(doc,'分折仍以原圖為單位。每個外層擬合折切出 25% 內部驗證，選 epoch 與門檻後，從相同初始化重訓完整擬合折；'
              '外層保留資料只用來評分。正規化只用擬合折正常圖與 800 張輔助正常圖。固定 border 8、closing 3、最小面積 12。')
    picture(doc,'round15_unet_report.png','圖 19　U-Net 調整與兩種對照的擬合及保留像素 F1。',width=14.0)

    h=doc.add_heading('三十六　U Net 改善幅度與泛化差距',level=1);h.paragraph_format.page_break_before=True
    values=[]
    for name in names:
        a,b=lookup[name,20261006],lookup[name,20261016]
        values.append([LABELS[name],f"{a['maximum_fold_fit_minus_held']:.5f}",f"{b['maximum_fold_fit_minus_held']:.5f}",
                       f"{a['image_metrics_separate']['fp']} / {b['image_metrics_separate']['fp']}"])
    table(doc,['方法','第一組最大逐折差距','第二組最大逐折差距','200 正常圖誤報張數'],values,[6.2,3.4,3.4,3.5])
    paragraph(doc,'逐折差距為擬合 F1 減保留 F1。正式替換要求兩組都比原 AE 幾何方法提高 >0.003、配對差值 95% 下界 >0、'
              '最大逐折差距 <0.10，重訓候選還須通過第二個初始化種子的重複驗證。舊 U-Net 有改善不等於已優於正式模型。')
    for name in names:
        if name in ('ae_geometry','old_unet'):continue
        a,b=lookup[name,20261006],lookup[name,20261016]
        paragraph(doc,f"{LABELS[name]}：相對舊 U-Net 的 F1 差值 {a['difference_from_old_unet']:+.6f}、{b['difference_from_old_unet']:+.6f}；"
                  f"配對 95% 差值區間 [{a['paired_old_unet_difference_95'][0]:+.5f}, {a['paired_old_unet_difference_95'][1]:+.5f}]、"
                  f"[{b['paired_old_unet_difference_95'][0]:+.5f}, {b['paired_old_unet_difference_95'][1]:+.5f}]。")
    a,b=lookup['full_precision_s42',20261006],lookup['full_precision_s42',20261016]
    paragraph(doc,f"全圖 seed 42 的保留 Precision 為 {a['held_out']['precision']:.5f}、{b['held_out']['precision']:.5f}；"
              f"Recall 為 {a['held_out']['recall']:.5f}、{b['held_out']['recall']:.5f}。"
              'F1、Precision 與 Recall 共同反映遮罩範圍的變化；不能只以正常圖誤報率或訓練 loss 判斷像素分割品質。')
    gate=v['robustness_gate']
    paragraph(doc,'第二初始化驗證的計算條件也在評分前固定：seed 42 兩組都比舊 U-Net 提高 >0.02，且最大逐折差距 <0.10，'
              f"才以 seed 123 重跑兩組分折。本輪是否執行為 {gate['repeat_training_seed123']}。"
              '此條件只控制計算量，不放寬正式採用標準；未執行第二初始化時，不能宣稱初始化穩定性已驗證。')
    d=v['context_diagnostic_fitting_images']
    paragraph(doc,f"固定同一權重，在六張擬合圖上比較全圖與重疊裁切，機率平均絕對差為 {d['mean_absolute_probability_difference']:.6f}。"
              'GroupNorm 以群組內統計正規化。[10] 改變裁切大小同時改變填補邊界、可見上下文與群組統計，'
              '這個診斷沒有使用標註選參數，仍不能單獨證明 GroupNorm 是下降原因。')

    h=doc.add_heading('三十七　U Net 學習曲線與核對限制',level=1);h.paragraph_format.page_break_before=True
    picture(doc,'round15_learning.png','圖 20　全圖 seed 42、分折 20261006 第一折的內部學習曲線，虛線為選定 epoch。',width=15.0)
    paragraph(doc,'這張曲線僅展示一折；採用判斷仍使用完整兩組外層保留分數。新舊損失定義不同，不能把 loss 數值下降當成性能改善。'
              '內部曲線用於 early stopping，不能當作外層泛化成績；每個候選已鎖定門檻再評分保留圖。')
    paragraph(doc,f"已還原 {v['held_predictions_restored']:,} 張保留、{v['fitting_predictions_restored']:,} 張擬合與 "
              f"{v['inner_predictions_restored']:,} 張內部預測，FP32 逐圖混淆計數完全一致。"
              f"核對 {v['new_checkpoint_count']} 個新增內／外層權重與 40 個原有權重雜湊，AE 權重保持固定；"
              '另核對 20 組完整內部門檻表、原圖分折、擬合限定的正規化、epoch 與門檻來源。'
              'seed 42 新網路的初始參數與舊四通道 U-Net 完全匹配。')
    paragraph(doc,'固定權重的裁切推論沿用原先以全圖推論選出的 epoch，因此不是完整的裁切訓練流程。'
              '全圖訓練同時改變多個設定，無法將收益單獨歸因於降低正像素權重、學習率或改用全圖。'
              '各輪的驗證池、AE 設計與候選開發已反覆使用；逐圖 bootstrap 未涵蓋重疊訓練折相依與適應性選模。'
              '預先固定條件能限制本輪調參，但不能消除歷史選模偏差。')
    paragraph(doc,'部分分折的擬合與保留差距仍可能超過限制。結果僅涵蓋本輪架構、資料與候選設定，'
              '不能保證沒有過擬合，也不能推論所有 U-Net 都無效。官方 Test 評估仍為四次，正式像素 F1 尚未超過 0.96。')
