"""Append the fixed-AE CW-SSIM score experiment and generalization limits."""
import json

def append_round23(doc,results,table,paragraph,picture):
    v=json.loads((results/'optimization_v23/verification.json').read_text(encoding='utf-8'));assert v['passed']
    p=json.loads((results/'optimization_v23/input_protocol.json').read_text(encoding='utf-8'))
    cache=json.loads((results/'optimization_v23/score_cache.json').read_text(encoding='utf-8'))
    diagnosis=json.loads((results/'optimization_v23/diagnosis.json').read_text(encoding='utf-8'))
    seeds=(20261006,20261016);lookup={(r['arm'],r['fold_seed']):r for r in v['experiments'] if r['inner_seed']==2320}
    h=doc.add_heading('五十五　第二十三輪固定 AE 與 CW SSIM 分數',level=1);h.paragraph_format.page_break_before=True
    scores='／'.join(f"{lookup['primary',s]['held_out']['f1']:.6f}" for s in seeds)
    paragraph(doc,f'加入 CW-SSIM 的內層選模結果為 pixel F1 {scores}。'+
        ('通過預先固定的內部驗證條件；這仍不是新的正式 Test 成績。' if v['adopt_candidate'] else '未通過預先固定的採用條件，保留原 AE 與幾何模型。'))
    table(doc,['CW 融合比例','第一組保留 F1','第二組保留 F1'],[
        *[[name,*[f"{lookup[str(j),s]['held_out']['f1']:.6f}" for s in seeds]] for j,name in enumerate(['0% 原 AE','10%','25%','50%','100%'])],
        ['內層選擇',*[f"{lookup['primary',s]['held_out']['f1']:.6f}" for s in seeds]]],[7.3,4.6,4.6])
    paragraph(doc,'固定 compact AE 與兩個去雜訊 AE，只改變異常分數。對原圖與每個重建圖分別建立複數可轉向金字塔，'
        '計算局部 CW-SSIM，再平均三個模型的異常图。以原像素殘差分數作對照，原有門檻 0.06、邊界 8 像素與候選篩選規則固定。'.replace('异','異').replace('图','圖'))
    paragraph(doc,'金字塔採三個方向分解層、六個方向，加高低頻殘差共 20 個頻帶；局部視窗 7×7，sum 公式穩定常數 0.001。'
        '先反射填補 32 像素，再裁回 512×512；各尺度分數以雙線性內插對齊。這是固定 AE 的分數實驗，沒有重現論文以 CW-SSIM 訓練 AE 的完整方法。[14]')
    paragraph(doc,f"尺度校正只取原本 800 張 AE 訓練正常圖中的前 128 張，依內部像素第 99.9 百分位比例將 CW 分數乘以 {cache['normalizer']:.6f}。"
        '校正不讀驗證影像或缺陷答案；五個融合比例事先固定，包含完全保留原分數。')
    picture(doc,'round23_comparison.png','圖 31　固定比例與內層選模的兩組保留 pixel F1。',width=15)
    h=doc.add_heading('五十六　第二十三輪過擬合與誤差檢查',level=1);h.paragraph_format.page_break_before=True
    table(doc,['分折','相對原模型差值','配對 95% 區間','最大配適差距','正常誤報'],[
        [str(s),f"{lookup['primary',s]['difference']:+.6f}",' 至 '.join(f'{x:+.5f}' for x in lookup['primary',s]['paired_95']),
         f"{lookup['primary',s]['maximum_fit_minus_held']:.5f}",f"{lookup['primary',s]['normal_false_images']}/200"] for s in seeds],[3,3.4,5.3,2.7,2.1])
    paragraph(doc,'每組外層五折，每折 280 張再分成內層訓練 210 張與選模 70 張。幾何模型只用內層訓練弱標註配適；選好融合比例後，'
        '以外層 280 張重新配適，保留 70 張只評分。主要採用判斷只看內層選出的流程，固定比例結果另列作診斷。')
    paragraph(doc,'若訓練折的合格候選只有單一類別，誤報篩選器改用該訓練類別的固定機率；有兩類時仍用原邏輯迴歸。'
        '這項修正完成於外層 F1 評估前，原始失敗程式與日誌保存於 qa/round23_pre_metric_repair，分數公式與融合範圍未改變。')
    paragraph(doc,'採用条件事先固定：兩組 F1 差值均 >0.003、配對 95% 下界 >0、每折配適減保留 F1 <0.10，且正常圖誤報不增加。'.replace('条件','條件'))
    paragraph(doc,'兩組各折選出的 CW 比例依序為 '+
        '；'.join(str(s)+'：'+', '.join(f'{w:.0%}' for w in lookup['primary',s]['selected_weights']) for s in seeds)+'。')
    baseline=diagnosis['rows'][0];standalone=diagnosis['rows'][-1]
    paragraph(doc,f"事後候選診斷中，原分數／純 CW 分數在 150 張缺陷圖中，候選中心距弱標註中心 ≤10 像素的張數為 "
        f"{baseline['matched_defective_images_within10']}／{standalone['matched_defective_images_within10']}；正常圖產生原始候選的張數為 "
        f"{baseline['normal_images_with_raw_components']}／{standalone['normal_images_with_raw_components']}。這些是後處理前的診斷，不用來選模，也不能當成正式 F1。")
    paragraph(doc,f"已獨立繪製並核對 {v['held_image_predictions_verified']:,} 次保留預測，重新配適並核對 "
        f"{v['inner_candidate_image_predictions_verified']:,} 次內層候選預測。分數圖抽查逐位元一致，正常尺度校正重新計算，固定 AE 雜湊、原分數逐圖基準与移除標註的輸出均通過。".replace('与','與'))
    paragraph(doc,'AE 沒有重新訓練，因此本輪不增加神經模型配適風險，但分數與幾何選擇仍可能過擬合。同一 350 張驗證池已多輪使用，'
        '兩組分折重疊，配對區間未納入整段開發調整與折間依賴；不能證明完全沒有 overfitting。尺寸與過濾仍使用 Train 弱標註，整體不是完全無監督。')
    paragraph(doc,'官方 Test 沒有重新讀取，既有 Test pixel F1 仍為 0.885501。此次結果僅適用於這組固定 AE、CW 分數設定與融合範圍，不能否定其他 CW-SSIM 訓練方式。')
