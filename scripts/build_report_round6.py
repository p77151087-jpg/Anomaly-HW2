"""Append measured supervised geometry experiments, including failed candidates."""
import json


def append_round6(doc,results,table,paragraph,picture):
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    result=read(results/'optimization_v6/verification.json')
    assert result['passed'] and not result['adopt_candidate']
    heading=doc.add_heading('十七　第六輪區域網路與 Dice 優化',level=1)
    heading.paragraph_format.page_break_before=True
    paragraph(doc,'本輪實際訓練小型區域網路、微調原本的尺寸模型，並加入局部影像特徵。新方法沒有穩定改善，'
              '因此仍保留第四輪交付模型，Test pixel F1 為 0.8855，尚未達到 0.96。本輪沒有再次載入官方 Test。')
    paragraph(doc,'區域網路接收依候選方向對齊的 96×96 影像，四個通道為高通原圖、E7 殘差、兩個去雜訊 AE 的平均殘差與一致性分數。'
              '三層卷積的通道數為 8、16、24，與原有八個幾何特徵合併，再輸出橢圓長短軸、中心位移及角度。'
              '三個 AE 權重固定；新增的小網路以真實 Train 缺陷弱遮罩進行有監督梯度訓練。')
    paragraph(doc,'主損失結合 soft Dice、尺寸 Smooth L1 與少量 BCE。另比較只用八個特徵的 MLP，以及尺寸損失為主的 CNN。'
              '每個擬合批次同步旋轉、翻轉、平移影像與遮罩，並對影像調整對比、加入小量雜訊；採 AdamW、weight decay、Dropout 與內層早停。'
              '保留折影像及其增強版本均不參與擬合。')
    names=['CNN 加 Dice','MLP 加 Dice','CNN 尺寸損失為主','有限幅度殘差 CNN','原模型 Dice 微調']
    rows=[[name,f"{r['pooled_fitting']['f1']:.4f}",f"{r['out_of_fold']['f1']:.4f}"] for name,r in zip(names,result['experiments'][:5])]
    rows.insert(0,['原固定 kernel 基準','0.9246',f"{result['dice_comparisons'][0]['fixed_baseline_f1']:.4f}"])
    table(doc,['方法','擬合 Pixel F1','保留折 Pixel F1'],rows,[9.0,3.75,3.75])
    paragraph(doc,'所有列使用 seed 20261006 的相同五個外層 fold，每折有 120 張缺陷供擬合、30 張缺陷供評估。'
              '新增網路的訓練輪數由擬合部分再留出 25% 選定，接著以全部外層擬合資料重訓。F1 由像素混淆計數加總計算。'
              '這批 Train 驗證資料已反覆參與方法開發，外折結果仍有選模偏差。')
    paragraph(doc,'小網路的擬合表現也較低，因此不能把失敗一律歸因為過擬合；本次設定下尚未學到比既有 kernel 模型更好的尺寸對應。')

    heading=doc.add_heading('十八　第六輪穩定性與採用判斷',level=1)
    heading.paragraph_format.page_break_before=True
    paragraph(doc,'為降低從頭學習的難度，另將原 kernel 尺寸預測作為起點，限制修正幅度並直接優化 Dice。'
              '內層允許選擇零次更新，以便在微調有害時回到原模型。相同設計用兩種外層分折種子重驗，結果如下。')
    rows=[]
    for r in result['dice_comparisons']:
        lo,hi=r['paired_vs_fixed_95']
        rows.append([r['seed'],f"{r['fixed_baseline_f1']:.4f}",f"{r['candidate_f1']:.4f}",f'{lo:+.4f} ～ {hi:+.4f}'])
    table(doc,['分折種子','固定基準','Dice 微調','差值抽樣 95% 區間'],rows,[3.6,3.0,3.3,6.6])
    paragraph(doc,'兩個種子都略低於各自的固定基準，兩次差值區間也都涵蓋零。第二次絕對分數較高主要反映分折不同，不能歸功於 Dice 微調。'
              '區間以相同影像成對抽樣 2,000 次計算，未包含外折相依性與反覆選方法的不確定性。'
              '不能只選較高的 0.9049 就宣稱穩定提升，亦未以此版本再試官方 Test。')
    residual=result['experiments'][3]
    paragraph(doc,'另一個 CNN 僅學習有限幅度的修正，並使用擬合資料內再分三折的原模型預測作為輸入，避免把過度樂觀的擬合預測當成老師。'
              f"五個外折選到的更新輪數為 {residual['selected_epochs']}；四折選擇零更新，整體 F1 為 {residual['out_of_fold']['f1']:.4f}，幾乎等同原模型。")
    trial=read(results/'patchkernel_v6/exploration.json')['rows']
    best=max(trial,key=lambda r:r['held_out']['f1'])
    worstfit=max(trial,key=lambda r:r['fitting']['f1'])
    paragraph(doc,'最後測試將明暗殘差局部影像用 PCA 壓成八維，再與幾何特徵送入 kernel ridge；PCA 只在各擬合折學習，'
              '鏡像副本也只來自該折。七組探索設定最高保留 F1 為 '
              f"{best['held_out']['f1']:.4f}，擬合 F1 則為 {best['fitting']['f1']:.4f}；另一組擬合達 {worstfit['fitting']['f1']:.4f}，"
              f"保留只有 {worstfit['held_out']['f1']:.4f}。提升很小且擬合差距擴大，因此停止此分支；探索最佳值不能當作獨立驗證成績。")
    paragraph(doc,'本輪支持的結論是：單純換成小網路或把損失改成 Dice，尚不足以改善現有模型。幾何校正每折只有 120 張真實缺陷，'
              '資料增強未增加新的弱標註規律；局部網路也可能受到裁切解析度與最佳化難度限制。這些是待驗證解釋，不能據此宣稱 0.90 是資料集上限。')
    paragraph(doc,'程式核對各外折互斥、內層只使用擬合影像、老師模型再分折，以及 700 張還原後的逐圖預測。'
              '同步增強的橢圓幾何與遮罩、Dice 梯度亦通過檢查。完整權重、選定 epoch、逐圖混淆計數與未採用的結果均保存在提交包。'
              '後續若要主張泛化提升，需新增未參與方法開發的驗證資料；不以重複調官方 Test 取代此步驟。')
