"""Append validation-only bottleneck evidence and rejected optimizations."""
import json
import statistics


def append_round5(doc,results,table,paragraph,picture):
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    data=read(results/'bottleneck_v5/attribution.json')
    check=read(results/'bottleneck_v5/verification.json')
    learning=read(results/'bottleneck_v5/learning_curve.json')
    assert not check['adopt_candidate']
    doc.add_heading('十五　第五輪誤差來源與資料量實驗',level=1)
    paragraph(doc,'第五輪沒有得到可靠的新提升，因此保留第四輪模型與 Test pixel F1 0.8855。本輪只讀官方 Train 的 350 張驗證影像，'
              '檢查橢圓預測的誤差來源，再測試新特徵、目標中心化、區域加權與模型平均；沒有進行第五次 Test 評估。')
    paragraph(doc,'重建第四輪五折預測後，150 張缺陷都保留了正確候選區域，200 張正常圖沒有誤報像素。'
              '這只適用於本次 Train 分折；官方 Test 仍有 1 張誤報與 1 張漏檢。剩餘驗證誤差主要是預測橢圓與弱遮罩的範圍不一致。'
              f"像素 FP 加 FN 共 {data['total_error_pixels']:,}，前 10 張占 {data['top10_error_fraction']:.1%}，前 20 張占 {data['top20_error_fraction']:.1%}。")
    rows=[]
    for label,key in [('實際第四輪保留折','baseline'),('僅置換正確短軸 寬度','oracle_short_axis'),
                      ('置換正確長短軸','oracle_axes'),('僅置換正確中心','oracle_center'),
                      ('僅置換正確角度','oracle_orientation'),('置換全部正確幾何','oracle_all_geometry')]:
        rows.append([label,f"{data['cases'][key]['f1']:.4f}"])
    table(doc,['誤差歸因條件','Pixel F1'],rows,[12.0,4.5])
    paragraph(doc,'表中除第一列外，均直接代入保留折答案，只能用於診斷，不能當成模型成績或可保證達成的上限。'
              '短軸置換的改善最大，支持寬度推估是目前主要瓶頸；但只修正尺寸仍約 0.958，若要超過 0.96，角度等誤差也必須處理。'
              '全部幾何置換接近 1，亦顯示不能把 0.90 稱為這個資料集的固有上限。')
    picture(doc,'bottleneck_v5.png','圖 10　左為用答案置換的誤差歸因，右為固定模型的資料量實驗。陰影為三次子抽樣範圍；120 張已使用全部擬合折缺陷，三次結果相同。',width=15.8)
    means={n:statistics.mean(r['held_out']['f1'] for r in learning['rows'] if r['defects_per_fitting_fold']==n) for n in (30,60,90,120)}
    paragraph(doc,'資料量實驗保持相同外層保留折、160 張正常擬合圖與原規則化設定，只改變每折參與幾何學習的缺陷數。'
              f"30、60、90、120 張的保留 F1 平均依序為 {means[30]:.4f}、{means[60]:.4f}、{means[90]:.4f}、{means[120]:.4f}。"
              '結果支持資料量限制，但不能據此保證增加資料就會達到 0.96；本輪仍重複使用先前開發過的資料。')

    heading=doc.add_heading('十六　第五輪候選比較與過擬合判斷',level=1)
    heading.paragraph_format.page_break_before=True
    trial=read(results/'signedcurve_v5/exploration.json')['rows']
    extensive=next(r for r in trial if r['config']['features']=='profile' and r['config']['alpha']==.001)
    paragraph(doc,'新增特徵量測明、暗殘差兩側的曲線。原特徵、4 個曲率、8 個精簡與 20 個完整輪廓特徵，各測 3 種規則化強度。'
              '另測目標中心化、線性趨勢、尺寸裁切、長度加權與九模型平均，共 28 列探索設定，部分基準重複。')
    paragraph(doc,f"增加到 28 維輸入的完整輪廓版本，alpha=0.001 時擬合 F1 為 {extensive['fitting']['f1']:.4f}，"
              f"保留折卻降到 {extensive['out_of_fold']['f1']:.4f}，呈現過擬合。探索中最佳精簡曲率版本約 0.9022；此值已參與選方法，另以內外層分折評估整個選擇程序。")
    rows=[]
    for r in check['comparisons']:
        interval=r['paired_bootstrap_95']
        rows.append([r['seed'],f"{r['round4_f1']:.4f}",f"{r['candidate_f1']:.4f}",f"{interval[0]:+.4f} ～ {interval[1]:+.4f}"])
    table(doc,['外層分折種子','第四輪','新候選程序','差值抽樣 95% 區間'],rows,[4.0,3.0,3.5,6.0])
    paragraph(doc,'五個外層 fold 的每個擬合部分內，再以三折選特徵與 alpha；兩版本使用完全相同的外層切分。'
              '兩組配對影像 bootstrap 區間均含 0，且換分折後改善方向不一致，因此不更換交付模型。抽樣 2,000 次未包含外折間相依性或反覆選模的不確定性，不能解讀為完整推論檢定。')
    picture(doc,'bottleneck_examples_v5.png','圖 11　像素誤差最大的六張 Train 驗證圖。綠線為弱遮罩，紅線為保留折預測；刻意展示難例，不代表平均表現。',width=13.8)
    paragraph(doc,'350 張驗證圖的遮罩讀取結果與快取完全一致，原始缺陷遮罩皆為二值，排除本輪讀圖造成差異。'
              f"{data['gt_short_below_2']} 張弱遮罩半短軸小於 2 像素，但放寬裁切只使保留 F1 從 0.8993 到 0.9002。"
              '弱遮罩邊界不同於可見裂痕；沒有重複標註或完整生成參數，不能斷言剩餘誤差都是標註錯誤。')
