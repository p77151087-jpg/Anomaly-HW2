"""Append the measured dropout ablation without changing the formal result."""
import json


def append_round11(doc, results, table, paragraph, picture):
    verified = json.loads((results / 'optimization_v11/verification.json').read_text(encoding='utf-8'))
    assert verified['passed'] and not verified['adopt_candidate']
    rows = verified['experiments']
    lookup = {(r['probability'], r['seed']): r for r in rows}
    heading = doc.add_heading('二十七　第十一輪 Dropout 對照', level=1)
    heading.paragraph_format.page_break_before = True
    paragraph(doc, '本輪測試增加 Dropout 是否能改善形狀修正 CNN 的泛化。'
              '兩組五折結果均未支持增加比例帶來穩定收益，因此保留第四輪正式 Test pixel F1 0.885501。'
              '這次只調整 CNN 小型全連接層的 Dropout，未改動 Autoencoder 或卷積編碼器中的 Dropout。')
    paragraph(doc, '沿用第九輪 20 個擬合折專屬的合成預訓練編碼器，分別比較 0、0.15、0.30、0.50。'
              '真實資料切分、交叉擬合老師、192 像素裁切、初始化、AdamW、學習率、資料增強及寬度修正界限相同。'
              '各外層擬合折內再留出 25% 選擇 epoch，包含不使用 CNN 修正的 epoch 0，之後重訓並評估外層保留影像。')
    paragraph(doc, 'Dropout 使用獨立亂數流，避免關閉 Dropout 後的亂數消耗差異改變批次順序或影像增強。'
              '對照重新訓練 0.15，不能只把它與歷史結果混用；權重核對也確認各比例的初始參數一致。'
              '所有驗證均先切換 eval 模式，評估時不隨機丟棄神經元。')
    values = []
    for p in (0., .15, .30, .50):
        a, b = lookup[p, 20261006], lookup[p, 20261016]
        values.append([f'{p:.2f}', f"{a['held_out']['f1']:.6f}", f"{b['held_out']['f1']:.6f}"])
    table(doc, ['Dropout 比例', 'seed 20261006 pixel F1', 'seed 20261016 pixel F1'], values, [4.3, 6.1, 6.1])
    paragraph(doc, '表中合併每組 350 張外層保留影像的像素混淆計數，再計算 F1。'
              '最高點不能代表可靠提升；需同時比較兩組切分與差值的不確定性。')
    picture(doc, 'round11_dropout.png', '圖 14　Dropout 比例與真實保留 F1。這些是驗證結果，並非新的 Test 成績。逐折擬合差距另列於下一節。', width=15.2)

    heading = doc.add_heading('二十八　Dropout 效果與過擬合檢查', level=1)
    heading.paragraph_format.page_break_before = True
    values = []
    for row in rows:
        if row['probability'] == .15: continue
        lo, hi = row['paired_dropout_difference_95']
        values.append([f"{row['probability']:.2f}", row['seed'],
                       f"{row['difference_from_dropout_015']:+.6f}", f'{lo:+.4f} ～ {hi:+.4f}'])
    table(doc, ['Dropout', '分折種子', '減 0.15 的 F1 差值', '配對差值 95% 區間'], values, [2.3, 3.3, 4.7, 6.2])
    values = []
    for p in (0., .15, .30, .50):
        values.append([f'{p:.2f}',
                       f"{lookup[p, 20261006]['maximum_fold_fit_minus_held']:.6f}",
                       f"{lookup[p, 20261016]['maximum_fold_fit_minus_held']:.6f}"])
    table(doc, ['Dropout 比例', 'seed 20261006 最大擬合差距', 'seed 20261016 最大擬合差距'], values, [3.7, 6.4, 6.4])
    paragraph(doc, '訓練前保存的最低採用條件包括：兩組切分都須比固定 kernel 基準提高超過 0.003，'
              '配對差值區間下界大於零，每折擬合減保留 F1 小於 0.10。'
              '核對時另比較重新訓練的 0.15 與歷史第九輪對照。本輪未達條件，因此不採用新設定。')
    paragraph(doc, '增加到 0.30、0.50，在兩組切分均低於重新訓練的 0.15。'
              '關閉 Dropout 的第一組差異極小，第二組較高，但未形成兩組一致且可靠的改善。'
              '擬合差距也沒有隨增加 Dropout 一致縮小；本設定下不能把成績受限單獨歸因於缺少正則化。')
    paragraph(doc, f"已還原 {verified['held_predictions_restored']:,} 張保留預測及 "
              f"{verified['fitting_predictions_restored']:,} 張擬合預測，核對 40 個修正權重與 20 個既有編碼器。"
              f"比較 {verified['matched_sampling_signatures_verified']} 個相同 epoch 的抽樣簽章，批次與增強亂數一致。"
              '移除預測輸入的標註與答案配對後，混淆計數不變；老師與標準化只使用各擬合折。')
    paragraph(doc, '同批真實驗證資料已反覆開發，仍有選模偏差；逐圖配對抽樣沒有包含分折相依與適應性選擇的不確定性。'
              '較小擬合差距不能證明完全沒有過擬合。本輪只測試這個 CNN 修正層，'
              '不能推論 Dropout 對所有架構無效。官方 Test 未再次讀取或評估，次數仍為四次，像素 F1 目標尚未超過 0.96。')
