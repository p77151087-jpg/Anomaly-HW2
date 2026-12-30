"""Append two report pages from measured round-2 experiment evidence."""
import json


def append_round2(doc, results, table, paragraph, picture):
    read = lambda path: json.loads(path.read_text(encoding="utf-8"))
    final = read(results / "optimization_v2" / "test.json")
    summary = read(results / "optimization_v2" / "summary.json")
    setting = final["selection_frozen_before_test"]["selected"]
    score = final["pixel_metrics"]
    old = read(results / "compact_fullres" / "test.json")
    previous = old["pixel_metrics"]
    doc.add_heading("七　第二輪異常區域判定優化", level=1)
    paragraph(doc, "本輪固定 E7 第 19 個 epoch 的權重，沒有重新訓練網路。先比較六種殘差分數與平滑尺度，"
              "再比較連通區域篩選及橢圓擬合。目標是減少正常紋理與邊緣誤報，並讓預測區域符合資料集的橢圓弱標註。"
              "這是偵測後處理的改善，不能解讀為 Autoencoder 重建能力提升。")
    paragraph(doc, "將原有 350 張驗證圖以 seed 20261005 分成兩組，每組各有 100 張正常圖、75 張缺陷圖。"
              "以第一組的像素 F1 排名選參數，第二組用於檢查穩定性，沒有參與程式的排名。"
              "兩組都曾參與第一輪驗證，因此第二組也不是全新獨立的保留資料。")
    table(doc, ["方法", "調參組 F1", "檢查組 F1", "完整驗證 F1"],
          [[row["label"], f"{row['tuning']['f1']:.4f}", f"{row['confirmation']['f1']:.4f}",
            f"{row['combined']['f1']:.4f}"] for row in summary["comparisons"]], [6.9, 3.2, 3.2, 3.2])
    doc.add_heading("分數與區域函數的比較", level=2)
    paragraph(doc, "分數包含絕對殘差、正殘差、負殘差、帶正負號殘差的平均（負值截為 0）、平均後取絕對值，以及 RMS。"
              "RMS 先平方、局部平均、再開根號，會增加大殘差的相對影響。比較 9、17、25、33、49 的平滑視窗，"
              "以及是否抑制外圈 8 像素；共有 60 組設定，每組使用 1/16384 的門檻網格。")
    paragraph(doc, "區域方法先對小視窗分數設門檻，以 3×3 closing 接合短缺口，並以 8 鄰接連通元件去除小區域。"
              "使用元件座標的主成分方向及投影範圍建立橢圓，再擴張長短半軸。初步比較 96 組設定，"
              "針對調參組最佳分數形式再細調 72 組。推論函數只接收殘差與全域參數，不讀取測試遮罩。")
    paragraph(doc, f"最後設定：RMS 視窗 {setting['window']}、門檻 {setting['threshold']:.4f}，"
              f"外圈抑制 {setting['border']} 像素；元件至少 {setting['min_area']} 像素；"
              f"短半軸增加 {setting['padding_minor']}、長半軸增加 {setting['padding_major']} 像素。"
              f"延長比例 sqrt((最大特徵值+1)/(最小特徵值+1)) 至少為 {setting['min_elongation']}。"
              "設定與程式、權重 SHA-256 在測試前保存於 frozen_selection.json。")
    paragraph(doc, "程式檢查包括橢圓方向、平移一致性、孤立雜訊排除、空預測、RMS 數值，以及搜尋與直接推論的混淆矩陣一致性。"
              "測試時也重算第一輪預測，確認舊版指標能重現。")

    doc.add_page_break()
    doc.add_heading("八　優化後測試結果", level=1)
    table(doc, ["指標", "第一輪 E7", "第二輪 E7 加區域處理"], [
        ["Test pixel F1", f"{previous['f1']:.4f}", f"{score['f1']:.4f}"],
        ["Precision", f"{previous['precision']:.4f}", f"{score['precision']:.4f}"],
        ["Recall", f"{previous['recall']:.4f}", f"{score['recall']:.4f}"],
        ["IoU", f"{previous['iou']:.4f}", f"{score['iou']:.4f}"],
        ["Test MSE", f"{old['reconstruction']['mse']:.6f}", f"{final['reconstruction']['mse']:.6f}"],
        ["Test MAE", f"{old['reconstruction']['mae']:.6f}", f"{final['reconstruction']['mae']:.6f}"]], [5.1, 5.7, 5.7])
    paragraph(doc, f"第二輪 TP={score['tp']:,}、FP={score['fp']:,}、FN={score['fn']:,}、TN={score['tn']:,}。"
              f"F1 提升 {score['f1'] - previous['f1']:.4f}。權重相同，重建 MSE／MAE 維持相同數值（顯示至六位小數）。"
              "所有指標涵蓋完整 1,150 張 Test 圖，沒有只挑選有缺陷的圖片。")
    picture(doc, "optimization_test_examples.png", "圖 4　沿用第一輪的固定三張測試圖，並列舊、新預測。橢圓由預測元件估計，標註只用於評估。", width=16.6)
    lo, hi = final["pixel_f1_bootstrap_95_interval"]
    paragraph(doc, f"以影像為單位重抽樣 1,000 次，固定模型的 F1 95% bootstrap 區間為 [{lo:.4f}, {hi:.4f}]。"
              "此區間只反映測試影像抽樣差異，沒有涵蓋不同訓練 seed、選模與調參的不確定性。")
