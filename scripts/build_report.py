"""Build the homework report from measured experiment files only."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "submission"
ORDER = ["sample_baseline", "compact_mse", "compact_lower_lr", "compact_wider", "compact_l1",
         "compact_relu", "compact_shallower", "compact_fullres", "sample_fullres", "sample_fullres_sigmoid"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def style_font(style, size):
    style.font.name = "Calibri"
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor(0, 0, 0)
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    fonts.set(qn("w:eastAsia"), "Microsoft JhengHei")
    for border in style.element.xpath(".//w:pBdr"):
        border.getparent().remove(border)


def table(doc, headers, rows, widths):
    result = doc.add_table(rows=1, cols=len(headers))
    result.alignment = WD_TABLE_ALIGNMENT.CENTER
    result.autofit = False
    for index, label in enumerate(headers):
        result.rows[0].cells[index].text = str(label)
    for row in rows:
        cells = result.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = str(value)
    for index, width in enumerate(widths):
        result.columns[index].width = Cm(width)
    for row_index, row in enumerate(result.rows):
        for index, cell in enumerate(row.cells):
            cell.width = Cm(widths[index])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            properties = cell._tc.get_or_add_tcPr()
            shading = OxmlElement("w:shd")
            shading.set(qn("w:fill"), "DCE6F1" if row_index == 0 else ("F4F6F8" if row_index % 2 == 0 else "FFFFFF"))
            properties.append(shading)
            margins = OxmlElement("w:tcMar")
            for side in ("top", "left", "bottom", "right"):
                element = OxmlElement("w:" + side)
                element.set(qn("w:w"), "90")
                element.set(qn("w:type"), "dxa")
                margins.append(element)
            properties.append(margins)
            borders = OxmlElement("w:tcBorders")
            for side in ("top", "left", "bottom", "right"):
                element = OxmlElement("w:" + side)
                element.set(qn("w:val"), "single")
                element.set(qn("w:sz"), "4")
                element.set(qn("w:color"), "D9D9D9")
                borders.append(element)
            properties.append(borders)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(2)
                paragraph.paragraph_format.space_before = Pt(2)
                paragraph.paragraph_format.line_spacing = 1.05
                if index > 0:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    run.font.size = Pt(9.5)
                    run.bold = row_index == 0
    header = OxmlElement("w:tblHeader")
    result.rows[0]._tr.get_or_add_trPr().append(header)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return result


def paragraph(doc, text):
    return doc.add_paragraph(text)


def picture(doc, name, caption, width=16.6):
    path = RESULTS / "figures" / name
    if not path.exists():
        raise FileNotFoundError(path)
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width))
    p = doc.add_paragraph(caption)
    p.paragraph_format.space_after = Pt(7)
    for run in p.runs:
        run.font.size = Pt(9)


def main():
    OUTPUT.mkdir(exist_ok=True)
    selection = read(RESULTS / "selection.json")
    selected_name = selection["selected"]
    experiments = {name: read(RESULTS / name / "result.json") for name in ORDER}
    final = read(RESULTS / selected_name / "test.json")
    optimized = read(RESULTS / "optimization_v2" / "test.json")
    optimized_score = optimized["pixel_metrics"]
    third = read(RESULTS / "optimization_v3" / "test.json")
    third_score = third["pixel_metrics"]
    fourth = read(RESULTS / 'optimization_v4/test.json')
    fourth_score = fourth['pixel_metrics']
    baseline = read(RESULTS / "sample_baseline" / "test.json")
    settings = experiments[selected_name]["config"]
    score = final["pixel_metrics"]
    environment = read(RESULTS / "environment.json")
    audit = read(RESULTS / "data_audit.json")
    assert audit["metric_checks"].startswith("passed")
    ids = {name: f"E{index}" for index, name in enumerate(ORDER)}
    doc = Document()
    section = doc.sections[0]
    section.page_height, section.page_width = Cm(29.7), Cm(21)
    section.top_margin = section.bottom_margin = Cm(1.8)
    section.left_margin = section.right_margin = Cm(2.0)
    for name, size in [("Normal", 10.5), ("Title", 22), ("Heading 1", 15), ("Heading 2", 12)]:
        style_font(doc.styles[name], size)
    normal = doc.styles["Normal"].paragraph_format
    normal.line_spacing, normal.space_after = 1.16, Pt(6)
    for name in ("Heading 1", "Heading 2"):
        doc.styles[name].paragraph_format.keep_with_next = True
        doc.styles[name].paragraph_format.space_before = Pt(10)
        doc.styles[name].paragraph_format.space_after = Pt(6)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    doc.core_properties.title = "AD HW2 自動編碼器異常偵測實驗報告"
    doc.core_properties.author = "唐懷毅"

    doc.add_paragraph("AD HW2 自動編碼器異常偵測", "Title")
    paragraph(doc, "實驗報告　唐懷毅　P77151087　2026 年 10 月 13 日")
    paragraph(doc, f"本實驗以 DAGM Class8 的正常影像訓練 Autoencoder，再利用重建誤差定位裂痕。"
              "第一輪比較十組模型，後續改善區域判定、去雜訊模型與有監督幾何校正；第四輪加入尺寸正規化與誤報篩選。"
              f"官方 Test 的 1,150 張影像上，四輪像素 F1 依序為 {score['f1']:.4f}、{optimized_score['f1']:.4f}、{third_score['f1']:.4f}、{fourth_score['f1']:.4f}。"
              f"目前{'已' if fourth_score['f1'] > .96 else '尚未'}超過 0.96。"
              "第五至二十三輪新候選的實測結果與採用判斷另列於後文，保留正式測試紀錄與過擬合限制。")
    doc.add_heading("一　資料集與實驗劃分", level=1)
    paragraph(doc, "DAGM Class8 是人工產生的紋理瑕疵資料集，影像為 512×512 灰階 PNG。"
              "官方 Train 與 Test 各有 1,000 張正常影像及 150 張缺陷影像。缺陷遮罩是粗略包覆缺陷的橢圓弱標註，"
              "不是逐像素描繪裂痕邊界。本實驗以官方 Train 建立訓練與驗證資料，保留完整官方 Test 作最終測試。[1]")
    table(doc, ["用途", "正常", "缺陷", "資料來源"], [
        ["AE 梯度訓練", 800, 0, "官方 Train"], ["模型與門檻驗證", 200, 150, "官方 Train"],
        ["最終測試", 1000, 150, "官方 Test"]], [6.1, 2.1, 2.1, 6.2])
    paragraph(doc, "切分使用固定亂數種子 42，清單保存在 results/splits.json。AE 只用正常影像訓練；"
              "缺陷圖與弱遮罩用於選設定及分折幾何校正，第六輪也訓練小型區域網路，因此完整流程含有監督學習。"
              "每輪先固定參數，再評估 Test；後續輪次已知之前的測試結果，屬於相同測試集的再次評估，不能視為全新、未接觸過的測試。")
    doc.add_heading("範例程式的資料讀取修正", level=2)
    paragraph(doc, "範例直接將 Class8/Train 傳入 torchvision ImageFolder，但此資料夾的原圖放在根目錄，"
              "唯一子資料夾 Label 裝的是遮罩。實際檢查發現 ImageFolder 只載入 150 張遮罩。"
              "因此改用原圖清單與 Labels.txt 配對，明確排除 Label 資料夾，並檢查正常標籤及訓練／測試互斥。"
              "另將範例中以 Test 當 validation 的做法改為從 Train 留出驗證資料。")
    doc.add_heading("前處理", level=2)
    paragraph(doc, "影像轉為單通道，像素除以 255 正規化到 0～1。E0～E6 以 128×128 進行初步參數比較；"
              "細裂痕在縮小後不易辨認，因此 E7～E9 保留原始 512×512。所有像素 F1 均以原始 512×512 遮罩計算；"
              "128×128 模型的誤差圖先以雙線性插值放大，再進行相同的遮罩比較。")

    doc.add_page_break()
    doc.add_heading("二　模型架構與訓練目標", level=1)
    paragraph(doc, "Autoencoder 接收影像 x，輸出重建影像 x̂，訓練目標是降低兩者的差異。"
              "正常資料反覆出現的紋理較容易被重建，未見過的裂痕則可能保留較大的重建誤差。此假設源自作業提供的研究與程式。[2][3]")
    doc.add_heading("範例形式的 Autoencoder", level=2)
    paragraph(doc, "編碼器含 5 層 Conv2d，卷積核依序為 11、9、7、5、3，第一層 stride 為 1，其餘為 2。"
              "解碼器含 4 層 ConvTranspose2d，卷積核依序為 5、7、9、11，stride 都為 2，最後接 1×1 Conv2d 輸出灰階重建圖。"
              "保留編碼器與解碼器之間的特徵拼接，以及 BatchNorm 和 LeakyReLU（負斜率 0.2）。"
              "E0 每層 48 channels；E8、E9 改為 16 channels，以降低原解析度訓練的計算量。")
    paragraph(doc, "E8 的輸出層保留範例的 BatchNorm 與 LeakyReLU。E9 移除輸出 BatchNorm，改用 Sigmoid，"
              "使重建值限制在與輸入相同的 0～1。兩者的其他設定相同，可比較輸出層設計的影響。")
    doc.add_heading("Compact Autoencoder", level=2)
    paragraph(doc, "Compact 模型不使用輸入端到輸出端的跳接。每個編碼階段使用一層 stride 2 的 3×3 卷積，"
              "再接一層 stride 1 的 3×3 卷積。解碼器以 4×4 轉置卷積放大，再以 3×3 卷積調整特徵，最後以 Sigmoid 輸出。")
    table(doc, ["設定", "編碼通道數", "編碼／解碼階段", "卷積層總數"], [
        ["標準 Compact", "16、32、64、128", "4／4", 16],
        ["加寬 E3", "32、64、128、256", "4／4", 16],
        ["較淺 E6", "16、32、64", "3／3", 12]], [4.3, 5.1, 4.1, 3.0])
    paragraph(doc, "CNN 的每層規模以通道數與特徵圖尺寸表示，比固定寫成全連接神經元數更準確。"
              "例如標準 Compact 的 128×128 輸入會依序變成 64×64×16、32×32×32、16×16×64、8×8×128。"
              "相同結構接收 512×512 時，瓶頸尺寸為 32×32×128。")
    doc.add_heading("Loss 與最佳權重", level=2)
    paragraph(doc, "MSE 是所有像素重建誤差平方的平均，對較大的誤差給予較高懲罰；L1／MAE 是絕對誤差的平均，"
              "用來比較不同訓練目標。使用 Adam 最佳化，固定 seed 42。每個 epoch 後計算正常驗證集的平均 loss，"
              "依各實驗使用的目標保存最佳 checkpoint。報告的 loss 採所有像素加權平均，並同時保留 MSE 與 MAE 供檢查。")

    doc.add_page_break()
    doc.add_heading("三　實驗設定與參數比較", level=1)
    rows = []
    for name in ORDER:
        config = experiments[name]["config"]
        note = {"sample_baseline": "範例形式", "compact_mse": "Compact 基準", "compact_lower_lr": "較低學習率",
                "compact_wider": "通道加倍", "compact_l1": "L1 loss", "compact_relu": "ReLU",
                "compact_shallower": "3 階段", "compact_fullres": "原解析度",
                "sample_fullres": "原解析度範例", "sample_fullres_sigmoid": "Sigmoid 輸出"}[name]
        rows.append([ids[name] + " " + note, config["image_size"], f"{config['learning_rate']:.4g}",
                     config["loss"].upper(), config["batch_size"], config["epochs"]])
    table(doc, ["實驗", "輸入邊長", "LR", "Loss", "Batch", "Epochs"], rows, [6.0, 2.1, 2.1, 2.0, 1.8, 2.5])
    paragraph(doc, "E2～E6 各自以 E1 為對照，一次更動學習率、通道數、loss、啟動函數或階段數。"
              "其餘 Compact 實驗使用 LeakyReLU。E0 是初步範例架構對照，epoch 與 batch 不同，"
              "不能把它和 Compact 的差異全部歸因於網路架構。原解析度實驗降低 batch size 以控制 GPU 記憶體用量，"
              "解析度比較也同時受到 batch 設定影響，每個 epoch 的參數更新次數亦不同。")
    doc.add_heading("異常分數與 F1 計算", level=2)
    paragraph(doc, "異常分數為逐像素 |x−x̂|。在驗證集比較 1、3、5、9 的平均平滑視窗；原解析度模型再加入 17、25、33，"
              "並以 4,096 個等距區間搜尋門檻。分數大於或等於門檻的像素判為異常，標註遮罩大於 0 的像素視為正類。"
              "將全部影像的 TP、FP、FN、TN 合併後計算 micro pixel F1；不是整張圖片分類 F1，也不是各圖 F1 的平均。")
    paragraph(doc, "Precision = TP / (TP + FP)，Recall = TP / (TP + FN)，F1 = 2TP / (2TP + FP + FN)。"
              "Accuracy = (TP + TN) / 全部像素。正常像素占多數，因此高 Accuracy 可能同時伴隨低 F1。"
              "實作已與 scikit-learn 的 F1、Precision、Recall、Accuracy 對照，並檢查全正常案例與門檻搜尋結果的一致性。")
    paragraph(doc, f"執行環境：{environment['gpu']}，PyTorch {environment['torch']}，CUDA {environment['cuda']}，"
              f"NumPy {environment['numpy']}。使用 GPU 混合精度訓練，驗證與最終評估使用 float32。"
              "第一輪各設定執行一個固定 seed；第三輪新增兩個 seed 的去雜訊模型，未將兩次結果當作完整的多次重跑分布。")

    doc.add_page_break()
    doc.add_heading("四　第一輪驗證結果與模型選擇", level=1)
    rows = []
    for name in ORDER:
        result = experiments[name]
        calibration = result["calibration"]["selected"]
        rows.append([ids[name], f"{result['parameters']:,}", result["best_epoch"],
                     f"{result['validation_normal_metrics']['mse']:.6f}", f"{calibration['f1']:.4f}",
                     f"{calibration['threshold']:.5f}", calibration["smoothing"]])
    table(doc, ["實驗", "參數量", "最佳 epoch", "正常驗證 MSE", "像素 F1", "門檻", "視窗"], rows,
          [1.2, 2.7, 2.3, 3.3, 2.1, 2.8, 2.1])
    paragraph(doc, f"第一輪選擇 {ids[selected_name]}，其驗證像素 F1 為 {selection['validation_f1']:.4f}。"
              "選擇依據是驗證集 F1；Test 分數未參與選模。128×128 與 512×512 的 loss 在不同尺度上計算，"
              "不可把兩者的 MSE 高低直接當作相同重建任務的排名。F1 則一律與原始尺寸遮罩比較。")
    picture(doc, "validation_comparison.png", "圖 1　各設定的驗證像素 F1。E0～E6 使用縮小影像，E7～E9 保留原解析度。")

    doc.add_page_break()
    doc.add_heading("五　第一輪測試結果與影像觀察", level=1)
    table(doc, ["指標", "E0 初步對照", ids[selected_name] + " 第一輪"], [
        ["測試 MSE", f"{baseline['reconstruction']['mse']:.6f}", f"{final['reconstruction']['mse']:.6f}"],
        ["測試 MAE", f"{baseline['reconstruction']['mae']:.6f}", f"{final['reconstruction']['mae']:.6f}"],
        ["Pixel F1", f"{baseline['pixel_metrics']['f1']:.4f}", f"{score['f1']:.4f}"],
        ["Precision", f"{baseline['pixel_metrics']['precision']:.4f}", f"{score['precision']:.4f}"],
        ["Recall", f"{baseline['pixel_metrics']['recall']:.4f}", f"{score['recall']:.4f}"],
        ["Accuracy", f"{baseline['pixel_metrics']['accuracy']:.6f}", f"{score['accuracy']:.6f}"],
        ["IoU", f"{baseline['pixel_metrics']['iou']:.4f}", f"{score['iou']:.4f}"]], [6.1, 5.2, 5.2])
    paragraph(doc, f"第一輪 E7 的 Test 門檻固定為 {final['threshold']:.6f}，平滑視窗為 {final['smoothing']}，"
              f"TP={score['tp']:,}、FP={score['fp']:,}、FN={score['fn']:,}、TN={score['tn']:,}。"
              "這些數字涵蓋全部 1,150 張 Test 影像，包括沒有缺陷的影像，不只挑選具有遮罩的 150 張。")
    picture(doc, "test_examples.png", "圖 2　固定展示 Test 第一張正常影像及前兩張缺陷影像。由左至右為原圖、重建誤差、標註與預測。0007 漏檢，0017 有定位；正常圖邊緣仍有少量誤報。")

    doc.add_page_break()
    doc.add_heading("六　第一輪實驗分析", level=1)
    base_f1 = experiments["compact_mse"]["calibration"]["selected"]["f1"]
    get_f1 = lambda name: experiments[name]["calibration"]["selected"]["f1"]
    paragraph(doc, f"學習率與模型規模：E1 的驗證 F1 為 {base_f1:.4f}。學習率從 0.001 降為 0.0003 的 E2 為 "
              f"{get_f1('compact_lower_lr'):.4f}；通道加倍的 E3 為 {get_f1('compact_wider'):.4f}；"
              f"減為三個編碼／解碼階段的 E6 為 {get_f1('compact_shallower'):.4f}。"
              "增加參數量或減少壓縮程度，沒有在縮圖條件下帶來可靠偵測。較低學習率可能需要更長訓練，這點尚未獨立驗證。")
    paragraph(doc, f"函數比較：以 L1 取代 MSE 的 E4，驗證 F1 為 {get_f1('compact_l1'):.4f}；"
              f"將 LeakyReLU 換為 ReLU 的 E5 為 {get_f1('compact_relu'):.4f}。"
              "MSE 對大誤差施加較高權重，L1 使用線性懲罰；LeakyReLU 在負區保留微小梯度，ReLU 將負值歸零。"
              "這些設定的 F1 都很低，單次實驗的小幅差距不足以宣稱某個函數普遍較好。L1 與 MSE 的 loss 尺度不同，亦不能直接比較數值大小。")
    full_f1 = experiments["compact_fullres"]["calibration"]["selected"]["f1"]
    paragraph(doc, f"影像解析度：E7 的驗證 F1 為 {full_f1:.4f}，E1 為 {base_f1:.4f}。"
              "原圖裂痕非常細，縮小會降低裂痕對比；保留原解析度是針對這個觀察做的調整。"
              "但 E7 也因記憶體限制降低 batch，不能將全部差異嚴格解讀為解析度的單一因果效果。")
    original_head = experiments["sample_fullres"]["calibration"]["selected"]["f1"]
    sigmoid_head = experiments["sample_fullres_sigmoid"]["calibration"]["selected"]["f1"]
    paragraph(doc, f"輸出層：E8 的驗證 F1 為 {original_head:.4f}，E9 為 {sigmoid_head:.4f}。"
              "E9 將輸出限制在 0～1，與影像正規化範圍一致；是否更有利於異常定位仍以驗證結果判斷。")
    paragraph(doc, "範例形式的跳接網路能取得很低的正常影像 MSE，卻未取得最高異常 F1。"
              "這與模型也能重建異常細節的可能性一致；目前結果支持以偵測指標選模，仍需更多影像與消融實驗才能確認機制。"
              "較大的誤差平滑視窗會改變預測區域範圍，應分別解讀橢圓弱標註的重合程度與真實裂痕邊界精度。")
    picture(doc, "learning_curves.png", "圖 3　原解析度模型的訓練與正常驗證 MSE 曲線。最佳權重不一定是最後一個 epoch。")

    doc.add_page_break()
    from build_report_round2 import append_round2
    append_round2(doc, RESULTS, table, paragraph, picture)
    doc.add_page_break()
    from build_report_round3 import append_round3
    append_round3(doc, RESULTS, table, paragraph, picture)
    doc.add_page_break()
    from build_report_round4 import append_round4
    append_round4(doc, RESULTS, table, paragraph, picture)
    doc.add_page_break()
    from build_report_round5 import append_round5
    append_round5(doc, RESULTS, table, paragraph, picture)
    from build_report_round6 import append_round6
    append_round6(doc, RESULTS, table, paragraph, picture)
    from build_report_round7 import append_round7
    append_round7(doc, RESULTS, table, paragraph, picture)
    from build_report_round8 import append_round8
    append_round8(doc, RESULTS, table, paragraph, picture)
    from build_report_round9 import append_round9
    append_round9(doc, RESULTS, table, paragraph, picture)
    from build_report_round10 import append_round10
    append_round10(doc, RESULTS, table, paragraph, picture)
    from build_report_round11 import append_round11
    append_round11(doc, RESULTS, table, paragraph, picture)
    from build_report_round12 import append_round12
    append_round12(doc, RESULTS, table, paragraph, picture)
    from build_report_round13 import append_round13
    append_round13(doc, RESULTS, table, paragraph, picture)
    from build_report_round14 import append_round14
    append_round14(doc, RESULTS, table, paragraph, picture)
    from build_report_round15 import append_round15
    append_round15(doc, RESULTS, table, paragraph, picture)
    from build_report_round16 import append_round16
    append_round16(doc, RESULTS, table, paragraph, picture)
    from build_report_round17 import append_round17
    append_round17(doc, RESULTS, table, paragraph, picture)
    from build_report_round18 import append_round18
    append_round18(doc, RESULTS, table, paragraph, picture)
    from build_report_round19 import append_round19
    append_round19(doc, RESULTS, table, paragraph, picture)
    from build_report_round20_21 import append_round20_21
    append_round20_21(doc, RESULTS, table, paragraph, picture)
    from build_report_round22 import append_round22
    append_round22(doc, RESULTS, table, paragraph, picture)
    from build_report_round23 import append_round23
    append_round23(doc, RESULTS, table, paragraph, picture)
    heading=doc.add_heading("五十七　重現方式與提交內容", level=1)
    heading.paragraph_format.page_break_before=True
    paragraph(doc, "AD_HW2.ipynb 內嵌下載、訓練、驗證及核對程式；Colab 選 GPU 後依各節執行。"
              "本機入口與參數見 README.txt；第三至二十三輪為 scripts/run_round3.py 至 scripts/run_round23.py，第二十輪使用 run_round20_layout.py。"
              "DRAEM 先執行 scripts/prepare_draem17.py，下載固定官方版本及 DTD；Notebook 附 numpy1.26 與 imgaug 相容安裝。")
    paragraph(doc, "results/ 保存 loss、逐圖混淆計數、選模與雜湊證據。正式 AE 使用 best.pt，區域網路另有分折權重。"
              "提交 ZIP 含既有 AE／U-Net 權重及 DRAEM 程式、JSON、圖表；大型 DRAEM 權重與機率快取保留在本機，未放入 ZIP，可從頭重訓。")
    paragraph(doc, "Notebook 的實測數字來自本機，程式格未偽裝成已執行的 Colab 輸出。第五至二十三輪未新增 Test 評估；"
              "重跑不覆寫既有證據，完整重訓應使用新的空白目錄，不複製 results。GPU 與套件版本不同仍可能產生差異。")
    doc.add_heading("參考資料", level=1)
    references = [
        "[1] Wieler, M., Hahn, T., & Hamprecht, F. A. Weakly Supervised Learning for Industrial Optical Inspection. DAGM 2007 dataset. https://zenodo.org/records/8086136",
        "[2] Minhas, M. S., & Zelek, J. (2020). Semi-supervised Anomaly Detection using AutoEncoders. https://arxiv.org/abs/2001.03674",
        "[3] Manpreet Singh. anomaly-detection-using-autoencoders. MIT License. https://github.com/msminhas93/anomaly-detection-using-autoencoders",
        "[4] 課程提供的 2026_AD_Homework.pptx（HW2，第 7～11 張）與 AD_HW2_Sample.zip。範例架構引用來源見 LICENSE_SAMPLE.txt。",
        "[5] Zavrtanik, V., Kristan, M., & Skocaj, D. (2021). DRAEM A Discriminatively Trained Reconstruction Embedding for Surface Anomaly Detection. https://arxiv.org/abs/2108.07610",
        "[6] Srivastava, N., et al. (2014). Dropout A Simple Way to Prevent Neural Networks from Overfitting. Journal of Machine Learning Research, 15, 1929–1958. https://jmlr.org/papers/v15/srivastava14a.html",
        "[7] PyTorch documentation. Dropout2d: channel-wise dropout for convolutional feature maps. https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.dropout.Dropout2d.html",
        "[8] Albumentations documentation. Test Time Augmentation: inverse spatial predictions before aggregation. https://albumentations.ai/docs/4-advanced-guides/test-time-augmentation/",
        "[9] Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net Convolutional Networks for Biomedical Image Segmentation. https://arxiv.org/abs/1505.04597",
        "[10] Wu, Y., & He, K. (2018). Group Normalization. https://arxiv.org/abs/1803.08494",
        "[11] Zavrtanik, V. Official DRAEM PyTorch implementation. MIT License. https://github.com/VitjanZ/DRAEM",
        "[12] Cimpoi, M., et al. (2014). Describing Textures in the Wild. DTD research dataset. https://www.robots.ox.ac.uk/~vgg/data/dtd/",
        "[13] scikit-learn documentation. HistGradientBoostingRegressor: tree depth, minimum leaf samples and L2 regularization. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html",
        "[14] Bionda, A., Frittoli, L., & Boracchi, G. (2022). Deep Autoencoders for Anomaly Detection in Textured Images using CW-SSIM. https://arxiv.org/abs/2208.14045",
    ]
    for text in references:
        p = paragraph(doc, text)
        for run in p.runs:
            run.font.size = Pt(9)
    output = OUTPUT / "AD_HW2_Report_唐懷毅_P77151087.docx"
    doc.save(output)
    print(output)


if __name__ == "__main__":
    main()
