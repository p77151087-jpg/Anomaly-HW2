"""Create a separate FFL supplement only from independently verified records.

The caller must run the documents authoring marker before this builder and
render/inspect every resulting page before delivery. No training or Test runs.
"""
from pathlib import Path
import hashlib
import json
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_report import style_font, table, paragraph

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/optimization_v25'
OUT = ROOT / 'submission'
DOCX = OUT / 'AD_HW2_FFL_AE_唐懷毅_P77151087.docx'
NB = OUT / 'AD_HW2_FFL_AE.ipynb'
KEYS = [(42, 20261006), (42, 20261016), (123, 20261006), (123, 20261016)]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def tab(doc, headers, rows, widths):
    result = table(doc, headers, rows, widths)
    for row in result.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(10.5)
    return result


def cell(kind, source):
    result = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def main():
    verified = read(DATA / 'verification.json')
    protocol = read(DATA / 'input_protocol.json')
    assert verified['passed'] and not verified['official_test_loaded']
    assert verified['input_protocol_sha256'] == hashlib.sha256((DATA / 'input_protocol.json').read_bytes()).hexdigest()
    assert verified['official_test_evaluation_rounds'] == 5
    lookup = {(r['arm'], r['training_seed'], r['fold_seed']): r for r in verified['rows']}
    assert len(lookup) == 12
    primary = [lookup['primary', *key] for key in KEYS]
    summary = read(DATA / 'summary.json')
    replication = read(DATA / 'replication_summary.json') if summary['first_gate_passed'] else None
    conclusion = ('通過預先固定的內部驗證與重複分割條件，仍需新資料確認泛化。'
                  if verified['adopt_candidate'] else '未通過預先固定的採用條件，保留原 AE 正式模型。')
    replication_text = ('初次四組條件全部通過，已換內層種子 22520 重複驗證；重複驗證'
                        + ('通過。' if replication['gate_passed'] else '未通過。')) if replication else '初次條件未全部通過，因此依事前規則沒有啟動第二個內層種子。'
    OUT.mkdir(exist_ok=True)
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = Inches(.65)
    section.left_margin = section.right_margin = Inches(.75)
    for name, size in [('Normal', 11), ('Title', 21), ('Heading 1', 14), ('Heading 2', 12)]:
        style_font(doc.styles[name], size)
    fmt = doc.styles['Normal'].paragraph_format
    fmt.line_spacing, fmt.space_after = 1.10, Pt(6)
    for name in ['Heading 1', 'Heading 2']:
        fmt = doc.styles[name].paragraph_format
        fmt.keep_with_next, fmt.space_before, fmt.space_after = True, Pt(10), Pt(6)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    footer._p.append(field)
    doc.core_properties.title, doc.core_properties.author = 'AD HW2 FFL AE 驗證補充報告', '唐懷毅'
    doc.add_paragraph('AD HW2 FFL AE 驗證補充報告', 'Title')
    paragraph(doc, '唐懷毅　P77151087　DAGM Class8　2026 年 10 月 13 日')
    paragraph(doc, '本輪用官方 Train 內部驗證 Focal Frequency Loss 的 AE 訓練。' + conclusion)
    doc.add_heading('兩個初始化與兩組分折結果', level=1)
    tab(doc, ['Pixel F1', '42 A', '42 B', '123 A', '123 B'], [
        ['原 AE', *[f"{r['original_f1']:.6f}" for r in primary]],
        ['匹配 MSE 對照', *[f"{lookup['0', *key]['held_out']['f1']:.6f}" for key in KEYS]],
        ['MSE 加 FFL', *[f"{lookup['1', *key]['held_out']['f1']:.6f}" for key in KEYS]],
        ['內層選模流程', *[f"{r['held_out']['f1']:.6f}" for r in primary]],
    ], [5.6, 3.05, 3.05, 3.05, 3.05])
    paragraph(doc, '42／123 是 AE 初始化種子；A／B 是外層分折種子 20261006／20261016。每欄皆彙總 350 張保留預測的像素混淆計數，不是整張影像的 image F1。')
    paragraph(doc, '主要判斷只看內層選模流程；兩個固定方法列作診斷，不依外層最高分選模型。相對匹配 MSE 的四次差值為 ' + '、'.join(f"{r['difference_matched']:+.6f}" for r in primary) + '。')
    doc.add_heading('只改正常影像訓練的目標', level=1)
    paragraph(doc, '新增目標為 MSE 加 1 倍 Focal Frequency Loss（FFL）。FFL 對較難重建的頻率增加相對權重；這次固定係數為 1，並未證明它是 Class8 的最佳係數。[1]')
    paragraph(doc, '使用完整 512×512 複數 FFT 與正交正規化。頻率誤差幅度的 alpha 為 1；每張圖、每個 channel 用最大幅度正規化成 0～1 權重，權重不傳梯度，全零誤差的權重為零。FFT 在 AMP 內仍使用 FP32。[2]')
    paragraph(doc, '沿用相同 Compact AE、800 張正常訓練影像、Adam 0.001、batch size 4 與 20 個 epoch。初始化與每 epoch 批次順序匹配第十二輪零 Dropout MSE 對照。固定最後一個 checkpoint，不用缺陷 F1 選 epoch。')
    paragraph(doc, '異常分數仍是 Compact AE 加兩個固定去雜訊 AE 的原 RMS3 殘差分數；門檻 0.06、邊界 8、closing 3、最小面積 12、elongation 1.5 與幾何設定皆固定。沒有新增頻域異常分數。這是既有模型加 FFL，非論文完整重現。')
    heading = doc.add_heading('過擬合與獨立核對', level=1)
    heading.paragraph_format.page_break_before = True
    tab(doc, ['初始化 分折', '相對原 AE', '配對 95% 差值區間', '最大配適差距', '正常誤報'], [
        [f"{r['training_seed']} {'A' if r['fold_seed'] == 20261006 else 'B'}",
         f"{r['difference_original']:+.6f}",
         f"[{r['paired_original_95'][0]:+.5f}, {r['paired_original_95'][1]:+.5f}]",
         f"{r['maximum_fit_minus_held']:.5f}", f"{r['normal_false_images']} / 200"]
        for r in primary], [3, 3.3, 5.5, 3.3, 2.6])
    paragraph(doc, '外層五折每次 280 張配適、70 張保留；內層將 280 張再分成 210／70 選 MSE 或 MSE 加 FFL。選定後用 280 張重配適幾何模型，外層 70 張只評分。同分選 MSE；弱標註只進入配適折，推論只接收影像特徵。')
    paragraph(doc, '採用條件事先固定：四組主要流程相對匹配 MSE 與原 AE 的 F1 皆提高 >0.003，兩個配對 95% 下界皆 >0；各折配適减保留 F1 <0.10、正常重建 MSE 差距比例 <0.10、正常誤報不增加。'.replace('减', '減') + replication_text)
    tab(doc, ['FFL AE 初始化', '正常訓練 MSE', '正常驗證 MSE', '驗證減訓練的比例'], [
        [str(seed), f"{read(DATA / f'ffl_seed{seed}/training_result.json')['clean_eval_training']['mse']:.8f}",
         f"{read(DATA / f'ffl_seed{seed}/training_result.json')['clean_eval_validation_normal']['mse']:.8f}",
         f"{read(DATA / f'ffl_seed{seed}/training_result.json')['eval_normal_mse_gap_ratio']:.3%}"]
        for seed in [42, 123]], [3.7, 4.1, 4.1, 5.8])
    paragraph(doc, '同一批 350 張驗證影像已反覆開發，兩組外層分折也重疊。2,000 次影像配對 bootstrap 未包含整段調整歷史、折間依賴與選模變動；正常重建差距小仍不能排除驗證過擬合。幾何模型使用 Train 弱橢圓標註，整體不是完全無監督。')
    paragraph(doc, f"已獨立繪製核對 {verified['independent_held_masks_verified']:,} 次外層保留、{verified['independent_inner_masks_verified']:,} 次內層選模及 {verified['independent_fit_masks_verified']:,} 次配適遮罩，重新抽取 {verified['components_recomputed']:,} 組特徵。FFL 獨立公式與梯度前置檢查、訓練後 {verified['independent_ffl_examples_verified']} 個獨立公式例子、權重與快取綁定、批次順序、逐圖基準及推論標註獨立性均通過。")
    paragraph(doc, '本輪阻擋官方 Test 影像與標註讀取，Test 比較累計維持五次。正式模型仍為原 AE，Test pixel F1 0.885501；表格為 Train 保留驗證，並非新增 Test 成績。')
    paragraph(doc, '[1] Jiang 等，Focal Frequency Loss for Image Reconstruction and Synthesis，ICCV 2021。https://arxiv.org/abs/2012.12821')
    paragraph(doc, '[2] 官方實作 EndlessSora focal-frequency-loss：focal_frequency_loss.py。https://github.com/EndlessSora/focal-frequency-loss/blob/master/focal_frequency_loss/focal_frequency_loss.py')
    doc.save(DOCX)

    cells = [
        cell('markdown', '# FFL AE 內部驗證\n\n唐懷毅 P77151087，DAGM Class8。兩個新 AE 以正常資料訓練，固定 MSE 加 1 倍 Focal Frequency Loss，與同初始化、同批次順序的 MSE 對照比較。這份 Notebook 預設只讀已完成 JSON；不訓練、不讀官方 Test。'),
        cell('code', "from pathlib import Path\nimport json, hashlib\nROOT = Path.cwd()\nif not (ROOT / 'results/optimization_v25/verification.json').exists() and (ROOT.parent / 'results/optimization_v25/verification.json').exists():\n    ROOT = ROOT.parent\nDATA = ROOT / 'results/optimization_v25'\nread = lambda path: json.loads(path.read_text(encoding='utf-8'))\nsha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()\nverified = read(DATA / 'verification.json')\nprotocol = read(DATA / 'input_protocol.json')\nassert verified['passed'] and not verified['official_test_loaded']\nassert verified['official_test_evaluation_rounds'] == 5\nassert verified['input_protocol_sha256'] == sha(DATA / 'input_protocol.json')\nfor name, digest in verified['source_sha256'].items():\n    assert sha(ROOT / name) == digest, name\nprint('Verified frozen source and protocol identity. No training or Test evaluation ran.')\nprint(protocol['ffl_settings'])\n"),
        cell('code', "for row in verified['rows']:\n    print(row['arm'], row['training_seed'], row['fold_seed'], 'F1', row['held_out']['f1'], 'original F1', row['original_f1'], 'difference from original', row['difference_original'])\nprint('Adoption gate:', verified['adopt_candidate'])\nsummary = read(DATA / 'summary.json')\nprint('Initial gate:', summary['first_gate_passed'])\nif summary['first_gate_passed']:\n    print('Replicated inner seed 22520 gate:', read(DATA / 'replication_summary.json')['gate_passed'])\nelse:\n    print('Replication was not triggered under the fixed protocol.')\n"),
        cell('markdown', '## 過擬合與判斷範圍\n\n固定第 20 epoch。內層 210／70 選兩個訓練方法，外層 280／70 重配適幾何後評分。主要流程四組皆須相對匹配對照與原 AE 提升 >0.003、兩個配對區間下界 >0、配適差距與正常重建差距 <0.10、正常誤報不增加，才換內層種子確認。固定方法最高分只作診斷。正常 MSE 差距小無法排除反覆使用相同驗證池的過擬合；弱橢圓標註配適使完整流程含監督學習。'),
        cell('code', "for row in verified['rows']:\n    if row['arm'] == 'primary':\n        print(row['training_seed'], row['fold_seed'], 'matched CI', row['paired_matched_95'], 'original CI', row['paired_original_95'], 'fit gap', row['maximum_fit_minus_held'], 'normal false images', row['normal_false_images'])\nfor row in verified['training_audit']:\n    print(row)\nprint('Independent mask counts:', verified['independent_held_masks_verified'], verified['independent_inner_masks_verified'], verified['independent_fit_masks_verified'])\nprint(verified['limitations'])\nprint('Formal Test pixel F1 remains 0.885501. No new official Test ran.')\n"),
        cell('markdown', '## 原始程式與重現\n\n提交 ZIP 附四個固定實驗程式、兩個 FFL AE 的 last.pt、20 epoch 紀錄與所有驗證 JSON。重訓需另建工作目錄，保留原結果，先建立原 AE、第十二輪零 Dropout MSE 對照、第二十四輪依賴及原 validation 重建快取，再執行 python scripts/run_round25.py。大量重建快取未封裝；完整重算仍需相同資料與環境。不要覆寫原紀錄或用 Test 搜尋係數。\n\n[FFL 論文](https://arxiv.org/abs/2012.12821) · [官方損失實作](https://github.com/EndlessSora/focal-frequency-loss/blob/master/focal_frequency_loss/focal_frequency_loss.py)')
    ]
    for index, c in enumerate(cells):
        c['id'] = f'ffl25-{index:02d}'
    NB.write_text(json.dumps(dict(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.11'}}, nbformat=4, nbformat_minor=5),
        ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'README_FFL_AE.txt').write_text(
        '第二十五輪 Focal Frequency Loss AE 驗證\n唐懷毅 P77151087\n\n' + conclusion + '\n' + replication_text +
        '\n新增 AD_HW2_FFL_AE_唐懷毅_P77151087.docx 與 AD_HW2_FFL_AE.ipynb；既有主報告、主 Notebook、CW-SSIM Test 與 SSIM 補充保留。'
        '\n此輪只用官方 Train 內部驗證，Test 比較維持五次，正式模型仍為第四輪原 AE，Test pixel F1 0.885501。'
        '\n\nNotebook 預設只展示已完成 JSON，不做訓練或 Test 推論。ZIP 附新增 last.pt、固定程式與獨立核對。'
        '\n從頭重現需另建工作目錄，先建立既有 AE、第十二輪 p0 MSE 對照、第二十四輪依賴及 validation 重建快取；大量快取未封裝。'
        '\n請保留原結果，不用 Test 搜尋設定。完整交付 QA 使用原工作目錄與 archive 備份。\n', encoding='utf-8')
    print('Created Round25 separate report and read-only Notebook.')


if __name__ == '__main__':
    main()
