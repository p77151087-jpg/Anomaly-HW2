"""Create a separate evidence supplement; do not alter the validation report or model."""
from pathlib import Path
import json,hashlib
from docx import Document
from docx.shared import Inches,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_report import style_font,table,paragraph
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'submission'
DATA=ROOT/'results/optimization_v23_test'
DOCX=OUT/'AD_HW2_CWSSIM_Test_唐懷毅_P77151087.docx'
NOTEBOOK=OUT/'AD_HW2_CWSSIM_Test.ipynb'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def comparison(r):
    lo,hi=r['paired_difference_95'];delta=r['difference_pixel_f1']
    if lo<=0<=hi:return 'Test 差值的配對 95% 區間跨過 0，這次比較無法確認可靠改善。'
    if delta>0:return '這個固定變體在本次 Test 的 F1 較高；先前驗證仍未通過採用條件，暫時保留原模型。'
    return '這個固定變體在本次 Test 的 F1 較低，保留原模型。'
def metrics_table(doc,headers,rows,widths):
    t=table(doc,headers,rows,widths)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:run.font.size=Pt(10.5)
    return t
def md(text):return dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True))
def code(text):return dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=text.splitlines(keepends=True))
def main():
    r=read(DATA/'test.json');p=read(DATA/'frozen_selection.json');v=read(DATA/'verification.json')
    assert v['passed'] and r['freeze_sha256']==sha(DATA/'frozen_selection.json') and not r['adopt_candidate']
    a,b=r['arms'];delta=r['difference_pixel_f1'];lo,hi=r['paired_difference_95']
    doc=Document();s=doc.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11)
    s.top_margin=s.bottom_margin=Inches(.65);s.left_margin=s.right_margin=Inches(.75)
    for name,size in [('Normal',11),('Title',21),('Heading 1',14),('Heading 2',12)]:style_font(doc.styles[name],size)
    normal=doc.styles['Normal'].paragraph_format;normal.line_spacing=1.12;normal.space_after=Pt(6)
    for name in ['Heading 1','Heading 2']:
        fmt=doc.styles[name].paragraph_format;fmt.keep_with_next=True;fmt.space_before=Pt(10);fmt.space_after=Pt(6)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');footer._p.append(f)
    doc.core_properties.title='AD HW2 CW SSIM Test 補充報告';doc.core_properties.author='唐懷毅'
    doc.add_paragraph('AD HW2 CW SSIM Test 補充報告','Title')
    paragraph(doc,'唐懷毅　P77151087　DAGM Class8　2026 年 10 月 13 日')
    paragraph(doc,f"固定 AE 加 10% CW-SSIM 的 Test pixel F1 為 {b['pixel_metrics']['f1']:.6f}，原模型為 {a['pixel_metrics']['f1']:.6f}。"+comparison(r))
    paragraph(doc,'本補充報告記錄第二十三輪驗證完成後，依使用者要求新增的一次官方 Test 比較。原本 57 頁驗證報告及正式模型保留；其「未新增 Test」描述屬此前階段的紀錄。')
    doc.add_heading('官方 Test 結果',level=1)
    metrics_table(doc,['指標','原 AE 與幾何模型','AE 加 10% CW'],[
        [label,f"{a['pixel_metrics'][key]:.6f}",f"{b['pixel_metrics'][key]:.6f}"]
        for label,key in [('Pixel F1','f1'),('Pixel Precision','precision'),('Pixel Recall','recall'),('Pixel IoU','iou')]
    ]+[['Pixel Accuracy',f"{100*a['pixel_metrics']['accuracy']:.6f}%",f"{100*b['pixel_metrics']['accuracy']:.6f}%"],
        ['正常影像誤報',f"{a['normal_false_images']} / 1000",f"{b['normal_false_images']} / 1000"]],[5.1,6.3,6.3])
    paragraph(doc,f'Test 共 1,150 張影像，包含 1,000 張正常與 150 張缺陷。F1 差值為 {delta:+.6f}，等於 {100*delta:+.4f} 個百分點；配對 95% 區間為 [{lo:+.6f}, {hi:+.6f}]。')
    paragraph(doc,f"CW 的真陽性像素較原模型少 {a['pixel_metrics']['tp']-b['pixel_metrics']['tp']:,}，誤判像素少 {a['pixel_metrics']['fp']-b['pixel_metrics']['fp']:,}。"
        'Accuracy 含大量正常背景，不能代替像素 F1。'+('本次 CW 變體達到 F1 0.96。' if b['pixel_metrics']['f1']>.96 else '本次 CW 變體仍未超過 F1 0.96。'))
    metrics_table(doc,['影像層級另列','原 AE','AE 加 10% CW'],[
        ['Image F1',f"{a['image_metrics_separate']['f1']:.6f}",f"{b['image_metrics_separate']['f1']:.6f}"],
        ['Image Accuracy',f"{100*a['image_metrics_separate']['accuracy']:.6f}%",f"{100*b['image_metrics_separate']['accuracy']:.6f}%"]],[5.1,6.3,6.3])
    paragraph(doc,'Image 指標只判斷整張是否有異常，另列以避免與像素定位成績混淆。')
    h=doc.add_heading('固定設定與過擬合限制',level=1);h.paragraph_format.page_break_before=True
    paragraph(doc,'先加總先前兩組五折的內層驗證混淆計數，從預先測試的非零比例中選出 10%。0% 原分數的內層 pooled F1 仍較高；因此這次非零變體是依要求作額外探索，並非驗證已推薦的升級。')
    metrics_table(doc,['CW 比例','先前內層 pooled F1'],[[f"{x['weight']:.0%}",f"{x['pixel_metrics']['f1']:.6f}"] for x in p['selection_rows']],[6.0,11.7])
    paragraph(doc,'選好比例後，只用官方 Train 的 350 張驗證影像重配適 CW 幾何模型；原 AE 對照沿用第四輪固定的完整 Train 幾何模型。三個 AE 的權重、門檻 0.06、CW 尺度校正與所有幾何設定均先固定，再讀 Test。')
    paragraph(doc,'固定 10% CW 在先前兩組外層診斷的 F1 為 0.894462、0.902366，均低於同分折原模型的 0.895022、0.903358。先前內層選模流程相對原模型差值為 +0.000091 與 −0.001500，亦未通過採用條件。')
    paragraph(doc,'沒有新增 AE 訓練，可避免本次權重繼續配適，但分數選擇與幾何模型仍可能過擬合。相同 Train 驗證池已反覆用於開發；此次也是同一官方 Test 的第五次 benchmark，不能視為全新的獨立保留資料。')
    paragraph(doc,'配對區間以影像為抽樣單位，2,000 次 bootstrap、seed 2301，只反映本次固定預測的抽樣變動，沒有納入過往選模、重複查看資料與訓練變動。單次 Test 比較無法證明完全沒有 overfitting。')
    paragraph(doc,'Test 標註只用於預測完成後計分，沒有選融合比例、調門檻或重配適模型。弱橢圓遮罩不等於精確裂痕邊界；幾何配適使用 Train 弱標註，整體方法不是完全無監督。')
    paragraph(doc,'核對通過 2,300 張預測遮罩的獨立橢圓繪製、5 張 CW 分數逐位元重算、逐圖混淆計數、標註移除及原模型歷史結果一致性。完整紀錄位於 results/optimization_v23_test，原模型不因這次 Test 自動替換。')
    doc.save(DOCX)
    cells=[md('# 固定 AE 加 CW SSIM 官方 Test 比較\n\n唐懷毅 P77151087，DAGM Class8。這是第二十三輪驗證完成後，明確要求的第五次官方 Test benchmark。此 Notebook 預設只讀取已完成紀錄，不訓練或重新評估 Test。原正式模型與主要 AD_HW2.ipynb 保留。'),
           code("from pathlib import Path\nimport json, hashlib\nROOT = Path.cwd()\nif not (ROOT / 'results/optimization_v23_test/test.json').exists() and (ROOT.parent / 'results/optimization_v23_test/test.json').exists():\n    ROOT = ROOT.parent\nDATA = ROOT / 'results/optimization_v23_test'\nread = lambda name: json.loads((DATA / name).read_text(encoding='utf-8'))\nsha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()\nresult, frozen, verification = read('test.json'), read('frozen_selection.json'), read('verification.json')\nassert verification['passed']\nassert result['freeze_sha256'] == sha(DATA / 'frozen_selection.json')\nassert verification['test_sha256'] == sha(DATA / 'test.json')\nassert verification['per_image_sha256'] == sha(DATA / 'test_per_image.json')\nassert result['images'] == 1150 and result['official_test_evaluation_rounds'] == 5\nassert not result['adopt_candidate']\nprint('Passed frozen result identity checks; no Test images were opened.')\n"),
           md('## 結果\n\nF1 是 pooled pixel F1，從全體混淆計數計算；image 指標另列。Accuracy 含大量正常背景像素。'),
           code("for arm in result['arms']:\n    print(arm['name'], 'CW weight', arm['weight'])\n    print('pixel:', arm['pixel_metrics'])\n    print('image (separate):', arm['image_metrics_separate'])\n    print('normal false images:', arm['normal_false_images'], '/', arm['normal_images'])\nprint('Pixel F1 difference:', result['difference_pixel_f1'])\nprint('Paired 95% interval:', result['paired_difference_95'])\n"),
           md('## Train 選擇與限制\n\n從先前兩組五折的內層驗證計數，選最佳非零 CW 比例 10%，再用全部 350 張官方 Train 驗證影像配適其幾何模型。零比例的內層 pooled F1 更高；本次是固定非零變體的額外比較。兩組外層驗證未通過採用條件，原正式模型保留。\n\nTest 僅在兩個預測產生後用於計分；不選比例或調模型。這是重複 benchmark，配對區間也未含過往選模不確定性，不能證明沒有 overfitting。此實驗只改固定 AE 的評分，沒有用 CW-SSIM loss 重訓 AE。'),
           code("print('Frozen at:', frozen['frozen_at'])\nfor row in frozen['selection_rows']:\n    print(row['weight'], row['pixel_metrics']['f1'])\nprint('Selected nonzero weight:', frozen['weight'])\nprint('Baseline preserved:', verification['baseline_exactly_preserved'])\nprint('Test used for selection:', verification['test_used_for_selection'])\nprint('Independent masks verified:', verification['independent_dense_masks_verified'])\nprint(result['limitations'])\n"),
           md('## 冻結程式的原始位元組\n\n以下只檢查附帶程式的 SHA256，不會執行 Test。各程式和既有 AE 模組在提交 ZIP 根目錄。ML 套件與資料在原工作目錄保留；CW 套件與約 4.7 GiB 評估快取未封裝。要重新做完整運算核對，需要原快取或另行建立完整環境；不要用新 Test 成績調參，也不要覆寫本次紀錄。'.replace('冻','凍')),
           code("for name, digest in frozen['source_sha256'].items():\n    assert sha(ROOT / name) == digest, name\nprint('Frozen Test scripts match exactly.')\n")]
    notebook=dict(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}},nbformat=4,nbformat_minor=5)
    for i,c in enumerate(cells):c['id']=f'cw-test-{i:02d}'
    NOTEBOOK.write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'README_CWSSIM_Test.txt').write_text('第二十三輪驗證後新增 Test 補充\n唐懷毅 P77151087\n\n最新官方 Test 為同一資料集的第五次 benchmark。詳見 AD_HW2_CWSSIM_Test_唐懷毅_P77151087.docx 與 AD_HW2_CWSSIM_Test.ipynb。原 57 頁 Word、主要 Notebook 及原 AE 正式模型保留；原報告「未新增 Test」描述截至此前驗證階段。\n\n只測一個預先固定的非零 CW 比例 10%，Test 不用於選模；前輪驗證未通過採用條件，無論這次 Test 分數多少，均未自動更換正式模型。\n\nNotebook 預設只讀已完成 JSON 與核對雜湊，不會重新訓練或評估 Test。完整 JSON 位於 results/optimization_v23_test。CW 套件及評估快取未封装，原工作目錄保留；ZIP 不是單獨一鍵重建所有 ML 環境的套件。\n'.replace('装','裝'),encoding='utf-8')
    print('Created separate Test appendix and read-only result Notebook:',DOCX,NOTEBOOK)
if __name__=='__main__':main()
