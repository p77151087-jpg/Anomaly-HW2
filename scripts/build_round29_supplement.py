"""Create a measured crossfitted axis-reweighting report and read-only Notebook."""
from pathlib import Path
import hashlib,json
from docx import Document
from docx.shared import Inches,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_report import style_font,table,paragraph

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/optimization_v29';SUB=ROOT/'submission'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))


def tab(doc,header,rows,widths):
    t=table(doc,header,rows,widths)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for r in p.runs:r.font.size=Pt(10.5)


def diagnostics(seed):
    bundles=[]
    for partition in [20261006,20261016]:
        report=read(DATA/f'validation_{seed}_{partition}_2920.json')
        for fold in report['folds']:
            bundles.extend([fold['inner_bundle'],fold['outer_bundle']])
    ess=[b['effective_sample_fractions'][2] for b in bundles]
    weights=[w for b in bundles for w in b['normalized_weights'][2]]
    return [str(seed),f'{min(ess):.3%} 至 {max(ess):.3%}',f'{min(weights):.4f} 至 {max(weights):.4f}']


def main():
    v=read(DATA/'verification.json');assert v['passed'] and not v['official_test_loaded'] and not v['neural_training']
    assert v['input_protocol_sha256']==hashlib.sha256((DATA/'input_protocol.json').read_bytes()).hexdigest()
    keys=[(42,20261006),(42,20261016),(123,20261006),(123,20261016)]
    lookup={(r['arm'],r['calibration_seed'],r['fold_seed']):r for r in v['rows']};primary=[lookup['primary',*k] for k in keys]
    conclusion='通過內部採用條件，仍需新資料確認泛化。' if v['adopt_candidate'] else '四組均小幅提升，但兩組信賴區間跨過零，未通過採用條件，正式模型維持原 AE。'
    doc=Document();s=doc.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11)
    s.top_margin=s.bottom_margin=Inches(.65);s.left_margin=s.right_margin=Inches(.75)
    for name,size in [('Normal',11),('Title',21),('Heading 1',14)]:style_font(doc.styles[name],size)
    fmt=doc.styles['Normal'].paragraph_format;fmt.line_spacing=1.10;fmt.space_after=Pt(6)
    fmt=doc.styles['Heading 1'].paragraph_format;fmt.keep_with_next=True;fmt.space_before=Pt(10);fmt.space_after=Pt(6)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.core_properties.title='AD HW2 橢圓軸長重加權驗證補充報告';doc.core_properties.author='唐懷毅'
    doc.add_paragraph('AD HW2 橢圓軸長重加權驗證','Title')
    paragraph(doc,'唐懷毅　P77151087　DAGM Class8　2026 年 10 月 15 日')
    paragraph(doc,'本輪固定 AE 與候選區域，測試降低難以預測樣本對軸長回歸的影響。'+conclusion)
    doc.add_heading('兩個校正分組種子與兩組分折結果',1)
    tab(doc,['Pixel F1','42 A','42 B','123 A','123 B'],[[label,*[f"{lookup[arm,*k]['held_out']['f1']:.6f}" for k in keys]] for arm,label in [('0','原均等權重'),('1','半強度重加權'),('2','完整重加權'),('primary','內層選模流程')]],[4.8,3.2,3.2,3.2,3.2])
    paragraph(doc,'42／123 是交叉預測分組種子，並非新神經網路初始化。A／B 為外層分折 20261006／20261016。每欄彙總同一批 350 張 Train 內部保留預測的像素計數；固定方法列僅供診斷，主要判斷依內層選模。')
    paragraph(doc,'主要流程相對同分折原模型的差值為 '+'、'.join(f"{r['difference_original']:+.6f}" for r in primary)+'。差距與有效樣本量通過門檻，但分折 B 的兩個差值區間含負值，尚不能排除未改善。')
    doc.add_heading('以配適資料的交叉預測建立權重',1)
    paragraph(doc,'每個內層或外層配適組，各取距弱標註中心 10 像素內最近的既有候選，一圖一筆。內層有 90 筆缺陷、外層 120 筆。沿用 8 個比例特徵，目標為弱橢圓短長軸除以原候選長軸。')
    paragraph(doc,'配適組內再做三折交叉預測；每折的 StandardScaler 與原 KernelRidge 只用該折訓練列。依預測殘差的中位數與 MAD 計算兩軸標準化誤差，尺度下限 0.01。Cauchy 形權重為 0.1 至 1，另測與均等權重各半，再將權重正規化為平均 1。[1]')
    paragraph(doc,'最後以全部配適列做一次加權回歸，沿用 RBF、alpha 0.001、gamma 0.25／8。每個配適組內的分類器、中心及角度校正均沿用原對照，只有兩軸回歸權重改變；AE、分數、候選與裁切規則固定。')
    paragraph(doc,'這是自訂的一次交叉預測重加權，並非完整迭代 Cauchy 求解。殘差大也可能是真實但少見的形狀，不能據此判定標註錯誤；本輪沒有移除標註。')
    h=doc.add_heading('過擬合控制與獨立核對',1);h.paragraph_format.page_break_before=True
    tab(doc,['分組 分折','相對原方法','配對 95% 差值區間','最大配適差距','正常誤報'],[[f"{r['calibration_seed']} {'A' if r['fold_seed']==20261006 else 'B'}",f"{r['difference_original']:+.6f}",f"[{r['paired_original_95'][0]:+.5f}, {r['paired_original_95'][1]:+.5f}]",f"{r['maximum_fit_minus_held']:.5f}",f"{r['normal_false_images']} / 200"] for r in primary],[2.8,3.1,5.5,3.5,2.7])
    paragraph(doc,'外層五折採 280 張配適、70 張保留；內層 210／70 選三種權重，同分優先原方法。內層與外層分別從自己的配適列重新估計尺度及權重。推論僅讀候選特徵，不讀標註。')
    paragraph(doc,'事先固定四組都須提升 >0.003、2,000 次影像配對 bootstrap 的 95% 差值下界 >0、各折配適減保留 F1 <0.10、正常誤報不增加，且所有配適組有效樣本量比例至少 0.50。未全部通過，因此未啟動另一內層分折 22920，也未改門檻。')
    tab(doc,['分組種子','完整重加權有效樣本量比例','正規化後完整權重範圍'],[diagnostics(seed) for seed in [42,123]],[3,7.5,7.1])
    paragraph(doc,'上表各含兩種外層分折、每折內外兩個配適組，共 20 組。有效樣本量比例用來限制權重集中，不能證明沒有過擬合。本輪沒有神經網路訓練；軸長配適 MSE 與原回歸交叉預測 MSE 僅作診斷，不是加權模型的保留 F1。')
    paragraph(doc,'350 張驗證圖已被多輪使用，A／B 也重疊。bootstrap 未納入整段調參歷史、折間依賴與選模變動。權重、既有篩選及幾何校正使用配適弱標註，完整流程含監督學習；仍需新資料確認泛化。')
    paragraph(doc,f"獨立以 NumPy 線性求解核對 {v['bundles_verified']} 組模型、{v['crossfit_prediction_rows_verified']:,} 筆交叉預測及權重；另以稠密遮罩重算 {v['independent_held_masks_verified']:,} 次外層保留、{v['independent_inner_masks_verified']:,} 次內層與 {v['independent_fit_masks_verified']:,} 次配適結果。原對照逐圖計數、分類與姿態、選模、bootstrap 及雜湊均通過。")
    paragraph(doc,'本輪未讀官方 Test，累計比較維持五次。正式模型仍為原 AE，Test pixel F1 0.885501。附軸長回歸參數與驗證紀錄；不產生新神經網路權重，大型影像及快取未封裝。')
    paragraph(doc,'[1] SciPy least_squares 文件的 Cauchy 損失形狀。https://docs.scipy.org/doc/scipy-1.16.1/reference/generated/scipy.optimize.least_squares.html。本輪僅借用降權形狀，未使用該求解器。')
    doc.save(SUB/'AD_HW2_Robust_Geometry_唐懷毅_P77151087.docx')
    codes=["from pathlib import Path\nimport json, hashlib\nROOT = Path.cwd()\nif not (ROOT / 'results/optimization_v29/verification.json').exists() and (ROOT.parent / 'results/optimization_v29/verification.json').exists():\n    ROOT = ROOT.parent\nDATA = ROOT / 'results/optimization_v29'\nread = lambda p: json.loads(p.read_text(encoding='utf-8'))\nverification = read(DATA / 'verification.json')\nprotocol = read(DATA / 'input_protocol.json')\nassert verification['passed'] and not verification['official_test_loaded'] and not verification['neural_training']\nassert verification['input_protocol_sha256'] == hashlib.sha256((DATA / 'input_protocol.json').read_bytes()).hexdigest()\nprint(json.dumps(protocol['settings'], ensure_ascii=False, indent=2))",
      "for row in verification['rows']:\n    print(json.dumps(row, ensure_ascii=False))",
      "print('Adopt candidate:', verification['adopt_candidate'])\nprint('Official Test accessed:', verification['official_test_loaded'])\nfor seed in [42, 123]:\n    fractions = []\n    for partition in [20261006, 20261016]:\n        report = read(DATA / f'validation_{seed}_{partition}_2920.json')\n        for fold in report['folds']:\n            for key in ['inner_bundle', 'outer_bundle']:\n                fractions.append(fold[key]['effective_sample_fractions'][2])\n    print('Calibration seed, min/max full-weight ESS fraction:', seed, min(fractions), max(fractions))\nprint(protocol['limitations'])"]
    texts=[('markdown','# 橢圓軸長重加權驗證\n\n唐懷毅 P77151087，DAGM Class8。固定原AE、候選與姿態，只調整兩軸回歸權重。本Notebook預設只讀已完成紀錄，不訓練或讀取Test。'),('code',codes[0]),('code',codes[1]),
      ('markdown','## 過擬合範圍\n\n內層210／70選三個權重，外層280／70重配適後評分。權重只用各配適組的三折交叉預測殘差，測兩個分組種子，非兩次神經網路訓練。ESS限制樣本權重集中；350張驗證圖重複使用，仍有驗證過擬合風險。'),('code',codes[2]),
      ('markdown','## 重現\n\n附robust_geometry_v29.py、前置檢查、runner、獨立驗證及JSON內的模型參數，沒有新神經網路權重。完整重算需另建工作目錄，準備原Train快取、原模型與前輪依賴，再執行 python scripts/run_round29.py。影像及大型快取未附；完整交付QA使用原工作目錄與archive。\n\n[SciPy Cauchy形狀參考](https://docs.scipy.org/doc/scipy-1.16.1/reference/generated/scipy.optimize.least_squares.html)；這是一次交叉預測降權，不是完整迭代求解。')]
    def cell(kind,text,i):return dict(cell_type=kind,id=f'robust29-{i}',metadata={},source=text.splitlines(keepends=True),**(dict(execution_count=None,outputs=[]) if kind=='code' else {}))
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),cells=[cell(k,t,i) for i,(k,t) in enumerate(texts)])
    (SUB/'AD_HW2_Robust_Geometry.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
    (SUB/'README_Robust_Geometry.txt').write_text('第二十九輪橢圓軸長重加權驗證\n唐懷毅 P77151087\n\n'+conclusion+'\n主要流程只依內層選模；固定方法列不另挑勝者。本輪只用Train，Test比較維持五次，正式F1 0.885501。附補充報告、只讀結果Notebook、JSON回歸參數與獨立核對。沒有新神經網路訓練。大量影像及快取未附；重現請在新工作目錄準備原模型、資料及依賴。完整交付QA使用原工作目錄與archive。\n',encoding='utf-8')
    print('Created verified Round29 supplement.')


if __name__=='__main__':main()
