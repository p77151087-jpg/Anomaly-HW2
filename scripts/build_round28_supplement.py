"""Write a measured masked-AE supplement and a read-only results Notebook."""
from pathlib import Path
import hashlib,json
from docx import Document
from docx.shared import Inches,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_report import style_font,table,paragraph
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/optimization_v28';SUB=ROOT/'submission'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))

def tab(doc,header,rows,widths):
    t=table(doc,header,rows,widths)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for r in p.runs:r.font.size=Pt(10.5)

def main():
    v=read(DATA/'verification.json');assert v['passed'] and not v['official_test_loaded']
    assert v['input_protocol_sha256']==hashlib.sha256((DATA/'input_protocol.json').read_bytes()).hexdigest()
    keys=[(42,20261006),(42,20261016),(123,20261006),(123,20261016)];lookup={(r['arm'],r['training_seed'],r['fold_seed']):r for r in v['rows']};primary=[lookup['primary',*k] for k in keys]
    conclusion='通過內部採用條件，仍需新資料確認泛化。' if v['adopt_candidate'] else '未通過預先固定的採用條件，正式模型維持原 AE。'
    doc=Document();s=doc.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.top_margin=s.bottom_margin=Inches(.65);s.left_margin=s.right_margin=Inches(.75)
    for name,size in [('Normal',11),('Title',21),('Heading 1',14)]:style_font(doc.styles[name],size)
    fmt=doc.styles['Normal'].paragraph_format;fmt.line_spacing=1.10;fmt.space_after=Pt(6)
    fmt=doc.styles['Heading 1'].paragraph_format;fmt.keep_with_next=True;fmt.space_before=Pt(10);fmt.space_after=Pt(6)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.core_properties.title='AD HW2 遮罩補圖 AE 驗證補充報告';doc.core_properties.author='唐懷毅'
    doc.add_paragraph('AD HW2 遮罩補圖 AE 驗證','Title');paragraph(doc,'唐懷毅　P77151087　DAGM Class8　2026 年 10 月 15 日')
    paragraph(doc,'以正常圖訓練遮罩補圖 AE。'+conclusion)
    doc.add_heading('兩個訓練種子與兩組分折結果',1)
    tab(doc,['Pixel F1','42 A','42 B','123 A','123 B'],[[label,*[f"{lookup[arm,*k]['held_out']['f1']:.6f}" for k in keys]] for arm,label in [('0','原正式模型'),('1','同初始化 MSE 對照'),('2','補圖取代原 AE'),('3','原分數 90% 加補圖 10%'),('primary','內層選模流程')]],[5.6,3.05,3.05,3.05,3.05])
    paragraph(doc,'42／123 是訓練種子，A／B 為外層分折 20261006／20261016。每欄彙總同一批 350 張 Train 內部保留預測的像素計數，並非 image F1 或新的 Test。主要判斷只看內層選模，固定方法列作診斷。')
    explanation='主要流程相對原模型的四次差值為 '+'、'.join(f"{r['difference_original']:+.6f}" for r in primary)+'。'
    positive=[r for r in primary if r['difference_original']>0]
    if positive and all(all(j<2 for j in r['selected_indices']) for r in positive):explanation+='較高的一組只選原模型或 MSE 對照，不能歸因於補圖。'
    paragraph(doc,explanation)
    doc.add_heading('正常訓練與遮罩推論',1)
    paragraph(doc,'Compact AE 共 518,129 參數；800 張正常圖、512×512、Adam 0.001、batch 4、AMP，固定 20 epochs。MSE 對照沿用第 12 輪 p0，架構、初始化及資料順序相同。16×16 格隨機相位與 0 至 15 像素位移遮住 25%，填 0.5；只計隱藏位置 MSE，不依驗證 loss 或 F1 選 checkpoint。')
    paragraph(doc,'推論以四個互補相位覆蓋全部像素，各像素只取被遮住時的預測；位移 0／0 與 8／8 的兩張補圖平均，共八次前向計算。檢查確認每組恰好遮住每像素一次，且隱藏目標不進入該次輸入。')
    paragraph(doc,'補圖殘差取代原 AE 在既有三模型 agreement 中的位置，經 RMS3 後，以前 128 張訓練正常圖的 q99.9 對齊原尺度，另測原分數 90% 加補圖 10%。既有去噪模型、門檻 0.06、邊界 8 及候選與幾何規則固定。')
    h=doc.add_heading('過擬合控制與獨立核對',1);h.paragraph_format.page_break_before=True
    tab(doc,['訓練 分折','相對原 AE','配對 95% 差值區間','最大配適差距','正常誤報'],[[f"{r['training_seed']} {'A' if r['fold_seed']==20261006 else 'B'}",f"{r['difference_original']:+.6f}",f"[{r['paired_original_95'][0]:+.5f}, {r['paired_original_95'][1]:+.5f}]",f"{r['maximum_fit_minus_held']:.5f}",f"{r['normal_false_images']} / 200"] for r in primary],[3,3.3,5.5,3.3,2.6])
    paragraph(doc,'外層五折為 280 張配適、70 張保留，內層 210／70 選四種方法，再於 280 張重配適後評外層 70 張。同分優先原方法；弱標註只供配適，推論只讀影像特徵，兩對照須重現歷史逐圖計數。')
    paragraph(doc,'採用條件事先固定：四組主要流程相對原模型及 MSE 對照都提升 >0.003，兩種配對 95% 差值下界 >0，各折配適減保留 F1 <0.10，正常重建 MSE 差距比例 <0.10，正常誤報不增加。全部通過才換內層種子 22820 確認。')
    tab(doc,['訓練種子','正常訓練 MSE','正常保留 MSE','保留減訓練比例'],[[str(seed),f"{read(DATA/f'inpaint_seed{seed}/training_result.json')['inpaint_eval_training']['mse']:.8f}",f"{read(DATA/f'inpaint_seed{seed}/training_result.json')['inpaint_eval_validation_normal']['mse']:.8f}",f"{read(DATA/f'inpaint_seed{seed}/training_result.json')['eval_normal_mse_gap_ratio']:.3%}"] for seed in [42,123]],[3,4.4,4.4,5.8])
    paragraph(doc,'逐 epoch 曲線固定使用各前 32 張訓練與保留正常圖；上表為最後全部 800 張訓練與 200 張保留正常圖，兩側皆用相同八次補圖推論。這不是直接輸入完整影像的重建 MSE，不能據此與舊模型 loss 比高低。')
    paragraph(doc,'同一批 350 張驗證圖已被多輪使用，兩組分折也重疊。2,000 次影像配對 bootstrap 未包含整段調參歷史、折間依賴與選模變動。正常圖差距小仍不能排除驗證過擬合；幾何模型使用弱橢圓標註，完整流程含監督學習。')
    paragraph(doc,f"已獨立核對 {v['components_recomputed']:,} 組特徵、{v['independent_held_masks_verified']:,} 次外層保留、{v['independent_inner_masks_verified']:,} 次內層與 {v['independent_fit_masks_verified']:,} 次配適遮罩。遮罩推論、20 輪資料及遮罩抽樣雜湊、正常 MSE、殘差快取、尺度、對照與選模均通過。")
    paragraph(doc,'本輪未讀官方 Test，累計比較維持五次。正式模型仍為原 AE，Test pixel F1 0.885501。附兩個補圖 AE 權重與完整驗證紀錄；大量影像及殘差快取未封裝。')
    paragraph(doc,'[1] Zavrtanik 等，RIAD，2021。https://doi.org/10.1016/j.patcog.2020.107706。本輪架構、遮罩、損失及推論流程為補圖概念改寫，並非完整重現。')
    doc.save(SUB/'AD_HW2_Inpaint_AE_唐懷毅_P77151087.docx')
    code=["from pathlib import Path\nimport json, hashlib\nROOT = Path.cwd()\nif not (ROOT / 'results/optimization_v28/verification.json').exists() and (ROOT.parent / 'results/optimization_v28/verification.json').exists():\n    ROOT = ROOT.parent\nDATA = ROOT / 'results/optimization_v28'\nread = lambda p: json.loads(p.read_text(encoding='utf-8'))\nverification = read(DATA / 'verification.json')\nprotocol = read(DATA / 'input_protocol.json')\nassert verification['passed'] and not verification['official_test_loaded']\nassert verification['input_protocol_sha256'] == hashlib.sha256((DATA / 'input_protocol.json').read_bytes()).hexdigest()\nprint(json.dumps(protocol['settings'], ensure_ascii=False, indent=2))",
      "for row in verification['rows']:\n    print(json.dumps(row, ensure_ascii=False))",
      "print('Adopt candidate:', verification['adopt_candidate'])\nprint('Official Test accessed:', verification['official_test_loaded'])\nfor seed in [42,123]:\n    result = read(DATA / f'inpaint_seed{seed}/training_result.json')\n    print(seed, result['inpaint_eval_training'], result['inpaint_eval_validation_normal'], result['eval_normal_mse_gap_ratio'])\nprint(protocol['limitations'])"]
    def cell(kind,text,i):return dict(cell_type=kind,id=f'inpaint28-{i}',metadata={},source=text.splitlines(keepends=True),**(dict(execution_count=None,outputs=[]) if kind=='code' else {}))
    texts=[('markdown','# 遮罩補圖 AE 內部驗證\n\n唐懷毅 P77151087，DAGM Class8。800張正常圖、同初始化Compact AE、固定20epochs。預設只讀已完成紀錄，不訓練或讀取Test。'),('code',code[0]),('code',code[1]),
      ('markdown','## 過擬合範圍\n\n內層210／70選四個方法，外層280／70重配適後評分。正常圖訓練與保留均用八次遮罩推論評估；其MSE與無遮罩AE不可直接比較。350張驗證圖已多次使用，兩組分折並非獨立資料，仍有驗證過擬合風險。'),('code',code[2]),
      ('markdown','## 重現\n\n附inpaint_v28.py、前置檢查、runner、獨立驗證與兩個last.pt。重新訓練需另建工作目錄，準備原Train資料、AE及去噪殘差、正常校正快取和保留的前輪依賴，再執行 python scripts/run_round28.py。大型快取未附，完整交付QA使用原工作目錄與archive。\n\n[RIAD概念來源](https://doi.org/10.1016/j.patcog.2020.107706)；這是作業改寫，不是完整重現。')]
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),cells=[cell(k,t,i) for i,(k,t) in enumerate(texts)])
    (SUB/'AD_HW2_Inpaint_AE.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
    (SUB/'README_Inpaint_AE.txt').write_text('第二十八輪遮罩補圖AE驗證\n唐懷毅 P77151087\n\n'+conclusion+'\n本輪只用官方Train；Test比較維持五次，正式F1 0.885501。附補充報告、只讀結果Notebook、兩個補圖AE權重與JSON。這是RIAD概念改寫，不是完整重現。大量影像與殘差快取未附；重現請在新工作目錄準備原模型、資料及依賴，不覆寫歷史紀錄。完整交付QA使用原工作目錄與archive。\n',encoding='utf-8')
    print('Created audited Round28 supplement.')
if __name__=='__main__':main()
