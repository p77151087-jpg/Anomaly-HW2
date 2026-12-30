"""Author a separate Feature AE report and read-only result Notebook after QA."""
from pathlib import Path
import json,hashlib
from docx import Document
from docx.shared import Inches,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_report import style_font,table,paragraph
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/optimization_v26';SUB=ROOT/'submission'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))

def tab(doc,head,rows,widths):
    t=table(doc,head,rows,widths)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs:r.font.size=Pt(10.5)

def main():
    v=read(DATA/'verification.json');assert v['passed'] and not v['official_test_loaded']
    assert v['input_protocol_sha256']==hashlib.sha256((DATA/'input_protocol.json').read_bytes()).hexdigest()
    keys=[(42,20261006),(42,20261016),(123,20261006),(123,20261016)]
    lookup={(x['arm'],x['training_seed'],x['fold_seed']):x for x in v['rows']};primary=[lookup['primary',*k] for k in keys]
    conclusion='通過內部採用條件，仍需新資料確認泛化。' if v['adopt_candidate'] else '未通過預先固定的採用條件，正式模型維持原 AE。'
    doc=Document();s=doc.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.top_margin=s.bottom_margin=Inches(.65);s.left_margin=s.right_margin=Inches(.75)
    for name,size in [('Normal',11),('Title',21),('Heading 1',14)]:style_font(doc.styles[name],size)
    f=doc.styles['Normal'].paragraph_format;f.line_spacing=1.10;f.space_after=Pt(6)
    f=doc.styles['Heading 1'].paragraph_format;f.keep_with_next=True;f.space_before=Pt(10);f.space_after=Pt(6)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.core_properties.title='AD HW2 Feature AE 驗證補充報告';doc.core_properties.author='唐懷毅'
    doc.add_paragraph('AD HW2 Feature AE 驗證補充報告','Title');paragraph(doc,'唐懷毅　P77151087　DAGM Class8　2026 年 10 月 15 日')
    paragraph(doc,'本輪固定原影像 encoder，只用正常圖訓練小型特徵 AE，比較局部特徵重建分數。'+conclusion)
    doc.add_heading('兩個初始化與兩組分折結果',1)
    tab(doc,['Pixel F1','42 A','42 B','123 A','123 B'],[[label,*[f"{lookup[arm,*k]['held_out']['f1']:.6f}" for k in keys]] for arm,label in [('0','原像素分數'),('1','像素 90% 加特徵 10%'),('2','純特徵分數'),('primary','內層選模流程')]],[5.6,3.05,3.05,3.05,3.05])
    paragraph(doc,'42／123 是新增特徵 AE 的初始化，原影像 encoder 全程相同。A／B 外層分折種子為 20261006／20261016；每欄彙總 350 張保留預測的像素計數。表格是 Train 內部 pixel F1，並非 image F1 或新的 Test。')
    paragraph(doc,'主要判斷只看內層選模，固定方法列作診斷。主要流程相對原模型的四次差值為 '+'、'.join(f"{x['difference_original']:+.6f}" for x in primary)+'。原像素對照須重現歷史逐圖混淆計數，不能依外層最高分挑方法。')
    doc.add_heading('正常特徵訓練與空間分數',1)
    paragraph(doc,'固定原 Compact AE 的 best.pt，取第二、三階段的 32 與 64 通道特徵，對齊為 128×128 的 96 通道特徵圖。每張正常訓練圖抽 512 個內部位置，共 800 張、409,600 個向量。通道均值與標準差僅由這些訓練向量估計，標準差下限 0.001。')
    paragraph(doc,'特徵 AE 為 96→48→16→48→96 的逐位置網路，共 10,960 個參數，LeakyReLU 0.2、線性輸出。使用 AdamW 0.001、weight decay 0.0001、batch 4096、FP32；固定第 20 epoch，不以驗證 F1 或 loss 挑 checkpoint。原 encoder 不計算梯度。')
    paragraph(doc,'將標準化特徵的通道平均平方誤差雙線性還原至 512×512 後開根號。只用原訓練正常圖前 128 張的 q99.9 比例校正尺度，再比較 0%、10% 或 100% 特徵分數。門檻 0.06、邊界 8 與原候選／幾何規則固定；通道統計與尺度擬合不使用保留圖。')
    paragraph(doc,'事後診斷：純特徵在兩個初始化各只產生 2、4 個候選，沒有候選接近真缺陷中心 10 像素內，因此無法配適幾何模型而輸出空遮罩。此診斷未參與選模。本實驗沿用既有 encoder，並非 DFR 完整重現。[1]')
    heading=doc.add_heading('過擬合與獨立核對',1);heading.paragraph_format.page_break_before=True
    tab(doc,['初始化 分折','相對原 AE','配對 95% 差值區間','最大配適差距','正常誤報'],[[f"{x['training_seed']} {'A' if x['fold_seed']==20261006 else 'B'}",f"{x['difference_original']:+.6f}",f"[{x['paired_original_95'][0]:+.5f}, {x['paired_original_95'][1]:+.5f}]",f"{x['maximum_fit_minus_held']:.5f}",f"{x['normal_false_images']} / 200"] for x in primary],[3,3.3,5.5,3.3,2.6])
    paragraph(doc,'外層五折每次 280 張配適、70 張保留；內層再分 210／70，選原像素、10% 混合或純特徵。以 280 張重配適選定方法的幾何模型後，外層 70 張只評分。同分優先原模型；弱標註只進入配適折，推論只接收影像特徵。')
    paragraph(doc,'採用條件事先固定：四組主要流程 F1 都提高 >0.003、影像配對 bootstrap 95% 差值下界 >0、各折配適減保留 F1 <0.10、正常特徵 MSE 差距比例 <0.10、正常誤報不增加。先全部通過才換內層種子 22620 確認。')
    tab(doc,['特徵 AE 初始化','訓練特徵 MSE','驗證特徵 MSE','驗證減訓練比例'],[[str(seed),f"{read(DATA/f'feature_seed{seed}/training_result.json')['clean_eval_training']['mse']:.8f}",f"{read(DATA/f'feature_seed{seed}/training_result.json')['clean_eval_validation_normal']['mse']:.8f}",f"{read(DATA/f'feature_seed{seed}/training_result.json')['eval_normal_mse_gap_ratio']:.3%}"] for seed in [42,123]],[3.7,4.1,4.1,5.8])
    paragraph(doc,'上述 MSE 是標準化特徵的重建誤差，不能直接和前幾輪的像素 MSE 比大小。訓練為 800 張、正常驗證為 200 張，每張抽 512 個位置；同一張圖的所有位置維持同一資料分組。')
    paragraph(doc,'同一批 350 張驗證圖已被多輪開發使用，兩組分折重疊；2,000 次影像配對 bootstrap 未包含整段調整歷史、折間依賴與選模變動。特徵重建差距小仍無法排除驗證過擬合。幾何模型使用弱橢圓標註，完整流程含監督學習。')
    paragraph(doc,f"已獨立核對 {v['components_recomputed']:,} 組特徵、{v['independent_held_masks_verified']:,} 次外層保留、{v['independent_inner_masks_verified']:,} 次內層與 {v['independent_fit_masks_verified']:,} 次配適遮罩。抽樣重播、通道統計、NumPy 特徵網路與 SciPy 分數公式、凍結權重、原模型逐圖計數及選模均通過。")
    paragraph(doc,'本輪未讀取官方 Test，累計比較維持五次。正式模型仍為原 AE，Test pixel F1 0.885501。新增權重、通道正規化參數與驗證紀錄已封裝；大量影像與重建快取未封裝。')
    paragraph(doc,'[1] Yang 等，DFR Deep Feature Reconstruction for Unsupervised Anomaly Segmentation，2020。https://arxiv.org/abs/2012.07122')
    doc.save(SUB/'AD_HW2_Feature_AE_唐懷毅_P77151087.docx')
    nb=read(SUB/'AD_HW2_FFL_AE.ipynb')
    for i,c in enumerate(nb['cells']):
        source=''.join(c['source']).replace('optimization_v25','optimization_v26').replace("protocol['ffl_settings']","protocol['settings']").replace('22520','22620')
        if c['cell_type']=='code':c['source']=source.splitlines(keepends=True);c['execution_count']=None;c['outputs']=[]
        c['id']=f'feature26-{i:02d}'
    nb['cells'][0]['source']=['# Feature AE 內部驗證\n\n唐懷毅 P77151087，DAGM Class8。固定原 encoder，訓練兩個 10,960 參數的局部特徵 AE；原像素、10% 混合與純特徵由內層選模，外層評分。預設只讀已完成紀錄。']
    nb['cells'][3]['source']=['## 過擬合與判斷範圍\n\n800 張正常圖訓練；每圖 512 個向量按原圖分組。正常統計與尺度只用訓練資料。固定20epochs，內層210／70選方法，外層280／70重配適後評分。特徵 MSE 不能與像素 MSE 直接比較，同一驗證池反覆使用仍有過擬合風險。固定方法最高分只供診斷。']
    nb['cells'][-1]['source']=['## 原始程式與重現\n\n附四個固定實驗程式、兩個 Feature AE last.pt、通道正規化檔、訓練與驗證紀錄。重訓需另建工作目錄，先建立原 AE、原 validation 殘差、前128張訓練正常重建快取及既有依賴，再執行 python scripts/run_round26.py。大量快取未封裝。預設結果展示不啟動訓練或 Test。完整交付 QA 依原工作目錄與 archive。\n\n[DFR 概念來源](https://arxiv.org/abs/2012.07122)']
    (SUB/'AD_HW2_Feature_AE.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
    (SUB/'README_Feature_AE.txt').write_text('第二十六輪 Feature AE 驗證\n唐懷毅 P77151087\n\n'+conclusion+'\n此輪只用官方 Train；Test 比較維持五次，正式 F1 0.885501。新增兩頁補充報告、只讀結果 Notebook、兩個特徵 AE 權重、.cache/feature_ae_v26/normalizer.json 及 JSON。大型快取未封裝，重訓需先在新工作目錄重建原模型與依賴；請保存原紀錄，不用 Test 選設定。完整 QA 使用原工作目錄與 archive。\n',encoding='utf-8')
    print('Created verified Round26 supplement.')
if __name__=='__main__':main()
