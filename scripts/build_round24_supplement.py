"""Create a validation supplement only from independently verified SSIM experiments."""
from pathlib import Path
import json,hashlib
from docx import Document
from docx.shared import Inches,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_report import style_font,table,paragraph
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/optimization_v24';OUT=ROOT/'submission'
DOCX=OUT/'AD_HW2_SSIM_AE_唐懷毅_P77151087.docx';NB=OUT/'AD_HW2_SSIM_AE.ipynb'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def tab(doc,headers,rows,widths):
    t=table(doc,headers,rows,widths)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for run in p.runs:run.font.size=Pt(10.5)
def cell(kind,text):
    c=dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
    if kind=='code':c.update(execution_count=None,outputs=[])
    return c
def main():
    v=read(DATA/'verification.json');assert v['passed'];p=read(DATA/'input_protocol.json')
    rows=v['rows'];keys=[(42,20261006),(42,20261016),(123,20261006),(123,20261016)];lookup={(x['arm'],x['training_seed'],x['fold_seed']):x for x in rows}
    primary=[lookup['primary',*k] for k in keys]
    conclusion='通過預先固定的內部驗證條件，仍需新資料確認泛化。' if v['adopt_candidate'] else '未通過預先固定的採用條件，保留原 AE 正式模型。'
    doc=Document();s=doc.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.top_margin=s.bottom_margin=Inches(.65);s.left_margin=s.right_margin=Inches(.75)
    for name,size in [('Normal',11),('Title',21),('Heading 1',14),('Heading 2',12)]:style_font(doc.styles[name],size)
    f=doc.styles['Normal'].paragraph_format;f.line_spacing=1.12;f.space_after=Pt(6)
    for name in ['Heading 1','Heading 2']:
        f=doc.styles[name].paragraph_format;f.keep_with_next=True;f.space_before=Pt(10);f.space_after=Pt(6)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.core_properties.title='AD HW2 SSIM AE 驗證補充報告';doc.core_properties.author='唐懷毅'
    doc.add_paragraph('AD HW2 SSIM AE 驗證補充報告','Title');paragraph(doc,'唐懷毅　P77151087　DAGM Class8　2026 年 10 月 13 日')
    paragraph(doc,'本輪用官方 Train 內部驗證 SSIM 訓練與異常分數。'+conclusion)
    doc.add_heading('兩個初始化與兩組分折結果',level=1)
    labels=['匹配 MSE 對照','只改 SSIM 訓練','只加 SSIM 分數','SSIM 訓練與分數','內層選模流程']
    arms=['0','1','2','3','primary']
    tab(doc,['Pixel F1','42 A','42 B','123 A','123 B'],[
        ['原 AE',*[f"{x['original_f1']:.6f}" for x in primary]],
        *[[label,*[f"{lookup[arm,*k]['held_out']['f1']:.6f}" for k in keys]] for label,arm in zip(labels,arms)]],[5.7,3,3,3,3])
    paragraph(doc,'42／123 是 AE 初始化種子；A／B 是外層分折種子 20261006／20261016。每欄皆彙總 350 張保留預測的像素混淆計數，不是整張影像的 image F1。')
    paragraph(doc,'四個固定方法列作診斷，主要判斷只看內層選模流程。相對原 AE 的四次差值為 '+ '、'.join(f"{x['difference_original']:+.6f}" for x in primary)+'。沒有依外層最高分挑一個方法當成可靠提升。')
    doc.add_heading('方法與正常資料訓練',level=1)
    paragraph(doc,'沿用相同 Compact AE、800 張正常訓練影像、Adam、batch size 4 與 AMP。新增損失為 MSE 加 0.1 倍 DSSIM；DSSIM 為 SSIM 的局部結構差異。相同初始化與每 epoch 的批次顺序均與第十二輪零 Dropout MSE 對照核對。'.replace('顺','順'))
    paragraph(doc,'固定第 20 epoch，不用缺陷 F1 或驗證 loss 選 checkpoint。SSIM 採 11×11 Gaussian 視窗、sigma 1.5、反射邊界，C1 為 0.0001、C2 為 0.0009，所有矩計算使用 FP32。[1]')
    paragraph(doc,'分數對照保留原 RMS 殘差；新分數以 90% 原分數加 10% 三個重建圖的平均 DSSIM。只用原 800 張訓練正常圖中的前 128 張估計尺度，門檻 0.06 與候選規則固定。這是論文概念的混合損失改寫，非原論文完整重現。')
    h=doc.add_heading('過擬合與獨立核對',level=1);h.paragraph_format.page_break_before=True
    tab(doc,['初始化 分折','相對原 AE','配對 95% 差值區間','最大配適差距','正常誤報'],[
        [f"{x['training_seed']} {'A' if x['fold_seed']==20261006 else 'B'}",f"{x['difference_original']:+.6f}",f"[{x['paired_original_95'][0]:+.5f}, {x['paired_original_95'][1]:+.5f}]",f"{x['maximum_fit_minus_held']:.5f}",f"{x['normal_false_images']} / 200"] for x in primary],[3,3.3,5.5,3.3,2.6])
    paragraph(doc,'每組外層五折，280 張配適與 70 張保留。內層再將 280 張分成 210 張配適、70 張選四個方法；選定後以 280 張重配適幾何模型，外層 70 張只評分。弱標註只進入配適折，推論只接收抽出的影像特徵。')
    paragraph(doc,'採用條件事先固定：四個初始化／分折組合相對匹配 MSE 與原 AE 的 F1 都提高 >0.003，兩個配對 95% 下界皆 >0；各折配適減保留 F1 <0.10，正常重建 MSE 差距比例 <0.10，正常誤報不增加。先通過才再換內層分割種子確認。')
    tab(doc,['SSIM AE 初始化','正常訓練 MSE','正常驗證 MSE','驗證減訓練的比例'],[
        [str(seed),f"{read(DATA/f'ssim_seed{seed}/training_result.json')['clean_eval_training']['mse']:.8f}",f"{read(DATA/f'ssim_seed{seed}/training_result.json')['clean_eval_validation_normal']['mse']:.8f}",f"{read(DATA/f'ssim_seed{seed}/training_result.json')['eval_normal_mse_gap_ratio']:.3%}"] for seed in [42,123]],[3.7,4.1,4.1,5.8])
    paragraph(doc,'相同 350 張驗證影像已被多輪開發使用，兩組分折彼此重疊。2,000 次影像配對 bootstrap 沒有包含整段調整歷史、折間依賴與選模變動；結果不能證明完全沒有 overfitting。幾何模型使用 Train 弱橢圓標註，因此整體不是完全無監督。')
    paragraph(doc,f"已獨立繪製核對 {v['independent_held_masks_verified']:,} 次外層保留、{v['independent_inner_masks_verified']:,} 次內層選模與 {v['independent_fit_masks_verified']:,} 次配適遮罩；重新抽取 {v['components_recomputed']:,} 組影像特徵。匹配 MSE 與原模型的逐圖基準、正常尺度重算、SSIM 獨立公式、權重與標註移除均通過。")
    paragraph(doc,'本輪阻擋官方 Test 影像與標註讀取，官方 Test 比較次數維持五次。正式成績仍為原模型 Test pixel F1 0.885501；上述表格是 Train 的保留驗證，不是新的 Test 成績。')
    paragraph(doc,'[1] Bergmann 等，Improving Unsupervised Defect Segmentation by Applying Structural Similarity To Autoencoders，2019。https://arxiv.org/abs/1807.02011')
    doc.save(DOCX)
    cells=[cell('markdown','# SSIM AE 兩因素內部驗證\n\n唐懷毅 P77151087，DAGM Class8。這份補充 Notebook 預設只讀已完成紀錄。新增兩個正常資料 AE，匹配 MSE 訓練對照，內層選四種損失／分數组合，外層評分。官方 Test 次數維持五次。'.replace('组合','組合')),
        cell('code',"from pathlib import Path\nimport json, hashlib\nROOT = Path.cwd()\nif not (ROOT / 'results/optimization_v24/verification.json').exists() and (ROOT.parent / 'results/optimization_v24/verification.json').exists():\n    ROOT = ROOT.parent\nDATA = ROOT / 'results/optimization_v24'\nread = lambda p: json.loads(p.read_text(encoding='utf-8'))\nsha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()\nverified = read(DATA / 'verification.json')\nprotocol = read(DATA / 'input_protocol.json')\nassert verified['passed'] and not verified['official_test_loaded']\nassert verified['input_protocol_sha256'] == sha(DATA / 'input_protocol.json')\nfor name, digest in verified['source_sha256'].items():\n    assert sha(ROOT / name) == digest, name\nprint('Verified frozen source and protocol identity. No training or Test evaluation ran.')\n"),
        cell('code',"for row in verified['rows']:\n    print(row['arm'], row['training_seed'], row['fold_seed'], 'F1', row['held_out']['f1'], 'difference from original', row['difference_original'])\nprint('Adoption gate:', verified['adopt_candidate'])\n"),
        cell('markdown','## 過擬合檢查\n\n固定第 20 epoch、相同初始化與批次順序。內層 210／70 選方法，外層 280／70 配適後評分。只以主要選模流程的四次結果判斷，固定方法最高分僅作診斷。相同驗證池仍反覆使用，不能視為新資料或完全無過擬合。'),
        cell('code',"for row in verified['rows']:\n    if row['arm'] == 'primary':\n        print(row['training_seed'], row['fold_seed'], row['paired_matched_95'], row['paired_original_95'], 'fit gap', row['maximum_fit_minus_held'], 'normal false images', row['normal_false_images'])\nfor row in verified['training_audit']:\n    print(row)\nprint(verified['limitations'])\n"),
        cell('markdown','## 原始程式與重訓\n\n提交 ZIP 附四個固定實驗程式、兩個 SSIM AE 的 last.pt、批次雜湊與所有驗證 JSON。要從頭重訓，請另建工作目錄並保存原紀錄，依序建立原 AE／第十二輪 MSE 對照與正常重建快取，再執行 python scripts/run_round24.py。重建快取未封裝，重現完整核對需建立相同資料與環境。不要覆寫既有紀錄或用 Test 調參。[方法來源](https://arxiv.org/abs/1807.02011)')]
    for i,c in enumerate(cells):c['id']=f'ssim24-{i:02d}'
    NB.write_text(json.dumps(dict(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}},nbformat=4,nbformat_minor=5),ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'README_SSIM_AE.txt').write_text('第二十四輪 SSIM AE 訓練與分數驗證\n唐懷毅 P77151087\n\n'+conclusion+'\n新增 AD_HW2_SSIM_AE_唐懷毅_P77151087.docx 和 AD_HW2_SSIM_AE.ipynb，主報告與既有 Test 補充保留。此輪全部為官方 Train 內部驗證，官方 Test 累計維持五次，正式模型仍為第四輪原 AE。\n\nNotebook 預設只展示已完成 JSON，沒有神經訓練或 Test 推論。ZIP 附新 last.pt 與固定程式。從頭重現需先建立既有 AE、第十二輪 p0 MSE 對照、原 validation 殘差與前128張原訓練正常圖的重建快取；ML 快取未封裝。請在新工作目錄重建並保存原始結果，不用 Test 搜尋設定。完整交付 QA 依原工作目錄與 archive 備份執行。\n',encoding='utf-8')
    print('Created Round24 separate report and read-only Notebook.')
if __name__=='__main__':main()
