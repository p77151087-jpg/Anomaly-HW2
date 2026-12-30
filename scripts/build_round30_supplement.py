"""Create the measured Contractive AE training supplement and result Notebook."""
from pathlib import Path
import hashlib,json
from docx import Document
from docx.shared import Inches,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_report import style_font,table,paragraph

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/optimization_v30';SUB=ROOT/'submission'
read=lambda p:json.loads(p.read_text(encoding='utf-8'));NAMES=['FP32 MSE','較弱收縮','較強收縮'];DIRS=['fp32_mse','contractive_weak','contractive_strong']


def tab(doc,header,rows,widths):
    t=table(doc,header,rows,widths)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs:r.font.size=Pt(10.5)


def main():
    v=read(DATA/'verification.json');p=read(DATA/'input_protocol.json');assert v['passed'] and not v['official_test_loaded']
    assert v['input_protocol_sha256']==hashlib.sha256((DATA/'input_protocol.json').read_bytes()).hexdigest()
    lookup={(r['arm'],r['training_seed'],r['fold_seed']):r for r in v['rows']};keys=[(42,20261006),(42,20261016),(123,20261006),(123,20261016)];primary=[lookup['primary',*k] for k in keys]
    results={(seed,j):read(DATA/f'{DIRS[j]}_seed{seed}/training_result.json') for seed in [42,123] for j in range(3)}
    conclusion='通過內部採用條件，仍需新資料確認泛化。' if v['adopt_candidate'] else '未通過預先固定的採用條件，正式模型維持原 AE。'
    doc=Document();s=doc.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.top_margin=s.bottom_margin=Inches(.65);s.left_margin=s.right_margin=Inches(.75)
    for name,size in [('Normal',11),('Title',21),('Heading 1',14)]:style_font(doc.styles[name],size)
    fmt=doc.styles['Normal'].paragraph_format;fmt.line_spacing=1.10;fmt.space_after=Pt(6)
    fmt=doc.styles['Heading 1'].paragraph_format;fmt.keep_with_next=True;fmt.space_before=Pt(10);fmt.space_after=Pt(6)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.core_properties.title='AD HW2 收縮式自動編碼器驗證補充報告';doc.core_properties.author='唐懷毅'
    doc.add_paragraph('AD HW2 收縮式自動編碼器驗證','Title');paragraph(doc,'唐懷毅　P77151087　DAGM Class8　2026 年 10 月 16 日')
    paragraph(doc,'依課程講義第 15 頁的 Contractive AE 方向，訓練兩種收縮強度與同精度 MSE 對照，共六個新模型。'+conclusion)
    doc.add_heading('兩個訓練種子與兩組分折結果',1)
    values=[['原正式模型',*[f"{lookup['0',*k]['original_f1']:.6f}" for k in keys]]]
    values += [[NAMES[j],*[f"{lookup[str(j),*k]['held_out']['f1']:.6f}" for k in keys]] for j in range(3)]
    values += [['內層選模流程',*[f"{r['held_out']['f1']:.6f}" for r in primary]]]
    tab(doc,['Pixel F1','42 A','42 B','123 A','123 B'],values,[4.8,3.2,3.2,3.2,3.2])
    paragraph(doc,'42／123 是訓練種子；A／B 為外層分折 20261006／20261016。每欄彙總同一批 350 張 Train 保留預測的像素計數。主要判斷依內層選模；固定方法列只供診斷，不能由外層另挑勝者。')
    paragraph(doc,'主要流程相對 MSE 的四組差值為 '+'、'.join(f"{r['difference_matched']:+.6f}" for r in primary)+'，95% 差值下界均未大於零。42 B 正常誤報由 0 增至 2 張；兩種子強收縮的特徵變異比值均低於 0.25。')
    doc.add_heading('配對差值與配適差距',1)
    tab(doc,['種子 分折','相對原模型','相對 MSE','配對 95% 差值區間\n相對 MSE','最大配適差距'],[[f"{r['training_seed']} {'A' if r['fold_seed']==20261006 else 'B'}",f"{r['difference_original']:+.6f}",f"{r['difference_matched']:+.6f}",f"[{r['paired_matched_95'][0]:+.6f}, {r['paired_matched_95'][1]:+.6f}]",f"{r['maximum_fit_minus_held']:.5f}"] for r in primary],[2.6,3,3,5.4,3.6])
    h=doc.add_heading('收縮正則化與固定訓練條件',1);h.paragraph_format.page_break_before=True
    paragraph(doc,'沿用 518,129 參數的 Compact AE，沒有 skip、BatchNorm 或 dropout。800 張正常圖、512×512、batch 4、Adam 0.001，固定訓練 20 epochs；三種方法在每個種子使用相同初始化與影像順序，全部採 FP32 並停用 TF32。')
    paragraph(doc,'在 MSE 外加入編碼器對輸入的 Jacobian 平方範數，除以每張潛在特徵元素數。每次更新以一組獨立 Rademacher 正負一探針做 VJP 無偏估計，保留計算圖使正則項梯度回傳參數；沒有用有限差分代替訓練導數。[1]')
    paragraph(doc,f"強度只由既有 seed42 MSE 模型與前 32 張正常訓練圖校準，以其 MSE／Jacobian 比值乘 0.01 或 0.1。固定 lambda 為 {p['lambdas'][1]:.9g} 與 {p['lambdas'][2]:.9g}，兩個種子共用。校準未使用保留缺陷或 F1。")
    paragraph(doc,'推論沿用原 AE 加兩個固定去噪 AE 的 RMS3 殘差與既有幾何規則，只替換 Compact AE。沒有新分數縮放、融合比例或門檻；本輪使用未綁定的卷積權重，屬原論文概念改寫。')
    paragraph(doc,'[1] Rifai 等，Contractive Auto Encoders，ICML 2011。https://icml.cc/2011/papers/455_icmlpaper.pdf。原文評估特徵分類，本輪另測 DAGM 像素 F1。')
    doc.add_heading('分折評估與採用條件',1)
    paragraph(doc,'外層五折為 280／70，內層 210／70 選 MSE、較弱或較強收縮，同分優先 MSE。幾何模型只用各配適組弱標註，推論僅讀影像特徵。固定取第 20 輪，正常保留曲線不供挑 checkpoint。')
    paragraph(doc,'採用須四組都比原模型及 MSE 提升 >0.003，兩種配對 95% 差值下界 >0，配適減保留 F1 <0.10，正常 MSE 差距比例 <0.10，正常誤報不增加；所選模型特徵變異比值須在 0.25 至 4、解碼權重比值不超過 2。全部通過才換內層 23020 確認。')
    h=doc.add_heading('正常重建與特徵尺度診斷',1);h.paragraph_format.page_break_before=True
    diagnostic_rows=[]
    for seed in [42,123]:
        baseline=results[seed,0]['diagnostics']
        for j in range(3):
            r=results[seed,j];d=r['diagnostics']
            diagnostic_rows.append([f'{seed} {NAMES[j]}',f"{r['clean_eval_training']['mse']:.7f}",f"{r['clean_eval_validation_normal']['mse']:.7f}",f"{r['eval_normal_mse_gap_ratio']:.2%}",f"{d['latent_image_variance']/baseline['latent_image_variance']:.3f}",f"{d['decoder_weight_rms']/baseline['decoder_weight_rms']:.3f}",f"{d['jacobian_per_latent']/baseline['jacobian_per_latent']:.3f}"])
    tab(doc,['模型','訓練 MSE','保留 MSE','MSE 差距','特徵變異\n比值','解碼權重\n比值','Jacobian\n比值'],diagnostic_rows,[3.4,2.6,2.6,2,2.4,2.4,2.2])
    paragraph(doc,'MSE 為全部 800 張訓練與 200 張保留正常圖；其餘指標用前 32 張訓練圖及固定四探針，與同種子 MSE 比較。每輪曲線僅取兩側前 32 張。Jacobian 下降也可能源自特徵縮放，因此另查跨影像特徵變異及解碼權重。')
    sensitivity=[]
    for seed in [42,123]:
        b=results[seed,0]['diagnostics']
        for j in [1,2]:
            d=results[seed,j]['diagnostics'];ratio=(d['jacobian_per_latent']/b['jacobian_per_latent'])/(d['latent_image_variance']/b['latent_image_variance'])
            sensitivity.append(f'{seed} {NAMES[j]} {ratio:.3f}')
    paragraph(doc,'Jacobian 比值再除以特徵變異比值，得到 '+ '、'.join(sensitivity)+'。此描述性尺度診斷接近 1 時，與整體特徵縮放相容；不能單憑原始 Jacobian 下降宣稱學到更好的特徵，也不據此重選模型。')
    paragraph(doc,'同一批 350 張驗證圖已被多輪使用，兩組分折重疊；bootstrap 未納入調參歷史與折間依賴。以上檢查不能排除驗證過擬合或所有特徵縮放。完整流程含弱標註幾何學習，仍需新資料確認泛化。')
    paragraph(doc,f"已核對六個模型的初始化、20 輪順序與探針種子、正常 MSE、Jacobian 與特徵診斷；重算 {v['components_recomputed']:,} 組候選特徵、{v['independent_held_masks_verified']:,} 次外層、{v['independent_inner_masks_verified']:,} 次內層及 {v['independent_fit_masks_verified']:,} 次配適遮罩。所有獨立檢查通過；校準係數以相對誤差 3e-6 核對，原稽核與數值修正版均保留。")
    paragraph(doc,'本輪未讀官方 Test，累計比較維持五次。正式 Test pixel F1 仍為 0.885501。附六個新模型權重與完整驗證 JSON；大型影像與殘差快取未附。')
    doc.save(SUB/'AD_HW2_Contractive_AE_唐懷毅_P77151087.docx')
    codes=["from pathlib import Path\nimport json, hashlib\nROOT = Path.cwd()\nif not (ROOT / 'results/optimization_v30/verification.json').exists() and (ROOT.parent / 'results/optimization_v30/verification.json').exists():\n    ROOT = ROOT.parent\nDATA = ROOT / 'results/optimization_v30'\nread = lambda p: json.loads(p.read_text(encoding='utf-8'))\nverification = read(DATA / 'verification.json')\nprotocol = read(DATA / 'input_protocol.json')\nassert verification['passed'] and not verification['official_test_loaded']\nassert verification['input_protocol_sha256'] == hashlib.sha256((DATA / 'input_protocol.json').read_bytes()).hexdigest()\nprint(json.dumps(protocol['settings'], ensure_ascii=False, indent=2))\nprint('Fixed coefficients:', protocol['lambdas'])",
      "for row in verification['rows']:\n    print(json.dumps(row, ensure_ascii=False))",
      "print('Adopt candidate:', verification['adopt_candidate'])\nprint('Official Test accessed:', verification['official_test_loaded'])\nfor seed in [42, 123]:\n    for name in ['fp32_mse', 'contractive_weak', 'contractive_strong']:\n        result = read(DATA / f'{name}_seed{seed}/training_result.json')\n        print(seed, name, result['clean_eval_training'], result['clean_eval_validation_normal'], result['eval_normal_mse_gap_ratio'], result['diagnostics'])\nprint(protocol['limitations'])"]
    texts=[('markdown','# 收縮式自動編碼器驗證\n\n唐懷毅 P77151087，DAGM Class8。六個新模型以正常圖訓練；本Notebook只讀已完成的結果，不重新訓練或讀取Test。'),('code',codes[0]),('code',codes[1]),
      ('markdown','## 過擬合與縮放限制\n\n同架構、同初始化、同資料順序，三組均為FP32／固定20epochs。兩個強度只用正常訓練圖校準；內層210／70選方法，外層280／70評分。特徵變異和decoder尺度可檢查明顯塌縮，但不能排除所有縮放或驗證過擬合。350張圖已反覆使用。'),('code',codes[2]),
      ('markdown','## 重現\n\n附contractive_v30.py、前置數學檢查、runner、獨立驗證及六個last.pt。訓練使用Rademacher VJP估計encoder Jacobian，不是有限差分一致性loss。完整重算需在另建工作目錄準備原Train、快取與前輪模型依賴，再執行 python scripts/run_round30_verified.py。大型快取未附；完整交付QA使用原工作目錄與archive。原校準係數的完全相等檢查過嚴，請用 run_round30_verified.py 及所附數值稽核修正版；訓練設定與採用門檻未修改。\n\n[ICML2011原始概念](https://icml.cc/2011/papers/455_icmlpaper.pdf)。這是未綁定權重的卷積AE改寫，不是原論文重現。')]
    def cell(kind,text,i):return dict(cell_type=kind,id=f'contractive30-{i}',metadata={},source=text.splitlines(keepends=True),**(dict(execution_count=None,outputs=[]) if kind=='code' else {}))
    n=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),cells=[cell(k,t,i) for i,(k,t) in enumerate(texts)])
    (SUB/'AD_HW2_Contractive_AE.ipynb').write_text(json.dumps(n,ensure_ascii=False,indent=2),encoding='utf-8')
    (SUB/'README_Contractive_AE.txt').write_text('第三十輪收縮式AE訓練與驗證\n唐懷毅 P77151087\n\n'+conclusion+'\n本輪只用Train；同精度MSE、較弱與較強收縮，各兩個種子、固定20epochs，共六個新模型。主要判斷依內層選模；固定方法只作診斷。Test比較維持五次，正式F1 0.885501。附補充報告、只讀結果Notebook、六個權重與JSON。大量影像與殘差快取未附；重現請另建工作目錄準備原模型、資料及依賴，完整交付QA使用原工作目錄與archive。原校準係數的完全相等檢查過嚴，請用 run_round30_verified.py 及所附數值稽核修正版；訓練設定與採用門檻未修改。\n',encoding='utf-8')
    print('Created verified Round30 supplement.')


if __name__=='__main__':main()
