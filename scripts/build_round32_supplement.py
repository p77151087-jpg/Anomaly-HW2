"""Create measured multiscale gradient AE supplement and read-only Notebook."""
from pathlib import Path
import hashlib,json
from docx import Document
from docx.shared import Inches,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_report import style_font,table,paragraph
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/optimization_v32';SUB=ROOT/'submission';RETAINED=ROOT/'results/optimization_v30'
read=lambda p:json.loads(p.read_text(encoding='utf-8'));NAMES=['FP32 MSE 對照','弱梯度損失','強梯度損失'];DIRS=['fp32_mse','gradient_weak','gradient_strong']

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
    results={(seed,j):read((RETAINED if j==0 else DATA)/f'{DIRS[j]}_seed{seed}/training_result.json') for seed in [42,123] for j in range(3)}
    diagnostics={}
    for seed in [42,123]:
        diagnostics[seed,0]=read(DATA/f'control_diagnostics_{seed}.json')
        for j in [1,2]:diagnostics[seed,j]=dict(training=results[seed,j]['diagnostics'],held=results[seed,j]['held_gradient_diagnostics'])
    conclusion='通過內部採用條件，仍需新資料確認泛化。' if v['adopt_candidate'] else '未通過預先固定的採用條件，正式模型維持原 AE。'
    doc=Document();s=doc.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.top_margin=s.bottom_margin=Inches(.65);s.left_margin=s.right_margin=Inches(.75)
    for name,size in [('Normal',11),('Title',21),('Heading 1',14)]:style_font(doc.styles[name],size)
    fmt=doc.styles['Normal'].paragraph_format;fmt.line_spacing=1.10;fmt.space_after=Pt(6)
    fmt=doc.styles['Heading 1'].paragraph_format;fmt.keep_with_next=True;fmt.space_before=Pt(10);fmt.space_after=Pt(6)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.core_properties.title='AD HW2 多尺度梯度重建驗證補充報告';doc.core_properties.author='唐懷毅'
    doc.add_paragraph('AD HW2 多尺度梯度重建驗證','Title');paragraph(doc,'唐懷毅　P77151087　DAGM Class8　2026 年 10 月 16 日')
    paragraph(doc,'本輪測試正常圖訓練的 AE 加入多尺度梯度損失，檢查紋理邊緣重建能否改善 pixel F1。兩種強度、兩個種子共四個新模型，與第 30 輪兩個固定 FP32 MSE 對照比較。'+conclusion)
    doc.add_heading('兩個訓練種子與兩組分折結果',1)
    values=[['原正式模型',*[f"{lookup['0',*k]['original_f1']:.6f}" for k in keys]]]
    values += [[NAMES[j],*[f"{lookup[str(j),*k]['held_out']['f1']:.6f}" for k in keys]] for j in range(3)]
    values += [['內層選模流程',*[f"{r['held_out']['f1']:.6f}" for r in primary]]]
    tab(doc,['Pixel F1','42 A','42 B','123 A','123 B'],values,[4.8,3.2,3.2,3.2,3.2])
    paragraph(doc,'42／123 為訓練種子；A／B 是外層分折 20261006／20261016。每欄彙總同一批 350 張 Train 保留預測的像素計數。主要判斷依內層選模；固定強度只供診斷，不能由外層另挑勝者。')
    paragraph(doc,'主要流程相對同精度 MSE 的四組 F1 差值為 '+'、'.join(f"{r['difference_matched']:+.6f}" for r in primary)+'；相對原正式模型為 '+'、'.join(f"{r['difference_original']:+.6f}" for r in primary)+'。')
    doc.add_heading('配對差值與配適差距',1)
    tab(doc,['種子 分折','正常誤報張數\n新／MSE／原','配對 95% 差值區間\n相對 FP32 MSE','最大配適差距'],[[f"{r['training_seed']} {'A' if r['fold_seed']==20261006 else 'B'}",f"{r['normal_false_images']} / {r['matched_normal_false_images']} / {r['original_normal_false_images']}",f"[{r['paired_matched_95'][0]:+.6f}, {r['paired_matched_95'][1]:+.6f}]",f"{r['maximum_fit_minus_held']:.5f}"] for r in primary],[3,4.2,6.6,4])
    h=doc.add_heading('多尺度梯度損失與公平對照',1);h.paragraph_format.page_break_before=True
    paragraph(doc,'沿用 518,129 個參數的 Compact AE，沒有 skip、BatchNorm 或 dropout。保留架構與推論方式，只在正常圖訓練時新增梯度重建項，與先前 SSIM、頻域損失及 VAE 分開比較。')
    paragraph(doc,'先計算重建減原圖的誤差圖，在原尺寸、平均池化 2 倍及 4 倍三個尺度，分別套用水平與垂直 Sobel 濾波。3×3 核除以 8，邊界採反射補值；兩方向平方誤差取平均後，再等權平均三個尺度。')
    paragraph(doc,'這相當於比較帶正負方向的重建梯度與原圖梯度。常數亮度偏移的梯度為零，因此仍保留像素 MSE。本輪採 Sobel 平方差，與原始影片預測研究的絕對梯度差公式不同，是梯度重建概念的改寫。[1]')
    paragraph(doc,f"損失為 MSE 加權梯度項。只由既有 seed42 FP32 MSE 模型與前 32 張正常訓練圖，計算 MSE／梯度誤差比值，再乘 0.05 或 0.20。固定 lambda 為 {p['lambdas'][1]:.9g}、{p['lambdas'][2]:.9g}，兩個種子共用；校準不讀缺陷 F1。")
    paragraph(doc,'四個新模型只用 800 張正常 Train 圖，512×512、batch 4、Adam 0.001、FP32 並停用 TF32，固定 20 epochs。每個種子與既有 MSE 對照使用相同初始化與影像順序；沒有重訓對照、提早停止或挑較佳 checkpoint。')
    paragraph(doc,'推論沿用三個 AE 的 RMS3 殘差一致性分數，只替換 Compact 成員；去噪成員、門檻、擷取規則與幾何設定皆固定。沒有新增分數縮放或融合比例。')
    paragraph(doc,'[1] Mathieu 等，Deep multi scale video prediction beyond mean square error，ICLR 2016。https://arxiv.org/abs/1511.05440。該研究並非 DAGM 異常偵測結果，不能推定本輪 F1 會提升。')
    doc.add_heading('分折與採用條件',1)
    paragraph(doc,'外層五折為 280／70，內層 210／70 選 MSE、弱梯度或強梯度，同分優先 MSE。幾何模型只用配適組弱標註，推論不讀標註。四組須皆比兩種對照提升 >0.003、兩種配對 95% 差值下界 >0、最大配適減保留 F1 <0.10，且正常誤報不增加。正常 MSE 與梯度誤差的保留／訓練落差比例皆須 <0.10，全過才以內層 23220 複驗。')
    h=doc.add_heading('正常重建與過擬合診斷',1);h.paragraph_format.page_break_before=True
    rows=[]
    for seed in [42,123]:
        for j in range(3):
            result=results[seed,j];d=diagnostics[seed,j];gap=d['held']['gradient_loss']/d['training']['gradient_loss']-1
            rows.append([f'{seed} {NAMES[j]}',f"{result['clean_eval_training']['mse']:.7f}",f"{result['clean_eval_validation_normal']['mse']:.7f}",f"{result['eval_normal_mse_gap_ratio']:.2%}",f"{d['training']['gradient_loss']:.8f}",f'{gap:.2%}'])
    tab(doc,['模型','訓練 MSE','保留 MSE','MSE 差距','訓練梯度誤差','梯度差距'],rows,[3.8,2.7,2.7,2.3,3.3,2.8])
    paragraph(doc,'兩側分別使用全部 800 張訓練與 200 張保留正常圖；梯度差距為保留梯度誤差除以訓練梯度誤差減一。每輪正常 MSE 曲線只取兩側前 32 張，用於診斷，不參與 checkpoint 選擇。')
    ratios=[]
    for seed in [42,123]:
        for j in [1,2]:ratios.append(f"{seed} {NAMES[j]} {diagnostics[seed,j]['held']['gradient_loss']/diagnostics[seed,0]['held']['gradient_loss']:.3f}")
    paragraph(doc,'保留正常圖的梯度誤差相對同種子 MSE 對照比值為 '+'、'.join(ratios)+'。此值小於 1 只表示邊緣重建誤差較小；若異常也被更準確重建，缺陷對比反而可能減弱，因此仍以保留 F1 判斷。')
    candidate=read(DATA/'candidate_diagnostics.json');assert candidate['diagnostic_only'] and candidate['not_used_for_selection']
    supports=[x['defects_with_candidate_within10'] for x in candidate['rows']]
    paragraph(doc,'事後描述性檢查的六組候選中心覆蓋數為 '+'、'.join(map(str,supports))+'／150，條件是距弱標註中心不超過 10 像素。這不是像素分割 F1，也未用於改選方法；僅反映新損失未增加此項原始候選覆蓋，後續篩選與遮罩形狀仍會影響結果。')
    paragraph(doc,'正常 MSE 或梯度落差小，不能證明沒有過擬合。350 張驗證圖已被多輪使用，兩組外層分折重疊，bootstrap 未納入調參歷史與折間依賴；完整流程含弱標註幾何學習，仍需新資料確認泛化。')
    paragraph(doc,f"獨立核對 Sobel 數值、損失梯度、正常圖校準、初始化、20 輪順序及正常誤差；重算 {v['components_recomputed']:,} 組候選特徵、{v['independent_held_masks_verified']:,} 次外層、{v['independent_inner_masks_verified']:,} 次內層與 {v['independent_fit_masks_verified']:,} 次配適遮罩。既有對照的外層逐張計數亦與第 30 輪一致，所有檢查通過。")
    paragraph(doc,'本輪未讀官方 Test，累計比較維持五次。正式 Test pixel F1 仍為 0.885501。附四個新權重、驗證 JSON 與只讀結果 Notebook；兩個對照權重位於第 30 輪既有資料。大型影像與殘差快取未附。')
    doc.save(SUB/'AD_HW2_Gradient_AE_唐懷毅_P77151087.docx')
    codes=["from pathlib import Path\nimport json, hashlib\nROOT = Path.cwd()\nif not (ROOT / 'results/optimization_v32/verification.json').exists() and (ROOT.parent / 'results/optimization_v32/verification.json').exists():\n    ROOT = ROOT.parent\nDATA = ROOT / 'results/optimization_v32'\nread = lambda p: json.loads(p.read_text(encoding='utf-8'))\nverification = read(DATA / 'verification.json')\nprotocol = read(DATA / 'input_protocol.json')\nassert verification['passed'] and not verification['official_test_loaded']\nassert verification['input_protocol_sha256'] == hashlib.sha256((DATA / 'input_protocol.json').read_bytes()).hexdigest()\nprint(json.dumps(protocol['settings'], ensure_ascii=False, indent=2))\nprint('Fixed coefficients:', protocol['lambdas'])",
        "for row in verification['rows']:\n    print(json.dumps(row, ensure_ascii=False))",
        "print('Adopt candidate:', verification['adopt_candidate'])\nprint('Official Test accessed:', verification['official_test_loaded'])\nfor seed in [42, 123]:\n    for index, name in enumerate(['fp32_mse', 'gradient_weak', 'gradient_strong']):\n        directory = ROOT / ('results/optimization_v30' if index == 0 else 'results/optimization_v32')\n        result = read(directory / f'{name}_seed{seed}/training_result.json')\n        diagnostics = read(DATA / f'control_diagnostics_{seed}.json') if index == 0 else {'training': result['diagnostics'], 'held': result['held_gradient_diagnostics']}\n        print(seed, name, result['clean_eval_training'], result['clean_eval_validation_normal'], result['eval_normal_mse_gap_ratio'], diagnostics)\nprint(protocol['limitations'])"]
    texts=[('markdown','# 多尺度梯度重建驗證\n\n唐懷毅 P77151087，DAGM Class8。四個新模型與兩個既有 FP32 MSE 對照；本 Notebook 只讀已完成結果，不重新訓練或讀 Test。'),('code',codes[0]),('code',codes[1]),('markdown','## 過擬合限制\n\n同架構、同初始化、同資料順序、固定 20 epochs。係數只用正常訓練圖校準；內層選模，外層評分。350 張驗證圖已反覆使用，正常 MSE 與梯度落差小也不能排除驗證過擬合。完整流程含弱標註幾何學習。'),('code',codes[2]),('markdown','## 重現\n\n附 gradient_v32.py、qa/preflight_gradient32.py、scripts/run_round32.py、獨立驗證及四個新 last.pt。對照沿用 results/optimization_v30/fp32_mse_seed42 與 seed123。完整重算需另建工作目錄，準備原 Train、前輪模型和影像／殘差快取，再執行 python scripts/run_round32.py；大量快取未附，完整交付 QA 依賴原工作目錄及 archive。\n\n[梯度損失相關研究](https://arxiv.org/abs/1511.05440)。本輪為三尺度帶正負方向的 Sobel 平方差，並非原文絕對梯度差公式或 DAGM 論文重現。')]
    def cell(kind,text,i):return dict(cell_type=kind,id=f'gradient32-{i}',metadata={},source=text.splitlines(keepends=True),**(dict(execution_count=None,outputs=[]) if kind=='code' else {}))
    n=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),cells=[cell(k,t,i) for i,(k,t) in enumerate(texts)])
    (SUB/'AD_HW2_Gradient_AE.ipynb').write_text(json.dumps(n,ensure_ascii=False,indent=2),encoding='utf-8')
    (SUB/'README_Gradient_AE.txt').write_text('第三十二輪多尺度梯度 AE 訓練與驗證\n唐懷毅 P77151087\n\n'+conclusion+'\n弱與強梯度損失各兩種子、固定20epochs，共四個新模型；同架構FP32 MSE對照沿用第30輪兩個既有模型。只用 Train，本輪未讀 Test，累計維持五次，正式F1 0.885501。附補充報告、只讀結果 Notebook、四個新權重與 JSON，對照權重已在第30輪資料。大型影像／殘差快取未附；重現需另建工作目錄準備原資料及前輪依賴，再執行 python scripts/run_round32.py。完整交付 QA 使用原工作目錄及 archive。\n',encoding='utf-8')
    print('Created verified Round32 supplement.')

if __name__=='__main__':main()
