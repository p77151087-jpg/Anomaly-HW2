"""Create measured spatial VAE supplement and read-only result Notebook."""
from pathlib import Path
import hashlib,json
from docx import Document
from docx.shared import Inches,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_report import style_font,table,paragraph
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/optimization_v31';SUB=ROOT/'submission'
read=lambda p:json.loads(p.read_text(encoding='utf-8'));NAMES=['空間 AE 對照','弱 KL VAE','強 KL VAE'];DIRS=['spatial_ae','vae_weak','vae_strong']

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
    doc.core_properties.title='AD HW2 小型 VAE 驗證補充報告';doc.core_properties.author='唐懷毅'
    doc.add_paragraph('AD HW2 小型 VAE 驗證','Title');paragraph(doc,'唐懷毅　P77151087　DAGM Class8　2026 年 10 月 16 日')
    paragraph(doc,'依課程講義第 52 至 58 頁的 VAE 方向，訓練兩種 KL 強度與同架構確定性 AE 對照，共六個新模型。'+conclusion)
    doc.add_heading('兩個訓練種子與兩組分折結果',1)
    values=[['原正式模型',*[f"{lookup['0',*k]['original_f1']:.6f}" for k in keys]]]
    values += [[NAMES[j],*[f"{lookup[str(j),*k]['held_out']['f1']:.6f}" for k in keys]] for j in range(3)]
    values += [['內層選模流程',*[f"{r['held_out']['f1']:.6f}" for r in primary]]]
    tab(doc,['Pixel F1','42 A','42 B','123 A','123 B'],values,[4.8,3.2,3.2,3.2,3.2])
    paragraph(doc,'42／123 為訓練種子；A／B 是外層分折 20261006／20261016。每欄彙總同一批 350 張 Train 保留預測的像素計數。主要判斷依內層選模；固定方法列只供診斷，不能從外層另挑勝者。')
    paragraph(doc,'主要流程相對同架構 AE 的四組 F1 差值為 '+'、'.join(f"{r['difference_matched']:+.6f}" for r in primary)+'。相對原正式模型為 '+'、'.join(f"{r['difference_original']:+.6f}" for r in primary)+'。')
    doc.add_heading('配對差值與配適差距',1)
    tab(doc,['種子 分折','正常誤報張數\n新／AE／原','配對 95% 差值區間\n相對同架構 AE','最大配適差距'],[[f"{r['training_seed']} {'A' if r['fold_seed']==20261006 else 'B'}",f"{r['normal_false_images']} / {r['matched_normal_false_images']} / {r['original_normal_false_images']}",f"[{r['paired_matched_95'][0]:+.6f}, {r['paired_matched_95'][1]:+.6f}]",f"{r['maximum_fit_minus_held']:.5f}"] for r in primary],[3,4.2,6.6,4])
    h=doc.add_heading('小型空間 VAE 與公平對照',1);h.paragraph_format.page_break_before=True
    count=results[42,0]['parameters']
    paragraph(doc,f'沿用 Compact 編碼器與解碼器，在中間以 1×1 卷積產生 16×32×32 的平均值與對數變異，再映回 128 個通道；共 {count:,} 個參數。保留空間位置，沒有 skip、BatchNorm 或 dropout。AE 對照保留相同模組，但不使用變異分支。')
    paragraph(doc,'VAE 訓練從平均值加標準差乘標準常態雜訊取樣。對數變異限制在負 10 至 10，標準差是對數變異一半的指數。KL 以對角高斯分布相對標準常態的解析式計算，對所有潛在元素取平均。[1]')
    paragraph(doc,'目標為像素平均 MSE 加權 KL，固定權重 0.0001 或 0.001，前五輪線性增加 KL 權重。這是加權 VAE 改寫；沒有定義觀測變異並做完整證據比較，因此不把本輪目標值解讀為可直接比較的標準 ELBO。')
    paragraph(doc,'只用 800 張正常 Train 圖，512×512、batch 4、Adam 0.001、FP32 並停用 TF32，固定 20 epochs。每個種子的三種方法使用相同初始化和影像順序，兩個 VAE 另共用雜訊種子序列。推論都解碼平均值，不以隨機抽樣挑最佳結果。')
    paragraph(doc,'殘差沿用原三個 AE 的 RMS3 一致性分數，只替換 Compact 成員；去噪成員、候選擷取、門檻和幾何設定均固定。沒有新增分數縮放或融合比例。')
    paragraph(doc,'[1] Kingma 與 Welling，Auto Encoding Variational Bayes，arXiv 1312.6114。https://arxiv.org/abs/1312.6114。本輪為空間卷積改寫，並非原論文重現。')
    doc.add_heading('分折與採用條件',1)
    paragraph(doc,'外層五折為 280／70，內層 210／70 選同架構 AE、弱 KL 或強 KL，同分優先 AE。幾何模型只用配適組弱標註；推論不讀標註。固定取第 20 輪，正常保留曲線不供挑 checkpoint。')
    paragraph(doc,'四組主要流程須皆比兩種對照提升 >0.003，配對 95% 差值下界皆 >0，最大配適減保留 F1 <0.10，正常 MSE 差距比例 <0.10，正常誤報不增加。所選模型至少一個活躍通道、平均 KL 至少 0.00001。全過才以內層 23120 複驗。')
    h=doc.add_heading('正常重建與潛在變數診斷',1);h.paragraph_format.page_break_before=True
    rows=[]
    for seed in [42,123]:
        for j in range(3):
            r=results[seed,j];d=r['diagnostics']
            rows.append([f'{seed} {NAMES[j]}',f"{r['clean_eval_training']['mse']:.7f}",f"{r['clean_eval_validation_normal']['mse']:.7f}",f"{r['eval_normal_mse_gap_ratio']:.2%}",f"{d['mean_kl']:.4f}",f"{d['posterior_variance']:.4f}",str(d['active_channels'])])
    tab(doc,['模型','訓練 MSE','保留 MSE','MSE 差距','平均 KL','後驗變異','活躍通道'],rows,[3.6,2.6,2.6,2.2,2.2,2.3,2.1])
    paragraph(doc,'MSE 使用全部 800 張訓練與 200 張保留正常圖，兩側都由平均值重建。KL、後驗變異與活躍通道使用前 32 張訓練圖；通道的跨影像平均變異 >0.0001 才計為活躍。AE 變異分支保持初始單位變異，其 KL 僅是診斷值。')
    paragraph(doc,'正常重建差距小，只表示未觀察到這項明顯落差；不能單憑此值判定沒有過擬合（overfitting）。非零 KL 與活躍通道也不能證明潛在變數保留了缺陷所需資訊，仍須看保留 F1 和正常誤報。')
    paragraph(doc,'同一批 350 張驗證圖已被多輪使用，兩組分折重疊；bootstrap 未納入調參歷史與折間依賴。因此這輪是反覆使用的 Train 驗證，不能替代獨立泛化測試。完整流程仍含弱標註幾何學習。')
    paragraph(doc,f"獨立核對 KL 解析值、重參數化梯度、變異分支梯度、六個模型的初始化和 20 輪順序、正常 MSE 與潛在診斷；重算 {v['components_recomputed']:,} 組候選特徵、{v['independent_held_masks_verified']:,} 次外層、{v['independent_inner_masks_verified']:,} 次內層及 {v['independent_fit_masks_verified']:,} 次配適遮罩，所有檢查通過。浮點重算採固定容許誤差。")
    paragraph(doc,'本輪未讀官方 Test，累計比較維持五次。正式 Test pixel F1 仍為 0.885501。附六個新權重與驗證 JSON；大量影像和殘差快取未附。完整訓練在 Python 腳本執行，Notebook 只讀已完成結果。')
    doc.save(SUB/'AD_HW2_VAE_唐懷毅_P77151087.docx')
    codes=["from pathlib import Path\nimport json, hashlib\nROOT = Path.cwd()\nif not (ROOT / 'results/optimization_v31/verification.json').exists() and (ROOT.parent / 'results/optimization_v31/verification.json').exists():\n    ROOT = ROOT.parent\nDATA = ROOT / 'results/optimization_v31'\nread = lambda p: json.loads(p.read_text(encoding='utf-8'))\nverification = read(DATA / 'verification.json')\nprotocol = read(DATA / 'input_protocol.json')\nassert verification['passed'] and not verification['official_test_loaded']\nassert verification['input_protocol_sha256'] == hashlib.sha256((DATA / 'input_protocol.json').read_bytes()).hexdigest()\nprint(json.dumps(protocol['settings'], ensure_ascii=False, indent=2))\nprint('Fixed arms:', protocol['arms'])",
        "for row in verification['rows']:\n    print(json.dumps(row, ensure_ascii=False))",
        "print('Adopt candidate:', verification['adopt_candidate'])\nprint('Official Test accessed:', verification['official_test_loaded'])\nfor seed in [42, 123]:\n    for name in ['spatial_ae', 'vae_weak', 'vae_strong']:\n        result = read(DATA / f'{name}_seed{seed}/training_result.json')\n        print(seed, name, result['clean_eval_training'], result['clean_eval_validation_normal'], result['eval_normal_mse_gap_ratio'], result['diagnostics'])\nprint(protocol['limitations'])"]
    texts=[('markdown','# 小型 VAE 驗證\n\n唐懷毅 P77151087，DAGM Class8。六個新模型以正常圖訓練；本 Notebook 只讀已完成結果，不重新訓練或讀 Test。'),('code',codes[0]),('code',codes[1]),('markdown','## 過擬合限制\n\n同架構、同初始化、同資料順序、固定 20 epochs。兩個 VAE 共用雜訊序列；內層選模、外層評分。推論解碼平均值。350 張圖已反覆使用，正常重建差距小不能排除驗證過擬合。完整流程含弱標註幾何學習。'),('code',codes[2]),('markdown','## 重現\n\n附 vae_v31.py、前置數學檢查、scripts/run_round31.py、獨立驗證和六個 last.pt。完整重算需另建工作目錄，準備原 Train、前輪模型和影像／殘差快取，再執行 python scripts/run_round31.py。大量快取未附，完整交付 QA 依賴原工作目錄及 archive。\n\n[原始 VAE 論文](https://arxiv.org/abs/1312.6114)。本輪使用空間潛在變數、加權 KL 及固定五輪暖身，是改寫而非論文重現。')]
    def cell(kind,text,i):return dict(cell_type=kind,id=f'vae31-{i}',metadata={},source=text.splitlines(keepends=True),**(dict(execution_count=None,outputs=[]) if kind=='code' else {}))
    n=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),cells=[cell(k,t,i) for i,(k,t) in enumerate(texts)])
    (SUB/'AD_HW2_VAE.ipynb').write_text(json.dumps(n,ensure_ascii=False,indent=2),encoding='utf-8')
    (SUB/'README_VAE.txt').write_text('第三十一輪小型空間 VAE 訓練與驗證\n唐懷毅 P77151087\n\n'+conclusion+'\n同架構確定性 AE、KL 0.0001、KL 0.001，各兩種子、固定20epochs，共六個新模型。內層選模，兩組外層五折評分。只用 Train，本輪未讀 Test，累計維持五次，正式F1 0.885501。附補充報告、只讀結果 Notebook、六個權重與 JSON。大型影像／殘差快取未附，重現需另建工作目錄準備原資料與前輪依賴，再執行 python scripts/run_round31.py；完整交付 QA 使用原工作目錄及 archive。\n',encoding='utf-8')
    print('Created verified Round31 supplement.')

if __name__=='__main__':main()
