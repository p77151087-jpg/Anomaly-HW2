"""Write the audited patch-memory supplement and stdlib-only results Notebook."""
from pathlib import Path
import hashlib,json
from docx import Document
from docx.shared import Inches,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_report import style_font,table,paragraph
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/optimization_v27';SUB=ROOT/'submission'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))

def tab(doc,header,rows,widths):
    t=table(doc,header,rows,widths)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs:r.font.size=Pt(10.5)

def main():
    v=read(DATA/'verification.json');assert v['passed'] and not v['official_test_loaded']
    assert v['input_protocol_sha256']==hashlib.sha256((DATA/'input_protocol.json').read_bytes()).hexdigest()
    keys=[(42,20261006),(42,20261016),(123,20261006),(123,20261016)]
    lookup={(r['arm'],r['bank_seed'],r['fold_seed']):r for r in v['rows']};primary=[lookup['primary',*k] for k in keys]
    conclusion='通過內部採用條件，仍需新資料驗證泛化。' if v['adopt_candidate'] else '未通過預先固定的採用條件，正式模型維持原 AE。'
    doc=Document();s=doc.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.top_margin=s.bottom_margin=Inches(.65);s.left_margin=s.right_margin=Inches(.75)
    for name,size in [('Normal',11),('Title',21),('Heading 1',14)]:style_font(doc.styles[name],size)
    fmt=doc.styles['Normal'].paragraph_format;fmt.line_spacing=1.10;fmt.space_after=Pt(6)
    fmt=doc.styles['Heading 1'].paragraph_format;fmt.keep_with_next=True;fmt.space_before=Pt(10);fmt.space_after=Pt(6)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.core_properties.title='AD HW2 正常特徵記憶庫驗證補充報告';doc.core_properties.author='唐懷毅'
    doc.add_paragraph('AD HW2 正常特徵記憶庫驗證','Title');paragraph(doc,'唐懷毅　P77151087　DAGM Class8　2026 年 10 月 15 日')
    paragraph(doc,'本輪固定 ImageNet 預訓練 ResNet18，用正常圖建立局部特徵記憶庫，測試最近鄰距離及其與 AE 的混合分數。'+conclusion)
    doc.add_heading('兩個記憶庫與兩組分折結果',1)
    tab(doc,['Pixel F1','42 A','42 B','123 A','123 B'],[[label,*[f"{lookup[arm,*k]['held_out']['f1']:.6f}" for k in keys]] for arm,label in [('0','原像素分數'),('1','像素 90% 加特徵 10%'),('2','純特徵分數'),('primary','內層選模流程')]],[5.6,3.05,3.05,3.05,3.05])
    paragraph(doc,'42／123 是記憶庫抽樣種子，並非兩個神經網路初始化。A／B 的外層分折種子是 20261006／20261016。每欄為同一批 350 張 Train 內部保留預測的彙總 pixel F1，並非 image F1 或新的 Test。')
    paragraph(doc,'主要流程相對原 AE 的四次差值為 '+'、'.join(f"{x['difference_original']:+.6f}" for x in primary)+'。固定方法只作診斷，不從外層最高分挑選方法；原像素對照必須重現歷史逐圖計數。')
    doc.add_heading('正常記憶庫與分數校正',1)
    paragraph(doc,'凍結 PyTorch 官方 ResNet18 ImageNet1K V1，維持 eval。512×512 灰階複製為 RGB 並作 ImageNet 正規化，不縮圖或裁切。layer1／2 的 64／128 通道各作 3×3 平均池化，雙線性對齊為 192×128×128 特徵。')
    paragraph(doc,'每張正常訓練圖抽 64 個內部位置，共 800 張、51,200 個向量，用來估計通道均值與標準差，下限 0.001。每個記憶庫從每圖再抽 8 個，共 6,400 個特徵，不使用驗證圖。距離採 FP32 通道 RMS 最近鄰，關閉 TF32。')
    paragraph(doc,'前 128 張訓練正常圖各排除自己的全部記憶向量，將距離還原至 512×512，以內部每 4 像素的 q99 扣除背景；正向超額以 q99.9 對齊原 RMS3 尺度。混合比例為 0%、10%、100%，門檻 0.06、邊界 8 與原幾何規則固定。通道統計仍來自全部訓練正常圖，校正不用保留圖。')
    paragraph(doc,'事後診斷：150 張缺陷圖中，距弱標註中心 10 像素內有合格候選的圖數，原方法為 150 張，10% 混合在兩種子各為 146、147 張，純特徵各為 96、95 張。此為候選診斷，不是最終遮罩召回率，也未用於調參。')
    h=doc.add_heading('過擬合控制與獨立核對',1);h.paragraph_format.page_break_before=True
    tab(doc,['記憶庫 分折','相對原 AE','配對 95% 差值區間','最大配適差距','正常誤報'],[[f"{x['bank_seed']} {'A' if x['fold_seed']==20261006 else 'B'}",f"{x['difference_original']:+.6f}",f"[{x['paired_original_95'][0]:+.5f}, {x['paired_original_95'][1]:+.5f}]",f"{x['maximum_fit_minus_held']:.5f}",f"{x['normal_false_images']} / 200"] for x in primary],[3,3.3,5.5,3.3,2.6])
    paragraph(doc,'外層五折為 280 張配適與 70 張保留，內層再分 210／70 選原像素、10% 混合或純特徵。選定後只在 280 張重新配適幾何模型，再評外層 70 張。同分優先原方法。弱橢圓標註只用於配適折，推論只讀影像特徵。')
    paragraph(doc,'採用條件事先固定：四組主要流程 F1 都提升 >0.003、影像配對 bootstrap 95% 差值下界 >0、各折配適減保留 F1 <0.10、正常距離比例差的絕對值 <0.10、正常誤報不增加。全部通過才換內層種子 22720 確認。')
    tab(doc,['記憶庫種子','訓練正常排除同圖距離','保留正常距離','相對距離差'],[[str(seed),f"{read(DATA/f'score_{seed}.json')['fit_loo_mean']:.6f}",f"{read(DATA/f'score_{seed}.json')['held_normal_mean']:.6f}",f"{read(DATA/f'score_{seed}.json')['normal_distance_gap_ratio']:.3%}"] for seed in [42,123]],[3.1,5.4,4.8,4.5])
    paragraph(doc,'上述為標準化特徵的最近鄰原始距離，不能與前幾輪的重建 MSE 直接比較。訓練正常診斷為 128 張、保留正常為 200 張；每圖內部每 4 像素彙總，沒有對保留圖擬合或微調 encoder。')
    paragraph(doc,'兩組分折及兩個記憶庫使用同一驗證池，不能當作四個獨立資料集。350 張圖已被多輪使用；2,000 次影像配對 bootstrap 未計入整段調整歷史、折間依賴與選模變動。凍結網路仍無法排除驗證過擬合，完整流程也包含弱標註的監督式幾何學習。')
    paragraph(doc,f"已獨立核對 {v['components_recomputed']:,} 組特徵、{v['independent_held_masks_verified']:,} 次外層保留、{v['independent_inner_masks_verified']:,} 次內層及 {v['independent_fit_masks_verified']:,} 次配適遮罩。正常抽樣重播、記憶庫來源、NumPy 直接距離公式、排除同圖、校正尺度、凍結權重及原模型逐圖計數均通過。")
    paragraph(doc,'本輪未讀官方 Test，累計比較維持五次。正式模型仍為原 AE，Test pixel F1 0.885501。封裝包含官方預訓練權重、兩個小型記憶庫、正規化檔與驗證紀錄；大型影像及分數快取未封裝。')
    paragraph(doc,'[1] Roth 等，Towards Total Recall in Industrial Anomaly Detection，2021。https://arxiv.org/abs/2106.08265。本輪使用平衡隨機子集與正常尾端校正，未重現貪婪 coreset 或分數重加權，不能視為完整 PatchCore。')
    doc.save(SUB/'AD_HW2_Patch_Memory_唐懷毅_P77151087.docx')
    code=["from pathlib import Path\nimport json, hashlib\nROOT = Path.cwd()\nif not (ROOT / 'results/optimization_v27/verification.json').exists() and (ROOT.parent / 'results/optimization_v27/verification.json').exists():\n    ROOT = ROOT.parent\nDATA = ROOT / 'results/optimization_v27'\nread = lambda p: json.loads(p.read_text(encoding='utf-8'))\nverification = read(DATA / 'verification.json')\nprotocol = read(DATA / 'input_protocol.json')\nassert verification['passed'] and not verification['official_test_loaded']\nassert verification['input_protocol_sha256'] == hashlib.sha256((DATA / 'input_protocol.json').read_bytes()).hexdigest()\nprint(json.dumps(protocol['settings'], ensure_ascii=False, indent=2))",
      "for row in verification['rows']:\n    print(json.dumps(row, ensure_ascii=False))",
      "print('Adopt candidate:', verification['adopt_candidate'])\nprint('Official Test accessed:', verification['official_test_loaded'])\nfor seed in [42,123]:\n    print(json.dumps(read(DATA / f'score_{seed}.json'), ensure_ascii=False))\nprint(protocol['limitations'])"]
    def cell(kind,text,i):return dict(cell_type=kind,id=f'patch27-{i}',metadata={},source=text.splitlines(keepends=True),**(dict(execution_count=None,outputs=[]) if kind=='code' else {}))
    texts=[('markdown','# 正常特徵記憶庫內部驗證\n\n唐懷毅 P77151087，DAGM Class8。固定 ImageNet ResNet18，只用800張正常訓練圖建立兩個6400向量記憶庫。預設只讀已完成紀錄。'),('code',code[0]),('code',code[1]),
       ('markdown','## 過擬合判斷\n\n正常圖校正排除自己的全部記憶向量；通道統計仍來自全部訓練正常圖。內層210／70選方法、外層280／70重配適後評分。兩組分折共用350張驗證圖，多輪使用仍有過擬合風險。固定方法最高分只作診斷。'),('code',code[2]),
       ('markdown','## 重現\n\n附 patch_memory_v27.py、前置檢查、runner及獨立驗證程式。預訓練權重、記憶庫及正規化檔已附；影像與分數快取未附。重現需另建工作目錄並準備原Train資料、AE殘差、正常校正快取及保留的前輪依賴，再執行 python scripts/run_round27.py。預設Notebook不訓練或讀Test。\n\n[PatchCore 概念來源](https://arxiv.org/abs/2106.08265)')]
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),cells=[cell(k,t,i) for i,(k,t) in enumerate(texts)])
    (SUB/'AD_HW2_Patch_Memory.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
    (SUB/'README_Patch_Memory.txt').write_text('第二十七輪正常特徵記憶庫驗證\n唐懷毅 P77151087\n\n'+conclusion+'\n本輪只使用官方Train；Test比較維持五次，正式F1 0.885501。新增補充報告、只讀結果Notebook、官方ResNet18權重、兩個記憶庫及正規化檔。這是PatchCore概念的改寫，不是完整重現。大型快取未封裝；重現需先在新目錄準備原資料與既有依賴，避免覆寫歷史紀錄。完整交付QA使用原工作目錄與archive。\n',encoding='utf-8')
    print('Created audited Round27 supplement.')
if __name__=='__main__':main()
