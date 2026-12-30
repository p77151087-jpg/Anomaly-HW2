"""A concise submission report that answers the actual HW2 rubric."""
from pathlib import Path
import json
from docx import Document
from docx.shared import Inches,Cm,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_report import style_font,table,paragraph
r=Path(__file__).resolve().parents[1];a=r/'qa/final_assets';out=r/'final_submission';out.mkdir(exist_ok=True)
e=json.loads((a/'evidence.json').read_text(encoding='utf-8'));experiments={x['config']['name']:x for x in e['experiments']}

def tab(doc,headers,rows,widths):
    t=table(doc,headers,rows,widths)
    for row in t.rows:
        for c in row.cells:
            for node in c._tc.xpath('./w:tcPr/w:tcMar/w:top | ./w:tcPr/w:tcMar/w:bottom'):
                node.set(qn('w:w'),'55')
            for p in c.paragraphs:
                p.paragraph_format.space_before=Pt(1)
                p.paragraph_format.space_after=Pt(1)
                for run in p.runs:run.font.size=Pt(10.5)
    spacer=doc.paragraphs[-1]
    spacer.paragraph_format.space_before=Pt(0)
    spacer.paragraph_format.space_after=Pt(3)
    spacer.paragraph_format.line_spacing=Pt(2)
    return t

def pic(doc,path,caption,width=17.6):
    p=doc.add_paragraph();p.paragraph_format.keep_with_next=True;p.add_run().add_picture(str(path),width=Cm(width))
    p=doc.add_paragraph(caption);p.paragraph_format.space_after=Pt(7)
    for run in p.runs:run.font.size=Pt(10)

def section(doc,title):
    h=doc.add_heading(title,1);h.paragraph_format.page_break_before=True

def main():
    doc=Document();s=doc.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.top_margin=s.bottom_margin=Inches(.65);s.left_margin=s.right_margin=Inches(.75)
    for name,size in [('Normal',11),('Title',21),('Heading 1',14),('Heading 2',12)]:style_font(doc.styles[name],size)
    f=doc.styles['Normal'].paragraph_format;f.line_spacing=1.10;f.space_after=Pt(6)
    for name in ['Heading 1','Heading 2']:
        f=doc.styles[name].paragraph_format;f.keep_with_next=True;f.space_before=Pt(10);f.space_after=Pt(6)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.core_properties.author='唐懷毅';doc.core_properties.title='AD HW2 自動編碼器異常偵測報告'
    doc.add_paragraph('AD HW2 自動編碼器異常偵測','Title');paragraph(doc,'唐懷毅　P77151087　2026 年 10 月 16 日')
    paragraph(doc,'本作業選用 DAGMC8，也就是 DAGM Class8，實作 Autoencoder 異常偵測。正式採用一個 Compact AE、兩個去雜訊 AE，加上由 Train 弱橢圓標註學習的幾何校正與候選篩選。完整流程屬半監督方法；只有三個神經網路的訓練不使用真實缺陷圖。')
    paragraph(doc,'正式模型在 1,150 張官方 Test 的 pixel F1 為 0.885501，pixel Accuracy 為 0.999839769，尚未達到作業列出的 DAGMC8 F1 0.96。三模型平均重建的 Test MSE 為 0.000128701，僅作重建診斷，實際分割使用殘差一致性分數。後續探索未取得足夠穩定的改善，因此保留此正式模型。')
    doc.add_heading('一 資料集與切分',1)
    tab(doc,['用途','正常圖','缺陷圖','總數'],[['官方 Train','1000','150','1150'],['神經網路訓練','800','0','800'],['正常 checkpoint 驗證','200','0','200'],['幾何校準與分折驗證','200','150','350'],['官方 Test','1000','150','1150']],[7.1,3.5,3.5,3.5])
    paragraph(doc,'Train 的 1,000 張正常圖以 seed 42 固定打散，取 800 張更新神經網路；其餘 200 張正常圖與 150 張缺陷圖構成 350 張幾何校準組。上表的 checkpoint 驗證是此校準組的正常子集合，不能將兩者再相加。')
    paragraph(doc,'原圖為 512×512 灰階，像素除以 255 正規化到 0 至 1。正式推論保留 512×512，初始比較另測 128×128。資料讀取只取 Train／Test 根目錄的原始 PNG，依編號配對 Label 遮罩；Label 不會被當成輸入影像。所有分割指標在 512×512 的官方弱橢圓遮罩上計算。')
    paragraph(doc,'資料來自課程指定的 Zenodo Class8.zip，下載檔 MD5 為 d02a892a8b6180893c8ea018848606cb。這次依選定範圍只完成 DAGMC8，未實作 RSDDsI。報告依課程簡報第 10 頁整理模型、參數、函式、Test Loss 與 F1。')

    section(doc,'二 模型架構與各層規模')
    paragraph(doc,'Compact AE 沒有輸入到輸出的 skip connection，使用 LeakyReLU 斜率 0.2，最後以 Sigmoid 重建影像。共 16 個卷積類層，包含 12 個 Conv2d 與 4 個 ConvTranspose2d，參數 518,129 個。卷積網路的神經元規模以下列通道與空間尺寸表示，沒有全連接層。')
    tab(doc,['階段','操作','通道','階段輸出'],[
        ['編碼 1','3×3 stride 2 與 3×3 stride 1','1→16→16','16×256×256'],
        ['編碼 2','3×3 stride 2 與 3×3 stride 1','16→32→32','32×128×128'],
        ['編碼 3','3×3 stride 2 與 3×3 stride 1','32→64→64','64×64×64'],
        ['編碼 4','3×3 stride 2 與 3×3 stride 1','64→128→128','128×32×32'],
        ['解碼 1','4×4 轉置卷積與 3×3 卷積','128→64→64','64×64×64'],
        ['解碼 2','4×4 轉置卷積與 3×3 卷積','64→32→32','32×128×128'],
        ['解碼 3','4×4 轉置卷積與 3×3 卷積','32→16→16','16×256×256'],
        ['解碼 4','4×4 轉置卷積與 3×3 輸出卷積','16→16→1','1×512×512']],[2.2,7.0,3.8,4.6])
    paragraph(doc,'兩個去雜訊 AE 使用相同架構，僅訓練種子不同。各有 15 個 Conv2d、487,009 個參數：編碼區塊通道依序 16、32、64、128，解碼為 64、32、16，再由 1×1 卷積輸出一個通道。每個編碼／解碼區塊含兩個 3×3 卷積，三次平均池化與雙線性上採樣，並串接對應編碼特徵。')
    paragraph(doc,'去雜訊網路預測修復殘差，再加回輸入並限制到 0 至 1；訓練使用 256×256 裁切，推論可處理完整 512×512。以訓練尺寸表示，編碼特徵圖為 16×256×256、32×128×128、64×64×64、128×32×32，解碼反向還原；全圖推論的空間尺寸各加倍。')
    paragraph(doc,'正式使用三個固定 checkpoint，總參數量 1,492,147。Compact AE 採第 19 輪；去雜訊 AE 的 seed 42 與 seed 123 分別採第 47 與第 49 輪。')

    section(doc,'三 訓練設定與 Loss')
    tab(doc,['設定','Compact AE','去雜訊 AE'],[['訓練資料','800 張正常圖','同一批 800 張正常圖'],['輸入與 batch','512×512　batch 4','256×256 裁切　batch 8'],['最佳化器','Adam','AdamW　weight decay 0.00001'],['初始 learning rate','0.001','0.001'],['訓練上限','20 epochs','50 epochs　patience 12'],['學習率調整','固定','Cosine　最低 0.00005'],['主要 Loss','重建 MSE','MSE 加 0.2 倍合成區修復 MSE'],['checkpoint 選擇','200 張正常圖的 MSE','200 張正常圖的固定合成修復目標']],[4.1,6.7,6.8])
    paragraph(doc,'Compact AE 以正常圖同時作輸入與目標。去雜訊 AE 在正常圖加入隨機正負彎曲線條與標準差 0.005 的高斯雜訊，再學習還原乾淨圖；另對合成線條區域加權，使小面積修復不被大背景稀釋。合成遮罩由程式產生，不取自真實缺陷標註。')
    paragraph(doc,'去雜訊訓練另使用隨機裁切、水平／垂直翻轉與梯度 norm 上限 5。三個神經網路均只按正常保留目標選 checkpoint，沒有用 Test F1 選 epoch。正式模型沿用這三個權重，後處理不會再改變其重建 Loss。')
    pic(doc,a/'loss_curves.png','圖 1　實際訓練紀錄。Compact 的驗證線是正常 MSE，去雜訊線是含合成修復項的目標，兩類 Loss 不直接比較。訓練線為更新期間批次目標，不能單憑與 epoch 結束驗證線的距離證明沒有過擬合。')

    section(doc,'四 參數與函式的比較')
    paragraph(doc,'先以統一資料切分比較 learning rate、通道寬度、深度、活化與 Loss。下表除最後一列外皆為 128×128、batch 16、20 epochs；F1 是原始像素門檻法的 Train 驗證成績，尚未加入最終幾何校正。')
    labels={'compact_mse':'MSE 基準','compact_lower_lr':'較低學習率','compact_wider':'較寬網路','compact_l1':'L1 Loss','compact_relu':'ReLU','compact_shallower':'較淺網路','compact_fullres':'512 與 batch 4'}
    rows=[]
    for name in labels:
        v=experiments[name];c=v['config'];rows.append([labels[name],str(c['width']),str(c['depth']),str(c['learning_rate']),c['loss'],c['activation'].replace('leaky_relu','Leaky'),f"{v['validation_normal_metrics']['mse']:.6f}",f"{v['validation_pixel_metrics']['f1']:.6f}"])
    tab(doc,['設定','寬度','深度','LR','Loss','活化','正常 MSE','Pixel F1'],rows,[3.6,1.2,1.2,1.8,1.2,1.8,3.4,3.4])
    paragraph(doc,'較低 learning rate 在同樣 20 輪下沒有改善正常 MSE。加寬與減少深度可降低部分重建誤差，卻沒有帶來相應的分割改善；ReLU 與 L1 的 F1 小幅上升，但在此低解析度設定仍很低。512 設定的 F1 提升最明顯，因此保留完整細裂痕資訊；此列同時改了 batch，不能將全部提升單獨歸因解析度。')
    doc.add_heading('範例形式與跳接重建的比較',2)
    rows=[]
    for name,label in [('sample_baseline','範例形式 128'),('sample_fullres','範例形式 512'),('sample_fullres_sigmoid','範例形式 512 Sigmoid'),('compact_fullres','Compact 512')]:
        v=experiments[name];rows.append([label,str(v['parameters']),f"{v['validation_normal_metrics']['mse']:.8f}",f"{v['validation_pixel_metrics']['f1']:.6f}"])
    tab(doc,['模型','參數量','正常 MSE','Pixel F1'],rows,[6.9,3.1,3.8,3.8])
    paragraph(doc,'這些是我以統一切分重跑的範例形式，並非原 Sample 檔的儲存成績。範例形式可得到很低的正常重建誤差，但 F1 仍差於 Compact。合理解釋是保留影像細節的能力也可能保留異常，因此選模型必須看保留 F1，不能只找最低正常 Loss；這個解釋仍不是獨立的機制證明。')

    section(doc,'五 正式異常分數與幾何校正')
    paragraph(doc,'推論先取得三個重建減原圖的有號殘差。將 Compact 殘差絕對值乘上兩個去雜訊殘差絕對值的平均，再開平方，形成固定一致性分數；接著以 3×3 RMS 平滑並略過邊界。這不是對三張重建圖直接平均後做分割。')
    tab(doc,['步驟','正式設定'],[['候選區域','門檻 0.06　邊界 8 像素　3×3 closing'],['基本篩選','面積至少 12　elongation 至少 1.5'],['軸長回歸','8 個尺寸正規化特徵　StandardScaler 與 RBF KernelRidge'],['正規化','目標軸長除以候選長軸　alpha 0.001　gamma 0.03125'],['候選分類','30 個形狀特徵　LogisticRegression C 0.1　門檻 0.5'],['位置姿態','Ridge 校正　中心位移限制 ±10 像素　角度限制 ±0.4 弧度'],['橢圓輸出','短軸限制 2 至 50　長軸 4 至 120 像素']],[4.1,13.5])
    paragraph(doc,'幾何模型以 350 張 Train 校準組的弱橢圓標註配適。匹配缺陷候選用於軸長與姿態回歸，正常及錯誤候選供篩選器學習。分折評估時只使用各配適折標註；正式凍結模型最後再用完整校準組配適。推論只收影像與其候選特徵，不收真實遮罩或影像編號。')
    doc.add_heading('已完成的主要測試階段',2)
    tab(doc,['階段','Test pixel F1'],[[row['name'],f"{row['f1']:.6f}"] for row in e['stages']],[12.1,5.5])
    paragraph(doc,'區域規則改善了單純像素門檻的破碎遮罩；去雜訊殘差提供另一種缺陷線索；尺寸正規化與候選篩選進一步改善弱橢圓形狀與誤報。這些是依序開發的歷史階段，不能視為未使用過資料上的四組獨立實驗。之後另做一次 CW SSIM 的探索性 Test 比較但未採用，累計官方 Test 比較為五次。')

    section(doc,'六 最終 Test Loss 與 F1')
    paragraph(doc,'正式設定在凍結後的 1,150 張 Test 上計分。後處理與第三階段使用相同神經權重，因此下列重建誤差沿用相同 checkpoint 的既有完整 Test 記錄；本次整理沒有重訓或重新評估 Test。')
    rows=[]
    for name,label in [('compact_fullres','Compact AE'),('denoise_seed42','去雜訊 AE seed 42'),('denoise_seed123','去雜訊 AE seed 123')]:
        v=e['test_reconstruction']['each_model'][name];rows.append([label,f"{v['mse']:.10f}",f"{v['mae']:.10f}"])
    v=e['test_reconstruction']['mean_output_diagnostic'];rows.append(['三網路平均重建 診斷',f"{v['mse']:.10f}",f"{v['mae']:.10f}"])
    tab(doc,['重建來源','Test MSE','Test MAE'],rows,[7.6,5,5])
    paragraph(doc,'若用單一數字描述平均重建，MSE 為 0.000128701366。這個平均輸出僅作診斷，實際偵測採上一節的殘差一致性分數。去雜訊 AE 的低重建 MSE 也不等於已經正確定位每個缺陷像素。')
    m=e['formal_test']['pixel_metrics']
    tab(doc,['Pixel Precision','Pixel Recall','Pixel F1','Pixel Accuracy'],[[f"{m[k]:.9f}" for k in ['precision','recall','f1','accuracy']]],[4.4,4.4,4.4,4.4])
    tab(doc,['TP','FP','FN','TN'],[[str(m[k]) for k in ['tp','fp','fn','tn']]],[4.4,4.4,4.4,4.4])
    paragraph(doc,'F1 同時衡量缺陷像素的 Precision 與 Recall；Accuracy 則計入大量正常背景。此資料即使全部預測為背景，Accuracy 也約 99.93%，但缺陷 F1 為零，所以作業應以 pixel F1 判斷，而不是只看 99.98% 的 Accuracy。')
    paragraph(doc,'另按整張影像是否有缺陷計算，image F1 為 0.993333，149 張缺陷檢出、1 張漏檢，正常圖 1 張誤報、999 張正確。這與 pixel F1 是不同評估層級，不能用 image F1 宣稱達到 DAGMC8 的 0.96 像素目標。')
    paragraph(doc,'原 Sample 檔儲存的 Global F1 為 0.069403、Accuracy 為 0.994564。其資料讀取、切分與門檻慣例不同，僅列為原檔紀錄，不能當成受控的一對一比較。本文參數比較以第四節的統一切分重跑結果為準。')

    section(doc,'七 過擬合檢查與後續改善')
    paragraph(doc,'原正式開發程序的兩組五折幾何驗證 pixel F1 分別為 0.898244、0.901805。下圖顯示各折配適與保留差距。這是在固定 AE 下評估幾何選擇，AE checkpoint 已使用正常保留圖，且驗證池曾參與更早的模型開發，不能視為完整流程的全新獨立驗證。')
    pic(doc,r/'results/figures/round4_cross_validation.png','圖 2　兩組分折均來自相同 350 張 Train 校準圖；配適與保留差距是診斷，不是沒有過擬合的證明。')
    paragraph(doc,'後續另測收縮正則化、小型 VAE 與多尺度梯度重建。下表為兩個神經訓練種子及兩組外層分折的內層選模成績；與上圖的開發選擇程序不同。各輪皆保留匹配對照，未從外層挑最高一格作為正式模型。')
    values=[['固定原設定 對照','0.895022','0.903358','0.895022','0.903358']]
    for version,label in [('30','收縮式 AE'),('31','小型 VAE'),('32','多尺度梯度 AE')]:
        rows=e['recent_experiments'][version]['primary'];values.append([label,*[f"{x['held_out']['f1']:.6f}" for x in rows]])
    tab(doc,['後續 Train 驗證','42 A','42 B','123 A','123 B'],values,[4.8,3.2,3.2,3.2,3.2])
    paragraph(doc,'最新梯度損失相對同精度 MSE 對照提升 0.00020 至 0.00247，但配對 95% 差值區間皆跨零，且一組正常誤報由 0 增至 1 張，沒有通過事前採用條件。正常重建與梯度誤差差距很小，仍不能排除多次驗證造成的選模過擬合。')
    paragraph(doc,'目前較明確的改善需求是穩定的缺陷邊界與弱橢圓形狀，而不只是把正常重建 Loss 壓低。下一次方法比較應先固定少量候選，再用未參與開發的新影像確認；這次停止調整並保留已記錄的正式模型。')

    section(doc,'八 影像觀察與程式使用')
    pic(doc,r/'results/figures/round4_test_crops.png','圖 3　既有 Test 紀錄中固定的前兩張缺陷範例。由左至右為原圖局部、官方弱橢圓、第三階段預測與正式預測。圖片只供觀察，整體成績仍依全部 1,150 張計數。')
    paragraph(doc,'例圖可見原始紋理中的細裂痕與標註橢圓範圍並不完全相同。幾何校正改善輸出形狀，但仍有邊界過多或不足的像素，因此影像層級大多可判斷有無缺陷，pixel F1 仍未達 0.96。')
    doc.add_heading('隨附 Notebook',2)
    paragraph(doc,'AD_HW2_唐懷毅_P77151087.ipynb 已合併 Loss 與 F1／Accuracy，內建完整正式程式、三個 checkpoint、歷史數據與三張 Train 保留範例。預設 Run All 可直接驗證來源與權重、重新加總歷史 Test 計數，並對 Train 範例做真正推論；不需另傳權重檔。')
    paragraph(doc,'從頭重跑時，在 Colab 選 GPU，再開啟資料下載與重訓開關。程式核對資料 MD5，在新目錄訓練三個網路、配適固定幾何模型並做分折檢查。完整 Test 評估另有獨立開關，預設關閉。')
    doc.add_heading('參考資料與授權',2)
    for text in ['課程 2026_AD_Homework.pptx，第 7 至 11 頁，作業主題、DAGMC8 F1 0.96 與繳交要求。',
                 'DAGM Class8 指定資料：https://zenodo.org/records/8086136。',
                 'Semi supervised Anomaly Detection using AutoEncoders：https://arxiv.org/abs/2001.03674。',
                 '範例架構程式：https://github.com/msminhas93/anomaly-detection-using-autoencoders。MIT 授權全文已保留於 Notebook。']:
        p=paragraph(doc,text);p.paragraph_format.space_after=Pt(3)
    path=out/'AD_HW2_Report_唐懷毅_P77151087.docx';doc.save(path);print('Created final rubric report:',path)

if __name__=='__main__':main()
