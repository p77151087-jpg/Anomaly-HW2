"""Append measured synthetic pretraining and matched transfer controls."""
import json


def append_round8(doc,results,table,paragraph,picture):
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    verified=read(results/'optimization_v8/verification.json')
    assert verified['passed'] and not verified['adopt_candidate']
    prep=verified['synthetic_pretraining']
    experiments={r['name']:r for r in verified['experiments']}
    heading=doc.add_heading('二十一　第八輪合成缺陷預訓練',level=1)
    heading.paragraph_format.page_break_before=True
    paragraph(doc,'本輪實作合成裂痕像素預訓練，再以真實 Train 弱遮罩微調寬度修正網路。'
              '兩組分折與有無預訓練的對照未支持採用，因此保留第四輪；沒有再次評估官方 Test。'
              '以合成異常學習特徵的方向參考 DRAEM [5]，此處使用既有 AE 殘差、獨立分割解碼器與橢圓修正頭，是自訂轉移實驗，並非完整重現該論文。')
    paragraph(doc,'背景只取原有 800 張 AE 訓練正常圖，每圖嘗試兩條隨機裂痕。包含明、暗及成對明暗曲線，'
              '半長 8～60 pixels、彎曲量 ±12、寬度 sigma 0.45～2.15、振幅 0.12～0.67。'
              '像素改變超過 0.015 的實際範圍為精確合成標註；部分正常裁切以全零遮罩訓練。'
              '候選中心只在產生合成訓練裁切時以已知合成位置配對，真實推論不使用標註位置。')
    table(doc,['預訓練資料與結果','數量或 F1'],[
        ['接受的合成缺陷／正常裁切',f"{prep['accepted_positive_crops']}／{prep['normal_crops']}"],
        ['拒絕的合成候選',prep['rejected_crops']],
        ['擬合／保留背景分組（實際涵蓋）',f"720／80（{prep['fitting_backgrounds_with_accepted_crops']}／{prep['validation_backgrounds_with_accepted_crops']}）"],
        ['合成精確標註的擬合／保留 F1',f"{prep['fitting']['precise_synthetic_pixel_f1']:.4f}／{prep['validation']['precise_synthetic_pixel_f1']:.4f}"]],[11.2,5.3])
    paragraph(doc,f"四個通道沿用真實 ROI 的定義與倍率，裁切為 192×192。分割預訓練以 Dice 加加權 BCE、"
              f"AdamW 0.001 訓練最多 40 epochs，最佳為第 {prep['best_epoch']} 輪。背景先分 720／80；"
              f"接受的裁切實際涵蓋 {prep['fitting_backgrounds_with_accepted_crops']}／{prep['validation_backgrounds_with_accepted_crops']} 個背景。"
              '此分組只隔離新編碼器，三個 AE 已用過全部 800 張背景。合成 F1 不可當作真實 DAGM 作業成績。')
    picture(doc,'round8_examples_report.png','圖 11　固定展示前兩個接受的合成候選與前兩個真實候選。合成標註沿細曲線，真實標註包覆較寬橢圓；兩種目標的差異可能限制轉移。',width=16.5)
    doc.paragraphs[-2].alignment=1

    heading=doc.add_heading('二十二　第八輪真實影像轉移比較',level=1)
    heading.paragraph_format.page_break_before=True
    paragraph(doc,'保留原 kernel 老師與誤報篩選，CNN 只作 0.5～2 倍的寬度修正。'
              '對照四種設定：隨機／預訓練編碼器，各自微調或凍結。每對使用相同分折、初始化種子、資料增強與損失；'
              '修正頭學習率 0.001，微調編碼器為 0.0001，Dropout 0.15、weight decay 0.003。'
              '內層 25% 保留資料選最多 250 epochs，允許零更新，再重訓外層擬合資料。老師亦在擬合資料內交叉擬合。')
    labels=[('scratch_finetune','隨機編碼器微調'),('pretrained_finetune','預訓練編碼器微調'),
            ('scratch_frozen','隨機編碼器凍結'),('pretrained_frozen','預訓練編碼器凍結')]
    rows=[]
    for key,label in labels:
        a,b=experiments[key],experiments[key+'_repeat']
        rows.append([label,f"{a['held_out']['f1']:.6f}",f"{b['held_out']['f1']:.6f}",
                     f"{a['selected_epochs'].count(0)}／{b['selected_epochs'].count(0)}"])
    a,b=experiments['scratch_finetune'],experiments['scratch_finetune_repeat']
    rows.insert(0,['固定 kernel 基準',f"{a['baseline_f1']:.6f}",f"{b['baseline_f1']:.6f}",'不適用'])
    table(doc,['相同分折比較','seed 20261006','seed 20261016','選零更新折數'],rows,[6.0,3.5,3.5,3.5])
    rows=[]
    for r in verified['matched_controls']:
        lo,hi=r['paired_difference_95']
        rows.append(['微調' if r['mode']=='finetune' else '凍結',r['seed'],
                     f"{r['difference']:+.6f}",f'{lo:+.4f} ～ {hi:+.4f}'])
    table(doc,['編碼器狀態','分折種子','預訓練減隨機 F1','配對差值 95% 區間'],rows,[3.1,3.2,4.3,5.9])
    paragraph(doc,'預訓練微調的兩次配對區間均含零，未穩定勝過隨機對照或固定基準。'
              '多折選零更新，代表實際執行內層訓練後未支持採用修正。合成精確邊界與弱橢圓寬度的差異可能限制轉移，'
              '但此結果不能推論所有預訓練方法都無效。')
    paragraph(doc,f"已核對合成資料來源、背景分組、零修正初始化、凍結權重、內外折及老師交叉擬合。"
              f"還原八組共 {verified['restored_predictions_verified']:,} 張保留預測；移除推論輸入中的答案、配對標籤及檔名後，混淆計數仍完全一致。"
              '採用條件沿用第七輪，並要求兩次均勝過相同隨機對照，本輪未滿足。'
              '同批資料反覆開發，抽樣未包含外折相依與選模不確定性，仍不能保證沒有過擬合。')
