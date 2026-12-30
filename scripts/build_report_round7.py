"""Append controlled learning diagnostics and resolution comparisons."""
import json


def append_round7(doc,results,table,paragraph,picture):
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    diagnosis=read(results/'optimization_v7/diagnosis.json')
    verified=read(results/'optimization_v7/verification.json')
    assert verified['passed'] and not verified['adopt_candidate']
    experiments={r['name']:r for r in verified['experiments']}
    heading=doc.add_heading('十九　第七輪學習能力與取樣診斷',level=1)
    heading.paragraph_format.page_break_before=True
    paragraph(doc,'本輪依序檢查小網路能否學會少量影像、裁切解析度是否造成資訊損失，再比較只修正寬度及加入角度的版本。'
              '調整後尚未取得可靠的泛化提升，因此交付模型仍為第四輪，官方 Test pixel F1 保持 0.8855；本輪未再評估 Test。')
    paragraph(doc,'小樣本診斷固定隨機選取 20 張 Train 缺陷圖，沿用第六輪 CNN 與 Dice 目標，關閉資料增強、Dropout 和 weight decay，'
              '訓練 1,000 epochs。輸入仍為 96×96，最後在相同 20 張圖以原始 512×512 遮罩計分，F1 為 '
              f"{diagnosis['memorized_pixel_metrics']['f1']:.4f}。這是刻意記憶訓練圖的檢查，不是保留折或測試成績。")
    paragraph(doc,'此結果顯示網路能表示並學到這 20 張圖的橢圓，未見使其完全無法學習的普遍性錯誤；'
              '它不能證明所有影像的表示限制、最佳化問題或泛化困難都已排除。檢查全部 150 張缺陷，'
              '有 2 張軸長、3 張中心位移、1 張角度超出第六輪輸出限制，各類可能重疊。')
    rows=[]
    for r in diagnosis['crop_roundtrip']:
        rows.append([f"{r['size']}×{r['size']}",f"{r['roundtrip_pixel_metrics']['f1']:.6f}",r['masks_lost_at_half_threshold']])
    table(doc,['裁切解析度','答案遮罩往返取樣 F1','取樣後消失的遮罩數'],rows,[5.4,5.6,5.5])
    paragraph(doc,'上表直接把正確弱遮罩取樣到局部網格，再轉回原圖比較，只量測標註的取樣損失。'
              '96×96 的往返 F1 已約 0.9968，表示標註遮罩的粗化並非本次巨大分數差距的主要來源。'
              '它未量測原始裂痕訊號的損失，也不是模型可達分數或性能上限。')
    ablation=verified['augmentation_ablation'];noaug=experiments['no_augmentation']
    table(doc,['同一 CNN 的單因素對照','保留折 Pixel F1'],[
        ['保留原本資料增強',f"{ablation['with_augmentation_f1']:.4f}"],
        ['只關閉資料增強',f"{ablation['without_augmentation_f1']:.4f}"]],[11.0,5.5])
    paragraph(doc,'此對照保留相同 CNN、分折、初始化種子、Dropout、weight decay、訓練預算與內層選 epoch 程序，只改資料增強。'
              '關閉後整體保留分數下降；其中一折擬合 F1 為 0.9492，保留只有 0.7896。'
              '這支持增強有助於泛化，不能因為移除增強使訓練 loss 降低，就視為優化成功。')

    heading=doc.add_heading('二十　第七輪解析度與局部修正比較',level=1)
    heading.paragraph_format.page_break_before=True
    paragraph(doc,'新版本保留三個 AE、原 kernel 模型、中心、長軸與誤報篩選。CNN 先只預測短軸的乘法修正，限制為原預測的 0.5～2 倍；'
              '角度版本再允許 ±0.2 弧度修正。使用相同四個影像通道、候選方向、裁切範圍與網路架構，比較 96、192、256 的局部解析度。')
    paragraph(doc,'訓練使用 Dice、對數寬度 Smooth L1 與修正量懲罰，AdamW 學習率 0.001、weight decay 0.003、Dropout 0.15。'
              '最多 250 epochs，內層保留分數 80 epochs 未改善且已訓練至少 100 epochs 才停止。'
              '內層可選零更新，外層以選定輪數重訓；寬度初始預測來自擬合資料內再分三折的老師模型。')
    labels=[('width96','96×96 只修正寬度'),('width192','192×192 只修正寬度'),
            ('width256','256×256 只修正寬度'),('width_angle256','256×256 寬度與角度')]
    rows=[['原固定 kernel 基準','0.9246',f"{experiments['width96']['baseline_f1']:.4f}"]]
    for key,label in labels:
        r=experiments[key];rows.append([label,f"{r['fitting']['f1']:.4f}",f"{r['held_out']['f1']:.4f}"])
    table(doc,['相同外層分折 seed 20261006','擬合 F1','保留折 F1'],rows,[9.1,3.7,3.7])
    paragraph(doc,'192×192 版本稍高，但 256×256 與加入角度都未改善，解析度效果並非單調上升。'
              '因此將略高的 192×192 版本以另一種外層分折 seed 20261016 重驗，並與每次完全相同分折的固定基準成對比較。')
    rows=[]
    for key in ('width192','width192_repeat'):
        r=experiments[key];lo,hi=r['paired_bootstrap_95']
        rows.append([r['seed'],f"{r['baseline_f1']:.4f}",f"{r['held_out']['f1']:.4f}",f'{lo:+.4f} ～ {hi:+.4f}'])
    table(doc,['分折種子','固定基準','192×192 修正','差值抽樣 95% 區間'],rows,[3.6,3.0,3.4,6.5])
    paragraph(doc,'此改善未達本輪採用條件：兩次相同分折比較都需改善超過 0.003、配對影像抽樣區間下界大於零，且最大擬合與保留差距小於 0.10。'
              '這是保守的開發決策規則，不是證明無過擬合的統計定理。所有資料已參與先前開發；抽樣區間亦未包含外折相依與反覆選模的不確定性。')
    paragraph(doc,'本輪較明確的發現是，小網路能記住少量影像，資料增強有助泛化，而提高裁切解析度本身沒有帶來穩定突破。'
              '新增方法均保存實際權重、內層選 epoch 紀錄及逐圖混淆計數；驗證腳本還原全部六組共 2,100 張保留預測並核對一致。'
              '合成缺陷預訓練尚未實作，本輪先完成上述診斷與控制變因比較，不能宣稱已驗證該方向的效果。')
