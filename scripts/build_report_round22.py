"""Append the measured joint-axis ridge and shallow-tree experiments."""
import json


def append_round22(doc,results,table,paragraph,picture):
    v=json.loads((results/'optimization_v22/verification.json').read_text(encoding='utf-8'));assert v['passed']
    seeds=(20261006,20261016);lookup={(r['family'],r['fold_seed']):r for r in v['experiments'] if r['partition_seed']==2120}
    h=doc.add_heading('五十三　第二十二輪雙軸殘差修正',level=1);h.paragraph_format.page_break_before=True
    primary='／'.join(f"{lookup['primary',s]['held_out']['f1']:.6f}" for s in seeds)
    paragraph(doc,f'內層選出的雙軸修正保留 pixel F1 為 {primary}。'
        +('通過固定採用條件，驗證與正式測試紀錄仍分開呈現。' if v['adopt_candidate'] else '未通過固定採用條件，正式模型保留原 AE 與幾何估計。'))
    table(doc,['方法','第一組保留 F1','第二組保留 F1'],[
        ['原 AE 與幾何',*[f"{lookup['primary',s]['baseline']['f1']:.6f}" for s in seeds]],
        *[[name,*[f"{lookup[family,s]['held_out']['f1']:.6f}" for s in seeds]] for family,name in [('linear','線性雙軸修正'),('boost','淺層提升樹雙軸修正'),('primary','內層選兩類與不修正')]]],[7.3,4.6,4.6])
    paragraph(doc,'第二十一輪僅以線性模型修正短軸。這輪保留原來 24 個橫向殘差特徵，再加入沿長軸的能量寬度、分散程度、尾端比例與中心偏移，共 39 個特徵。'
        '取樣範圍沿預測長軸延伸至 ±1.5 倍，不使用標註決定取樣位置。')
    paragraph(doc,'修正器同時估計弱標註短軸及長軸相對教師預測的對數比。兩軸修正各限制於原值的 0.8 至 1.25 倍，中心、方向、候選區域與過濾規則固定。'
        '這輪同時改變特徵與修正目標，不能把相對第二十一輪的差異單獨歸因於樹模型。')
    paragraph(doc,'七個候選包含不修正、兩個 Ridge 修正強度，以及四個淺層梯度提升樹設定。Ridge 的 alpha 固定 100；樹深度固定 2，葉節點至少 20 或 30 個樣本，'
        'L2 為 10 或 30、更新 80 或 40 次，learning rate 0.05。修正強度為 0.5 或 1，不用外層結果增加候選。')
    picture(doc,'round22_comparison.png','圖 30　雙軸修正的兩組保留 pixel F1；各方法均由內層選設定。',width=15)
    h=doc.add_heading('五十四　第二十二輪泛化與採用判斷',level=1);h.paragraph_format.page_break_before=True
    table(doc,['分折','相對原模型差值','配對 95% 區間','最大配適差距','正常誤報'],[
        [str(s),f"{lookup['primary',s]['difference']:+.6f}",' 至 '.join(f'{x:+.5f}' for x in lookup['primary',s]['paired_95']),
         f"{lookup['primary',s]['maximum_fitting_minus_held']:.5f}",f"{lookup['primary',s]['normal_false_images']}/200"] for s in seeds],[3,3.4,5.3,2.7,2.1])
    paragraph(doc,'每折外層 280 張再分成內層 210 張與選模 70 張。教師在內層訓練群組內作三折交叉配適，尺寸目標使用教師未見過該圖的預測；'
        '選定設定後，以外層 280 張重新交叉配適與訓練修正器，外層保留 70 張只評分。兩組分折均與既有 AE 基準逐圖匹配。')
    paragraph(doc,'線性及樹模型各自的內層選擇結果另列作診斷；主要方法由內層在全部七個設定中選擇。採用條件預先固定：'
        '兩組 F1 差值均 >0.003、配對 95% 下界 >0、最大配適減保留 F1 <0.10，且正常誤報不增加。')
    paragraph(doc,f"本輪第二教師分折{'已執行' if v['repeat_gate']['repeat_teacher_partition'] else '未啟動，因第一教師分折未通過固定門檻'}。"
        '這是尺寸修正器的實際訓練，神經網路權重固定；並非重新訓練 AE 或新增官方 Test 評估。')
    paragraph(doc,f"已还原 {len(v['checkpoints_sha256'])} 個模型，獨立繪製並核對 {v['held_image_predictions_verified']:,} 次保留預測，"
        f"重新配適並核對 {v['inner_candidate_image_predictions_verified']:,} 次內層候選預測。教師分折、訓練特徵與目標雜湊、內層選擇及原模型基準計數均通過。".replace('还原','還原'))
    paragraph(doc,'推論只读殘差與預測候選；加入錯誤標註不改變輸出。兩軸的修正範圍、固定中心與方向，也在還原模型時逐圖檢查。'.replace('只读','只讀'))
    paragraph(doc,'限制模型容量、使用內外層分折及正常誤報檢查，可以控制部分過擬合風險，不能證明完全沒有 overfitting。'
        '同一 350 張驗證池已多輪使用，兩組分折重疊，配對區間未包含整段開發調整歷史。弱橢圓 F1 也不等於精確裂痕邊界表現。')
    paragraph(doc,'尺寸修正使用 Train 訓練折的缺陷弱標註，整體流程不是完全無監督。正式 Test pixel F1 紀錄仍為 0.885501，沒有新增 Test。')
