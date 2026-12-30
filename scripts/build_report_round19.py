"""Append independently verified grayscale intervention measurements."""
import json


def append_round19(doc,results,table,paragraph,picture):
    v=json.loads((results/'optimization_v19/verification.json').read_text(encoding='utf-8'));assert v['passed']
    seeds=(20261006,20261016)
    lookup={(r['arm'],r['fold_seed']):r for r in v['experiments'] if r['training_seed']==42}
    h=doc.add_heading('四十八　第十九輪 DRAEM 灰階對照',level=1);h.paragraph_format.page_break_before=True
    gray='／'.join(f"{lookup['gray',s]['held_out']['f1']:.6f}" for s in seeds)
    rgb='／'.join(f"{lookup['rgb',s]['held_out']['f1']:.6f}" for s in seeds)
    decision='通過兩個初始化的固定採用條件；仍未新增正式 Test 評估。' if v['adopt_candidate'] else '未通過固定採用條件，正式結果保留原 AE＋幾何。'
    paragraph(doc,f'灰階版本的保留 pixel F1 為 {gray}，匹配彩色版本為 {rgb}。{decision}')
    paragraph(doc,'本輪固定前輪 Perlin＋代理橢圓設定，只有受擾影像在所有增強與混合完成後作 BGR 亮度投影，'
        '再複製成三通道；支撐外的正常像素保持原值。先轉灰階再作色彩增強會重新產生色差，因此轉換放在最後。')
    table(doc,['方法','第一組保留 pixel F1','第二組保留 pixel F1'],[
        ['原 AE＋幾何',*[f"{lookup['gray',s]['baseline_f1']:.6f}" for s in seeds]],
        ['彩色 Perlin＋代理橢圓',*[f"{lookup['rgb',s]['held_out']['f1']:.6f}" for s in seeds]],
        ['灰階 Perlin＋代理橢圓',*[f"{lookup['gray',s]['held_out']['f1']:.6f}" for s in seeds]]],[6.5,5,5])
    paragraph(doc,'灰階從同一初始化重訓 100 epochs、3,200 次更新；第一初始化彩色對照沿用第十八輪已完整還原的權重。'
        '全部 100 epochs 的共同抽樣、原始彩色輸入與目標雜湊逐一匹配。800 張正常圖作梯度訓練，350 張驗證影像全部排除。')
    paragraph(doc,'灰階是事先固定的主要候選。彩色與灰階各只用每折 70 張內層資料選十個檢查點、原始／橢圓後處理與九門檻；'
        '外層 70 張只評分，不看外層結果再決定顏色版本。這輪設定仍受先前驗證結果啟發。')
    picture(doc,'round19_color_report.png','圖 28　匹配彩色與灰階版本的兩組保留 pixel F1，並列原 AE＋幾何參考。',width=15)
    h=doc.add_heading('四十九　第十九輪泛化檢查',level=1);h.paragraph_format.page_break_before=True
    for s in seeds:
        r=lookup['gray',s];ci=r['paired_rgb_difference_95']
        paragraph(doc,f"分折 {s}：灰階相對彩色 {r['rgb_difference']:+.6f}，逐圖配對 95% 差值區間 [{ci[0]:+.5f}, {ci[1]:+.5f}]；"
            f"相對原 AE {r['difference']:+.6f}。最大校正減保留 F1 {r['maximum_calibration_minus_held']:.5f}，正常誤報 {r['normal_false_images']}/200。")
    crossed=all(lookup['gray',s]['paired_rgb_difference_95'][0]<=0<=lookup['gray',s]['paired_rgb_difference_95'][1] for s in seeds)
    if crossed:
        paragraph(doc,'兩組灰階相對彩色的配對差值區間均包含 0，未顯示穩定增益。灰階 Recall 較高，但 Precision 下降且正常誤報增加；'
            '這輪顯示單純移除色差不足以改善整體 F1，仍不能排除顏色依賴與其他資料落差共同影響。')
    paragraph(doc,'採用門檻為兩組均比 AE 提高 >0.003、配對區間下界 >0、最大校正差距 <0.10，且正常誤報不增。'
        'seed42 通過才重訓 seed123 並再次核對；'
        f"本輪第二初始化{'已啟動' if v['repeat_gate']['repeat_seed123'] else '未啟動'}。")
    rows=[]
    for n in v['normal_reconstruction']:
        if n['seed']!=42:continue
        rows.append([n['arm'],f"{n['train_mean']:.6f}",f"{n['held_mean']:.6f}",f"{n['relative_gap']:.2%}"])
    table(doc,['第 100 epoch','正常訓練 MSE','正常保留 MSE','相對差距'],rows,[4,4.3,4.3,4.4])
    paragraph(doc,'重建 MSE 是正常背景的診斷，不是缺陷 F1，也未必對應內層選出的 epoch。固定合成診斷只更換背景池，'
        '沿用訓練紋理、生成器與橢圓目標；合成分數不能當成真實作業成績。')
    rows=[]
    for model in ['rgb','gray']:
        same=next(x for x in v['synthetic_diagnosis'] if x['arm']==model and x['seed']==42)
        opposite=next(x for x in v['cross_color_synthetic_diagnosis'] if x['model_arm']==model and x['seed']==42)
        get=lambda x:next(g for g in x['groups'] if g['group']=='held_normal')['metrics']['f1']
        rows.append([model,f"{get(same):.6f}",f"{get(opposite):.6f}"])
    table(doc,['第 100 epoch 模型','同色合成保留 F1','換色合成保留 F1'],rows,[6,5.5,5.5])
    rgb_same=next(x for x in v['synthetic_diagnosis'] if x['arm']=='rgb' and x['seed']==42)
    rgb_gray=next(x for x in v['cross_color_synthetic_diagnosis'] if x['model_arm']=='rgb' and x['seed']==42)
    paragraph(doc,'換色診斷固定第 100 epoch、門檻 0.5、相同合成目標，不參與選模。'
        f"彩色模型 F1 由 {get(rgb_same):.4f} 降至 {get(rgb_gray):.4f}，顯示顏色有影響；"
        '但灰階重訓未穩定提升真實 F1，不能解釋全部落差。')
    paragraph(doc,f"已還原 {v['new_checkpoints_restored']} 個新檢查點並核對 {v['candidate_image_predictions_verified']:,} 次候選預測（350 張原圖）。"
        '驗證池多輪重用、分折重疊，bootstrap 未含適應性設計，不能排除 overfitting。'
        '未新增 Test，正式 pixel F1 仍為 0.885501。')
