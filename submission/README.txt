最新第32輪補充　2026 年 10 月 16 日
已完成四個多尺度梯度AE新模型，沿用第30輪兩個FP32 MSE對照，固定20epochs、兩個種子、內層選模及兩組五折保留驗證。未通過採用條件，正式模型維持原AE。本輪未讀Test，累計維持五次。詳見 README_Gradient_AE.txt。以下第1至31輪紀錄完整保留。

最新第31輪補充　2026 年 10 月 16 日
已完成同架構AE、弱KL及強KL小型VAE共六個新模型，固定20epochs、兩個種子、內層選模及兩組五折保留驗證。未通過採用條件，正式模型維持原AE。本輪未讀Test，累計維持五次。詳見 README_VAE.txt。以下第1至30輪紀錄完整保留。

最新第30輪補充　2026 年 10 月 16 日
已完成同精度MSE、較弱及較強Contractive AE共六個新模型，固定20epochs、兩個種子、內層選模及兩組五折保留驗證。未通過採用條件，正式模型維持原AE。本輪未讀Test，累計維持五次。詳見 README_Contractive_AE.txt。以下第1至29輪紀錄完整保留。

最新第29輪補充　2026 年 10 月 15 日
已完成固定AE之橢圓軸長交叉預測重加權、兩個校正分組種子、內層選模與兩組五折保留驗證。四組均小幅提升，但兩組95%差值區間跨零，未通過採用條件。正式模型維持原AE；本輪未讀Test，累計維持五次。詳見 README_Robust_Geometry.txt。以下第1至28輪紀錄完整保留。

最新第28輪補充　2026 年 10 月 15 日
已完成只用正常資料的遮罩補圖AE、兩個訓練種子、同初始化MSE對照、內層選模及兩組五折保留驗證。詳見 README_Inpaint_AE.txt、補充報告與Notebook。沒有新增官方Test，累計維持五次。以下第1至27輪紀錄完整保留。

最新第27輪補充　2026 年 10 月 15 日
已完成固定ImageNet ResNet18正常局部特徵記憶庫、兩個抽樣種子、內層選模與兩組五折保留驗證。詳見 README_Patch_Memory.txt、補充報告與Notebook。沒有新增官方Test，累計維持五次，正式模型仍為原AE。以下第1至26輪紀錄完整保留。

最新第26輪補充　2026 年 10 月 15 日
已完成固定原 encoder、兩個小型 Feature AE 的正常資料訓練，原像素、10%混合與純特徵的內層選模及兩組五折保留驗證。詳見 README_Feature_AE.txt、Feature AE 補充報告與 Notebook。沒有新增官方 Test，累計維持五次，正式模型仍為原 AE。以下第1至25輪及 Test 紀錄完整保留。

最新第25輪補充　2026 年 10 月 13 日
已完成兩個 FFL AE 的正常資料訓練，MSE 與 MSE＋FFL 的匹配對照、內層選模及兩組五折保留驗證。詳見 README_FFL_AE.txt、AD_HW2_FFL_AE.ipynb 與 FFL AE 補充報告。此次未新增官方 Test，累計維持五次，正式模型仍為原第四輪 AE。以下第1至24輪與 Test 敘述為完整保留的歷史紀錄。

最新第24輪補充　2026 年 10 月 13 日
已完成兩個 SSIM AE 的正常資料訓練，四組損失／分數方法的兩初始化、兩組五折內部驗證。詳見 README_SSIM_AE.txt、AD_HW2_SSIM_AE.ipynb 與 SSIM AE 補充報告。此次未新增官方 Test，累計維持五次。以下 Test 與第1至23輪敘述為歷史紀錄。

最新 Test 補充　2026 年 10 月 13 日
固定原 AE 加 10% CW-SSIM 已完成一次官方 Test 比較，同一 Test 累計第五次 benchmark。前輪驗證未通過採用條件，原正式模型保留。請先看 README_CWSSIM_Test.txt 及 Test 補充報告／Notebook。下列原始紀錄保留截至第23輪驗證完成時的敘述。

AD HW2 — 唐懷毅 P77151087

主要提交檔案：AD_HW2_Report_唐懷毅_P77151087.docx、AD_HW2.ipynb。
hw2.py 為第一輪訓練程式，optimize_hw2.py 為第二輪區域優化，第三輪由 scripts/run_round3.py 執行；results 保存實測紀錄。
範圍：DAGM Class8，未包含 RSDDsI。

Colab：上傳 AD_HW2.ipynb，選 GPU 執行階段，依序執行。Notebook 本身包含所需程式，不需另行上傳 .py。
本機：安裝相容 CUDA 的 PyTorch，執行 pip install -r requirements.txt。
依序執行 python scripts/prepare_data.py、python hw2.py train、python hw2.py evaluate。
第二輪依序執行 python optimize_hw2.py search、regions、refine、freeze、evaluate。
第三輪執行 python scripts/run_round3.py，訓練兩個去雜訊 AE、分折幾何校正、固定設定後評估。
第四輪執行 python scripts/run_round4.py，比較尺寸正規化、規則化強度與誤報篩選，再鎖定設定測試。
第五輪執行 python scripts/run_round5.py，重現誤差歸因、資料量、新特徵、區域加權及模型平均比較。
第五輪新候選沒有穩定改善，保留第四輪 Test pixel F1 0.885501，不進行第五次 Test 評估。Oracle 分數只作誤差診斷，不能作實際成績。
第六輪執行 python scripts/run_round6.py。新增區域 CNN、MLP、殘差 CNN、kernel Dice 與局部 PCA 特徵；新網路使用真實 Train 弱遮罩進行有監督梯度訓練，AE 權重固定。
第六輪没有穩定提升，仍保留第四輪，Test 評估次數維持四次。fold 權重、內層選 epoch 紀錄、逐圖混淆計數與驗證腳本均已封裝。
第七輪執行 python scripts/run_round7.py，包含 20 張學習診斷、96/192/256 裁切比較、寬度與角度修正、資料增強對照。20 張記憶 F1 0.996429 不是泛化成績。
第七輪 192 寬度修正的兩次保留折為 0.899903、0.903973，沒有穩定改善，仍保留第四輪。
第八輪執行 python scripts/run_round8.py，實際完成合成裂痕預訓練、真實弱遮罩微調及四組匹配對照的兩次分折驗證。
第八輪沒有可靠收益，仍保留第四輪。合成精確遮罩 F1 不能當成真實弱橢圓成績；附預訓練權重、每折權重、紀錄與例圖。
第九輪執行 python scripts/run_round9.py，在同批合成裁切上改用擬合折估計的近似弱橢圓預訓練，比較微調與凍結的兩組五折。
第九輪未達採用條件；附 20 個分折編碼器、代理橢圓規則、真實預測權重及核對紀錄，Test 評估次數仍為四次。
第九輪重播入口依該次第八輪合成清單核對數量；接受數量可能隨獨立重訓改變，但裁切必須與同次參考逐筆相同。本機實測仍為 1,697 個。
第十輪執行 python scripts/run_round10.py，在各擬合折匹配合成輸入抽樣，直接沿用第九輪真實轉移訓練；兩組五折未達採用條件，保留第四輪。
第十輪附 20 個編碼器、老師與抽樣規則、每折真實權重、內層選 epoch 紀錄及逐圖混淆計數。重抽樣降低多樣性，另核對合成與真實擬合差距；仍未新增 Test 評估。
第十一輪執行 python scripts/run_round11.py，比較四種 CNN 修正層 Dropout；相同批次與增強亂數的兩組五折沒有穩定收益，仍保留第四輪。
第十一輪附 40 個修正權重、逐圖混淆計數、內層選 epoch 與過擬合核對；不重新訓練既有 20 個合成編碼器，不新增 Test 評估。
第十二輪執行 python scripts/run_round12.py，從頭訓練 0、0.05、0.10、0.20 bottleneck Dropout2d 的兩種種子 AE；固定正常圖、批次順序與第 20 epoch。
第十二輪附八個 AE 最終權重、loss 曲線、兩組五折的 5,600 張保留預測與正常重建核對。未達採用條件，維持第四輪正式結果，Test 評估仍四次。
第十三輪執行 python scripts/run_round13.py，固定三個 AE 的四種推論時翻轉／旋轉整合；兩組五折無穩定收益，保留第四輪。
第十三輪附 3,500 張保留及 14,000 張擬合預測、逐圖混淆計數、正常重建統計及權重／逆轉換核對；沒有新增 Test 評估。
第十四輪執行 python scripts/run_round14.py，比較原圖與原圖加三個固定 AE 殘差的小型 U-Net 像素分割；以內部驗證選 epoch／門檻，再外層評分。
第十四輪附 40 個 U-Net 內外層權重與兩組五折紀錄，核對分折、正規化、裁切亂數及逐圖計數；未達採用條件，仍保留第四輪，不新增 Test 評估。
第十五輪執行 python scripts/run_round15.py，比較U-Net擴展門檻、重疊裁切推論與全圖訓練；只以內部驗證選門檻及epoch，外層評分。
第十五輪附新增內外層權重、內部門檻表、第二初始化的預先計算條件與逐圖計數；未達正式採用條件，保留第四輪，不新增Test評估。
第十六輪執行 python scripts/run_round16.py，固定全圖U-Net的20個內外層權重，內層選橢圓後處理，外層評分；沒有神經重訓或新增Test評估。
第十六輪附140候選的內層選擇、兩組五折逐圖計數、固定例圖及獨立繪製核對；正式模型仍為第四輪，弱橢圓F1不等於裂痕邊界精度。
第十七輪先執行 python scripts/prepare_draem17.py，再執行 python scripts/run_round17.py，最後可執行 python scripts/diagnose_round17.py。
第十七輪使用原版完整寬度DRAEM，重建與分割以MSE+SSIM+Focal共同更新；800正常圖訓練，真實弱遮罩只作內層校正。
固定100epochs及3200次更新，不是原作者700epochs的精確重現；結果與限制另見Word與Notebook。仍無新的Test評估。
DRAEM需要Python3.10至3.12、numpy1.26.4、imgaug0.4.0及影像依賴；Notebook附隔離安裝步驟。
主提交ZIP保留既有AE/U-Net權重與DRAEM程式、雜湊、候選表和圖表；大型DRAEM權重及機率快取保留在本機results/optimization_v17，不重複封裝，可從頭重訓。
第十八輪執行 python qa/preflight_draem18.py，再執行 python scripts/run_round18.py。四組完整聯合DRAEM比較Perlin/細裂痕與精確/代理橢圓目標；匹配初始化、抽樣與100epochs預算。
第十八輪主要方法內層選四組與epoch/門檻，外層只評分；所有新權重、逐圖候選計數與抽樣雜湊均核對，沒有新增Test評估。代理橢圓由合成支撐產生，不讀真實標註；大型權重與機率快取留在本機results/optimization_v18，可從頭重訓。
第十九輪執行 python scripts/run_round19.py，先自動檢查配對樣本與共同梯度，再訓練增強後灰階的完整DRAEM；固定前輪Perlin＋代理橢圓，逐epoch核對彩色輸入、目標與抽樣。
第十九輪彩色seed42對照沿用第十八輪完整權重與機率快取；由ZIP重現需依序重訓第17、18輪，再執行19。請先備份results/optimization_v19的已完成JSON，不把它當成已有權重的訓練目錄。主ZIP附新程式與完整JSON；大型DRAEM權重及機率快取留在本機。
第二十輪執行 python scripts/run_round20_layout.py，測原始像素裁切、Class8正常紋理合成及兩者組合；維持完整DRAEM與100epochs預算。由ZIP重現需先備份第20輪JSON，完整重訓第18輪取得匹配DTD對照；大型第20輪權重與機率快取留在本機。
原 scripts/check_round20.py 的區塊稽核因 np.array 與 np.stack 張量記憶體排列不同而失敗；修正版只匹配排列，原有逐位元一致與全部驗證條件不變。原始來源、失敗日誌及診斷另存，Notebook包含歷史日誌以保留證據；使用 run_round20_layout.py 重現。
第二十一輪執行 python scripts/run_round21.py，以固定AE殘差橫向剖面作小幅短軸修正；教師在訓練群組內三折交叉配適，內層選零修正或六個Ridge設定。由ZIP重現需先備份第21輪JSON與joblib模型。沒有新增正式Test；驗證池仍反覆使用。
第二十二輪執行 python scripts/run_round22.py，以39個橫向／縱向殘差特徵修正雙軸，內層選不修正、Ridge或深度2的梯度提升樹；外層只評分。附30個尺寸模型，重訓前先備份第22輪JSON與joblib。未通過採用條件，正式模型維持第四輪；沒有新增Test，不能保證完全沒有過擬合。
第二十三輪執行 python scripts/run_round23.py，再 python scripts/diagnose_round23.py；先安裝 pyrtools==1.0.10 至 .vendor/cwssim23，以及 opencv-python-headless。固定AE，只比較CW-SSIM融合分數，正常尺度用原訓練正常圖校正。第23輪完整JSON已封裝，CW快取與Windows套件未封裝；重跑前備份第23輪結果與快取，先建立AE及第13輪baseline。沒有新增Test，驗證池重用仍有過擬合風險。
由ZIP重新訓練第17／18輪前，請先把results/optimization_v17與results/optimization_v18移至備份目錄，再執行流程；ZIP中的JSON是既有實測紀錄，沒有對應的大型聯合權重。保留第1至16輪的參考結果與AE／U-Net權重。未完成實驗也不會被程式靜默覆寫，需先備份該輪結果後整組重跑。Notebook在DRAEM步驟前核對並還原原始程式換行，避免Windows／Linux文字寫入使固定雜湊失效。
參數由 Train 驗證資料選出，但同一 Test 已看過前三輪結果，屬重複 benchmark，並非全新保留資料。
第一輪 Test pixel F1 0.470246；第二輪 0.706275。模型權重相同，重建 MSE 維持 0.00103713。
第三輪 Test pixel F1 0.842324，尚未超過 0.96；另列 image F1 0.934169。
第四輪 Test pixel F1 0.885501；另列 image F1 0.993333，不能用 image F1 代替像素目標。
第三輪神經網路以真實正常圖訓練，但幾何迴歸使用 Train 缺陷弱遮罩，不能宣稱整個系統完全無監督。
已有 result.json 的實驗會略過；要完整重跑，請把程式放在新的空白工作目錄，勿一起複製 results。
封裝附 E0、E7 及兩個去雜訊模型權重；全部第一輪模型權重保留在原始工作目錄 results。
資料集約 393 MB，會由官方下載並核對 MD5，未塞入提交壓縮檔。
第一輪 seed 42，新增去雜訊模型 seed 42、123；不同 GPU／套件版本仍可能產生數值差異。
