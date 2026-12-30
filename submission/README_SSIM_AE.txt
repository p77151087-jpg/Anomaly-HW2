第二十四輪 SSIM AE 訓練與分數驗證
唐懷毅 P77151087

未通過預先固定的採用條件，保留原 AE 正式模型。
新增 AD_HW2_SSIM_AE_唐懷毅_P77151087.docx 和 AD_HW2_SSIM_AE.ipynb，主報告與既有 Test 補充保留。此輪全部為官方 Train 內部驗證，官方 Test 累計維持五次，正式模型仍為第四輪原 AE。

Notebook 預設只展示已完成 JSON，沒有神經訓練或 Test 推論。ZIP 附新 last.pt 與固定程式。從頭重現需先建立既有 AE、第十二輪 p0 MSE 對照、原 validation 殘差與前128張原訓練正常圖的重建快取；ML 快取未封裝。請在新工作目錄重建並保存原始結果，不用 Test 搜尋設定。完整交付 QA 依原工作目錄與 archive 備份執行。
