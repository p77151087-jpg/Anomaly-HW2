第二十五輪 Focal Frequency Loss AE 驗證
唐懷毅 P77151087

未通過預先固定的採用條件，保留原 AE 正式模型。
初次條件未全部通過，因此依事前規則沒有啟動第二個內層種子。
新增 AD_HW2_FFL_AE_唐懷毅_P77151087.docx 與 AD_HW2_FFL_AE.ipynb；既有主報告、主 Notebook、CW-SSIM Test 與 SSIM 補充保留。
此輪只用官方 Train 內部驗證，Test 比較維持五次，正式模型仍為第四輪原 AE，Test pixel F1 0.885501。

Notebook 預設只展示已完成 JSON，不做訓練或 Test 推論。ZIP 附新增 last.pt、固定程式與獨立核對。
從頭重現需另建工作目錄，先建立既有 AE、第十二輪 p0 MSE 對照、第二十四輪依賴及 validation 重建快取；大量快取未封裝。
請保留原結果，不用 Test 搜尋設定。完整交付 QA 使用原工作目錄與 archive 備份。
