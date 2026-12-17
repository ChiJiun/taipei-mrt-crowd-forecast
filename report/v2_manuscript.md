# 台北捷運全網短期站點人流預測與擁擠預警

## 摘要

本研究使用台北捷運分時起訖站資料，預測各站未來一至兩小時的進站人次與依進站小時歸戶的目的地旅次。LightGBM、GRU、TCN、STGCN 與 Graph WaveNet 採用相同的時間切分、資訊可用規則、站點有效方向遮罩及評分樣本。研究以同架構對照檢驗實體路網、訓練期起訖站流向及自適應圖的作用，並比較直接預測和以歷史剖面為基準的殘差學習。模型、評分鍵與預警門檻都以 8 月驗證選定，鎖定後對 9 月執行一次統一評估，共 18 組比較、32 個模型與種子組合、258,326 筆評分樣本。9 月四任務等權 MAE 以殘差目標的 LightGBM（G5）最低，為 65.82 人次，較修正日別基準 G0b 低 3.96 人次（日區塊 bootstrap 95% 區間 −4.85 至 −3.10）。最佳深度模型為自適應圖 Graph WaveNet（76.46 ± 2.41），與 G5 的逐時損失差異經 HAC 修正的 Diebold–Mariano 檢定仍顯著。同架構內，自適應圖較固定 OD 圖低 11.47 人次，STGCN 的 OD 圖較單位矩陣低 4.30 人次，三個種子方向一致。以 8 月門檻回放 9 月，G5 的總流量擁擠預警在全部站時的 Recall 為 0.71–0.81、Precision 為 0.94–0.97；在歷史剖面不會觸發的非例行站時，Recall 降至 0.20–0.44。

## 1　緒論

捷運站的進站量隨通勤時段與日別變化，轉乘結構和站間旅次分布也可能影響短期預測。逐時預測可以提供站務規劃與預警的提早資訊。開放起訖站資料的時間欄位依進站小時計算，部分目的地資訊要等旅客完成旅次才會完整。若把同小時完整的目的地旅次當作即時輸入，模型得到的資訊會超出實際發報時點的可用範圍。

本研究把站點短期預測拆成四個任務，分別為進站及目的地旅次的 $t+1$ 與 $t+2$。主要問題有三個層次。第一，校正日別、加入空間資訊與改用殘差目標是否改善樹模型。第二，在同一圖模型架構內，實體路網、歷史起訖站流向和自適應圖各帶來多少效益，以及學習到的邊在不同種子之間是否一致。第三，在相同評分口徑下，樹模型和深度模型的差異能否轉化成更有效的擁擠預警。預警的評估同時考慮提前偵測、漏報、誤報和每日全網告警負擔。

## 2　相關研究

Hung 等人以台北捷運紅線的逐時人流，研究納入天氣、空氣品質、假日與活動的多教師知識蒸餾。其研究範圍提供台北捷運的在地參照。本研究以 122 個全網面板站名為比較範圍，將樹模型的特徵消融與圖模型的結構對照放在同一評估設計下。線上捷運 OD 預測研究也指出，仍在途的乘客使最近時段的 OD 資訊不完整，因此本研究的主要情境採進站資訊作為近期觀測流。[1][2]

STGCN 以圖卷積及時間卷積建模交通序列，Graph WaveNet 則加入由資料學習的鄰接關係。Liu 等人結合實體與虛擬關係預測捷運人流。Gao 等人的 ReDyNet 進一步建模實體連接、環境及流量觸發的關係。本研究在各架構內固定其餘設定，再改變圖的來源。STGCN 的單位矩陣對照讓各站可用自身時間序列，提供評估跨站傳播效益的基準。[3][4][5][6][7]

LightGBM 適合整合疏密不一的表格特徵，表格模型比較研究也支持把梯度提升樹作為深度模型的基準。多任務結果需要對齊切分、遮罩和評分樣本；MASE 另外用訓練期季節基準提供相對尺度。預警事件的類別比例不均，因此報告以 AP、Precision、Recall 與營運負擔共同判讀。[8][9][10][11][12]

## 3　資料與資訊可用性

主研究面板涵蓋 2025 年 10 月至 2026 年 9 月。時間採 Asia/Taipei，小時索引為 $t$。$t$ 小時觀測完成後發報，目標時間是 $t+h$。$\mathrm{entries}(t)$ 表示在 $t$ 進站的人次。$\mathrm{exits}(t)$ 表示於 $t$ 進站、以該站為目的地的旅次數，時間索引沿用進站小時。資料來自臺北大眾捷運公司分時 OD 開放資料。辦公日曆使用 TaiwanCalendar 整理的人事行政總處日曆，氣象來源為 Open-Meteo；既有歷史氣象代理值為模式分析值。 [13][14][15][16]

主比較保留 **122 個面板站名**，其中 3 個站名缺進站方向、14 個站名缺目的地旅次方向。結構性缺失由站點對應表固定，適用於損失與評分。路網與斷面分析使用 **118 個實體節點**；站型 K-means 使用 **108 個分群單位**。這三種口徑應附在對應的表格。總流量擁擠門檻只對雙向有效的站設定。 [F-3 資料契約](../docs/v2_data_contract.md)

依目標時間切分，訓練截至 **2026-07-31 23:00**，8 月為驗證，9 月為封存測試。日別分為平日與補班日、一般週六、週日與指定假日；春節連假區段中的週六歸入第三組。歷史剖面、尺度、擁擠標籤門檻及 OD 矩陣只用訓練期資料擬合。主比較採用 **past_only / entries_only**。模型使用起點已完成的進站觀測、可預知日曆與訓練期資訊，近期目的地旅次標為不可得。天氣、活動及颱風資料保持關閉，以對齊 G 與 H 的主要實驗設定。 [F-3 資料契約](../docs/v2_data_contract.md) · [研究規劃](../docs/v2_research_plan.md)

## 4　方法

### 4.1　LightGBM 與特徵消融

LightGBM 跨站共用模型，每個預測時距與方向有獨立的任務模型。G0a 與 G0b 採配對設計，只改日別及其衍生歷史剖面。G0a 重現 v1 實際運作的二類日別，G0b 使用修正的三類日別。另保留 history-only 作為僅使用有限進站歷史的對照。G1、G2 和 G3 分別加入鄰站／同線／全網進站特徵、OD 流向特徵，以及兩者的組合。G4 比較 8／16 維訓練期 OD-SVD 特徵，並在固定維度下比較保留或移除站點 ID。G5 與 G3 使用相同特徵和權重，將目標改為 $(y-\mathrm{HA})/\mathrm{scale}$，預測時還原至原始人次並設下限零。G7 交接已驗證的 G5；動態剖面 G6 和延伸設定留待後續。 [G 交接清單](../results/v2/validation/g-ablation-validation-f3/handoff.json)

### 4.2　深度時間序列與時空圖模型

深度模型共用 24 小時觀測視窗、觀測遮罩、目標遮罩、已知日曆與週期特徵，聯合輸出兩個預測時距和兩個方向。H1 包含 GRU、TCN 及相同架構的三種 STGCN。三種 STGCN 分別使用單位矩陣、實體路網與訓練期 OD。OD 圖先在 118 個實體節點聚合，再依共用站序展開；對缺少入向 OD 的 10 個站名，以訓練期出向分布反向構成代理，並另做排除該批站名的評分敏感度分析。 [H1 r2 審查證據](../results/v2/validation/h1-review-aug-r2/review.json)

Graph WaveNet 以擴張時間卷積和雙向圖擴散建模，H6 使用固定訓練期 OD 圖，H7 使用由站點嵌入學得的自適應圖。兩組均採用兩個方向的 support，因此圖傳播的基礎寬度一致。H7 的權重由低秩站點嵌入經 ReLU 與列方向 softmax 產生。圖分析比較非對角權重與 Top-8 邊，並檢查嵌入與已建立的站型分群的關聯。凍結換圖在推論時替換 support，量測已訓練權重對圖變化的敏感度。 [H2 r2 交接](../results/v2/validation/h2-validation-r2-summary/j_handoff.json)

### 4.3　擁擠預警與斷面負荷

預警以站點總旅次（進站加目的地旅次）的訓練期門檻定義代理標籤。相對標籤使用各站訓練期 P95；雙門檻標籤另要求超過全網站時 P95（6,260 人次）。分數為 G5 的總流量預測除以對應門檻，雙門檻取兩個比值的較小者。每個標籤與時距的決策門檻取 8 月 Recall 至少 0.7 的最高觀測分數，並寫入鎖定清單。v1 的直接分類器只有 9 月分數、沒有 v2 鍵上的 8 月分數，因此不納入本次鎖定，只保留為歷史對照。評估單位為雙向有效的 105 站的站時，另以訓練期歷史剖面是否已超過門檻區分例行與非例行站時，並報告 AP、Precision、Recall、F1、全網每日告警與誤報量，以及漏報對誤報 5:1、10:1、20:1 的成本敏感度。總流量屬於閘門／旅次代理，車廂與月台擁擠的驗證另需實際載重或密度觀測。斷面與轉乘負荷由實際進站量或預測進站量套用相同 OD 指派而得，兩種推估值的差距量化進站預測誤差在指派下的傳遞。 [17] · [正式評估契約](../configs/v2/j_results_contract.json)

## 5　實驗設計與評估

F-3 在預測前固定評分鍵。8 月聯合比較排除無法同時涵蓋兩個預測時距的邊界起點，保留 743 個共同預測起點。評分排除目標時段 01–05 時，保留 00 時，進站每個時距各 69,972 筆、目的地旅次各 63,504 筆，共 **266,952** 筆。任務以人次尺度計算 MAE、RMSE、WAPE 及 MASE；MASE 使用訓練期 168 小時季節基準。四任務等權平均 MAE 用於驗證選模，並保留逐任務結果。G 的消融採以目標日為區塊的配對 bootstrap，避免把同一天多站點當作獨立樣本。 [F-3 資料契約](../docs/v2_data_contract.md) · [正式評估契約](../configs/v2/j_results_contract.json)

G 的主要消融共用 3,000 輪上限與 100 輪早停耐心，使用 seed 42。深度模型以 RTX 2050 執行 r2，使用相同 60 epoch 上限、patience 5 與 seeds 42、123、2026。先各 seed 計算四任務等權平均，再報跨 seed 平均及樣本標準差。8 月同時用於早停與驗證回報，其成績反映經過選擇的 checkpoint。正式 9 月評估先固定模型程式、模型檔和設定的指紋、圖、比較名單、種子、門檻與評分輸出，再執行一次。 [J 鎖定流程](../docs/v2_j_preflight.md)

9 月評分鍵沿用 F-3 規則，共 599 個評分起點與 30 個目標日，進站每個時距 67,711 筆、目的地旅次每個時距 61,452 筆，合計 **258,326** 筆；有序鍵雜湊在讀取後與鎖定值核對一致。第一次正式執行因入口程式的讀取許可在 `python -m` 啟動下被重複載入而於讀取前中止，面板檔未被計算雜湊或開啟。修正入口後重新打包、重跑前置檢查並以新的執行編號 r2 鎖定，比較名單、模型檔、種子與門檻皆未改變；原紀錄與保留分支均保存。 [修正紀錄](../docs/v2_j_correction_r2.md) · [r2 鎖定清單](../results/v2/locked_manifest.json) · [r2 執行紀錄](../results/v2/j-execution/j-v2-september-2026-r2.json)

9 月結果的推論採三種互補方式。G 消融以目標日為區塊做 2,000 次配對 bootstrap（seed 42），四任務等權差值使用相同的抽樣日。深度模型報告同種子差值。事先指定的三組主要比較（G5 對 STGCN OD、G5 對 Graph WaveNet 自適應圖、G0b 對 G5）以 Diebold–Mariano 檢定 [18] 判讀：損失為營運時段絕對誤差，先對每個目標小時跨站與四任務平均，深度模型使用三種子平均預測，變異數採 Newey–West HAC [19]（落後 5 期），並以 Holm 法 [20] 處理三組比較。 [分析程式](../src/v2/j_report.py)

## 6　8 月驗證結果

| 工作流 | 模型 | 四任務等權 MAE | 樣本 SD | 種子數 |
| --- | --- | ---: | ---: | ---: |
| G | history-only | 131.69 | — | 1 |
| G | G0a 舊日別 | 71.12 | — | 1 |
| G | G0b 修正日別 | 70.76 | — | 1 |
| G | G3 空間 direct | 68.41 | — | 1 |
| G | G5 同特徵 residual | 66.62 | — | 1 |
| H1 r2 | GRU | 107.61 | 2.95 | 3 |
| H1 r2 | TCN | 95.05 | 1.48 | 3 |
| H1 r2 | STGCN Identity | 93.85 | 3.58 | 3 |
| H1 r2 | STGCN Physical | 91.71 | 2.96 | 3 |
| H1 r2 | STGCN OD | 90.08 | 1.77 | 3 |
| H2 r2 | Graph WaveNet H6 固定 OD | 91.06 | 4.25 | 3 |
| H2 r2 | Graph WaveNet H7 自適應 | 80.36 | 2.43 | 3 |

表中單一種子的 SD 無法估計。版本與證據見 [G0 摘要](../results/v2/validation/g0-validation-f3-3000/handoff.json)、[G 配對區間](../results/v2/validation/g-ablation-validation-f3/paired_ci.csv)、[H1 r2](../results/v2/validation/h1-review-aug-r2/macro_summary.csv)、[H2 r2](../results/v2/validation/h2-validation-r2-summary/macro_summary.csv)。

**日別與目標消融。** G0b 的等權點估計較 G0a 低 0.36 人次，四個任務的整體差值區間均跨零。一般週六的四個任務點估計皆變差，週日與指定假日皆改善，兩種子集各只有五個目標日。G5 在相同 3,000 輪預算下較 G3 低 1.79 人次，四個任務的配對區間均低於零。排除小南門一筆極端預測後，進站 $t+2$ 的差距由約 −1.81 變為 −1.48 人次。32 個新模型中有 30 個達輪數上限，方法之間的細微排序和收斂仍有不確定性。 [日別配對表](../results/v2/validation/g0-validation-f3-3000/daytype_paired.csv) · [消融與限制](../results/v2/validation/g-ablation-validation-f3/handoff.json)

**圖結構對照。** H1 r2 的 15 組訓練皆於 60 輪上限前針對驗證集早停。STGCN OD 相對 Identity 的同種子差為 −3.78 ± 2.58 人次，三個種子方向一致。OD 與 Physical 在個別種子的排序有反轉。H2 r2 的六組訓練同樣在達上限前早停，H7 相對 H6 的同種子差為 −10.70 ± 4.56 人次。H6 在第 21 至 44 輪停止，延長預算後改善幅度因種子而異，跨種子 SD 由 r1 的 0.55 增至 r2 的 4.25。三個種子的比較用來描述方向和變異。 [H1 r2 停止證據](../results/v2/validation/h1-review-aug-r2/epoch_budget.csv) · [H2 r2 停止證據](../results/v2/validation/h2-validation-r2-summary/epoch_budget.csv)

**圖的穩定性。** H7 跨種子平均 Top-8 邊重疊為 19.9%，與訓練期功能相似圖的 Pearson 相關為 −0.026。ReLU 前嵌入與 K-means 站型的平均 ARI 為 0.246、NMI 為 0.353。這些結果顯示低預測誤差可以伴隨較弱的跨種子邊一致性。嵌入分析與經 softmax 形成的鄰接矩陣分開解讀。 [圖比較](../results/v2/validation/h2-validation-r2-summary/graph_comparisons_summary.csv) · [站型一致性](../results/v2/validation/h2-validation-r2-summary/embedding_type_agreement_summary.csv)

## 7　9 月正式評估結果

本章數字全部來自執行 `j-v2-september-2026-r2` 的公開產物，期間為 2026-09-01 00:00 至 09-30 23:00 的目標時間，口徑為 122 個面板站名、past_only / entries_only、F-3 固定評分鍵。 [逐筆預測與分數](../results/v2/final/j-v2-september-2026-r2/result.json) · [整理表](../results/v2/final-analysis/j-v2-september-2026-r2/run.json)

### 7.1　主結果

| 工作流 | 模型 | 圖 | 種子數 | 四任務 MAE | 樣本 SD | WAPE | MASE | 8 月 MAE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G | history-only | — | 1 | 128.62 | — | 0.129 | 0.977 | 131.69 |
| G | G0a 舊日別 | — | 1 | 71.12 | — | 0.071 | 0.541 | 71.12 |
| G | G0b 修正日別 | — | 1 | 69.78 | — | 0.070 | 0.531 | 70.76 |
| G | G1 鄰站／同線／全網 | 實體 | 1 | 67.71 | — | 0.068 | 0.516 | — |
| G | G2 OD 流向 | OD | 1 | 67.90 | — | 0.068 | 0.517 | — |
| G | G3 空間 direct | 實體＋OD | 1 | 67.61 | — | 0.068 | 0.515 | 68.41 |
| G | G4 8 維 SVD、含站 ID | OD-SVD | 1 | 69.63 | — | 0.070 | 0.530 | — |
| G | G4 8 維 SVD、無站 ID | OD-SVD | 1 | 69.74 | — | 0.070 | 0.531 | — |
| G | G4 16 維 SVD、含站 ID | OD-SVD | 1 | 70.03 | — | 0.070 | 0.533 | — |
| G | G4 16 維 SVD、無站 ID | OD-SVD | 1 | 69.66 | — | 0.070 | 0.530 | — |
| G | **G5 同特徵 residual** | 實體＋OD | 1 | **65.82** | — | **0.066** | **0.501** | 66.62 |
| H1 | GRU | — | 3 | 105.31 | 4.43 | 0.106 | 0.802 | 107.61 |
| H1 | TCN | — | 3 | 92.36 | 1.54 | 0.093 | 0.704 | 95.05 |
| H1 | STGCN Identity | 單位矩陣 | 3 | 90.62 | 4.40 | 0.091 | 0.690 | 93.85 |
| H1 | STGCN Physical | 實體 | 3 | 87.43 | 3.08 | 0.088 | 0.666 | 91.71 |
| H1 | STGCN OD | OD | 3 | 86.32 | 3.50 | 0.087 | 0.658 | 90.08 |
| H2 | Graph WaveNet 固定 OD | OD 雙向 | 3 | 87.93 | 4.25 | 0.088 | 0.670 | 91.06 |
| H2 | **Graph WaveNet 自適應** | 自適應雙向 | 3 | **76.46** | 2.41 | **0.077** | **0.583** | 80.36 |

WAPE 與 MASE 為四任務平均；深度模型先在各種子內平均，再報跨種子平均與樣本標準差。8 月欄沿用第 6 章。 [主表](../results/v2/final-analysis/j-v2-september-2026-r2/main_macro.csv)

9 月的排序與 8 月一致。G5 在四個任務都最低，進站 $t+1$、$t+2$ 分別為 53.26 與 60.06 人次，目的地旅次 $t+1$、$t+2$ 為 73.25 與 76.70 人次。所有 LightGBM 設定都低於所有深度模型。深度模型中最佳的 Graph WaveNet 自適應圖仍比 G5 高 10.65 人次，其次是 STGCN OD 與 Graph WaveNet 固定 OD。各模型 9 月 MAE 都比 8 月略低或持平，因此 8 月到 9 月沒有出現明顯的分布偏移。目的地旅次任務的誤差在每個模型都高於進站任務，符合目的地旅次只能由近期進站推估的資訊限制。 [逐任務表](../results/v2/final-analysis/j-v2-september-2026-r2/main_task.csv)

### 7.2　LightGBM 配對消融

| 比較 | 改變 | 四任務 ΔMAE | 95% 區間 | 判讀 |
| --- | --- | ---: | --- | --- |
| G0b vs G0a | 二類改三類日別 | −1.34 | [−2.15, −0.55] | 改善 |
| G1 vs G0b | 加實體／同線／全網進站 | −2.07 | [−2.71, −1.45] | 改善 |
| G2 vs G0b | 加訓練期 OD 流向 | −1.89 | [−2.38, −1.41] | 改善 |
| G3 vs G0b | 兩者合併 | −2.17 | [−2.81, −1.52] | 改善 |
| G1 vs G3 | 移除 OD 特徵 | +0.10 | [−0.08, 0.30] | 跨零 |
| G2 vs G3 | 移除實體特徵 | +0.29 | [−0.04, 0.59] | 跨零 |
| G4 8 維含 ID vs G0b | 加 OD-SVD | −0.16 | [−0.26, −0.04] | 微小改善 |
| G4 8 維無 ID vs G0b | 加 OD-SVD、移除 ID | −0.04 | [−0.25, 0.16] | 跨零 |
| G4 16 維含 ID vs G0b | 加 OD-SVD | +0.24 | [0.09, 0.38] | 變差 |
| G4 16 維無 ID vs G0b | 加 OD-SVD、移除 ID | −0.12 | [−0.34, 0.10] | 跨零 |
| G4 8 維：無 ID vs 含 ID | 移除站 ID | +0.11 | [−0.12, 0.34] | 跨零 |
| G4 16 維：無 ID vs 含 ID | 移除站 ID | −0.36 | [−0.55, −0.19] | 改善 |
| G5 vs G0b | 空間特徵＋殘差目標 | −3.96 | [−4.85, −3.10] | 改善 |
| **G5 vs G3** | 只改為殘差目標 | **−1.79** | [−2.40, −1.26] | 改善 |

Δ 為前者減後者，負值代表前者誤差較低；區間以 30 個目標日為區塊做配對 bootstrap。 [配對區間](../results/v2/final-analysis/j-v2-september-2026-r2/g_paired_ci.csv)

殘差目標的效益在 9 月得到確認。G5 與 G3 的特徵和權重相同，進站 $t+1$、$t+2$ 與目的地旅次 $t+1$、$t+2$ 的差值為 −2.14、−1.80、−1.39 與 −1.83 人次，區間都不含零，大小與 8 月的 −1.79 相同。空間特徵帶來約 2 人次的改善，但實體與 OD 兩組特徵高度重疊：在 G3 中移除任一組，差值區間都跨零。OD-SVD 嵌入幾乎沒有額外效益，16 維含站 ID 的設定甚至變差；移除站 ID 在 16 維時改善 0.36 人次。修正日別在 9 月的四任務差值區間不含零，比 8 月更明確，主要來自目的地旅次任務（−2.50 與 −1.90），進站 $t+1$ 的差值仍跨零。

### 7.3　圖結構與深度模型對照

| 同種子比較 | seed 42 | seed 123 | seed 2026 | 平均 ± SD | 方向一致 |
| --- | ---: | ---: | ---: | ---: | --- |
| STGCN OD − Identity | −2.25 | −6.29 | −4.36 | −4.30 ± 2.02 | 是 |
| STGCN Physical − Identity | −1.81 | −1.10 | −6.68 | −3.20 ± 3.04 | 是 |
| STGCN OD − Physical | −0.44 | −5.19 | +2.31 | −1.11 ± 3.80 | 否 |
| Graph WaveNet 自適應 − 固定 OD | −6.19 | −12.93 | −15.28 | −11.47 ± 4.72 | 是 |

[同種子差值](../results/v2/final-analysis/j-v2-september-2026-r2/graph_same_seed.csv)

在 STGCN 內，加入實體圖或 OD 圖都比單位矩陣低，三個種子方向一致，顯示跨站傳播對同一架構有實質幫助；OD 與 Physical 之間的排序隨種子反轉，和 8 月相同。Graph WaveNet 自適應圖相對固定 OD 圖的差距在 9 月擴大為 11.47 人次，三個種子都同方向。這項差距同時包含可學習的站點嵌入與圖結構本身，8 月分析也顯示自適應圖的邊在不同種子間只有約 20% 重疊，因此只能說明自適應機制整體的效益，不能把學到的邊解讀為穩定的站間關係。

### 7.4　事先指定的主要比較

| 比較 | 逐時平均損失差 | HAC 落後 | DM 統計量 | Holm 調整 p |
| --- | ---: | ---: | ---: | --- |
| G5 − STGCN OD | −12.60 | 5 | −11.55 | < 0.001 |
| G5 − Graph WaveNet 自適應 | −6.14 | 5 | −10.41 | < 0.001 |
| G0b − G5 | +3.91 | 5 | +10.94 | < 0.001 |

損失差以 570 個目標小時的跨站四任務平均絕對誤差計算；深度模型使用三種子平均預測。此處的逐時平均以樣本數加權，數值與表 7.1 的等權四任務平均不同。 [DM 檢定](../results/v2/final-analysis/j-v2-september-2026-r2/dm_tests.csv)

三組比較在 Holm 調整後都顯著。G5 優於兩個最佳圖模型，也優於修正日別的基準。DM 的損失差使用三種子平均預測與逐時樣本加權，大小不宜和表 7.1 的等權差值直接相減比較。

### 7.5　日別子集

| 模型 | 平日（20 日） | 一般週六（4 日） | 週日與指定假日（6 日） |
| --- | ---: | ---: | ---: |
| G0a | 69.34 | 81.12 | 70.37 |
| G0b | 68.75 | 78.98 | 67.08 |
| G3 | 66.33 | 77.58 | 65.22 |
| G5 | 63.94 | 76.82 | 64.74 |
| STGCN OD | 85.78 | 97.48 | 80.68 |
| Graph WaveNet 自適應 | 74.69 | 87.71 | 74.88 |

數值為四任務等權 MAE，深度模型為三種子平均。 [日別表](../results/v2/final-analysis/j-v2-september-2026-r2/daytype_macro.csv)

一般週六是所有模型最難預測的日別。三類日別使週六與週日／假日的誤差都比 G0a 低，與 8 月週六變差的觀察不同；9 月只有 4 個一般週六，這項差異仍需更多月份確認。G5 相對 G3 的改善主要集中在平日（−2.39），在週日與指定假日只有 −0.48。

### 7.6　擁擠預警

| 標籤 | 時距 | 子集 | 正例 | AP | Precision | Recall | F1 | 告警／日 | 誤報／日 | 漏報／日 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 相對 | 1 | 全部 | 4,265 | 0.954 | 0.945 | 0.781 | 0.855 | 117.5 | 6.5 | 31.2 |
| 相對 | 2 | 全部 | 4,265 | 0.960 | 0.956 | 0.732 | 0.830 | 108.9 | 4.8 | 38.0 |
| 相對 | 1 | 非例行 | 865 | 0.711 | 0.803 | 0.325 | 0.463 | 11.7 | 2.3 | 19.5 |
| 相對 | 2 | 非例行 | 865 | 0.692 | 0.825 | 0.201 | 0.323 | 7.0 | 1.2 | 23.0 |
| 雙門檻 | 1 | 全部 | 1,312 | 0.953 | 0.946 | 0.805 | 0.870 | 37.2 | 2.0 | 8.5 |
| 雙門檻 | 2 | 全部 | 1,312 | 0.953 | 0.968 | 0.712 | 0.820 | 32.2 | 1.0 | 12.6 |
| 雙門檻 | 1 | 非例行 | 349 | 0.709 | 0.794 | 0.441 | 0.567 | 6.5 | 1.3 | 6.5 |
| 雙門檻 | 2 | 非例行 | 349 | 0.698 | 0.845 | 0.249 | 0.385 | 3.4 | 0.5 | 8.7 |

評估單位為 105 個雙向有效站的站時（每個時距 59,745 筆），每日數值以 30 個全網日平均；門檻為 8 月鎖定值。 [預警表](../results/v2/final-analysis/j-v2-september-2026-r2/alerts.csv)

以 8 月鎖定的門檻回放 9 月，全部站時的 Recall 介於 0.71 與 0.81，與 8 月設定的 0.7 相符或略高；Precision 在 0.94 以上，全網每日誤報只有 1 至 6.5 次。這些擁擠站時大多是例行尖峰，歷史剖面本身就會超過門檻。非例行站時才是預警真正需要補足的部分，此時 Recall 降至 0.20–0.44，$t+2$ 又低於 $t+1$，Precision 仍維持 0.79 以上。也就是說，G5 發出的非例行告警多半正確，但多數非例行擁擠沒有被提前預測。若漏報成本為誤報的 10 倍，雙門檻 $t+1$ 的每日成本為 87.3 個誤報當量，相對標籤 $t+1$ 為 318.5，主要都來自漏報；不同成本比只改變尺度，不改變以漏報為主的結論。直接分類器未納入鎖定，本章沒有直接分類與迴歸加門檻的 9 月比較。

## 8　討論與限制

**為何圖模型沒有勝過 LightGBM。** 在相同資訊與評分鍵下，最佳圖模型仍比 G5 高約 10.6 人次。可能的原因有三點。第一，G5 以訓練期日別與小時的歷史剖面為基準，只學習偏離剖面的部分；捷運人流的週期性很強，這個基準已經解釋大部分變異。深度模型雖有日曆與週期特徵，仍須從 24 小時視窗自行學出同樣的結構。第二，LightGBM 直接使用鄰站、同線與 OD 流向的表格特徵，跨站資訊以明確欄位進入；圖模型則需透過卷積或擴散學習。第三，深度模型只用 60 epoch 上限與三個種子，在 RTX 2050 的算力下沒有做大範圍的超參數搜尋。同架構對照仍顯示跨站資訊有用：STGCN 加圖、Graph WaveNet 改用自適應圖都穩定降低誤差。因此本研究的結論是，在此資料規模與預算下，強基準加殘差目標的樹模型比圖模型更有效率，而不是跨站資訊沒有價值。

**殘差目標與日別。** 殘差目標在 8 月與 9 月都帶來約 1.8 人次的改善，並且四個任務方向一致，是本研究中最穩定的單一改變。三類日別在 9 月比 8 月更明確地改善，但一般週六每月只有四到五天，週六與假日的結論仍依賴少數日期。

**預警的實際意義。** 迴歸加門檻能以很高的 Precision 標示擁擠站時，但多數是歷史剖面已能預知的例行尖峰。非例行擁擠的 Recall 只有 0.20–0.44，表示僅用過去進站與日曆，難以提前看見活動或突發造成的人潮。要改善這部分，需要活動、天氣或即時事件等本研究主比較中關閉的外部資訊。

**限制。** 近期目的地旅次的延遲可得性、日曆特徵的發布時點和結構性缺失都會影響離線評估與實際營運的可比性。固定訓練期歷史剖面可包含部分訓練列本身，因果剖面的替代設計仍值得驗證。9 月 v1 結果先前已被檢視，因此 9 月不是完全未接觸的保留集；本研究以鎖定流程避免用 9 月 v2 結果調整任何設定。LightGBM 消融只有一個種子，其區間只反映抽樣日的不確定性，不含訓練隨機性。大站、尖峰與特殊事件的樣本分布差異很大，應和全體結果並列。擁擠標籤是閘門總旅次的代理，若要核對車廂或月台的實際擁擠程度，仍需獨立的載重或密度量測；斷面負荷的 OD 指派亦未以實測載重校準。直接分類器、事件層級回放與多月滾動回測尚未完成，列為後續工作。

## 9　結論

本研究在共同的資訊可用規則與固定評分鍵下，比較 LightGBM 特徵消融與多種深度時空模型，並以鎖定後只執行一次的 9 月評估確認 8 月的選擇。主要發現如下：

1. 以歷史剖面為基準的殘差目標 LightGBM（G5）在 9 月四任務 MAE 最低（65.82 人次），相對修正日別基準低 3.96 人次，相對同特徵的直接預測低 1.79 人次，配對區間都不含零。
2. 跨站資訊有用但不需要複雜形式：鄰站／同線／全網進站特徵與訓練期 OD 流向特徵各自帶來約 2 人次改善，兩者高度重疊；OD-SVD 嵌入幾乎沒有額外效益。
3. 在同一深度架構內，圖結構穩定降低誤差，Graph WaveNet 自適應圖較固定 OD 圖低 11.47 人次；但最佳圖模型仍顯著高於 G5，且自適應圖的邊在種子間不穩定，不宜解讀為站間關係。
4. 以 8 月門檻回放 9 月，迴歸加門檻的擁擠預警對例行尖峰可靠，對非例行擁擠的召回有限，後續需引入外部事件資訊並完成直接分類與事件層級的比較。

## 參考文獻

[1] Y.-W. Hung, Y.-S. Siao, and K.-P. Shih, "On Taipei MRT passenger flow prediction by considering multiple external factors," in *Proc. IEEE 2nd Int. Conf. Consumer Technol. (ICCT-Pacific)*, 2026, pp. 431–434, doi: 10.1109/ICCT-Pacific69083.2026.11518839.

[2] L. Liu, Y. Zhu, G. Li, Z. Wu, L. Bai, and L. Lin, "Online metro origin-destination prediction via heterogeneous information aggregation," *IEEE Trans. Pattern Anal. Mach. Intell.*, 2022, doi: 10.1109/TPAMI.2022.3178184.

[3] B. Yu, H. Yin, and Z. Zhu, "Spatio-temporal graph convolutional networks: A deep learning framework for traffic forecasting," in *Proc. 27th Int. Joint Conf. Artif. Intell. (IJCAI)*, 2018, pp. 3634–3640, doi: 10.24963/ijcai.2018/505.

[4] Z. Wu, S. Pan, G. Long, J. Jiang, and C. Zhang, "Graph WaveNet for deep spatial-temporal graph modeling," in *Proc. 28th Int. Joint Conf. Artif. Intell. (IJCAI)*, 2019, pp. 1907–1913, doi: 10.24963/ijcai.2019/264.

[5] L. Liu, J. Chen, H. Wu, J. Zhen, G. Li, and L. Lin, "Physical-virtual collaboration modeling for intra- and inter-station metro ridership prediction," *IEEE Trans. Intell. Transp. Syst.*, vol. 23, no. 4, pp. 3377–3391, Apr. 2022, doi: 10.1109/TITS.2020.3036057.

[6] Q. Gao, Z. Wang, L. Huang, G. Trajcevski, G. Liu, and X. Chen, "Responsive dynamic graph disentanglement for metro flow forecasting," in *Proc. AAAI Conf. Artif. Intell.*, vol. 39, no. 11, 2025, pp. 11690–11698, doi: 10.1609/aaai.v39i11.33272.

[7] Z. Shao, Z. Zhang, F. Wang, W. Wei, and Y. Xu, "Spatial-temporal identity: A simple yet effective baseline for multivariate time series forecasting," in *Proc. 31st ACM Int. Conf. Inf. Knowl. Manage. (CIKM)*, 2022, pp. 4454–4458, doi: 10.1145/3511808.3557702.

[8] G. Ke *et al.*, "LightGBM: A highly efficient gradient boosting decision tree," in *Adv. Neural Inf. Process. Syst. (NIPS)*, vol. 30, 2017, pp. 3146–3154.

[9] L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?," in *Adv. Neural Inf. Process. Syst. (NeurIPS), Datasets and Benchmarks Track*, vol. 35, 2022, pp. 507–520.

[10] Z. Shao *et al.*, "Exploring progress in multivariate time series forecasting: Comprehensive benchmarking and heterogeneity analysis," *IEEE Trans. Knowl. Data Eng.*, vol. 37, no. 1, pp. 291–305, Jan. 2025, doi: 10.1109/TKDE.2024.3484454.

[11] R. J. Hyndman and A. B. Koehler, "Another look at measures of forecast accuracy," *Int. J. Forecast.*, vol. 22, no. 4, pp. 679–688, 2006, doi: 10.1016/j.ijforecast.2006.03.001.

[12] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, Art. no. e0118432, 2015, doi: 10.1371/journal.pone.0118432.

[13] 臺北大眾捷運股份有限公司，分時各站起訖站（OD）旅次開放資料，政府資料開放平臺，資料集 128506。https://data.gov.tw/dataset/128506

[14] 行政院人事行政總處，「中華民國政府行政機關辦公日曆表」，政府資料開放平臺，資料集 14718。https://data.gov.tw/dataset/14718

[15] ruyut, "TaiwanCalendar," GitHub repository. https://github.com/ruyut/TaiwanCalendar

[16] P. Zippenfenig, "Open-Meteo.com Weather API," Zenodo, 2023, doi: 10.5281/zenodo.7970649.

[17] E. Jenelius, "Data-driven metro train crowding prediction based on real-time load data," *IEEE Trans. Intell. Transp. Syst.*, vol. 21, no. 6, pp. 2254–2265, Jun. 2020, doi: 10.1109/TITS.2019.2914729.

[18] F. X. Diebold and R. S. Mariano, "Comparing predictive accuracy," *J. Bus. Econ. Stat.*, vol. 13, no. 3, pp. 253–263, 1995, doi: 10.1080/07350015.1995.10524599.

[19] W. K. Newey and K. D. West, "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix," *Econometrica*, vol. 55, no. 3, pp. 703–708, 1987.

[20] S. Holm, "A simple sequentially rejective multiple test procedure," *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979.

## 重現來源

數字皆可追溯至 GitHub 分支 `ws/v2-J-final` 的鎖定與輸出產物：[r2 鎖定清單](../results/v2/locked_manifest.json)、[9 月輸出](../results/v2/final/j-v2-september-2026-r2/result.json)、[整理表](../results/v2/final-analysis/j-v2-september-2026-r2/run.json)、[修正紀錄](../docs/v2_j_correction_r2.md)。完整文獻回顧見 [文獻回顧](../docs/literature_review.md)，v1 歷史比較保留於 [v1 原稿](final_report.md)。資料授權：臺北捷運 OD 資料依政府資料開放授權條款；Open-Meteo 依 CC BY 4.0。
