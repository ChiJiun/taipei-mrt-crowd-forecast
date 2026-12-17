# v2 執行清單（tasks）

> 本檔是 `docs/v2_research_plan.md`（以下稱「規劃」）的逐步執行清單：規劃說明「為什麼、怎麼做」，本檔只記「做什麼、做到哪」。細節以規劃為準，本檔不重複；兩者不一致時以規劃為準並回頭修正本檔。  
> 建立 2026-12-10，更新 2026-12-11。截止 **2026-12-21 23:59:59**，內部目標 12/18 鎖定模型、12/20 完成提交包（規劃 §10）。

## 使用方式

- 每項格式：`- [ ] ID 任務（規劃 §節）`，下方視需要列 **產出**、**完成條件**、**依賴**。沒寫依賴就表示只依賴所屬工作流的前置閘門。
- **各工作流只勾自己的區塊**，在自己的分支／PR 中更新，避免多人同時改同一段造成衝突。勾選時可在行尾加 `（PR #n）` 或 commit SHA。
- 不再做的項目不要刪除：改成 `- [x] ~~G6a …~~ 已刪減：原因`，保留紀錄（規劃 §10 刪減順序）。
- 標記：**〔必做〕** 不可因時程取消（規劃 §10「不可取消」）；**〔選做〕** 可依刪減順序砍；**〔隊友〕** 由既有 issue 負責，本檔只追蹤整合點，不展開實作。
- 本檔只記錄狀態，不得把未完成的結果寫成已完成。

## 進度總覽（2026-12-11）

| 工作流 | Issue | 分支 | 狀態 |
|---|---|---|---|
| F 資料契約 | #15 | `ws/v2-F-data-contract` | PR #28 已合併至 `main`（`48ba25f`，`v2-F-3`）；Issue #15 仍開啟 |
| G LightGBM | #16 | `ws/v2-G-lightgbm` | F 與 PR #23 已合併，先同步基準再啟動 G0 |
| H1 STGCN | #17 | `ws/v2-H1-stgcn` | r2 共五模型、15 次正式 8 月驗證完成 |
| H2 Graph WaveNet | #18 | `ws/v2-H2-graph-wavenet` | 等 H1.1–H1.4 介面穩定 |
| I 儀表板 | #19 | `ws/v2-I-dashboard` | v1 demo 在 `origin/claude/sharp-lamport-ua33r8`，待選取提交並接上 F 資料介面 |
| J 整合與報告 | #20 | `ws/v2-J-final` | 9 月鎖定評估 r2 完成（PR #48、#49 已合併）；v2 論文 PDF 完成，簡報由隊友另行處理 |
| 交件 | #21 | — | 未開始；等 J |
| 隊友 | #10（PR #14）、#11（PR #23）、#12、#13（PR #25） | 各自分支 | PR #14、#23、#25、#27 已合併；#12 維持原工作流 |

---

## 0. 開工前（每個 session 開始時）

- [ ] 0.1 讀規劃與對應 issue，`git fetch` 後記錄目前 `origin/main` SHA（規劃 §9）
- [ ] 0.2 核對本機基準包含 PR #14 Link Load、#23 LightGBM-BD、#25 異常溢流、#27 共用評估、#28 資料契約，並記錄實際 SHA 和 `contract_version`（規劃 §2、§12）
- [ ] 0.3 用獨立 worktree 開自己工作流的分支，不在共用資料夾切分支（規劃 §9）
- [ ] 0.4 結束時在 PR 或 issue 留下：測試結果、已完成／未完成、變更檔案、接續指令（規劃 §9）

## 1. F：資料、時間與實驗契約（#15）〔必做〕

> PR #28 已完成 F 基礎契約驗收。以下勾選僅記錄 F 交付與已跑的驗收，下游實驗仍依各區塊追蹤。

### 1.1 切分與預測時點（規劃 §3.1）
- [x] F1.1 文件化預測單位 `(station, origin_ts, horizon, target_ts)`、起點 t 的可得時間定義、`exits` 語意
  - 產出：`docs/v2_data_contract.md`
- [x] F1.2 定義固定共同樣本。8 月聯合 h1/h2 有 743 個起點，營運時段篩選後每個 horizon 有 588 個目標小時
- [x] F1.3 列出需做 oracle 的設定（完整 OD、目標時段實際天氣）及其標記方式

### 1.2 站點映射與遮罩（規劃 §3.2）
- [x] F2.1 建立權威映射
  - 產出：`data/processed/v2/station_mapping.csv`（原始站名、實體站 ID、路線、有效方向、路網／K-means 納入旗標、理由）
  - 完成條件：122 面板站名、118 路網節點、108 K-means 單位都可追溯；板橋等特殊拆名已查核
- [x] F2.2 由映射衍生 `direction_mask.csv`。遮罩依資料語意與訓練期證據決定
- [x] F2.3 合併前後進站與目的地旅次總量守恆
- [ ] F2.4 〔交接 J5a〕若產出實體站補充版，依訓練期重新估計擁擠門檻並保留 v1 標籤對照。F 已驗證原始站名的雙方向有效門檻
- [ ] F2.5 〔交接 I9／J〕v2 Link Load 使用統一映射動態計數，保留 PR #14 的 v1 重現路徑

### 1.3 共用特徵與資訊可用性（規劃 §3.3）
- [x] F3.1 三類日別共用函式（一般週六／週日與特殊假日／補班），供迴歸與分類共用
  - 完成條件：日曆單元測試含 2024-02-17、2025-02-08
- [x] F3.2 颱風公告接入共用特徵。晚於起點或缺公告時間的資料在保守模式遮罩
- [x] F3.3 天氣提供 `past_only` 基準及有發布時間才可用的目標預報。現有預報缺發布時間
- [x] F3.4 活動設 as-of 閘門與稽核。現有活動檔缺發布時間，保守模式遮罩
- [x] F3.5 OD：訓練期矩陣與四種資訊設定，季節 lag 固定在 target−24h／168h（文獻 [72][73]）
- [x] F3.6 歷史剖面 fit cutoff ≤ 訓練期末。主比較統一採固定剖面，並揭露它可能包含訓練列自身目標。因果剖面另列 G0.3
- [x] F3.7 快取鍵含資料、擬合、設定、遮罩、程式與契約版本；quick 輸出路徑隔離

### 1.4 洩漏與一致性測試（規劃 §3.4）
- [x] F4.1 未來觀測擾動測試
- [x] F4.2 擬合邊界測試（剖面、OD、Scaler、擁擠門檻）。SVD 擬合與測試由 G4 負責
- [x] F4.3 已知未來特徵測試（阻擋未發布資訊，缺發布時間另列稽核）
- [x] F4.4 面板完整性與 t+1/t+2 對齊測試
- [x] F4.5 遮罩與圖測試（masked MAE、鄰接非負、站序一致）
- [x] F4.6 輸出隔離測試（quick／validation 與 v1 隔離，受鎖目標預設不可讀）
  - 驗收：v2 測試 41 項、v1 報告數字一致性檢查（`python src/50_check_report_numbers.py --strict`）86 項全數通過

### 1.5 共用評估介面（規劃 §2、§4.2）
- [x] F5.1 重用 main 的 PR #27 營運時段、WAPE／MASE。J 接續既有日區塊 bootstrap 與非例行子集定義
- [x] F5.2 定義主要選模指標與四任務等權平均規則
- [x] F5.3 定義逐筆預測 schema（規劃 §9）與 run 紀錄欄位（含 `contract_version`）
- [x] F5.4 固定共同評分鍵。以合成 8 月輸出驗證 G/H 四任務分數等價並拒絕缺列，以真實 8 月資料驗證共用輸入對齊
- [x] F5.5 驗證 `entries_only`／延遲 OD 套用到 G 與 H。受影響的 8 月模型試驗由 G/H 在 `v2-F-3` 下重建

### F 驗收
- [x] F✓ 基礎契約、方向遮罩、站點映射與共同評分驗收通過並已合併（PR #28，規劃 §3.4）。正式模型結果與 9 月測試依下游驗收追蹤

---

## 2. G：LightGBM 進階優化（#16）

> F 與 PR #23 已在 main。同步後用 `load_panel_for_stage`、`build_tabular_input` 串起 8 月資料。G 與 H1 共用 `v2-F-3` 和資訊模式，先用 `build_regression_cohort` 固定主表評分鍵，再用 `score_regression` 評分。`align_common_*` 只供輸入診斷或補充分析。所有選擇只看 8 月驗證集（規劃 §4.1、§12）。

- [ ] G0.1 〔必做〕G0a（舊二類日別）與 G0b（三類日別）配對消融（規劃 §5「日別獨立消融」）
  - `build_tabular_input` 與採用時的 `causal_spatial_features` 均設 G0a 的 `legacy_daytype=True`、G0b 的 `False`。兩組都用 `od_information_mode="entries_only"`。exits 任務的近期 lag、rolling 與季節 lag 為缺值，解讀與 v1 的 MAE 差異時需明列資訊口徑
  - 完成條件：四任務 × 整體／平日／週六／週日假日 MAE、樣本數、配對 ΔMAE 與日區塊 CI
- [ ] G0.2 〔必做〕history-only 對照組（不含外部資訊；欄位固定）
- [ ] G0.3 〔獨立選做〕比較固定剖面與因果剖面（expanding 或時間分塊）。因果版只用發報時可得且在該折擬合截止內的歷史，G0a／G0b 採相同政策（規劃 §5）
- [x] G1 G0 + Neighbour（欄位寫入設定檔）
- [x] G2 G0 + OD
- [x] G3 G0 + All Spatial
- [x] G4 OD-SVD 8／16 總維、train-only、固定 random state。僅 8 維保留站點 ID 的等權 MAE 點估計略低於 G0b，整體缺乏穩健的增益或維度排序。移除 ID 的單因子比較採同維度的 noid vs id。
- [x] G5 Scaled Residual。與相同特徵的 G3 direct 配對，8 月四任務等權 MAE 低 1.79 人次。此差距限於共同 3,000 輪預算。G3 的 direct 排名與 G4 的細微排序仍不確定。
- [x] ~~G6 動態歷史剖面~~ 已刪減：優先完成同預算的 G1–G5。
- [x] ~~G6a 相似站異常比~~ 已刪減：延後探索性相似站消融。
- [x] ~~G6b 雨 × 平日尖峰、雨 × 假日下午~~ 已刪減：沿用既有保守資訊設計。
- [x] G7 交接已跑過的 G5（G3 特徵加殘差目標），未另擬合未驗證的組合。8 月用於早停和選模，9 月由 J 凍結後評估。
- [x] G8 保存欄位、設定、原 checkpoint／曲線路徑和雜湊，並打包 Git 可重算的共用評分鍵與九組 8 月逐筆預測。

從 Git checkout 在 repo 根目錄執行 `python -B src/v2_g_evidence.py`。入口只載入 F-3 validation panel，
以凍結順序核對 266,952 筆營運時段評分鍵及真值，再從無損 Parquet 重算 36 個任務分數、52 組配對日區塊 CI。
交接清單同時記錄標準 UTF-8/LF 鍵指紋與歷史 H2/J 使用的 CRLF 指紋，兩者來自相同順序的鍵。
差值為候選減對照，負值代表候選 MAE 較低。這是同一份驗證樣本上的配對描述。
[交接清單](../results/v2/validation/g-ablation-validation-f3/handoff.json)、
[J 任務分數](../results/v2/validation/g-ablation-validation-f3/j_scores.csv)、
[全部配對區間](../results/v2/validation/g-ablation-validation-f3/paired_ci.csv)。

### G 驗收
- [ ] G✓ G0 重跑成功；G1–G5 有驗證結果；G6/G7 有選擇紀錄或取捨理由；未用測試 MAE 決策；負面結果保留（規劃 §5）

---

## 3. H1：深度時空與 STGCN（#17）

> 與 G 並行。同步 main 後先接 `build_sequence_input`、`x_observed_mask`、固定目標遮罩和經核對的未來特徵，並用同一套 8 月 `score_regression` 驗收匯出。H2（Graph WaveNet）接續 H1.1–H1.4。

### 共用訓練介面（規劃 §6.2、§6.4）
- [x] H1.1 資料張量 `X_hist [B,L,N,F]`、`X_future [B,2,N,F]`、靜態特徵、mask；輸出 `[B,2,N,2]`
- [x] H1.2 訓練期正規化、輸出還原原始人次並非負、masked loss
- [x] H1.3 CPU／CUDA 驗證 shape、masked loss、梯度、記憶體、epoch 時間與 checkpoint 恢復
- [x] H1.4 seed `42, 123, 2026`、逐 epoch 曲線、資源、參數量、best epoch；r2 另明列上限、停止原因和末段變化

### 圖建構（規劃 §6.3）
- [x] H1.5 Identity、Physical（含 TWINS）、OD 圖；固定矩陣、站序和訓練截止時間保存於 `results/v2/graphs/`
- [ ] H1.6 〔選做〕Hybrid 圖；〔選做〕功能相似圖（與 G6a 同 k 與相似度）

### 正式訓練（各 3 seed）（規劃 §6.1）
- [x] H0 〔必做〕GRU（r1／r2 已完成）
- [x] H1 〔必做〕TCN（r1／r2 已完成）
- [x] H2 〔必做〕STGCN Identity（r1／r2 已完成）
- [x] H3 〔必做〕STGCN Physical（r1／r2 已完成）
- [x] H4 〔必做〕STGCN OD（r1／r2 已完成）
- [ ] H5 〔選做〕STGCN Hybrid
- [ ] H9 〔選做〕STGCN 功能相似圖（可只跑 1 seed，須標示探索性，不計入 27 次）

### H1 驗收
- [x] H1✓ r2 共用 60 epoch 上限、patience 5，從原 seeds 重新初始化；15 次全部早停，已產出 J 交接。

**r1 訓練上限。** `h1-stgcn-aug-r1` 與 `h1-temporal-aug-r1` 的訓練 SHA 是 `bf4a314`。兩組使用 F-3、`past_only / entries_only`、7/31 23:00 台灣時間擬合截止、743 個 8 月 origin 和 266,952 筆評分列。15 次都到 20 epoch 上限，5 次的最佳輪在第 20 epoch，早停未觸發。第 15 輪至末段最佳的 macro MAE 仍改善 1.91%–8.56%，收斂尚未確認。OD 較 Identity 低 2.94% 只是這一輪同預算下的暫定觀察。三個 seed 的 H3／H4 差異不足以判定穩定排序，截斷也可能影響報出的 seed 變異。8 月最佳輪與分數使用同一驗證集，解讀時需考慮選模的樂觀偏差。GRU（5,602）、TCN（14,530）和 STGCN（16,642）參數量不同，序列基準分數不能單獨歸因於架構。

**H4 固定圖。** 先用訓練期 OD 聚合到 118 個實體站。每個接收站保留前 8 個來源，展回 122 個名稱時在來源別名間均分。實測 O→D 鄰邊保留方向。中原、中和、十四張、幸福、新北產業園區、新埔民生、景平、板新、橋和、秀朗橋缺少實測跨站入邊，其列改用自身實測出邊的反向代理；這是局部補接假設。Physical 含 TWINS 邊，對齊 OD 的 0.5 自環權重；OD 的配對名稱共用實體站鄰居。Identity 維持全自環。

r1 中 OD − Identity 的配對平均 macro MAE 差，全樣本是 −2.84，評分時排除 10 站後是 −2.86。代理站子集的進站差為 −0.31。r2 對應三項是 −3.78、−3.81、−0.70。此檢查只切換評分樣本，模型仍以原圖訓練和推論，不能估計移除代理邊的效果。

**r2 正式 8 月結果。** `h1-stgcn-aug-r2` 與 `h1-temporal-aug-r2` 鎖在 `981aaa8`，沿用相同切分、遮罩、圖、架構及 seeds。15 次皆以 patience 在第 24–52 輪停止，最佳輪介於 19–47；末五輪皆未超越各自最佳 8 月分數。三種子 macro MAE 平均 ± 樣本 SD 為 GRU 107.61 ± 2.95、TCN 95.05 ± 1.48、Identity 93.85 ± 3.58、Physical 91.71 ± 2.96、OD 90.08 ± 1.77。OD 與 Identity 的 8 月平均差約 4.02%；OD − Physical 的配對平均是 −1.64，樣本 SD 2.38，個別 seed 排序也不同，無法由這三個 seed 判定差異穩定。8 月仍是選模資料。

**r2 交接。** [STGCN r2](../results/v2/validation/h1-stgcn-aug-r2-summary/j_handoff.json)、[GRU／TCN r2](../results/v2/validation/h1-temporal-aug-r2-summary/j_handoff.json) 與 [r2 複驗索引](../results/v2/validation/h1-review-aug-r2/review.json) 為目前的 8 月驗證證據。五模型合表、末段曲線統計與 OD 三子集比對可由 `python -B -m v2.h1.review --round r2` 重建。r1 保留為歷史結果，`superseded_by.json` 指向 r2。r1 的 20-epoch 設定可用 `git show bf4a314:configs/v2/h1.json` 取得；兩輪交接均以 `config_source` 固定 Git revision、路徑及 blob SHA-256。

**重現與交接。** [STGCN r1](../results/v2/validation/h1-stgcn-aug-r1-summary/j_handoff.json) 與 [GRU／TCN r1](../results/v2/validation/h1-temporal-aug-r1-summary/j_handoff.json) 保留原分數、checkpoint、圖與 legacy cohort 雜湊。另存依共同鍵欄位排序、固定 LF 的 UTF-8 CSV 雜湊，供 J 核對同一 cohort。設定 `PYTHONPATH=src` 後，以 `python -B -m v2.h1.review --round r1` 重評逐筆結果並產出 [五模型總表](../results/v2/validation/h1-review-aug-r1/macro_summary.csv)、[停止與末段變化](../results/v2/validation/h1-review-aug-r1/epoch_budget.csv)、[OD 三子集對照](../results/v2/validation/h1-review-aug-r1/proxy_macro_summary.csv)。全樣本與排除 10 站均用四任務等權 macro；代理站子集只有有效進站，取兩個 horizon 的等權平均。逐筆 Parquet 與續訓檔由 H1 工作樹保管，個別相對路徑記在交接清單。Hybrid 與功能圖本輪未跑；9 月評估由 J 鎖定後執行。

---

## 4. H2：Graph WaveNet（#18）

沿用 H1 的視窗、站序、方向遮罩、seed 和 8 月評分口徑。正式 run 為 `h2-validation-r2`，訓練版本 `fef23ff`（相對 r1 只把 `configs/v2/h2.json` 的 `epochs` 由 20 提高到 60，patience 仍為 5），兩組共用 `past_only / entries_only` 與 266,952 筆 8 月評分樣本。

- [x] H6 〔必做〕Graph WaveNet 固定 OD（3 seed）
- [x] H7 〔必做〕Graph WaveNet Adaptive（3 seed）
- [ ] H8 〔選做〕固定 OD + Adaptive（3 seed，留待單 GPU 排程）。混合圖需要擴充 support 組合；若增加 support，投影層的參數量也會增加，比較時須另報。
- [x] H2.1 保存各 seed 的 adaptive adjacency；跨 seed 矩陣相關、top-k Jaccard；與 OD／Physical 比較（規劃 §6.5）
- [x] H2.2 H2-a：以截至 7/31 的平日進出站剖面建構功能相似參照，並比較 K-means 同群矩陣。功能圖的 H2 定義與 G6a 是否一致，留待 G 的定義確認。
- [x] H2.3 H2-b：三個 seed 各自從最佳 checkpoint 取 embedding，以 t-SNE 呈現並保存 ARI／NMI。
- [ ] H2.4 解讀段落：可學習 embedding 的效果 vs. 跨站傳播，與 Identity（H2）差距並列（文獻 [26][74]）

r2 六組都由 patience 停止（實跑 21–44 epochs，最佳 epoch 16–39，皆未達 60），前 20 個 epoch 的驗證 MAE 與訓練損失和 r1 逐位相同。訓練中途關機一次，只有 H6 seed 2026 從第 4 個 epoch 結束時的 `last.pt` 續跑，自第 5 個 epoch 接續（[續跑紀錄](../results/v2/validation/h2-validation-r2-summary/resume.json)）；該組前 20 個 epoch 同樣和 r1 逐位相同。8 月 macro MAE（seed 平均 ± 樣本標準差）為 H6 **91.06 ± 4.25**、H7 **80.36 ± 2.43**。同 seed 配對的 H7 − H6 為 −5.45／−12.92／−13.71（平均 **−10.70 ± 4.56**，相對 H6 低 11.75%，配對 t 檢定 p≈0.056，df=2）。三個 seed 方向一致，但 seed 數少，不宜稱為顯著。H6 的 SD 很可能有相當部分來自 patience 5 下的停止時點：三個 seed 分別在第 39、33、16 個 epoch 取得最佳（87.13／90.49／95.57），seed 2026 在第 21 個 epoch 就因連續五輪未改善而停止，其餘兩組到第 30 個 epoch 後仍在進步，只有三個 seed，無法把停止時點和 seed 差異清楚分開，因此不宜把這個 SD 解讀為固定 OD 圖本身不穩定。H7 的跨 seed Top-8 邊重疊平均 **19.9%**。H7 與功能相似參照的非對角 Pearson 平均 **−0.026**，Top-8 Jaccard **0.027**。在 108 個獨立 K-means 單位上，用 checkpoint 的接收與發送角色分解出的 embedding 進行分群後，ARI 平均 **0.246**（0.194–0.301），NMI 平均 **0.353**（0.314–0.391）。Embedding 有部分站型訊息，使用它算出的邊與功能參照仍只有很弱的對應。H7 的節點 embedding 增加 2,440 個參數。若 J 並列 STGCN Identity，應把它當成跨架構對照，同一架構內仍需額外控制組才能估計可學習 embedding 與跨站傳播各自的效果。

凍結三個 H7 checkpoint 後，只在推論時換圖。相同 8 月 cohort 的 macro MAE 為學習圖 **80.36 ± 2.43**、換成 Identity **594.31 ± 111.75**、換成 H6 固定 OD **591.37 ± 85.41**。這項消融反映已訓練 H7 對換圖的敏感度。替代圖與模型權重、BatchNorm 統計都沒有重新配適，因此其分數不能代替各圖重訓的結果。

H7 對學習鄰接矩陣取正向與轉置後列正規化的反向 support，藉此和 H6 維持相同的兩個 support。原版 Graph WaveNet 的 adaptive 圖只佔一個 support（[Wu et al., 2019，式 6–7](https://ijcai.org/proceedings/2019/0264.pdf#page=3)）。H6 的正向固定圖沿用 H1，連通節點自環權重為 0.5。反向列正規化後自環權重會變動。兩組卷積另外都保留零階 identity 項。感受野 31 小時，其中最近 24 小時是實際輸入，其餘由左側零補齊。

H2-b 的 SVD 使用 ReLU 前 logits，保留了建圖時被截平的負值差異。ARI／NMI 描述 embedding 的站型資訊。這三組 H7 跨 seed 比較的 Top-8 邊界同分列均為 0。

J 可從 [交接清單](../results/v2/validation/h2-validation-r2-summary/j_handoff.json) 核對 6 組最佳 checkpoint、run 記錄、曲線、分數、設定、輸入、站序與圖檔雜湊，並讀取每個 run 的 J 預算欄位（`max_budget`、`actual_budget`、`best_iteration_or_epoch`、`cap_reached`、`stop_reason`、`convergence_status`）。[停止審查](../results/v2/validation/h2-validation-r2-summary/review.json)、[逐 run epoch 預算](../results/v2/validation/h2-validation-r2-summary/epoch_budget.csv)、[分任務成績](../results/v2/validation/h2-validation-r2-summary/mae_summary.csv)、[macro MAE](../results/v2/validation/h2-validation-r2-summary/macro_summary.csv)、[圖比較](../results/v2/validation/h2-validation-r2-summary/graph_comparisons.csv) 與 [embedding 圖](../results/v2/validation/h2-validation-r2-summary/embedding_tsne.png) 隨版本納入。逐筆預測與用來續訓的 `last.pt` 保存在原 worktree。主表 cohort 鍵雜湊採原始順序、UTF-8／LF 的 `8a470f0926d908a622170a59885ad8b43b69c9637154b5e47ce7678ac9fb3136`；H2 原本記錄的 CRLF 雜湊 `6223afb2122d90bc4354877b64adcd1ba4bccde8ec2417e68d7c79271fbf49d1` 與排序後 LF 雜湊 `41c97617…` 一併保存在交接清單。

**r2 與 H1 r2 並列（跨架構，僅供參考）**：H7 80.36 ± 2.43 低於 H1 STGCN OD（H4）90.08 ± 1.77 與 Identity（H2）93.85 ± 3.58；H6 91.06 ± 4.25 與 H4 相近。兩個工作流共用 seed 值與 8 月 cohort，但架構不同，同 seed 相減不是真正的配對設計。

**r1（已由 r2 取代）**：r1 六組都停在 20 epochs 上限，H6 95.06 ± 0.55、H7 83.97 ± 1.87（H7 低 11.67%）。[r1 交接清單](../results/v2/validation/h2-validation-r1-summary/j_handoff.json) 保留作為預算診斷，並以 `superseded_by.json` 指向 r2。r2 的 H6／H7 seed 2026 在 r1 已於第 16／19 epoch 達最佳，延長預算後最佳 epoch 與分數不變。原因是 patience 為 5，這兩組在 r1 只要再跑到第 21／24 個 epoch 就會自然停止，20 輪上限只比自然停止早 1／4 輪截斷，最佳點已經出現。

**r1 複審交接註記（歷史）**

- 六組都跑滿 20 epochs，early stopping 均未觸發，最佳 epoch 落在第 16–20 個。驗證曲線後段仍有波動，8 月分數來自用同一驗證集選出的最佳 checkpoint。
- 交接清單原始 cohort 雜湊採 Windows 的 CRLF。用同一批 266,952 個評分鍵與相同順序重序列化為 UTF-8／LF，SHA-256 為 `8a470f0926d908a622170a59885ad8b43b69c9637154b5e47ce7678ac9fb3136`。J 可先統一換行再核對跨平台結果。分析程式的 `*_source_sha256` 記錄執行當下的原始位元組，也會受 checkout 換行影響。
- `ba567e4` 公布 r1 結果時，只將六份 `run.json` 的 `artifact_path` 轉成 repo 相對路徑。r1 訓練沿用 PyTorch 的 cuDNN benchmark 預設 `False`，當時的 metadata 未單獨記錄該旗標。

~~~powershell
$env:PYTHONPATH = 'src'
# r2: add --resume to continue an interrupted run from last.pt at the same commit.
python -B -m v2.h2.run --device cuda --run-id h2-validation-r2
python -B -m v2.h2.analyze --run-id h2-validation-r2 --top-k 8
python -B -m v2.h2.ablate --run-id h2-validation-r2
python -B -m v2.h2.review --round r2
~~~

`review` 會在 `j_handoff.json` 補上 J 契約欄位。之後單獨重跑 `analyze` 時，只要 6 組 run 與輸入雜湊不變，這些欄位會原樣保留；若 run 已改變，舊審查欄位會被捨棄，須重跑 `review`。

### H2 驗收
- [x] H2✓ 固定／Adaptive 三 seed 對照齊全，跨 seed 圖分析與三張 embedding 投影均已保存（規劃 §6.5）。H2.4 的 STGCN Identity 並列交由 J 報告。

---

## 5. I：離線互動儀表板（#19）

> 先同步 main，再執行 `git fetch origin claude/sharp-lamport-ua33r8`。v1 demo（`11bd332`）在 `origin/claude/sharp-lamport-ua33r8`，可檢查差異後 cherry-pick 到 I 分支或以獨立 PR 帶入。若採用六折預警負擔表（`432d7ef`），先核對並帶入來源結果 `0289c82`，再驗證重建方式。F 的站點映射及逐筆預測契約可先接入，用 run metadata 區分 `contract_version`。保留 v1／demo 標示，J 鎖定後才匯入正式 v2 預測（規劃 §7、§12）。

- [ ] I1 〔必做〕單一自包含 `dashboard/index.html` 骨架（無 CDN、無網路請求）
- [ ] I2 〔必做〕路網圖與站點搜尋（真實站序；使用 F2.1 映射）
- [ ] I3 〔必做〕時間滑桿、t+1/t+2、清楚區分發報時間與目標時間，回放不偷看未來
- [ ] I4 〔必做〕單站詳細資訊（預測／實際曲線、歷史剖面、預警分數與門檻）
- [ ] I5 〔必做〕資料來源與授權標示（Open-Meteo CC BY 4.0、捷運 OD 來源、日曆來源）
- [ ] I6 歷史事件回放（一般通勤、活動、7 月颱風、跨年；無資料則標示不支援）
- [ ] I7 OD 流向與 Adaptive Graph 檢視（區分真實流向與模型學到的權重）
- [ ] I8 模型比較表（只用 J 鎖定的結果）
- [ ] I9 Link Load 整合（用統一映射；標示為「進站量推估負荷」，規劃 §7）〔隊友 PR #14〕
- [ ] I10 〔選做〕情境模擬（預先計算的有限情境）
- [ ] I11 〔選做〕擁擠機率校準（未做則一律稱「預警分數」）
- [ ] I12 〔選做〕預警原因說明（前三大 SHAP）
- [x] I13 J 鎖定後換成 v2 正式逐時資料（G5 9 月正式預測，`--locked-manifest` 驗證通過）；v1 情境仍標 v1 demo，因其資料確為 v1（`ws/v2-J-wrapup`）
- [ ] I14 測試：離線開啟、無網路請求、站點選取、兩種 horizon、時間對齊、缺失表示、不同螢幕尺寸；抽查數值與 prediction parquet 一致；檢查 HTML 大小

### I 驗收
- [ ] I✓ 離線單一 HTML 可操作；每項資料有來源及版本

---

## 6. J：最終整合、測試與報告（#20）

> 依賴：F✓、G✓、H1✓、H2✓、I 可用版本、隊友評估成果。

### 6.1 鎖定與測試（規劃 §4.1、§8 第 1–4 步）
- [x] J1 合併 F/G/H/I 與隊友評估工作，確認報告數字來源（`results/v2/final/j-v2-september-2026-r2/result.json`）
- [x] J2 寫入 `results/v2/locked_manifest.json`（Git SHA、面板與共同評分鍵 hash、入選與指定比較組、checkpoint／擬合物與設定 hash、seed、評估設定 hash、驗證集門檻、輸出 schema），核對實際資料、模型與設定後才啟動測試（r2 lock，preflight 46/46；r1 失敗與修正見 `docs/v2_j_correction_r2.md`）
- [x] J3 統一執行 9 月測試（含所有預先指定的消融、基準與三 seed；不只報勝者）（`j-v2-september-2026-r2`，PR #48）
- [x] J4 多月滾動起點回測（只用每折過去資料；成本不足時依規劃 §4.1 的優先順序）（鎖定後補充：G5／G3／HA，6–8 月三折，深度模型未重擬合；`results/v2/backtest/g5-rolling/`）
- [x] J5 更新擁擠分類與事件回測；比較直接分類 vs. 最佳迴歸加門檻（直接分類器與事件回放為鎖定後補充，`supplement/`）
- [x] J5a 〔條件式，接 F2.4〕若產出實體站補充版，用該版訓練資料重新估計擁擠門檻並保留 v1 標籤對照。若省略補充版，記錄此項不適用（不適用：未產出實體站補充版，門檻以原始站名估計）
- [x] J6 〔建議做〕DM 檢定：事先指定的主要比較，HAC 變異數；報 p 值與多重比較處理（規劃 §4.2，文獻 [88]）（Newey–West lag 5、Holm，`dm_tests.csv`）
- [ ] J7 產出主表、圖結構消融、GNN 多 seed、站型／特殊事件、成本敏感度、圖穩定性圖表；匯出 v2 正式逐時結果給 I13（已完成：主表、圖結構消融、GNN 三 seed、日別子集、成本敏感度、匯出給 I13；未做：圖穩定性圖表）

### 6.2 報告內容（規劃 §8 第 5–8 步）
- [x] J8 更新 `report/final_report.md`；保留 v1 對照，不同口徑不混在同一張無說明的表（v2 另寫 `report/v2_manuscript.md`；v1 報告保留原狀並在開頭註明以 v2 為準）
- [ ] J9 v1 方法勘誤：`hist_dt` 實際只有兩類日別（規劃 §1.1）
- [ ] J10 Related Work 依文獻回顧第 1–8、14–15 節組織，至少含 [70][80]；天氣段落加 [92][93]
- [ ] J11 方法章：天氣寫成「Open-Meteo 提供的 ECMWF IFS 高解析度分析值」[62]（不寫 ERA5）；OD 特徵 [73]；全域模型 [85]；資訊可用性 [89]；站型分群 [91]；direct 策略 [90]（選用）
- [ ] J12 Experimental Setup：[76][86][87]；有做 DM 就引用 [88]
- [ ] J13 Discussion：「若 GNN 未勝過 LightGBM」論述（依實際結果取捨）[49][50][52][53][26][74][75]；時間序列基礎模型列為未來方向 [82][83][84]；未用 SMOTE 的理由 [35][36][38]
- [ ] J14 限制章：擁擠為閘門流量代理 [41]、轉乘 [60]、Link Load 未校準 [58][59]、`exits` 即時可得性 [72]、累積降雨未建模 [93]、未知發布時間、未完成實驗與負面結果
- [ ] J15 References 只保留正文實際引用的條目；「待查證」與預印本引用前再確認（`docs/references.bib`）
- [ ] J16 與 PR #14 作者確認 Link Load 描述與口徑一致（論文已沿用 PR #14 指派程式未修改，`src/v2/j_link_load.py`；尚待作者確認描述）

### 6.3 產出與一致性（規劃 §8 第 5–6 步）
- [x] J17 `requirements.txt` 補 statsmodels、prophet、shap、torch 並確認版本；更新 README 重現步驟（另補 scipy、python-docx、python-pptx）
- [x] J18 更新 `src/50_check_report_numbers.py`，執行 strict 數字一致性檢查（v2 另寫 `src/v2/check_manuscript_numbers.py`，論文數字 0 失敗；v1 檢查程式保留給 v1 報告）
- [ ] J19 產生 Word／PPTX／PDF（`src/50_build_docx.py`、`src/50_build_slides.py`），檢查版面（論文 PDF 已完成，`src/v2/build_manuscript_pdf.py`；簡報由隊友處理）
- [ ] J20 確認報告、簡報、README、儀表板數字一致（論文、README、儀表板已一致；簡報待隊友完成後核對）

### J 驗收
- [ ] J✓ 關鍵數字可追溯至鎖定結果；表格含口徑與期間；各產出一致；v1 未被覆蓋；可按文件重現（規劃 §8）

---

## 7. 交件（#21）（規劃 §13）

- [ ] D1 報告 PDF 章節齊全：Abstract、Introduction、Method、Experiments（Dataset／Environment、Experimental Setup、Evaluation Metrics、Results）、Discussion／Analysis、Conclusion、References
- [ ] D2 Slides PDF（問題、方法、結果、結論）
- [ ] D3 錄製 ≤ 5 分鐘影片，上傳 YouTube（可 Unlisted），確認可觀看後寫入 `Group10_video.txt`（不得填虛構連結）
- [ ] D4 整理 `Group10_code/`（程式、設定、重現所需資料或取得方式）與 `Group10_README.md`（安裝、執行、重現、預期輸出）
- [ ] D5 打包 `Group10_Final.zip`，根層五項：`Group10_report.pdf`、`Group10_slides.pdf`、`Group10_video.txt`、`Group10_code/`、`Group10_README.md`
- [ ] D6 驗證：PDF 可開、重現指令可用、影片連結有效、ZIP 結構與組別正確
- [ ] D7 團隊於 eeclass 正式提交並確認成功（12/21 23:59:59 前）

---

## 8. 刪減紀錄

時間不足時依規劃 §10 的順序刪減，並在此記錄：

| 日期 | 刪減項目 | 原因 | 影響的結論 |
|---|---|---|---|
| | | | |
