# 文獻回顧：台北捷運站點人流預測與擁擠預警

> 第 10 組｜資料科學導論期末專題｜整理日期：2026-12-10
> 用途：期末論文 Related Work、References，以及 v2（`docs/v2_research_plan.md`）可再優化或加入的方向。
> BibTeX：`docs/references.bib`（引用鍵與本文 `[n]` 編號對照見第 13 節）。
> 第 1–9 節以經典與高引用文獻為主；2022–2026 的新近文獻補充在第 14 節（[70]–[84]）；評估方法、全域模型、站型分群與極端天氣的補充在第 15 節（[85]–[93]）。

## 0. 查證方式與標記

- 每一筆文獻都在 2026-12-10 用網路搜尋查證標題、作者、年份與出處；DOI 以 Crossref API 比對，arXiv 編號以 arXiv API 比對，會議論文以會議官網（IJCAI、AAAI、PMLR、NeurIPS、JMLR）確認。
- **待查證**：只確認了部分欄位（例如只有 arXiv 版、正式出版的卷期未確認），引用前要再看一次原文。
- 只讀了摘要與書目資料，沒有逐篇細讀全文。「重點」是依摘要整理的，引用具體數字（例如改善幅度）前請回原文確認。
- 文中「我們」指本專題 v1 已完成的內容；「已規劃」指 `docs/v2_research_plan.md` 已列入的工作。

---

## 1. 捷運站點進出站人流的短期預測

### 1.1 台灣與台北捷運的在地研究

**[1] Y. Wei and M.-C. Chen, 2012.** "Forecasting the short-term metro passenger flow with empirical mode decomposition and neural networks," *Transportation Research Part C*, 21(1), 148–162. DOI: [10.1016/j.trc.2011.06.009](https://doi.org/10.1016/j.trc.2011.06.009)
- 重點：先用 EMD 把進站序列拆成多個本質模態（IMF），再用倒傳遞神經網路（BPN）預測。作者為國立交通大學團隊，研究對象為台北捷運。
- 關聯：國際期刊中最早以台北捷運做短期人流預測的研究之一，可放在 Introduction／Related Work 說明「台北捷運短期預測已有研究基礎」。它是逐站單變量模型，沒有外部變數，也沒有做擁擠預警；我們則是全網 122 個站名、共用一個模型，並加入天氣、活動、颱風等外部資訊。

**[2] M.-C. Chen and Y. Wei, 2011.** "Exploring time variants for short-term passenger flow," *Journal of Transport Geography*, 19(4), 488–498. DOI: [10.1016/j.jtrangeo.2010.04.003](https://doi.org/10.1016/j.jtrangeo.2010.04.003)
- 重點：同一團隊探討短期人流的時間變異型態（時段、星期等），資料來自台北捷運公司。
- 關聯：支持我們以「站點 × 日別 × 小時」的歷史剖面作為基準與特徵（Historical Average、LightGBM-B 的剖面偏離特徵）。

**[3] L. Liu, R.-C. Chen, and S. Zhu, 2020.** "Impacts of Weather on Short-Term Metro Passenger Flow Forecasting Using a Deep LSTM Neural Network," *Applied Sciences*, 10(8), 2962. DOI: [10.3390/app10082962](https://doi.org/10.3390/app10082962)
- 重點：以台北車站的逐時人流建立深度 LSTM，加入天氣變數；摘要指出前一小時的氣溫與風速是雨天預測最重要的天氣變數，加入合適天氣變數後 LSTM 優於四種常用方法。
- 關聯：同樣是台北捷運加天氣的研究，可與我們 SHAP 的結論「天氣平均貢獻小，但在雨天誤差中扮演關鍵角色」對照。差異：它只做單一站點；我們做全網，並明確區分觀測天氣與預報天氣（JMA 預報命中率 0.44）。

**[4] L. Liu, R.-C. Chen, Q. Zhao, and S. Zhu, 2019.** "Applying a multistage of input feature combination to random forest for improving MRT passenger flow prediction," *Journal of Ambient Intelligence and Humanized Computing*, 10(11), 4515–4532. DOI: [10.1007/s12652-018-1135-2](https://doi.org/10.1007/s12652-018-1135-2)
- 重點：在台北車站以多階段特徵組合挑選隨機森林的輸入。
- 關聯：在地研究中使用樹模型的例子，支持我們以樹模型（LightGBM）作為主力；我們則是全站共用的梯度提升模型，並做系統性的特徵消融（G0–G7，已規劃）。

**[5] J.-L. Wu, M. Lu, and C.-Y. Wang, 2023.** "Forecasting metro rail transit passenger flow with multiple-attention deep neural networks and surrounding vehicle detection devices," *Applied Intelligence*, 53(15), 18531–18546. DOI: [10.1007/s10489-023-04483-x](https://doi.org/10.1007/s10489-023-04483-x)
- 重點：以台北捷運 2017-01～2019-03 的逐時進出站量，搭配車站周邊道路車輛偵測器（VD）資料，用多重注意力深度網路預測；摘要指出它優於 7 個基準模型。
- 關聯：最接近我們資料粒度（逐時、台北捷運）的近期在地研究。它使用道路 VD 作為外部訊號，我們使用天氣、活動與 OD 流向；可以在 Discussion 提出「周邊道路／公車資料」作為未來的外部特徵。

**[6] Y. He, Y. Zhao, and K. L. Tsui, 2018.** "An Analysis of Factors Influencing Metro Station Ridership: Insights from Taipei Metro," *Proc. IEEE ITSC 2018*, 1598–1603. DOI: [10.1109/ITSC.2018.8569948](https://doi.org/10.1109/ITSC.2018.8569948)
- 重點：分析台北捷運各站運量的影響因素（站點周邊建成環境等）。
- 關聯：說明站型差異的來源，可引用來支持我們以 K-means 站型分群解釋誤差差異（商圈觀光型、辦公型最難預測）。

### 1.2 國際代表研究與經典方法

**[7] Y. Liu, Z. Liu, and R. Jia, 2019.** "DeepPF: A deep learning based architecture for metro passenger flow prediction," *Transportation Research Part C*, 101, 18–34. DOI: [10.1016/j.trc.2019.01.027](https://doi.org/10.1016/j.trc.2019.01.027)
- 重點：端到端深度模型，同時預測進站與出站，並納入外部環境因素、時間相依、空間特性與營運特性。
- 關聯：與我們同樣同時預測進站／出站並加入外部因素；後續研究指出 DeepPF 只應用在少數車站，我們則是全網。

**[8] J. Zhang, F. Chen, Z. Cui, Y. Guo, and Y. Zhu, 2021.** "Deep Learning Architecture for Short-Term Passenger Flow Forecasting in Urban Rail Transit," *IEEE Transactions on Intelligent Transportation Systems*, 22(11), 7004–7014. DOI: [10.1109/TITS.2020.3000761](https://doi.org/10.1109/TITS.2020.3000761)（arXiv: [1912.12563](https://arxiv.org/abs/1912.12563)）
- 重點：ResLSTM 結合 ResNet（站間空間相關）、GCN（路網拓撲）與注意力 LSTM；輸入分成進站、出站、路網拓撲、天氣與空氣品質四個分支；以北京地鐵 10／15／30 分鐘粒度驗證。
- 關聯：同時用路網圖與天氣，是我們 H1（STGCN＋Physical 圖＋外部特徵）的直接參照。它的圖只有實體路網；我們比較 Physical、OD 與 Adaptive 圖，並以 LightGBM 作為強基準。

**[9] B. M. Williams and L. A. Hoel, 2003.** "Modeling and Forecasting Vehicular Traffic Flow as a Seasonal ARIMA Process: Theoretical Basis and Empirical Results," *Journal of Transportation Engineering*, 129(6), 664–672. DOI: [10.1061/(ASCE)0733-947X(2003)129:6(664)](https://doi.org/10.1061/(ASCE)0733-947X(2003)129:6(664))
- 重點：從理論與實證兩方面說明交通流量適合以季節性 ARIMA 建模。
- 關聯：我們 SARIMAX 對照組（SARIMA(2,0,0)(1,0,0)₂₄＋外生變數）的方法依據；v1 發現 SARIMAX 是最強的傳統對照。

**[10] S. J. Taylor and B. Letham, 2018.** "Forecasting at Scale," *The American Statistician*, 72(1), 37–45. DOI: [10.1080/00031305.2017.1380080](https://doi.org/10.1080/00031305.2017.1380080)
- 重點：Prophet，可分解趨勢、多重季節與假日效應的加法模型。
- 關聯：我們的 Prophet 對照組；v1 結論是 Prophet 不適合小時級預測，與 Prophet 主要為日資料商業預測設計相符。

**[11] G. Ke et al., 2017.** "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, 3146–3154. [論文連結](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
- 重點：以 GOSS（梯度單邊抽樣）與 EFB（互斥特徵綑綁）加速 GBDT 訓練。
- 關聯：主模型；必須引用。

**[12] T. Chen and C. Guestrin, 2016.** "XGBoost: A Scalable Tree Boosting System," *Proc. 22nd ACM SIGKDD*, 785–794. DOI: [10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
- 重點：可擴展的梯度提升樹系統，是許多競賽與表格資料任務的強基準。
- 關聯：說明梯度提升樹是表格／特徵工程型預測的主流方法；我們未另跑 XGBoost（計畫已決定不新增樹模型種類）。

**[13] E. I. Vlahogianni, M. G. Karlaftis, and J. C. Golias, 2014.** "Short-term traffic forecasting: Where we are and where we're going," *Transportation Research Part C*, 43, 3–19. DOI: [10.1016/j.trc.2014.01.005](https://doi.org/10.1016/j.trc.2014.01.005)
- 重點：短期交通預測的回顧，提出應重視反應式／非例行條件下的預測、模型比較的公平性與可轉移性等挑戰。
- 關聯：可作為 Introduction 的綜述引用，並支持我們把「非例行事件偵測率」與「公平比較（相同切分、遮罩、資訊可用性）」放在核心。

---

## 2. 時空圖神經網路（交通與捷運人流）

**[14] B. Yu, H. Yin, and Z. Zhu, 2018.** "Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting," *Proc. IJCAI 2018*, 3634–3640. DOI: [10.24963/ijcai.2018/505](https://doi.org/10.24963/ijcai.2018/505)（arXiv: [1709.04875](https://arxiv.org/abs/1709.04875)）
- 重點：STGCN，以「時間閘控卷積＋圖卷積＋時間閘控卷積」的 ST-Conv block 取代 RNN，訓練快、參數少。
- 關聯：H1 的主架構（已規劃）。原論文的圖是依道路距離建立的對稱權重圖；我們的 OD 圖是有向的，計畫已註明需定義對稱化規則或採定向傳播。

**[15] Y. Li, R. Yu, C. Shahabi, and Y. Liu, 2018.** "Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting," *ICLR 2018*. arXiv: [1707.01926](https://arxiv.org/abs/1707.01926)
- 重點：DCRNN，把交通流視為有向圖上的擴散過程，使用前向與後向雙向擴散卷積，結合 seq2seq GRU。
- 關聯：「有向圖用雙向擴散」的來源。Graph WaveNet 承襲這個設計，因此 H2 固定 OD 圖保留 forward/backward diffusion 有直接文獻依據（已規劃）。

**[16] Z. Wu, S. Pan, G. Long, J. Jiang, and C. Zhang, 2019.** "Graph WaveNet for Deep Spatial-Temporal Graph Modeling," *Proc. IJCAI 2019*, 1907–1913. DOI: [10.24963/ijcai.2019/264](https://doi.org/10.24963/ijcai.2019/264)（arXiv: [1906.00121](https://arxiv.org/abs/1906.00121)）
- 重點：以節點 embedding 學出自適應鄰接矩陣（adaptive adjacency），搭配擴張因果卷積；在 METR-LA、PEMS-BAY 上表現優異。
- 關聯：H2 的主架構（已規劃）；「固定 OD 圖 vs. Adaptive 圖」對照就是在檢驗它的核心主張。

**[17] S. Guo, Y. Lin, N. Feng, C. Song, and H. Wan, 2019.** "Attention Based Spatial-Temporal Graph Convolutional Networks for Traffic Flow Forecasting," *Proc. AAAI 2019*, 33(01), 922–929. DOI: [10.1609/aaai.v33i01.3301922](https://doi.org/10.1609/aaai.v33i01.3301922)
- 重點：ASTGCN，分成近期、日週期、週週期三個分支，並在時空兩個維度加入注意力。
- 關聯：支持我們在深度模型中也提供週期資訊（計畫 6.2：「12–24h 序列不能代替 168h 的週期資訊」）。若 STGCN 只看 L=24 的輸入，應另外輸入週期延遲或歷史剖面，否則與 LightGBM 的比較不公平。

**[18] X. Geng et al., 2019.** "Spatiotemporal Multi-Graph Convolution Network for Ride-Hailing Demand Forecasting," *Proc. AAAI 2019*, 33(01), 3656–3663. DOI: [10.1609/aaai.v33i01.33013656](https://doi.org/10.1609/aaai.v33i01.33013656)
- 重點：ST-MGCN，用多張圖（鄰近、功能相似、交通連通）編碼區域間的非歐氏關係，再做多圖卷積。
- 關聯：「多圖」概念的代表作（叫車需求，非捷運）。支持我們的 Hybrid 圖（H5），也支持「功能相似圖」作為新的固定圖候選（見第 11 節建議 H1-a）。

**[19] Y. Han, S. Wang, et al., 2019.** "Predicting Station-Level Short-Term Passenger Flow in a Citywide Metro Network Using Spatiotemporal Graph Convolutional Neural Networks," *ISPRS International Journal of Geo-Information*, 8(6), 243. DOI: [10.3390/ijgi8060243](https://doi.org/10.3390/ijgi8060243)（完整作者名單待查證）
- 重點：STGCNNmetro，把上海捷運全網建成圖，以圖卷積預測各站進出站量。
- 關聯：「把 STGCN 類模型用在全網捷運站點」的直接先例，支持 H1 的研究設計；它使用實體路網圖，沒有比較 OD 圖。

**[20] L. Liu, J. Chen, H. Wu, J. Zhen, G. Li, and L. Lin, 2022.** "Physical-Virtual Collaboration Modeling for Intra- and Inter-Station Metro Ridership Prediction," *IEEE Transactions on Intelligent Transportation Systems*, 23(4), 3377–3391. DOI: [10.1109/TITS.2020.3036057](https://doi.org/10.1109/TITS.2020.3036057)（arXiv: [2001.04889](https://arxiv.org/abs/2001.04889)；程式碼：[HCPLab-SYSU/PVCGN](https://github.com/HCPLab-SYSU/PVCGN)）
- 重點：PVCGN，同時使用實體路網圖與兩張「虛擬」圖（站點流量相似圖、OD 相關圖），以協作式圖網路預測站內進出量與站間 OD；以上海與杭州捷運驗證。
- 關聯：**與 RQ2 最相關的文獻**：它直接主張「實體圖之外，OD／相似度構成的虛擬圖能提供額外資訊」。我們的 v1 空間消融（OD 特徵 −3～4%、實體鄰站 +2%）方向一致；v2 用同一 STGCN 架構分開比較 Identity／Physical／OD，可以把 PVCGN 的「組合效果」拆成單一圖的貢獻。

**[21] J. Zhang, F. Chen, Y. Guo, and X. Li, 2020.** "Multi-graph convolutional network for short-term passenger flow forecasting in urban rail transit," *IET Intelligent Transport Systems*, 14(10), 1210–1217. DOI: [10.1049/iet-its.2019.0873](https://doi.org/10.1049/iet-its.2019.0873)
- 重點：Conv-GCN，結合多圖 GCN 與 3D CNN。這裡的「多圖」指把近期、日週期、週週期三種進出站模式各用一個 GCN 分開處理（不是多種站間關係圖），再用 3D CNN 整合進出站資訊；以北京地鐵 10／15／30 分鐘粒度驗證，RMSE 優於 7 個基準。
- 關聯：捷運網路級 GCN 的實證，且同時處理近期／日／週三種時間模式，可對照我們特徵中的近期延遲與同時段歷史剖面。注意它的「多圖」是時間模式而非站間關係，**不要**拿來支持 Hybrid 圖設計（那部分引用 [18][20]）。

**[22] W. Jiang and J. Luo, 2022.** "Graph neural network for traffic forecasting: A survey," *Expert Systems with Applications*, 207, 117921. DOI: [10.1016/j.eswa.2022.117921](https://doi.org/10.1016/j.eswa.2022.117921)
- 重點：交通預測 GNN 的系統性回顧，整理圖的建構方式（路網、距離、相似度、自適應）與常用資料集。
- 關聯：Related Work 的綜述引用，可用來說明「圖結構如何建構」是這個領域的開放問題。

---

## 3. 實體路網 vs. OD 需求圖 vs. 自適應圖，以及學出的鄰接矩陣可否解釋

**[23] L. Bai, L. Yao, C. Li, X. Wang, and C. Wang, 2020.** "Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting," *NeurIPS 2020*. arXiv: [2007.02842](https://arxiv.org/abs/2007.02842)
- 重點：AGCRN，完全不用預先定義的圖，由節點 embedding 推出圖（DAGG），並以節點專屬參數（NAPL）建模各節點的模式。
- 關聯：「不需要先驗圖也能表現好」的代表主張；這正是 H2 Adaptive vs. 固定 OD 要檢驗的事。

**[24] Z. Wu, S. Pan, G. Long, J. Jiang, X. Chang, and C. Zhang, 2020.** "Connecting the Dots: Multivariate Time Series Forecasting with Graph Neural Networks," *Proc. 26th ACM SIGKDD*, 753–763. DOI: [10.1145/3394486.3403118](https://doi.org/10.1145/3394486.3403118)
- 重點：MTGNN，以圖學習模組學出**單向、稀疏（每節點保留 top-k）**的鄰接矩陣，不需要先驗圖。
- 關聯：H2 解釋 Adaptive 圖時，可參考其 top-k 稀疏化，用每站 top-k 鄰居做跨 seed 的 Jaccard 比較（計畫 6.5 已規劃 top-k Jaccard，可引用 MTGNN 作為依據）。

**[25] C. Shang, J. Chen, and J. Bi, 2021.** "Discrete Graph Structure Learning for Forecasting Multiple Time Series," *ICLR 2021*. arXiv: [2101.06861](https://arxiv.org/abs/2101.06861)
- 重點：GTS，以機率方式學出離散圖結構，並可加入先驗圖作為正則化；作者也討論學出的圖與已知圖之間的差異。
- 關聯：支持我們在 Discussion 的謹慎立場：學出的圖不一定等於真實的旅次關係，應與 OD 圖、實體圖做量化比較，而非只看一張熱圖。

**[26] Z. Shao, Z. Zhang, F. Wang, W. Wei, and Y. Xu, 2022.** "Spatial-Temporal Identity: A Simple yet Effective Baseline for Multivariate Time Series Forecasting," *Proc. 31st ACM CIKM*, 4454–4458. DOI: [10.1145/3511808.3557702](https://doi.org/10.1145/3511808.3557702)
- 重點：STID，只用「節點身分 embedding＋一天中時段＋星期」三種 embedding 加上 MLP，不用任何圖卷積，就能在多個交通資料集上與 STGNN 打平或更好。作者認為 STGNN 的成效很大部分來自區分不同節點（解決樣本難以區分的問題），而不一定來自圖傳播。
- 關聯：**對 RQ2／RQ5 很重要**。(1) 支持我們把 Identity 圖 STGCN 列為「不可省」的對照：若 Identity 與 Physical／OD 差不多，代表收益主要來自站點身分而非跨站傳播；(2) 支持 G4 的設計（station ID＋OD-SVD embedding）；(3) 解釋 Adaptive 圖時須注意，學出的 embedding 可能主要在編碼「站點身分」，而非站間關係。

（另見 [16] Graph WaveNet、[18] ST-MGCN、[20] PVCGN，三者分別代表自適應圖、多圖與實體＋虛擬圖。）

**本節小結（給論文用）**：目前的文獻大致分成三種立場：(a) 以實體路網為圖（[8][14][19]）；(b) 以需求、OD 或相似度建構虛擬圖，常與實體圖並用（[18][20]）；(c) 從資料學出圖（[16][23][24][25]）。但 [26] 指出許多收益可能來自節點身分。我們的 v2 設計（同架構下 Identity／Physical／OD／Hybrid，加上 GWN 固定／Adaptive，三個 seed，跨 seed 圖穩定性）可以直接回應這個爭議。就我們查到的範圍，台北捷運還沒有這種控制良好的圖結構比較。

---

## 4. 天氣、假日與大型活動對大眾運輸人流的影響

**[27] Z. Guo, N. H. M. Wilson, and A. Rahbee, 2007.** "Impact of Weather on Transit Ridership in Chicago, Illinois," *Transportation Research Record*, 2034(1), 3–10. DOI: [10.3141/2034-01](https://doi.org/10.3141/2034-01)
- 重點：芝加哥公車與軌道運量受天氣影響，而且影響程度依日別（平日／週末）與運具不同。
- 關聯：支持我們 EDA 的發現：降雨對假日（非通勤）的抑制大於平日，也支持「雨 × 假日」交互特徵。

**[28] P. Arana, S. Cabezudo, and M. Peñalba, 2014.** "Influence of weather conditions on transit ridership: A statistical study using data from Smartcards," *Transportation Research Part A*, 59, 1–12. DOI: [10.1016/j.tra.2013.10.019](https://doi.org/10.1016/j.tra.2013.10.019)
- 重點：以智慧卡資料分析天氣（雨、風、溫度）對運量的影響，週末與非通勤旅次較敏感。
- 關聯：同上，可與 [27] 一起引用，說明我們「中雨讓假日降 7–9%、平日降 2–3%」的結果與國際文獻方向一致。

**[29] S. Tao, J. Corcoran, F. Rowe, and M. Hickman, 2018.** "To travel or not to travel: 'Weather' is the question. Modelling the effect of local weather conditions on bus ridership," *Transportation Research Part C*, 86, 147–167. DOI: [10.1016/j.trc.2017.11.005](https://doi.org/10.1016/j.trc.2017.11.005)
- 重點：以逐時智慧卡資料與在地氣象站資料分析天氣對公車運量的影響，影響依時段與天氣型態而異。
- 關聯：支持我們的限制說明：單一格點天氣無法反映局部雷陣雨；也支持「雨 × 時段」交互作用的建議（第 11 節 G-b）。

**[30] M. Ni, Q. He, and J. Gao, 2017.** "Forecasting the Subway Passenger Flow Under Event Occurrences With Social Media," *IEEE Transactions on Intelligent Transportation Systems*, 18(6), 1623–1632. DOI: [10.1109/TITS.2016.2611644](https://doi.org/10.1109/TITS.2016.2611644)
- 重點：以 Twitter 主題標籤偵測活動，並把社群貼文率的線性模型與 SARIMA 結合成混合模型（OPL），預測活動期間地鐵站人流。
- 關聯：與我們的「活動旗標＋規模」特徵相似，但他們用社群訊號估計活動影響。v1 的限制中提到南港展覽館等站仍有未登錄的異常尖峰，社群或售票資料是可能的補救方向。

**[31] F. C. Pereira, F. Rodrigues, and M. Ben-Akiva, 2015.** "Using Data From the Web to Predict Public Transport Arrivals Under Special Events Scenarios," *Journal of Intelligent Transportation Systems*, 19(3), 273–288. DOI: [10.1080/15472450.2013.868284](https://doi.org/10.1080/15472450.2013.868284)
- 重點：從網頁擷取活動資訊（類型、時間、熱門程度），預測特殊活動下的大眾運輸到站人數。
- 關聯：我們的活動清單也來自官方網站與維基百科（574 筆）；這篇可作為「以網路爬取活動資料」的方法依據。

**[32] F. Rodrigues, S. S. Borysov, B. Ribeiro, and F. C. Pereira, 2017.** "A Bayesian Additive Model for Understanding Public Transport Usage in Special Events," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 39(11), 2113–2126. DOI: [10.1109/TPAMI.2016.2635136](https://doi.org/10.1109/TPAMI.2016.2635136)
- 重點：把特殊活動期間的運量拆成「例行成分＋各活動成分」的貝氏加法模型，可估計每個活動的個別貢獻。
- 關聯：與我們 G5「殘差學習」（目標＝實際－歷史平均）的精神相同；也可以用來解釋為何同一站同時段有多個活動時難以分離各自的影響。

**[33] Y. Li, X. Wang, S. Sun, X. Ma, and G. Lu, 2017.** "Forecasting short-term subway passenger flow under special events scenarios using multiscale radial basis function networks," *Transportation Research Part C*, 77, 306–328. DOI: [10.1016/j.trc.2017.02.005](https://doi.org/10.1016/j.trc.2017.02.005)
- 重點：以多尺度 RBF 網路預測特殊活動（演唱會、比賽等）期間的地鐵進出站量。
- 關聯：活動情境下的捷運短期預測，與我們的「活動站時誤差分析」與預警回放直接相關。

**[34] E. Chen, Z. Ye, C. Wang, and M. Xu, 2020.** "Subway Passenger Flow Prediction for Special Events Using Smart Card Data," *IEEE Transactions on Intelligent Transportation Systems*, 21(3), 1109–1120. DOI: [10.1109/TITS.2019.2902405](https://doi.org/10.1109/TITS.2019.2902405)
- 重點：以智慧卡資料預測特殊活動期間的地鐵人流。
- 關聯：同上。可在 Related Work 說明：多數活動研究只針對少數站或少數活動，我們則把活動當成全網共用模型的一組特徵，並評估非例行事件的預警偵測率。

---

## 5. 擁擠預警、異常事件偵測與類別不平衡

**[35] H. He and E. A. Garcia, 2009.** "Learning from Imbalanced Data," *IEEE Transactions on Knowledge and Data Engineering*, 21(9), 1263–1284. DOI: [10.1109/TKDE.2008.239](https://doi.org/10.1109/TKDE.2008.239)
- 重點：類別不平衡學習的經典回顧（重抽樣、成本敏感學習、評估指標）。
- 關聯：支持我們比較 class weight、欠採樣等處理方式，並以 AP／PR 曲線評估。

**[36] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, 2002.** "SMOTE: Synthetic Minority Over-sampling Technique," *Journal of Artificial Intelligence Research*, 16, 321–357. DOI: [10.1613/jair.953](https://doi.org/10.1613/jair.953)
- 重點：以內插方式合成少數類樣本。
- 關聯：常見的不平衡處理方法；我們沒有使用。可在 Discussion 說明：正類率 1.7–5.7% 並不極端、AUC 約 0.998，而且時間序列中的 SMOTE 合成樣本可能破壞時間結構，因此改以驗證集重選門檻。

**[37] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, 2017.** "Focal Loss for Dense Object Detection," *Proc. IEEE ICCV 2017*, 2999–3007. DOI: [10.1109/ICCV.2017.324](https://doi.org/10.1109/ICCV.2017.324)
- 重點：focal loss 降低易分類樣本的權重。
- 關聯：v1 已比較 focal loss，結果與無加權相差不到 0.005 AP；這是引用來源。

**[38] T. Saito and M. Rehmsmeier, 2015.** "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets," *PLOS ONE*, 10(3), e0118432. DOI: [10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432)
- 重點：類別不平衡時，PR 曲線比 ROC 更能反映分類器表現。
- 關聯：支持我們以 AP 而非只看 AUC（AUC 都接近 1，難以區分方法），也支持計畫中「非例行子集須有負例定義才能算 AP／Precision」的要求。

**[39] A. Niculescu-Mizil and R. Caruana, 2005.** "Predicting good probabilities with supervised learning," *Proc. 22nd ICML*, 625–632. DOI: [10.1145/1102351.1102430](https://doi.org/10.1145/1102351.1102430)
- 重點：比較 Platt scaling 與 isotonic regression 對各類分類器（含提升樹）的機率校準效果；提升樹的原始輸出常未校準。
- 關聯：計畫 7 已規定「未校準就稱為預警分數」；若想在儀表板顯示「擁擠機率」，可依這篇在驗證集做 isotonic 校準（第 11 節 I-b）。

**[40] H. Wang, L. Li, P. Pan, Y. Wang, and Y. Jin, 2019.** "Online detection of abnormal passenger out-flow in urban metro system," *Neurocomputing*, 359, 327–340. DOI: [10.1016/j.neucom.2019.04.075](https://doi.org/10.1016/j.neucom.2019.04.075)
- 重點：線上偵測捷運站異常大量出站人流。
- 關聯：與我們的「非例行擁擠事件」及 #13（未登錄活動異常偵測）直接相關；可引用作為異常偵測的對照方法類型。

**[41] E. Jenelius, 2020.** "Data-Driven Metro Train Crowding Prediction Based on Real-Time Load Data," *IEEE Transactions on Intelligent Transportation Systems*, 21(6), 2254–2265. DOI: [10.1109/TITS.2019.2914729](https://doi.org/10.1109/TITS.2019.2914729)
- 重點：以列車即時載重資料預測各車廂擁擠程度（斯德哥爾摩）。
- 關聯：說明「真正的擁擠」需要列車或月台載重資料；我們只有閘門 OD，擁擠標籤是高流量代理（v1 限制 3）。可作為未來工作的依據。

---

## 6. 預測區間與 Conformal Prediction（時間序列）

**[42] R. Koenker and G. Bassett, 1978.** "Regression Quantiles," *Econometrica*, 46(1), 33–50. DOI: [10.2307/1913643](https://doi.org/10.2307/1913643)
- 重點：分位數迴歸的奠基論文（pinball loss）。
- 關聯：LightGBM P10／P50／P90 分位數迴歸的理論來源。

**[43] Y. Romano, E. Patterson, and E. J. Candès, 2019.** "Conformalized Quantile Regression," *NeurIPS 2019 (Advances in Neural Information Processing Systems 32)*. arXiv: [1905.03222](https://arxiv.org/abs/1905.03222)
- 重點：CQR，用校準集的 conformity score 修正分位數迴歸區間，在可交換性假設下保證有限樣本覆蓋率，同時保留異質寬度。
- 關聯：v1 分組 CQR 的直接來源（整體覆蓋 79.6–80.4%）。

**[44] I. Gibbs and E. Candès, 2021.** "Adaptive Conformal Inference Under Distribution Shift," *NeurIPS 2021 (Advances in Neural Information Processing Systems 34)*. arXiv: [2106.00170](https://arxiv.org/abs/2106.00170)
- 重點：ACI，依每一步是否覆蓋，線上調整有效的 α，在分布漂移下長期平均覆蓋率仍接近目標。
- 關聯：v1 發現 9 月開學後尖峰覆蓋只有 72–75%（校準月 8 月是暑假），正是可交換性被破壞的情形。ACI 為 #12（ACI／滾動 CQR，隊友 issue）的依據，**已規劃（#12）**。

**[45] M. Zaffran, O. Féron, Y. Goude, J. Josse, and A. Dieuleveut, 2022.** "Adaptive Conformal Predictions for Time Series," *Proc. 39th ICML*, PMLR 162, 25834–25866. [論文連結](https://proceedings.mlr.press/v162/zaffran22a.html)（arXiv: [2202.07282](https://arxiv.org/abs/2202.07282)）
- 重點：分析 ACI 的步長選擇，提出聚合多個步長的 AgACI，避免手動調參。
- 關聯：若 #12 實作 ACI，可用 AgACI 避免以測試月調 γ（符合計畫 4.1「不以測試集選模」）。

**[46] C. Xu and Y. Xie, 2021.** "Conformal prediction interval for dynamic time-series," *Proc. 38th ICML*, PMLR 139, 11559–11569. [論文連結](https://proceedings.mlr.press/v139/xu21h.html)
- 重點：EnbPI，以 bootstrap 集成的殘差建立不需要可交換性的序列預測區間。
- 關聯：時間序列 conformal 的另一條路線；可在 Related Work 簡述，不建議在剩餘時間內實作。

**[47] A. N. Angelopoulos and S. Bates, 2023.** "Conformal Prediction: A Gentle Introduction," *Foundations and Trends in Machine Learning*, 16(4), 494–591. DOI: [10.1561/2200000101](https://doi.org/10.1561/2200000101)（arXiv 版：[2107.07511](https://arxiv.org/abs/2107.07511)）
- 重點：conformal prediction 的入門教材，包含 CQR、分組（Mondrian／conditional）覆蓋與分布漂移的討論。
- 關聯：「分組 CQR」（尖峰／非尖峰各自校準）可引用這篇的分組覆蓋討論作為依據。

**[48] A. N. Angelopoulos, E. J. Candès, and R. J. Tibshirani, 2023.** "Conformal PID Control for Time Series Prediction." arXiv: [2307.16895](https://arxiv.org/abs/2307.16895)（正式出版會議待查證）
- 重點：把 ACI 推廣成 PID 控制形式，加入誤差積分與「scorecaster」預測下一步分數，更能處理季節性與趨勢漂移。
- 關聯：僅在 Related Work 提及；不建議新增實作。

---

## 7. 樹模型 vs. 深度學習（表格與時間序列）

**[49] L. Grinsztajn, E. Oyallon, and G. Varoquaux, 2022.** "Why do tree-based models still outperform deep learning on typical tabular data?" *NeurIPS 2022 Datasets and Benchmarks Track (Advances in Neural Information Processing Systems 35)*, 507–520. DOI: [10.52202/068431-0037](https://doi.org/10.52202/068431-0037)
- 重點：在 45 個中型表格資料集上，樹模型仍優於深度模型；原因包括對無資訊特徵較穩健、能學習不平滑的函數等。
- 關聯：**RQ3 的核心引用**。我們的 LightGBM 輸入是高度工程化的表格特徵（延遲、剖面偏離、日曆、活動），若 GNN 未能勝過 LightGBM，這篇可以支持「這是預期內的結果，而非實作失敗」。

**[50] R. Shwartz-Ziv and A. Armon, 2022.** "Tabular data: Deep learning is not all you need," *Information Fusion*, 81, 84–90. DOI: [10.1016/j.inffus.2021.11.011](https://doi.org/10.1016/j.inffus.2021.11.011)
- 重點：在多個表格資料集上 XGBoost 通常優於近期的表格深度模型，而且調參成本較低；集成兩者效果最好。
- 關聯：同上；也支持未來把 GNN 預測當成 LightGBM 特徵（stacking，#11）的想法。

**[51] Y. Gorishniy, I. Rubachev, V. Khrulkov, and A. Babenko, 2021.** "Revisiting Deep Learning Models for Tabular Data," *NeurIPS 2021*. arXiv: [2106.11959](https://arxiv.org/abs/2106.11959)
- 重點：提出 ResNet 與 FT-Transformer 等強基準；結論是沒有一種方法普遍勝出，GBDT 仍是很強的基準。
- 關聯：同上，可一起引用來平衡論點（深度模型並非一定輸）。

**[52] S. Makridakis, E. Spiliotis, and V. Assimakopoulos, 2022.** "M5 accuracy competition: Results, findings, and conclusions," *International Journal of Forecasting*, 38(4), 1346–1364. DOI: [10.1016/j.ijforecast.2021.11.013](https://doi.org/10.1016/j.ijforecast.2021.11.013)
- 重點：M5 競賽（Walmart 階層銷售）中，前段隊伍大多使用 LightGBM，以「全域模型（跨序列共用一個模型）＋外生變數＋大量特徵」勝出。
- 關聯：**直接支持我們「全站共用一個 LightGBM（global model）」的設計**，以及加入日曆、活動等外生變數。

**[53] T. Januschowski, Y. Wang, K. Torkkola, T. Erkkilä, H. Hasson, and J. Gasthaus, 2022.** "Forecasting with trees," *International Journal of Forecasting*, 38(4), 1473–1481. DOI: [10.1016/j.ijforecast.2021.10.004](https://doi.org/10.1016/j.ijforecast.2021.10.004)
- 重點：討論樹模型為何在 M5 等預測競賽中勝出（處理外生變數、穩健、計算成本低等），並提出其限制。
- 關聯：同 [52]；可用來討論樹模型無法外推（例如颱風日迴歸仍高估）的限制。

**[54] A. Zeng, M. Chen, L. Zhang, and Q. Xu, 2023.** "Are Transformers Effective for Time Series Forecasting?" *Proc. AAAI 2023*, 37(9), 11121–11128. DOI: [10.1609/aaai.v37i9.26317](https://doi.org/10.1609/aaai.v37i9.26317)
- 重點：簡單的單層線性模型（DLinear）在長期預測基準上勝過多數 Transformer 模型，提醒複雜深度模型需要有強而簡單的基準。
- 關聯：支持我們保留 Historical Average、Seasonal Naive、GRU／TCN 等簡單基準，並要求 STGCN 不能只跟弱基準比。

**[55] R. J. Hyndman and A. B. Koehler, 2006.** "Another look at measures of forecast accuracy," *International Journal of Forecasting*, 22(4), 679–688. DOI: [10.1016/j.ijforecast.2006.03.001](https://doi.org/10.1016/j.ijforecast.2006.03.001)
- 重點：提出 MASE，以 naive 預測誤差為尺度，可跨序列比較，也不會因實際值為 0 而失效（MAPE 會）。
- 關聯：隊友負責的 WAPE／MASE 指標（計畫 4.2）的引用來源；凌晨與小站有大量 0 值，不宜用 MAPE。

---

## 8. 路網斷面負荷與 OD 指派（transit assignment）

**[56] H. Spiess and M. Florian, 1989.** "Optimal strategies: A new assignment model for transit networks," *Transportation Research Part B*, 23(2), 83–102. DOI: [10.1016/0191-2615(89)90034-9](https://doi.org/10.1016/0191-2615(89)90034-9)
- 重點：以「最佳策略」為基礎的大眾運輸指派模型，是 Emme 等規劃軟體採用的經典方法。
- 關聯：說明 Link Load（#10／PR #14）的指派屬於簡化版（固定最短路徑與訓練期 OD 比例），並非完整的運輸指派模型。

**[57] J. Zhao, A. Rahbee, and N. H. M. Wilson, 2007.** "Estimating a Rail Passenger Trip Origin-Destination Matrix Using Automatic Data Collection Systems," *Computer-Aided Civil and Infrastructure Engineering*, 22(5), 376–387. DOI: [10.1111/j.1467-8667.2007.00494.x](https://doi.org/10.1111/j.1467-8667.2007.00494.x)
- 重點：從自動收費（AFC）資料推估軌道運輸 OD 矩陣。
- 關聯：我們的 OD 已由捷運公司提供（進站＋出站閘門配對），因此不需要推估 OD；可引用來說明封閉式閘門系統的 OD 資料品質優於開放式系統。

**[58] L. Sun, Y. Lu, J. G. Jin, D.-H. Lee, and K. W. Axhausen, 2015.** "An integrated Bayesian approach for passenger flow assignment in metro networks," *Transportation Research Part C*, 52, 116–131. DOI: [10.1016/j.trc.2015.01.001](https://doi.org/10.1016/j.trc.2015.01.001)
- 重點：結合智慧卡進出站時間與路徑選擇的貝氏模型，推估乘客在捷運網路中的實際路徑與斷面流量。
- 關聯：**指出我們 Link Load 的主要限制**：開放資料只有進站時段、沒有出站時間，所以無法像這篇一樣用旅行時間校準路徑選擇。報告與儀表板應標示「推估負荷」（計畫 7 已規定）。

**[59] W. Zhu, H. Hu, and Z. Huang, 2014.** "Calibrating Rail Transit Assignment Models with Genetic Algorithm and Automated Fare Collection Data," *Computer-Aided Civil and Infrastructure Engineering*, 29(7), 518–530. DOI: [10.1111/mice.12075](https://doi.org/10.1111/mice.12075)
- 重點：以 AFC 資料與基因演算法校準軌道指派模型參數。
- 關聯：同 [58]；說明「指派模型需要校準資料」，而我們沒有斷面觀測，因此 Link Load 的 WAPE 只代表進站預測誤差經固定指派後的傳遞。

**[60] Y. Wu, T. Liu, L. Gong, Q. Luo, and B. Du, 2024.** "Mining smart card data to estimate transfer passenger flow in a metro network," *IET Intelligent Transport Systems*, 18(10), 1830–1846. DOI: [10.1049/itr2.12481](https://doi.org/10.1049/itr2.12481)
- 重點：從智慧卡資料推估捷運網路中的轉乘人流。
- 關聯：v1 限制 3 提到「站內轉乘旅客在 OD 中看不到」；這篇可作為未來推估轉乘站實際負荷的方法參考。

---

## 9. 資料來源與軟體的正式引用

**[61] 臺北大眾捷運股份有限公司**，「臺北捷運各站分時進出量統計」（Statistics of hourly entries and exits at each Taipei MRT station），政府資料開放平臺，dataset 128506，政府資料開放授權條款第 1 版。<https://data.gov.tw/dataset/128506>（下載程式實際使用臺北市資料大平臺 API，dataset id `63f31c7e-7fc3-418b-bd82-b95158755b4d`；引用時建議同時標示取用日期）
- 說明：資料內容為每日分時各站進出站（OD）流量。授權條款要求標示來源，論文與儀表板都要寫。

**[62] P. Zippenfenig, 2023.** *Open-Meteo.com Weather API* [Computer software]. Zenodo. DOI: [10.5281/zenodo.7970649](https://doi.org/10.5281/zenodo.7970649)
- 說明：Open-Meteo 官方指定的引用方式（CC BY 4.0）。官方也要求在顯示資料的地方加上「Weather data by Open-Meteo.com」連結，**儀表板要加**。我們使用 archive API 與 historical forecast API（JMA、ECMWF IFS）。

**[63] H. Hersbach et al., 2020.** "The ERA5 global reanalysis," *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999–2049. DOI: [10.1002/qj.3803](https://doi.org/10.1002/qj.3803)
- 說明：只有在報告提到「再分析資料」時才需要引用。**注意**：v1 已發現我們使用的格點「觀測」值與 ECMWF IFS 前幾小時預報拼接相同，不一定是 ERA5；論文中應描述為「Open-Meteo 提供的高解析度模式分析值」，不要直接寫成 ERA5。

**[64] ruyut, *TaiwanCalendar*（中華民國政府行政機關辦公日曆表 JSON）**，GitHub repository, <https://github.com/ruyut/TaiwanCalendar>（建立於 2022-08；本專案以 jsDelivr 取用）。原始資料：行政院人事行政總處「中華民國政府行政機關辦公日曆表」，政府資料開放平臺 dataset 14718，<https://data.gov.tw/dataset/14718>。
- 說明：軟體／資料整理者沒有正式論文，以 repository 方式引用即可，同時引用原始官方資料。

**[65] S. M. Lundberg and S.-I. Lee, 2017.** "A Unified Approach to Interpreting Model Predictions," *NIPS 2017 (Advances in Neural Information Processing Systems 30)*. arXiv: [1705.07874](https://arxiv.org/abs/1705.07874)
- 說明：SHAP 的原始論文。

**[66] S. M. Lundberg et al., 2020.** "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, 2(1), 56–67. DOI: [10.1038/s42256-019-0138-9](https://doi.org/10.1038/s42256-019-0138-9)
- 說明：TreeSHAP（樹模型的精確 SHAP 計算）；我們對 LightGBM 做 SHAP 時用的就是這個演算法，應同時引用 [65][66]。

**[67] A. Paszke et al., 2019.** "PyTorch: An Imperative Style, High-Performance Deep Learning Library," *NeurIPS 2019 (Advances in Neural Information Processing Systems 32)*. arXiv: [1912.01703](https://arxiv.org/abs/1912.01703)
- 說明：H1／H2 的深度學習框架。

**[68] F. Pedregosa et al., 2011.** "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, 12(85), 2825–2830. [論文連結](https://jmlr.org/papers/v12/pedregosa11a.html)
- 說明：K-means 分群與評估指標。

**[69] S. Seabold and J. Perktold, 2010.** "Statsmodels: Econometric and Statistical Modeling with Python," *Proc. 9th Python in Science Conference*, 92–96. DOI: [10.25080/Majora-92bf1922-011](https://doi.org/10.25080/Majora-92bf1922-011)
- 說明：SARIMAX 的實作套件（`src/30_timeseries.py` 使用 `statsmodels.tsa.statespace.sarimax.SARIMAX`）。注意 `requirements.txt` 沒有列出 statsmodels、prophet、shap，重現步驟需另外安裝（這屬 J 的範圍，本次未改）。

> 未列入：pandas、NumPy、Matplotlib 等套件本次未逐一查證正式引用，需要時請以各套件官網的 citation 頁面為準；Prophet 套件引用 [10] 即可。

---

## 10. 我們 vs. 既有研究

表中「—」代表原文摘要未載明或本研究未使用，不代表原研究一定沒有。

| 研究 | 資料與尺度 | 時間粒度 | 模型 | 圖結構 | 外部特徵 | 預警／擁擠分類 |
|---|---|---|---|---|---|---|
| Wei & Chen 2012 [1] | 台北捷運 | 短期 | EMD＋BPN | 無 | — | 無 |
| Liu et al. 2020 [3] | 台北車站（單站） | 逐時 | 深度 LSTM | 無 | 天氣 | 無 |
| Wu et al. 2023 [5] | 台北捷運，2017-01～2019-03 | 逐時 | 多重注意力 DNN | 無 | 周邊道路 VD | 無 |
| DeepPF [7] | 少數車站 | 短期 | 深度模型 | — | 外部環境、營運特性 | 無 |
| ResLSTM [8] | 北京地鐵全網 | 10／15／30 分鐘 | ResNet＋GCN＋注意力 LSTM | 實體路網 | 天氣、空氣品質 | 無 |
| STGCNNmetro [19] | 上海捷運全網 | 短期 | 時空 GCN | 實體路網 | — | 無 |
| PVCGN [20] | 上海、杭州捷運 | 短期 | 協作式圖網路 | 實體＋相似度＋OD 相關圖 | — | 無 |
| ST-MGCN [18] | 叫車需求（區域） | 短期 | 多圖 GCN | 鄰近＋功能相似＋連通 | — | 無 |
| Graph WaveNet [16] | 道路感測器（METR-LA、PEMS-BAY） | 5 分鐘 | 擴張卷積＋GCN | 固定＋自適應 | — | 無 |
| Ni et al. 2017 [30] | 紐約單一車站 | 短期 | SARIMA＋社群線性模型 | 無 | 社群活動訊號 | 無（活動偵測） |
| Chen et al. 2020 [34] | 特殊活動場景 | 短期 | 智慧卡資料模型 | — | 活動 | 無 |
| Hung et al. 2026 [80] | 台北捷運紅線全線 | 逐時 | 多教師知識蒸餾（FS-MTKD） | 無（依摘要） | 天氣、空氣品質、週末、假日、活動 | 無 |
| **本研究 v1** | **台北捷運 122 站名，2025-10～2026-09（另有 24 個月歷史回測）** | **逐時，t+1／t+2** | **LightGBM（全站共用）、SARIMAX、Prophet** | **OD 流向特徵、鄰站特徵** | **天氣（觀測＋預報）、日曆、574 筆活動、颱風停班** | **有：雙門檻分類、成本敏感回放回測、CQR 區間** |
| **本研究 v2（已規劃）** | 同上，加有效方向遮罩 | 同上 | LightGBM G0–G7、GRU／TCN、STGCN、Graph WaveNet，三個 seed | **同架構比較 Identity／Physical／OD／Hybrid；GWN 固定 OD vs. Adaptive** | 同上，加上資訊可用性（發布時間）規範 | 同上，加非例行子集與全網告警數 |

**可在論文中主張的差異（須以 v2 實際結果為準）**：

1. 以台北捷運為對象、在**相同架構與預算**下比較實體圖、OD 圖與自適應圖，並包含 Identity 對照與跨 seed 圖穩定性分析；就我們查到的文獻範圍，這在台北捷運研究中尚未出現。
2. 把迴歸預測延伸到**成本敏感的擁擠預警與事件層級回放回測**（提前量、漏報、每站每日誤報），多數人流預測文獻只報 MAE／RMSE。
3. 明確處理**外部資訊的可用性**（觀測 vs. 預報天氣、活動是否事前公布、颱風停班公告時間），多數文獻直接使用實際天氣。
4. 以強基準 LightGBM 與深度時空模型做對等比較，呼應 [49][52][54] 對「強基準」的要求。

---

## 11. 建議可加入／優化的項目

標示說明：**已規劃**＝`v2_research_plan.md` 或既有 issue 已涵蓋，這裡只補上文獻依據；**新建議**＝計畫中還沒有的項目。難度以「低（< 半天）／中（約 1 天）／高（> 1 天）」估計。計畫第 2 節已決定不新增 CatBoost、不新增 Rolling Conformal、不大規模增加模型種類，以下新建議均遵守這個原則。

### 11.1 G：LightGBM

| 編號 | 項目 | 狀態 | 文獻依據 | 預期價值 | 難度 |
|---|---|---|---|---|---|
| G-0 | OD-SVD embedding（G4）、殘差目標（G5）、動態剖面（G6） | 已規劃 | STID [26]（站點身分 embedding 的價值）；Rodrigues [32]（例行＋事件加法分解） | 引用依據 | — |
| G-a | 「功能相似」特徵：以訓練期 24 小時剖面相關性找出每站 top-k 相似站，取其起點時異常比（anomaly ratio）的加權平均作為特徵 | **新建議** | ST-MGCN [18]、PVCGN [20] 的相似度圖 | 與 OD 流向特徵互補：可捕捉同類型站（如商圈站）同時受天氣或連假影響；v1 顯示「全網／同線異常比」對雨天很有效，相似站異常比是更細的版本 | 低（沿用 `41_spatial_features.py` 的異常比計算） |
| G-b | 雨 × 時段交互（雨 × 平日尖峰、雨 × 假日下午） | **新建議**（v1 只有雨 × 假日） | Tao [29]、Guo [27]、Arana [28]：天氣效果因時段與旅次目的而異 | 針對 v1 最大誤差來源之一（雨天平日尖峰）；樹模型理論上可自行學交互，但雨天樣本少（測試月只有 36 個雨天小時），明確交互特徵可能較穩定 | 低。須在驗證集確認，無改善就不保留 |
| G-c | 驗證時同時報 MASE（以 Seasonal Naive 為尺度） | 已規劃（隊友） | Hyndman & Koehler [55] | 跨站比較時避免大站主導 | — |

### 11.2 H1：STGCN

| 編號 | 項目 | 狀態 | 文獻依據 | 預期價值 | 難度 |
|---|---|---|---|---|---|
| H1-0 | Identity／Physical／OD／Hybrid 同架構比較 | 已規劃 | PVCGN [20]、ST-MGCN [18]、STID [26] | 引用依據；Identity 對照的必要性可引用 [26] | — |
| H1-a | 第五種固定圖：**功能相似圖**（訓練期剖面相關或 K-means 同群，top-k 稀疏化） | **新建議**，屬選做 | ST-MGCN [18]（功能相似圖）、PVCGN [20]（相似度虛擬圖） | 回答「OD 圖的效益是來自真實旅次關係，還是只是把相似站連在一起」：若相似圖 ≈ OD 圖，代表 OD 圖的價值可能主要來自相似性 | 中（建圖低，但多 3 個 seed 的訓練）。時間不足時優先度低於 H5，可只跑 1 個 seed 當探索並清楚標示 |
| H1-b | 深度模型輸入 168 小時週期資訊（週期延遲或歷史剖面） | 已規劃（計畫 6.2） | ASTGCN [17]（近期／日／週三分支） | 引用依據；確保與 LightGBM 公平比較 | — |
| H1-c | OD 圖的方向處理：對稱化 vs. 前向／後向雙 support | 已規劃（計畫 6.1） | DCRNN [15] 的雙向擴散 | 引用依據 | — |

### 11.3 H2：Graph WaveNet

| 編號 | 項目 | 狀態 | 文獻依據 | 預期價值 | 難度 |
|---|---|---|---|---|---|
| H2-0 | 固定 OD vs. Adaptive；跨 seed 相關與 top-k Jaccard | 已規劃 | Graph WaveNet [16]、MTGNN [24]（top-k 稀疏圖）、GTS [25] | 引用依據 | — |
| H2-a | 將 Adaptive 鄰接矩陣與「功能相似圖」（H1-a 的圖或 K-means 同群）做相關分析，而不只與 OD／Physical 比 | **新建議** | STID [26]：學出的 embedding 可能主要在編碼站點身分／類型；GTS [25] | 若 Adaptive 圖與站型相似度高度相關、但與 OD 相關低，就能具體說明「學到的是站型而非旅次」，回答 RQ5 | 低（只做事後分析，不需要重新訓練） |
| H2-b | 把 Adaptive 圖的節點 embedding 做 t-SNE／UMAP，或與 K-means 站型做 ARI／NMI 比較 | **新建議** | STID [26]、AGCRN [23]（節點 embedding 代表節點模式） | 產出一張直觀的可解釋性圖：embedding 是否自動分出站型 | 低 |

### 11.4 I：儀表板

| 編號 | 項目 | 狀態 | 文獻依據 | 預期價值 | 難度 |
|---|---|---|---|---|---|
| I-0 | 「實際進站量推估負荷」等標籤、預測區間、預警分數用語 | 已規劃 | Sun [58]、Zhu [59]（指派需校準）；Niculescu-Mizil [39] | 引用依據 | — |
| I-a | **資料來源與授權標示**：「Weather data by Open-Meteo.com」連結（CC BY 4.0）、捷運 OD 依政府資料開放授權條款標示來源 | **新建議（建議必做）** | Open-Meteo 授權頁 [62]；data.gov.tw [61] | 符合授權要求，避免交件時被質疑 | 低（頁尾一行文字） |
| I-b | 若要顯示「擁擠機率」：在驗證集做 isotonic 校準，並附可靠度圖 | **新建議**（選做；不做則維持「預警分數」） | Niculescu-Mizil & Caruana [39] | 讓營運人員可直接解讀機率；不影響排序與 AP | 低–中 |
| I-c | 預警說明：每則預警顯示前三大 SHAP 貢獻（如「活動」「前一小時異常偏高」「降雨」） | **新建議**（選做） | Lundberg [65][66] | 讓預警可解釋，展示價值高 | 中（要預先計算並內嵌 SHAP 值，注意 HTML 大小） |

### 11.5 J：報告

| 編號 | 項目 | 狀態 | 文獻依據 | 預期價值 | 難度 |
|---|---|---|---|---|---|
| J-0 | Related Work 依本文第 1–8 節組織；References 用第 12 節 IEEE 清單 | 新增（本文產出） | — | 補齊論文必需章節 | 低 |
| J-a | 預先寫好「若 GNN 未勝過 LightGBM」的討論框架：引用 [49][50][52][53] 說明全域 GBDT＋工程化特徵在中等規模資料上本來就是強基準；引用 [26] 說明圖傳播收益可能有限 | **新建議** | [26][49][50][52][53] | 讓負面結果變成有依據的發現（計畫第 1.2 節要求完整報告負面結果） | 低 |
| J-b | 方法章描述天氣時避免寫成 ERA5，改寫為「Open-Meteo 提供的 ECMWF IFS 高解析度分析值」並引用 [62] | **新建議** | [62][63] | 避免引用錯誤 | 低 |
| J-c | 在限制中加入一句：擁擠標籤為閘門流量代理，真正的車廂／月台擁擠需載重資料 [41]；轉乘站負荷需轉乘推估 [60] | **新建議** | [41][60] | 讓限制段落有文獻支撐 | 低 |
| J-d | ACI／AgACI（#12）若完成，引用 [44][45] 說明其處理 8 月→9 月開學分布漂移的動機 | 已規劃（#12） | [44][45][47] | 引用依據 | — |
| J-e | v1 說明不使用 SMOTE 的理由（時間序列合成樣本可能破壞時間結構；門檻已於驗證集重選） | **新建議** | [35][36][38] | 回應審查者可能的問題 | 低 |

### 11.6 不建議在本期加入（列入 Future Work）

- 社群媒體或售票資料估計活動規模 [30][31]：資料取得成本高，無法在 12/21 前完成。
- 周邊道路 VD 或公車資料作為外部訊號 [5]：同上。
- 正式的運輸指派模型與路徑選擇校準 [56][58][59]：開放資料缺出站時間，無法校準。
- EnbPI、Conformal PID [46][48]：與「不新增 Rolling Conformal」的決定衝突。

---

## 12. 參考文獻清單草稿（IEEE 格式）

[1] Y. Wei and M.-C. Chen, "Forecasting the short-term metro passenger flow with empirical mode decomposition and neural networks," *Transp. Res. Part C Emerg. Technol.*, vol. 21, no. 1, pp. 148–162, 2012, doi: 10.1016/j.trc.2011.06.009.

[2] M.-C. Chen and Y. Wei, "Exploring time variants for short-term passenger flow," *J. Transp. Geogr.*, vol. 19, no. 4, pp. 488–498, 2011, doi: 10.1016/j.jtrangeo.2010.04.003.

[3] L. Liu, R.-C. Chen, and S. Zhu, "Impacts of weather on short-term metro passenger flow forecasting using a deep LSTM neural network," *Appl. Sci.*, vol. 10, no. 8, Art. no. 2962, 2020, doi: 10.3390/app10082962.

[4] L. Liu, R.-C. Chen, Q. Zhao, and S. Zhu, "Applying a multistage of input feature combination to random forest for improving MRT passenger flow prediction," *J. Ambient Intell. Humaniz. Comput.*, vol. 10, no. 11, pp. 4515–4532, 2019, doi: 10.1007/s12652-018-1135-2.

[5] J.-L. Wu, M. Lu, and C.-Y. Wang, "Forecasting metro rail transit passenger flow with multiple-attention deep neural networks and surrounding vehicle detection devices," *Appl. Intell.*, vol. 53, no. 15, pp. 18531–18546, 2023, doi: 10.1007/s10489-023-04483-x.

[6] Y. He, Y. Zhao, and K. L. Tsui, "An analysis of factors influencing metro station ridership: Insights from Taipei Metro," in *Proc. 21st Int. Conf. Intell. Transp. Syst. (ITSC)*, 2018, pp. 1598–1603, doi: 10.1109/ITSC.2018.8569948.

[7] Y. Liu, Z. Liu, and R. Jia, "DeepPF: A deep learning based architecture for metro passenger flow prediction," *Transp. Res. Part C Emerg. Technol.*, vol. 101, pp. 18–34, 2019, doi: 10.1016/j.trc.2019.01.027.

[8] J. Zhang, F. Chen, Z. Cui, Y. Guo, and Y. Zhu, "Deep learning architecture for short-term passenger flow forecasting in urban rail transit," *IEEE Trans. Intell. Transp. Syst.*, vol. 22, no. 11, pp. 7004–7014, Nov. 2021, doi: 10.1109/TITS.2020.3000761.

[9] B. M. Williams and L. A. Hoel, "Modeling and forecasting vehicular traffic flow as a seasonal ARIMA process: Theoretical basis and empirical results," *J. Transp. Eng.*, vol. 129, no. 6, pp. 664–672, 2003, doi: 10.1061/(ASCE)0733-947X(2003)129:6(664).

[10] S. J. Taylor and B. Letham, "Forecasting at scale," *Amer. Statistician*, vol. 72, no. 1, pp. 37–45, 2018, doi: 10.1080/00031305.2017.1380080.

[11] G. Ke *et al.*, "LightGBM: A highly efficient gradient boosting decision tree," in *Adv. Neural Inf. Process. Syst. (NIPS)*, vol. 30, 2017, pp. 3146–3154.

[12] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Mining*, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.

[13] E. I. Vlahogianni, M. G. Karlaftis, and J. C. Golias, "Short-term traffic forecasting: Where we are and where we're going," *Transp. Res. Part C Emerg. Technol.*, vol. 43, pp. 3–19, 2014, doi: 10.1016/j.trc.2014.01.005.

[14] B. Yu, H. Yin, and Z. Zhu, "Spatio-temporal graph convolutional networks: A deep learning framework for traffic forecasting," in *Proc. 27th Int. Joint Conf. Artif. Intell. (IJCAI)*, 2018, pp. 3634–3640, doi: 10.24963/ijcai.2018/505.

[15] Y. Li, R. Yu, C. Shahabi, and Y. Liu, "Diffusion convolutional recurrent neural network: Data-driven traffic forecasting," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2018. [Online]. Available: https://arxiv.org/abs/1707.01926

[16] Z. Wu, S. Pan, G. Long, J. Jiang, and C. Zhang, "Graph WaveNet for deep spatial-temporal graph modeling," in *Proc. 28th Int. Joint Conf. Artif. Intell. (IJCAI)*, 2019, pp. 1907–1913, doi: 10.24963/ijcai.2019/264.

[17] S. Guo, Y. Lin, N. Feng, C. Song, and H. Wan, "Attention based spatial-temporal graph convolutional networks for traffic flow forecasting," in *Proc. AAAI Conf. Artif. Intell.*, vol. 33, no. 1, 2019, pp. 922–929, doi: 10.1609/aaai.v33i01.3301922.

[18] X. Geng *et al.*, "Spatiotemporal multi-graph convolution network for ride-hailing demand forecasting," in *Proc. AAAI Conf. Artif. Intell.*, vol. 33, no. 1, 2019, pp. 3656–3663, doi: 10.1609/aaai.v33i01.33013656.

[19] Y. Han, S. Wang, *et al.*, "Predicting station-level short-term passenger flow in a citywide metro network using spatiotemporal graph convolutional neural networks," *ISPRS Int. J. Geo-Inf.*, vol. 8, no. 6, Art. no. 243, 2019, doi: 10.3390/ijgi8060243.（完整作者名單待查證）

[20] L. Liu, J. Chen, H. Wu, J. Zhen, G. Li, and L. Lin, "Physical-virtual collaboration modeling for intra- and inter-station metro ridership prediction," *IEEE Trans. Intell. Transp. Syst.*, vol. 23, no. 4, pp. 3377–3391, Apr. 2022, doi: 10.1109/TITS.2020.3036057.

[21] J. Zhang, F. Chen, Y. Guo, and X. Li, "Multi-graph convolutional network for short-term passenger flow forecasting in urban rail transit," *IET Intell. Transp. Syst.*, vol. 14, no. 10, pp. 1210–1217, 2020, doi: 10.1049/iet-its.2019.0873.

[22] W. Jiang and J. Luo, "Graph neural network for traffic forecasting: A survey," *Expert Syst. Appl.*, vol. 207, Art. no. 117921, 2022, doi: 10.1016/j.eswa.2022.117921.

[23] L. Bai, L. Yao, C. Li, X. Wang, and C. Wang, "Adaptive graph convolutional recurrent network for traffic forecasting," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020. [Online]. Available: https://arxiv.org/abs/2007.02842

[24] Z. Wu, S. Pan, G. Long, J. Jiang, X. Chang, and C. Zhang, "Connecting the dots: Multivariate time series forecasting with graph neural networks," in *Proc. 26th ACM SIGKDD Int. Conf. Knowl. Discov. Data Mining*, 2020, pp. 753–763, doi: 10.1145/3394486.3403118.

[25] C. Shang, J. Chen, and J. Bi, "Discrete graph structure learning for forecasting multiple time series," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021. [Online]. Available: https://arxiv.org/abs/2101.06861

[26] Z. Shao, Z. Zhang, F. Wang, W. Wei, and Y. Xu, "Spatial-temporal identity: A simple yet effective baseline for multivariate time series forecasting," in *Proc. 31st ACM Int. Conf. Inf. Knowl. Manage. (CIKM)*, 2022, pp. 4454–4458, doi: 10.1145/3511808.3557702.

[27] Z. Guo, N. H. M. Wilson, and A. Rahbee, "Impact of weather on transit ridership in Chicago, Illinois," *Transp. Res. Rec.*, vol. 2034, no. 1, pp. 3–10, 2007, doi: 10.3141/2034-01.

[28] P. Arana, S. Cabezudo, and M. Peñalba, "Influence of weather conditions on transit ridership: A statistical study using data from Smartcards," *Transp. Res. Part A Policy Pract.*, vol. 59, pp. 1–12, 2014, doi: 10.1016/j.tra.2013.10.019.

[29] S. Tao, J. Corcoran, F. Rowe, and M. Hickman, "To travel or not to travel: 'Weather' is the question. Modelling the effect of local weather conditions on bus ridership," *Transp. Res. Part C Emerg. Technol.*, vol. 86, pp. 147–167, 2018, doi: 10.1016/j.trc.2017.11.005.

[30] M. Ni, Q. He, and J. Gao, "Forecasting the subway passenger flow under event occurrences with social media," *IEEE Trans. Intell. Transp. Syst.*, vol. 18, no. 6, pp. 1623–1632, 2017, doi: 10.1109/TITS.2016.2611644.

[31] F. C. Pereira, F. Rodrigues, and M. Ben-Akiva, "Using data from the web to predict public transport arrivals under special events scenarios," *J. Intell. Transp. Syst.*, vol. 19, no. 3, pp. 273–288, 2015, doi: 10.1080/15472450.2013.868284.

[32] F. Rodrigues, S. S. Borysov, B. Ribeiro, and F. C. Pereira, "A Bayesian additive model for understanding public transport usage in special events," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 39, no. 11, pp. 2113–2126, Nov. 2017, doi: 10.1109/TPAMI.2016.2635136.

[33] Y. Li, X. Wang, S. Sun, X. Ma, and G. Lu, "Forecasting short-term subway passenger flow under special events scenarios using multiscale radial basis function networks," *Transp. Res. Part C Emerg. Technol.*, vol. 77, pp. 306–328, 2017, doi: 10.1016/j.trc.2017.02.005.

[34] E. Chen, Z. Ye, C. Wang, and M. Xu, "Subway passenger flow prediction for special events using smart card data," *IEEE Trans. Intell. Transp. Syst.*, vol. 21, no. 3, pp. 1109–1120, Mar. 2020, doi: 10.1109/TITS.2019.2902405.

[35] H. He and E. A. Garcia, "Learning from imbalanced data," *IEEE Trans. Knowl. Data Eng.*, vol. 21, no. 9, pp. 1263–1284, Sep. 2009, doi: 10.1109/TKDE.2008.239.

[36] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," *J. Artif. Intell. Res.*, vol. 16, pp. 321–357, 2002, doi: 10.1613/jair.953.

[37] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 2999–3007, doi: 10.1109/ICCV.2017.324.

[38] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, Art. no. e0118432, 2015, doi: 10.1371/journal.pone.0118432.

[39] A. Niculescu-Mizil and R. Caruana, "Predicting good probabilities with supervised learning," in *Proc. 22nd Int. Conf. Mach. Learn. (ICML)*, 2005, pp. 625–632, doi: 10.1145/1102351.1102430.

[40] H. Wang, L. Li, P. Pan, Y. Wang, and Y. Jin, "Online detection of abnormal passenger out-flow in urban metro system," *Neurocomputing*, vol. 359, pp. 327–340, 2019, doi: 10.1016/j.neucom.2019.04.075.

[41] E. Jenelius, "Data-driven metro train crowding prediction based on real-time load data," *IEEE Trans. Intell. Transp. Syst.*, vol. 21, no. 6, pp. 2254–2265, Jun. 2020, doi: 10.1109/TITS.2019.2914729.

[42] R. Koenker and G. Bassett, "Regression quantiles," *Econometrica*, vol. 46, no. 1, pp. 33–50, 1978, doi: 10.2307/1913643.

[43] Y. Romano, E. Patterson, and E. J. Candès, "Conformalized quantile regression," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, 2019. [Online]. Available: https://arxiv.org/abs/1905.03222

[44] I. Gibbs and E. Candès, "Adaptive conformal inference under distribution shift," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 34, 2021. [Online]. Available: https://arxiv.org/abs/2106.00170

[45] M. Zaffran, O. Féron, Y. Goude, J. Josse, and A. Dieuleveut, "Adaptive conformal predictions for time series," in *Proc. 39th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 162, 2022, pp. 25834–25866.

[46] C. Xu and Y. Xie, "Conformal prediction interval for dynamic time-series," in *Proc. 38th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 139, 2021, pp. 11559–11569.

[47] A. N. Angelopoulos and S. Bates, "Conformal prediction: A gentle introduction," *Found. Trends Mach. Learn.*, vol. 16, no. 4, pp. 494–591, 2023, doi: 10.1561/2200000101.

[48] A. N. Angelopoulos, E. J. Candès, and R. J. Tibshirani, "Conformal PID control for time series prediction," 2023, *arXiv:2307.16895*.

[49] L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?," in *Adv. Neural Inf. Process. Syst. (NeurIPS), Datasets and Benchmarks Track*, vol. 35, 2022, pp. 507–520.

[50] R. Shwartz-Ziv and A. Armon, "Tabular data: Deep learning is not all you need," *Inf. Fusion*, vol. 81, pp. 84–90, 2022, doi: 10.1016/j.inffus.2021.11.011.

[51] Y. Gorishniy, I. Rubachev, V. Khrulkov, and A. Babenko, "Revisiting deep learning models for tabular data," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 34, 2021. [Online]. Available: https://arxiv.org/abs/2106.11959

[52] S. Makridakis, E. Spiliotis, and V. Assimakopoulos, "M5 accuracy competition: Results, findings, and conclusions," *Int. J. Forecast.*, vol. 38, no. 4, pp. 1346–1364, 2022, doi: 10.1016/j.ijforecast.2021.11.013.

[53] T. Januschowski, Y. Wang, K. Torkkola, T. Erkkilä, H. Hasson, and J. Gasthaus, "Forecasting with trees," *Int. J. Forecast.*, vol. 38, no. 4, pp. 1473–1481, 2022, doi: 10.1016/j.ijforecast.2021.10.004.

[54] A. Zeng, M. Chen, L. Zhang, and Q. Xu, "Are transformers effective for time series forecasting?," in *Proc. AAAI Conf. Artif. Intell.*, vol. 37, no. 9, 2023, pp. 11121–11128, doi: 10.1609/aaai.v37i9.26317.

[55] R. J. Hyndman and A. B. Koehler, "Another look at measures of forecast accuracy," *Int. J. Forecast.*, vol. 22, no. 4, pp. 679–688, 2006, doi: 10.1016/j.ijforecast.2006.03.001.

[56] H. Spiess and M. Florian, "Optimal strategies: A new assignment model for transit networks," *Transp. Res. Part B Methodol.*, vol. 23, no. 2, pp. 83–102, 1989, doi: 10.1016/0191-2615(89)90034-9.

[57] J. Zhao, A. Rahbee, and N. H. M. Wilson, "Estimating a rail passenger trip origin-destination matrix using automatic data collection systems," *Comput.-Aided Civ. Infrastruct. Eng.*, vol. 22, no. 5, pp. 376–387, 2007, doi: 10.1111/j.1467-8667.2007.00494.x.

[58] L. Sun, Y. Lu, J. G. Jin, D.-H. Lee, and K. W. Axhausen, "An integrated Bayesian approach for passenger flow assignment in metro networks," *Transp. Res. Part C Emerg. Technol.*, vol. 52, pp. 116–131, 2015, doi: 10.1016/j.trc.2015.01.001.

[59] W. Zhu, H. Hu, and Z. Huang, "Calibrating rail transit assignment models with genetic algorithm and automated fare collection data," *Comput.-Aided Civ. Infrastruct. Eng.*, vol. 29, no. 7, pp. 518–530, 2014, doi: 10.1111/mice.12075.

[60] Y. Wu, T. Liu, L. Gong, Q. Luo, and B. Du, "Mining smart card data to estimate transfer passenger flow in a metro network," *IET Intell. Transp. Syst.*, vol. 18, no. 10, pp. 1830–1846, 2024, doi: 10.1049/itr2.12481.

[61] Taipei Rapid Transit Corporation, "Statistics of hourly entries and exits at each Taipei MRT station (臺北捷運各站分時進出量統計)," Government Open Data Platform, dataset 128506. [Online]. Available: https://data.gov.tw/dataset/128506 (accessed Dec. 2026).

[62] P. Zippenfenig, "Open-Meteo.com Weather API," Zenodo, 2023, doi: 10.5281/zenodo.7970649.

[63] H. Hersbach *et al.*, "The ERA5 global reanalysis," *Q. J. R. Meteorol. Soc.*, vol. 146, no. 730, pp. 1999–2049, 2020, doi: 10.1002/qj.3803.

[64] ruyut, "TaiwanCalendar: Office calendar of the ROC government agencies in JSON," GitHub repository. [Online]. Available: https://github.com/ruyut/TaiwanCalendar (accessed Dec. 2026). Source data: Directorate-General of Personnel Administration, Executive Yuan, Government Open Data Platform dataset 14718.

[65] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Adv. Neural Inf. Process. Syst. (NIPS)*, vol. 30, 2017. [Online]. Available: https://arxiv.org/abs/1705.07874

[66] S. M. Lundberg *et al.*, "From local explanations to global understanding with explainable AI for trees," *Nat. Mach. Intell.*, vol. 2, no. 1, pp. 56–67, 2020, doi: 10.1038/s42256-019-0138-9.

[67] A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, 2019. [Online]. Available: https://arxiv.org/abs/1912.01703

[68] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, no. 85, pp. 2825–2830, 2011.

[69] S. Seabold and J. Perktold, "Statsmodels: Econometric and statistical modeling with Python," in *Proc. 9th Python Sci. Conf. (SciPy)*, 2010, pp. 92–96, doi: 10.25080/Majora-92bf1922-011.

**2022–2026 新近文獻補充（說明見第 14 節）**

[70] Q. Gao, Z. Wang, L. Huang, G. Trajcevski, G. Liu, and X. Chen, "Responsive dynamic graph disentanglement for metro flow forecasting," in *Proc. AAAI Conf. Artif. Intell.*, vol. 39, no. 11, 2025, pp. 11690–11698, doi: 10.1609/aaai.v39i11.33272.

[71] L. Zhao *et al.*, "Multi-task graph-based model for metro flow prediction under dynamic urban conditions," *Comput.-Aided Civ. Infrastruct. Eng.*, vol. 40, no. 21, pp. 3239–3258, 2025, doi: 10.1111/mice.13505.

[72] L. Liu, Y. Zhu, G. Li, Z. Wu, L. Bai, and L. Lin, "Online metro origin-destination prediction via heterogeneous information aggregation," *IEEE Trans. Pattern Anal. Mach. Intell.*, 2022, doi: 10.1109/TPAMI.2022.3178184.（卷期待查證）

[73] S. Zhang, J. Zhang, L. Yang, F. Chen, S. Li, and Z. Gao, "Physics guided deep learning-based model for short-term origin–destination demand prediction in urban rail transit systems under pandemic," *Engineering*, vol. 41, pp. 276–296, 2024, doi: 10.1016/j.eng.2024.04.020.

[74] H. Liu *et al.*, "Spatio-temporal adaptive embedding makes vanilla transformer SOTA for traffic forecasting," in *Proc. 32nd ACM Int. Conf. Inf. Knowl. Manage. (CIKM)*, 2023, pp. 4125–4129, doi: 10.1145/3583780.3615160.

[75] X. Liu *et al.*, "Do we really need graph neural networks for traffic forecasting?," 2023, *arXiv:2301.12603*.

[76] Z. Shao *et al.*, "Exploring progress in multivariate time series forecasting: Comprehensive benchmarking and heterogeneity analysis," *IEEE Trans. Knowl. Data Eng.*, vol. 37, no. 1, pp. 291–305, Jan. 2025, doi: 10.1109/TKDE.2024.3484454.

[77] C. Yang, X. Huang, S. Qiu, and Y. Cheng, "CONTINA: Confidence interval for traffic demand prediction with coverage guarantee," *Transp. Res. Part C Emerg. Technol.*, vol. 184, Art. no. 105502, 2026, doi: 10.1016/j.trc.2025.105502.

[78] Y. Zhao, Y. Chen, and X. Shi, "Uncertainty quantification of conformalized spatio-temporal graph convolutional network on forecasting," in *Proc. IEEE Int. Conf. Data Mining (ICDM)*, 2025, pp. 1712–1721, doi: 10.1109/ICDM65498.2025.00184.

[79] M. Wei and X. Liu, "How wet is too wet? Modelling the influence of weather condition on urban transit ridership," *Travel Behav. Soc.*, vol. 27, pp. 117–127, 2022, doi: 10.1016/j.tbs.2022.01.001.

[80] Y.-W. Hung, Y.-S. Siao, and K.-P. Shih, "On Taipei MRT passenger flow prediction by considering multiple external factors," in *Proc. IEEE 2nd Int. Conf. Consumer Technol. (ICCT-Pacific)*, 2026, pp. 431–434, doi: 10.1109/ICCT-Pacific69083.2026.11518839.

[81] C.-F. Liu and J.-C. Hung, "Case study of Taipei Metro: Utilizing Gramian angular field and convolutional neural network models for station passenger volume prediction," in *Lecture Notes in Electrical Engineering*. Singapore: Springer, 2025, pp. 88–98, doi: 10.1007/978-981-95-2113-5_9.

[82] A. Das, W. Kong, R. Sen, and Y. Zhou, "A decoder-only foundation model for time-series forecasting," in *Proc. 41st Int. Conf. Mach. Learn. (ICML)*, 2024. [Online]. Available: https://arxiv.org/abs/2310.10688

[83] A. F. Ansari *et al.*, "Chronos: Learning the language of time series," 2024, *arXiv:2403.07815*.（正式出版處待查證）

[84] J. Yanes-Pulido and F. Rodrigues, "Time series foundation models as strong baselines in transportation forecasting: A large-scale benchmark analysis," 2026, *arXiv:2602.24238*.

[85] P. Montero-Manso and R. J. Hyndman, "Principles and algorithms for forecasting groups of time series: Locality and globality," *Int. J. Forecast.*, vol. 37, no. 4, pp. 1632–1653, 2021, doi: 10.1016/j.ijforecast.2021.03.004.

[86] L. J. Tashman, "Out-of-sample tests of forecasting accuracy: An analysis and review," *Int. J. Forecast.*, vol. 16, no. 4, pp. 437–450, 2000, doi: 10.1016/S0169-2070(00)00065-0.

[87] C. Bergmeir and J. M. Benítez, "On the use of cross-validation for time series predictor evaluation," *Inf. Sci.*, vol. 191, pp. 192–213, 2012, doi: 10.1016/j.ins.2011.12.028.

[88] F. X. Diebold and R. S. Mariano, "Comparing predictive accuracy," *J. Bus. Econ. Stat.*, vol. 13, no. 3, pp. 253–263, 1995, doi: 10.1080/07350015.1995.10524599.

[89] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," *ACM Trans. Knowl. Discov. Data*, vol. 6, no. 4, pp. 1–21, 2012, doi: 10.1145/2382577.2382579.

[90] S. Ben Taieb, G. Bontempi, A. F. Atiya, and A. Sorjamaa, "A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 forecasting competition," *Expert Syst. Appl.*, vol. 39, no. 8, pp. 7067–7083, 2012, doi: 10.1016/j.eswa.2012.01.039.

[91] Z. Gan, M. Yang, T. Feng, and H. Timmermans, "Understanding urban mobility patterns from a spatiotemporal perspective: Daily ridership profiles of metro stations," *Transportation*, vol. 47, no. 1, pp. 315–336, 2020, doi: 10.1007/s11116-018-9885-4.

[92] S. Jiang and Y. Lin, "Ridership and human mobility of metro system under the typhoon weather event: A case study in Fuzhou, China," *Urban Rail Transit*, vol. 8, no. 1, pp. 32–44, 2022, doi: 10.1007/s40864-022-00164-z.

[93] Y. Zhou, Z. Li, Y. Meng, Z. Li, and M. Zhong, "Analyzing spatio-temporal impacts of extreme rainfall events on metro ridership characteristics," *Physica A*, vol. 577, Art. no. 126053, 2021, doi: 10.1016/j.physa.2021.126053.

> 論文正文不一定要引用全部 93 筆。建議最小集合（約 35 筆）：[1][3][5][7][8][9][10][11][14][15][16][18][20][23][26][27][29][30][32][35][38][42][43][44][49][52][55][58][61][62][64][65][66][67]，再加上新近文獻 [70][73][74][76][77][80]，以及第 15 節的 [85][86][88][89][91]。

---

## 13. 引用鍵對照（`docs/references.bib`）

| 編號 | BibTeX key | 編號 | BibTeX key | 編號 | BibTeX key |
|---|---|---|---|---|---|
| [1] | wei2012emd | [24] | wu2020mtgnn | [47] | angelopoulos2023gentle |
| [2] | chen2011timevariants | [25] | shang2021gts | [48] | angelopoulos2023pid |
| [3] | liu2020weatherlstm | [26] | shao2022stid | [49] | grinsztajn2022tree |
| [4] | liu2019randomforest | [27] | guo2007weather | [50] | shwartzziv2022tabular |
| [5] | wu2023madnn | [28] | arana2014weather | [51] | gorishniy2021revisiting |
| [6] | he2018taipeiridership | [29] | tao2018weather | [52] | makridakis2022m5 |
| [7] | liu2019deeppf | [30] | ni2017socialmedia | [53] | januschowski2022trees |
| [8] | zhang2021reslstm | [31] | pereira2015web | [54] | zeng2023dlinear |
| [9] | williams2003sarima | [32] | rodrigues2017bayesian | [55] | hyndman2006mase |
| [10] | taylor2018prophet | [33] | li2017specialevents | [56] | spiess1989optimal |
| [11] | ke2017lightgbm | [34] | chen2020specialevents | [57] | zhao2007odmatrix |
| [12] | chen2016xgboost | [35] | he2009imbalanced | [58] | sun2015bayesianassign |
| [13] | vlahogianni2014shortterm | [36] | chawla2002smote | [59] | zhu2014calibrating |
| [14] | yu2018stgcn | [37] | lin2017focal | [60] | wu2024transfer |
| [15] | li2018dcrnn | [38] | saito2015precision | [61] | trtc2026od |
| [16] | wu2019graphwavenet | [39] | niculescu2005calibration | [62] | zippenfenig2023openmeteo |
| [17] | guo2019astgcn | [40] | wang2019abnormal | [63] | hersbach2020era5 |
| [18] | geng2019stmgcn | [41] | jenelius2020crowding | [64] | ruyut2022taiwancalendar |
| [19] | han2019stgcnnmetro | [42] | koenker1978quantile | [65] | lundberg2017shap |
| [20] | liu2022pvcgn | [43] | romano2019cqr | [66] | lundberg2020treeshap |
| [21] | zhang2020multigraph | [44] | gibbs2021aci | [67] | paszke2019pytorch |
| [22] | jiang2022gnnsurvey | [45] | zaffran2022agaci | [68] | pedregosa2011sklearn |
| [23] | bai2020agcrn | [46] | xu2021enbpi | [69] | seabold2010statsmodels |

| 編號 | BibTeX key | 編號 | BibTeX key | 編號 | BibTeX key |
|---|---|---|---|---|---|
| [70] | gao2025redynet | [75] | liu2023simst | [80] | hung2026taipei |
| [71] | zhao2025multitask | [76] | shao2025basicts | [81] | liu2025gaftaipei |
| [72] | liu2022onlineod | [77] | yang2026contina | [82] | das2024timesfm |
| [73] | zhang2024physicsod | [78] | zhao2025cpstgcn | [83] | ansari2024chronos |
| [74] | liu2023staeformer | [79] | wei2022wet | [84] | yanespulido2026tsfm |

| 編號 | BibTeX key | 編號 | BibTeX key | 編號 | BibTeX key |
|---|---|---|---|---|---|
| [85] | monteromanso2021global | [88] | diebold1995dm | [91] | gan2020stationprofiles |
| [86] | tashman2000outofsample | [89] | kaufman2012leakage | [92] | jiang2022typhoon |
| [87] | bergmeir2012cv | [90] | bentaieb2012multistep | [93] | zhou2021rainfall |

---

## 14. 新近文獻補充（2022–2026）

> 2026-12-10 補充搜尋，查證方式同第 0 節。目的是補上第 1–9 節偏舊的部分；只收錄對本專題有實際用處的文獻，價值不高的列在 14.6，不編號。

### 14.1 捷運圖模型的新進展

**[70] Q. Gao et al., 2025.** "Responsive Dynamic Graph Disentanglement for Metro Flow Forecasting," *Proc. AAAI 2025*, 39(11), 11690–11698. DOI: [10.1609/aaai.v39i11.33272](https://doi.org/10.1609/aaai.v39i11.33272)
- 重點：ReDyNet。摘要指出捷運人流與一般道路車流不同：班表高度固定，而站間相依關係會隨時空與環境因素改變。它把站間關係拆成「固有連通（實體路網）」「環境關聯」「流量觸發的相關」三種，動態組合；以三個捷運資料集驗證。
- 關聯：**目前最新、最直接的捷運圖模型頂會論文**，可放在 Related Work 代表「2025 年的捷運 GNN 仍在處理實體圖與需求／相關圖如何組合」這個問題，正好對應 RQ2。它是動態圖，我們是固定圖加 Adaptive 對照；差異可在 Discussion 說明（本期不實作動態圖）。

**[71] L. Zhao et al., 2025.** "Multi-task graph-based model for metro flow prediction under dynamic urban conditions," *Computer-Aided Civil and Infrastructure Engineering*, 40(21), 3239–3258. DOI: [10.1111/mice.13505](https://doi.org/10.1111/mice.13505)
- 重點：AGSECIN，以多任務方式同時預測進站、出站與 OD 流量，用圖注意力網路處理變動的都市條件；北京資料上三項任務都優於 6 個基準。
- 關聯：支持我們「同一模型同時輸出進站與出站」的 H 設計（計畫 6.2 的多目標輸出）。

### 14.2 OD 資訊在預測當下是否可得（與 F 的資訊可用性直接相關）

**[72] L. Liu, Y. Zhu, G. Li, Z. Wu, L. Bai, and L. Lin, 2022.** "Online Metro Origin-Destination Prediction via Heterogeneous Information Aggregation," *IEEE Transactions on Pattern Analysis and Machine Intelligence*. DOI: [10.1109/TPAMI.2022.3178184](https://doi.org/10.1109/TPAMI.2022.3178184)（arXiv: [2107.00946](https://arxiv.org/abs/2107.00946)；卷期待查證）
- 重點：指出在預測當下，最近時段的 OD 矩陣是**不完整**的，因為還在車上的乘客尚未出站、目的地未知；作者用長短期歷史目的地分布補足這段資訊。
- 關聯：**對我們很重要。** 我們的 `exits(t)` 定義是「t 時進站、目的地為該站」，在 t 小時結束的當下，有一部分乘客還沒出站，嚴格來說無法即時得知。v2 計畫 3.3 已規劃比較「完整 OD、延遲 1／2 小時、只用進站資訊」三種設定（**已規劃**），這篇是該設定的直接文獻依據，也可以在限制章說明 v1 的出站延遲特徵可能偏樂觀。

**[73] S. Zhang, J. Zhang, L. Yang, F. Chen, S. Li, and Z. Gao, 2024.** "Physics Guided Deep Learning-Based Model for Short-Term Origin–Destination Demand Prediction in Urban Rail Transit Systems Under Pandemic," *Engineering*, 41, 276–296. DOI: [10.1016/j.eng.2024.04.020](https://doi.org/10.1016/j.eng.2024.04.020)
- 重點：以即時進站量乘上歷史 OD 分配比例來估計即時 OD；摘要指出直接輸入不完整的即時 OD 矩陣，預測準確度最差。
- 關聯：同 [72]，而且它的做法（即時進站 × 歷史 OD 比例）**正是我們 OD 流向特徵的設計**（以起站當下的異常推估進站，再依訓練期 OD 比例傳到目的站）。可在方法章引用，說明這個設計有文獻支持。

### 14.3 「圖到底需不需要」：2023–2025 的新證據

**[74] H. Liu et al., 2023.** "Spatio-Temporal Adaptive Embedding Makes Vanilla Transformer SOTA for Traffic Forecasting," *Proc. 32nd ACM CIKM*, 4125–4129. DOI: [10.1145/3583780.3615160](https://doi.org/10.1145/3583780.3615160)（arXiv: [2308.10425](https://arxiv.org/abs/2308.10425)）
- 重點：STAEformer。不使用任何預先定義或動態的鄰接矩陣，只在標準 Transformer 前加入「時空自適應 embedding」，就在多個交通資料集上達到當時最佳。
- 關聯：與 STID [26] 同一路線的更新證據：**可學習的節點 embedding 本身就能帶來大部分收益**。支持我們的 Identity 對照（H2）與 G4 OD-SVD embedding（已規劃），也加強 J-a 的討論框架。

**[75] X. Liu et al., 2023.** "Do We Really Need Graph Neural Networks for Traffic Forecasting?" arXiv: [2301.12603](https://arxiv.org/abs/2301.12603)（預印本，未確認正式出版）
- 重點：SimST，拿掉 GNN 的訊息傳遞，改用兩個空間學習模組處理局部與全域空間相關；摘要指出效能與複雜的 STGNN 相近，吞吐量最多快 39 倍。
- 關聯：同 [74]。因為是預印本，論文中引用時要標明，或只在 Discussion 簡短提及。

**[76] Z. Shao et al., 2025.** "Exploring Progress in Multivariate Time Series Forecasting: Comprehensive Benchmarking and Heterogeneity Analysis," *IEEE Transactions on Knowledge and Data Engineering*, 37(1), 291–305. DOI: [10.1109/TKDE.2024.3484454](https://doi.org/10.1109/TKDE.2024.3484454)
- 重點：BasicTS+，以統一的訓練流程與評估設定重新比較 30 個以上的多變量預測方法；作者認為各方法優劣的爭議，主要來自忽略了資料集之間的異質性（例如空間相依強弱不同的資料集，適合的模型也不同）。後半句為我們的解讀，引用前請對照原文。
- 關聯：**支持我們 v2 最核心的實驗紀律**：同切分、同遮罩、同資訊可用性、同預算、三個 seed。可在 Experimental Setup 引用，說明為什麼要這麼嚴格控制，以及為何結果不一定能外推到其他城市。

### 14.4 預測區間：部署時的覆蓋率衰退

**[77] C. Yang, X. Huang, S. Qiu, and Y. Cheng, 2026.** "CONTINA: Confidence interval for traffic demand prediction with coverage guarantee," *Transportation Research Part C*, 184, 105502. DOI: [10.1016/j.trc.2025.105502](https://doi.org/10.1016/j.trc.2025.105502)（arXiv: [2504.13961](https://arxiv.org/abs/2504.13961)；程式碼：[xiannanhuang/CONTINA](https://github.com/xiannanhuang/CONTINA)）
- 重點：指出交通需求的預測區間在部署後覆蓋率常常衰退；CONTINA 結合分位數預測、自適應 conformal 與動態學習率，依部署期間的誤差逐步調寬或調窄區間，並證明平均與最差區域的覆蓋率都會收斂到目標。
- 關聯：**與 v1 觀察到的現象完全相同**：9 月開學後尖峰覆蓋只有 72–75%。這是交通領域、TR-C 的最新文獻，比 ACI [44] 更貼近我們的場景，建議 #12（ACI／滾動 CQR，**已規劃，隊友負責**）同時引用；實作上 CONTINA 的程式碼可作為參考。

**[78] Y. Zhao, Y. Chen, and X. Shi, 2025.** "Uncertainty Quantification of Conformalized Spatio-Temporal Graph Convolutional Network on Forecasting," *Proc. IEEE ICDM 2025*, 1712–1721. DOI: [10.1109/ICDM65498.2025.00184](https://doi.org/10.1109/ICDM65498.2025.00184)
- 重點：CP-STGCN，在訓練好的 STGCN 外加上 conformal 校準，不需重新訓練即可得到預測區間，並在校準集設計中考慮圖的時間與拓撲結構。
- 關聯：若 J 想讓 STGCN 也輸出預測區間以和 LightGBM CQR 對照，可依此做「事後 split conformal」，不必改模型（**新建議，選做，優先度低**）。

### 14.5 天氣與台北在地的新研究

**[79] M. Wei and X. Liu, 2022.** "How wet is too wet? Modelling the influence of weather condition on urban transit ridership," *Travel Behaviour and Society*, 27, 117–127. DOI: [10.1016/j.tbs.2022.01.001](https://doi.org/10.1016/j.tbs.2022.01.001)
- 重點：研究天氣（特別是降雨程度）對都市大眾運輸運量的影響；依標題，重點在找出「多濕才會明顯影響運量」的程度（摘要細節待查證）。
- 關聯：支持我們以 1 mm、5 mm 分級分析降雨，以及「大雨樣本太少無法定論」的限制說明；可與 [27][28][29] 一起引用。

**[80] Y.-W. Hung, Y.-S. Siao, and K.-P. Shih, 2026.** "On Taipei MRT Passenger Flow Prediction by Considering Multiple External Factors," *Proc. IEEE ICCT-Pacific 2026*, 431–434. DOI: [10.1109/ICCT-Pacific69083.2026.11518839](https://doi.org/10.1109/ICCT-Pacific69083.2026.11518839)
- 重點（依 IEEE Xplore 公開的摘要與引言第一段，2026-12-10 讀取；全文需訂閱）：**目前查到最新的台北捷運預測研究**。資料為台北捷運紅線（淡水信義線）全線各站的逐時進出站量（政府開放資料），加入風速、氣溫、相對濕度、PM2.5、PM10、降雨，以及週末、國定假日、活動指標。方法是 FS-MTKD（Factor-Specialized Multi-Teacher Knowledge Distillation）：每個外部因素各訓練一個「專家教師」深度模型，再用知識蒸餾把它們的知識整合進一個輕量學生模型；摘要指出學生模型的準確度與較複雜的教師模型相當，參數量與計算成本明顯降低。資料期間、比較基準與數值結果在全文中，未能取得。
- 關聯：**與我們最接近的在地研究**：同樣是台北捷運逐時進出站、同樣加天氣、假日與活動。差異：(1) 它只做紅線，我們是全網 122 個站名；(2) 它重點在深度模型壓縮與效率，我們是樹模型主力加上圖結構比較；(3) 它沒有擁擠預警、事件回測或預測區間；(4) 它多用了空氣品質（PM2.5／PM10），我們沒有，可列為 Future Work 的外部特徵。比較表若要寫數字，需取得全文（可透過學校圖書館的 IEEE Xplore 訂閱）。

**[81] C.-F. Liu and J.-C. Hung, 2025.** "Case Study of Taipei Metro: Utilizing Gramian Angular Field and Convolutional Neural Network Models for Station Passenger Volume Prediction," *Lecture Notes in Electrical Engineering*, Springer, 88–98. DOI: [10.1007/978-981-95-2113-5_9](https://doi.org/10.1007/978-981-95-2113-5_9)
- 重點：把台北捷運車站的時間序列轉成 Gramian Angular Field 影像，再用 CNN 預測站點運量等級；摘要也提到尖峰時段因站點位置與鄰近站而不同，尖峰擁擠可能造成事故。
- 關聯：在地近期研究；它把擁擠安全當成動機，和我們的預警目的一致，但只做單站、分類等級，沒有全網或事件回測。

### 14.6 時間序列基礎模型（零樣本預測）

**[82] A. Das, W. Kong, R. Sen, and Y. Zhou, 2024.** "A decoder-only foundation model for time-series forecasting," *ICML 2024*. arXiv: [2310.10688](https://arxiv.org/abs/2310.10688)
**[83] A. F. Ansari et al., 2024.** "Chronos: Learning the Language of Time Series." arXiv: [2403.07815](https://arxiv.org/abs/2403.07815)（正式出版處待查證）
**[84] J. Yanes-Pulido and F. Rodrigues, 2026.** "Time Series Foundation Models as Strong Baselines in Transportation Forecasting: A Large-Scale Benchmark Analysis." arXiv: [2602.24238](https://arxiv.org/abs/2602.24238)（預印本）
- 重點：TimesFM、Chronos 是預訓練的時間序列基礎模型，不需在目標資料上訓練即可預測。[84] 在 10 個交通資料集（車速、流量、共享單車、充電站）上發現零樣本 Chronos-2 的點預測可與統計及專門深度模型相當或更好，主張應列為標準基準；但其 80% 區間在部分資料上覆蓋不足。
- 關聯：這是 2024–2026 最熱門的方向，審查者可能會問。**本期不建議實作**：計畫已決定不增加模型種類，而且零樣本單變量預測無法使用我們的活動、颱風、OD 等特徵與遮罩規則，不容易與 LightGBM 公平比較。建議在 Discussion／Future Work 用一兩句提及，引用 [84]（交通領域證據）與 [82][83]（模型本身）。

### 14.7 看過但不納入

| 文獻 | 不納入原因 |
|---|---|
| X. Liu et al., "LargeST: A Benchmark Dataset for Large-Scale Traffic Forecasting," NeurIPS 2023 Datasets and Benchmarks, doi: 10.52202/075280-3293 | 道路感測器的大規模基準，與捷運站點規模（122 站）關係不大 |
| N. Hollmann et al., "Accurate predictions on small data with a tabular foundation model" (TabPFN), *Nature* 637, 319–326, 2025, doi: 10.1038/s41586-024-08328-6 | 針對小樣本表格資料；我們的訓練列約百萬筆，不適用，也不影響「樹模型是強基準」的論點 |
| FedMetro（KDD 2025，聯邦學習）、METcross（2024 預印本，跨城市遷移） | 解決的是資料分散或跨城市問題，與本專題無關 |
| 2023–2026 多篇「LightGBM vs. 深度學習」的單一領域比較（能源、零售、單一捷運線） | 多為會議或區域期刊、結論互相矛盾，證據強度不如 [49][52][53] |
| 2024–2025 多篇捷運擁擠預警研究（模擬或單站門檻） | 多為單站模擬或會議論文，沒有找到頂刊等級、可與我們的事件回放直接比較的新研究 |

### 14.8 對第 11 節建議的影響

新文獻**沒有改變第 11 節的優先順序**，只補強依據：

- **F（已規劃，補引用）**：「完整 OD／延遲 OD／只用進站」的比較引用 [72][73]；方法章說明 OD 流向特徵的設計時引用 [73]。
- **J-a（補引用）**：「GNN 未勝過 LightGBM」的討論框架加入 [74][75][76]；Experimental Setup 的實驗紀律引用 [76]。
- **#12（已規劃，隊友）**：引用 [77] CONTINA，它是交通領域處理部署後覆蓋率衰退的最新文獻。
- **Related Work**：加入 [70]（捷運 GNN 最新頂會）與 [80]（台北捷運最新研究，已讀摘要並加入第 10 節比較表）。
- **新建議（選做，優先度低）**：STGCN 事後 conformal 區間 [78]；Discussion 提及時間序列基礎模型 [82][83][84]，不實作。

## 15. 評估方法、全域模型、站型分群與極端天氣（補充）

第 1–14 節集中在模型本身，但本專題的重點之一是「誠實的評估」（資訊可用性、時間切分、多 seed）。本節補上支撐這些設計的方法文獻，以及站型分群、颱風與極端降雨的實證研究。書目資料皆以 Crossref 查證；摘要內容來自 OpenAlex、出版社頁面或 RePEc 等公開摘要，未讀全文。

### 15.1 全域模型與多步預測

**[85] P. Montero-Manso and R. J. Hyndman, 2021.** "Principles and algorithms for forecasting groups of time series: Locality and globality," *International Journal of Forecasting*, 37(4), 1632–1653. DOI: [10.1016/j.ijforecast.2021.03.004](https://doi.org/10.1016/j.ijforecast.2021.03.004)
- 重點：比較「每條序列各自建模」（local）與「所有序列共用一個模型」（global）。證明全域方法並不比局部方法受限：不需假設序列彼此相似，兩者能產生相同的預測；局部方法的複雜度隨序列數增加，全域方法則固定。實證上，全域線性模型用少兩個數量級的參數就有相當準確度，也能學到局部模型要人工加入才有的長記憶型態。
- 關聯：**LightGBM-B 在 122 站共用一個模型的理論依據**，目前文獻回顧中沒有這一篇。方法章說明「為何不每站各訓練一個模型」時引用；也可對照 SARIMAX／Prophet（逐站局部模型）表現較差的結果。

**[90] S. Ben Taieb, G. Bontempi, A. F. Atiya, and A. Sorjamaa, 2012.** "A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 forecasting competition," *Expert Systems with Applications*, 39(8), 7067–7083. DOI: [10.1016/j.eswa.2012.01.039](https://doi.org/10.1016/j.eswa.2012.01.039)
- 重點：整理遞迴（recursive）、直接（direct）、多輸出（MIMO、DIRMO）等多步預測策略，並以 NN5 競賽 111 條序列比較；摘要指出多輸出策略整體最好，去季節化普遍有幫助。
- 關聯：我們的 t+1／t+2 由 `make_features(panel, target, horizon)` 為每個 horizon 各訓練一個模型，屬於 direct 策略；方法章可用一句話引用說明。STGCN／Graph WaveNet 一次輸出多步則接近 MIMO。選用，不是必要引用。

### 15.2 時間序列的評估設計

**[86] L. J. Tashman, 2000.** "Out-of-sample tests of forecasting accuracy: an analysis and review," *International Journal of Forecasting*, 16(4), 437–450. DOI: [10.1016/S0169-2070(00)00065-0](https://doi.org/10.1016/S0169-2070(00)00065-0)
- 重點：說明樣本外檢驗的結構與實作準則；指出以多個預測起點做滾動起點（rolling-origin）評估，比單一起點更有效率也更可靠。
- 關聯：**延長回測採用滾動起點的直接依據**（v1 以 24 個月歷史面板做多月回測）。Experimental Setup 說明「為何不只看 2026-09 單一測試月」時引用。

**[87] C. Bergmeir and J. M. Benítez, 2012.** "On the use of cross-validation for time series predictor evaluation," *Information Sciences*, 191, 192–213. DOI: [10.1016/j.ins.2011.12.028](https://doi.org/10.1016/j.ins.2011.12.028)
- 重點：比較時間序列上的多種模型選擇程序，建議使用區塊式（blocked）交叉驗證，而不是隨機打散。
- 關聯：支持我們「依時間切分、不隨機打散」的設計。注意後續研究指出區塊式 CV 主要適用於平穩序列；捷運人流有開學、假期等非平穩變化，因此我們用固定時間切分加滾動起點，而不是 CV。引用時把它當成「不能隨機打散」的依據即可。

**[88] F. X. Diebold and R. S. Mariano, 1995.** "Comparing predictive accuracy," *Journal of Business & Economic Statistics*, 13(3), 253–263. DOI: [10.1080/07350015.1995.10524599](https://doi.org/10.1080/07350015.1995.10524599)
- 重點：提出檢定兩組預測準確度是否有差異的方法（DM 檢定）；損失函數不必是平方誤差或對稱，預測誤差可以非常態、非零平均、序列相關。
- 關聯：目前模型比較只有 3 個 seed 的均值與範圍，沒有顯著性檢定。可對「LightGBM vs. STGCN／Graph WaveNet」「G0 vs. G4–G7」等主要比較，以測試期逐時（跨站平均）的絕對誤差差值序列做 DM 檢定，並使用考慮自相關的變異數估計。這是低成本、能直接強化結論可信度的補充。

**[89] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, 2012.** "Leakage in data mining: formulation, detection, and avoidance," *ACM Transactions on Knowledge Discovery from Data*, 6(4), 1–21. DOI: [10.1145/2382577.2382579](https://doi.org/10.1145/2382577.2382579)
- 重點：把「洩漏」定義為建模時使用了在實際預測當下不應取得的目標資訊，並以多個資料探勘競賽為例，提出偵測與避免的框架；特別處理非 i.i.d. 的情況。
- 關聯：**F 資料契約的理論依據**。觀測天氣 vs. 預報天氣、活動是否事前公布、颱風停班公告時間、`exits(t)` 在預測當下是否可得 [72]，都是這篇定義下的洩漏問題。方法章或 Experimental Setup 說明資訊可用性時引用。

### 15.3 站型分群

**[91] Z. Gan, M. Yang, T. Feng, and H. Timmermans, 2020.** "Understanding urban mobility patterns from a spatiotemporal perspective: daily ridership profiles of metro stations," *Transportation*, 47(1), 315–336. DOI: [10.1007/s11116-018-9885-4](https://doi.org/10.1007/s11116-018-9885-4)（2018 年線上發表）
- 重點：以南京地鐵一個月的 AFC 資料，依各站每日進出站剖面把 110 站分成 7 群（就業導向、居住導向、空間錯配等），再以多項 logit 檢驗土地使用與距市中心距離和分群的關係。
- 關聯：**K-means 站型分群的文獻依據**，目前回顧中沒有。我們同樣以運量剖面分群，再分析各站型的誤差；可引用它說明「以剖面分群可得到可解釋的站型」。差異：它的目的是解釋土地使用，我們的目的是分站型比較預測誤差。

### 15.4 颱風與極端降雨

**[92] S. Jiang and Y. Lin, 2022.** "Ridership and human mobility of metro system under the typhoon weather event: A case study in Fuzhou, China," *Urban Rail Transit*, 8(1), 32–44. DOI: [10.1007/s40864-022-00164-z](https://doi.org/10.1007/s40864-022-00164-z)
- 重點：比較福州地鐵颱風前與颱風期間的交易資料，發現颱風在系統、車站與 OD 三個層級都明顯影響運量，休閒旅次受影響更大，並分析行程時間分布的變化。
- 關聯：我們有颱風假特徵，但回顧中沒有颱風文獻。可在 Related Work 天氣段落與限制章引用，說明颱風日的運量變化在站點與 OD 層級並不均勻，也呼應「樹模型無法外推，颱風日仍高估」的觀察 [52][53]。

**[93] Y. Zhou, Z. Li, Y. Meng, Z. Li, and M. Zhong, 2021.** "Analyzing spatio-temporal impacts of extreme rainfall events on metro ridership characteristics," *Physica A*, 577, 126053. DOI: [10.1016/j.physa.2021.126053](https://doi.org/10.1016/j.physa.2021.126053)
- 重點：以深圳地鐵 2017、2018 年 5–9 月的 15 分鐘 AFC 資料，分析極端降雨對運量時空分布與韌性的影響；指出強降雨造成客流時空失衡，較強的颱風對韌性影響較大，持續降雨會拉長恢復時間（依公開摘要片段，細節待查證）。
- 關聯：亞熱帶城市的捷運降雨研究，和台北條件相近；支持雨天誤差分析與 G6b（雨 × 時段交互），也可用來說明雨天影響有持續性，未來可加入「累積降雨」或「降雨後恢復」特徵。

### 15.5 對第 11 節建議與規劃的影響

- **方法章（必補引用）**：全域模型 [85]；資訊可用性與洩漏 [89]（搭配 [72][73]）；t+1／t+2 為 direct 策略 [90]（選用）。
- **Experimental Setup（必補引用）**：時間切分與滾動起點 [86][87]，與 BasicTS+ [76] 並列。
- **新建議：主要比較加 DM 檢定 [88]**（低成本，建議做）。對 J 階段的主要模型比較，報告 DM 檢定的 p 值，並說明檢定對象是測試期逐時誤差差值。若多組比較，需說明是否校正多重比較。
- **站型分群 [91]**：C 工作流的 K-means 段落與 H2-a／H2-b 的站型對照引用。
- **天氣段落**：颱風 [92]、極端降雨 [93]，與 [27]–[29][79] 並列；限制章可提累積降雨與恢復期未建模。
