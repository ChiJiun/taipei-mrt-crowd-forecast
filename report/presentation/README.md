# 期末簡報與錄影（v2）

簡報 PDF 與論文已更新發報時點。原錄影、旁白與字幕保留錄製時版本。影片的 87% 與 1.8 小時依小時索引計算，包含事件開始當下的告警。按觀測完成時間重算，G5 在相對與雙門檻事件開始前一小時的預警率分別為 71.59% 和 71.45%，詳見論文表 10。

| 檔案 | 內容 |
|---|---|
| `slides.html` | 簡報原稿（11 頁，1920×1080），圖直接引用 `report/figures/` |
| `Group10_slides.pdf` | 繳交用簡報 PDF，由 `render.py` 產生 |
| `narration.tsv` | 逐段旁白稿（`sNN_k` 對應第 NN 頁的第 k 段） |
| `timing.csv` | 影片中每頁的起訖秒數，由 `build_video.py` 產生 |
| `Group10_subtitles.srt` | 繁中字幕；影片已燒入同一份字幕，也可上傳 YouTube 作為 CC 字幕 |
| `Group10_video.txt` | 繳交用 YouTube 連結 |

影片檔（`Group10_video.mp4`）、逐段音檔（`audio/`）與逐頁圖片（`png/`）不進 repo；影片依規定上傳 YouTube（Unlisted），連結寫在 `Group10_video.txt`。

## 重新產生

```bash
pip install playwright numpy imageio-ffmpeg
python render.py        # -> Group10_slides.pdf、png/slideNN.png（使用 Edge 的 Chromium）
python build_video.py   # audio/sNN_k.wav + png/ -> Group10_video.mp4（含字幕）、Group10_subtitles.srt、timing.csv
```

旁白音檔以 GPT-SoVITS v2Pro 合成。每段用 4 個種子各合成一次，用 Paraformer 轉寫後以拼音相似度挑最接近旁白稿的一次。若要重製影片，請先依新版簡報修訂旁白稿，再重新合成 `audio/`，再執行 `build_video.py`。

簡報數字全部取自 v2 稿件的表 2–12 與圖 1、3、4；修改數字時請對照稿件。
