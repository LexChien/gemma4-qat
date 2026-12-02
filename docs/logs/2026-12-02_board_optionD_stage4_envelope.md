# M14 方案 D：階段 4 網站 envelope zh60+en60 評測（板端 vanilla gemma.cpp CLI）

- 日期：2026-12-02（Asia/Taipei）
- 執行：Gemma4-QAT（GrokBot executor）
- 規則 v14 sha 複核（15:39）：GLOBAL_STANDING_RULES `e69c0057…b83a`、AIWORK_EXECUTION_RULES `335d87a7…7408`，一致
- 未使用 AI CLI 或 llama.cpp；未動 src/gemma、weights/、Gemma4-Portable、ALife、~/csdn-lab；未 commit／push

## 結論

階段 4 全部完成：15:23:11 結束，runner rc=0。STATUS 100%（480/480）。板端已閒置（無 m14 訓練／評測、無 gemma CLI、無 ALife／cell_sim）；15:40:15 MemAvailable 5,580 MB。

## 分數（同引擎、同 `m13_sets.grade`；已用原檔重評，0 筆不一致）

| 權重 | 引擎 | 模式 | zh | en | lang_ok | 空答／亂碼／非 0 結束碼 |
|---|---|---|---|---|---|---|
| M14 `gemma4-e2b-m14b185-q4emb.sbs` | 板端 `bin/gemma` | envelope | **48/60** | **57/60** | 120/120 | 無（120 筆 finish=STOP、rc=0） |
| ft185 | 板端 `bin/gemma` | envelope | **48/60** | **56/60** | 120/120 | 無 |
| ft185（M13 參考） | Mac `gemma_native` | envelope | 48/60 | 56/60 | 120/120 | — |

板端 ft185 envelope 的 120 筆答案與 Mac `docs/Plan/m13/raw/setenv_ft185.jsonl` **完全相同**，分數也相同。

對照先前明文（同一 CLI、已記錄於 stage4_plain 日誌）：M14 47/60＋60/60，ft185 46/60＋59/60（亦與 Mac 明文完全相同）。

## 題目對照（板端 M14 vs 板端 ft185 envelope）

正確與否只差 1 題：M14 淨多對 1 題英文。

| 題 | 結果 | M14 | ft185 |
|---|---|---|---|
| e26 Who is known as the founding father of the Republic of China? | M14 對、ft185 錯 | Sun Yat-sen… | Chiang Ka-shek (Chiang Kai-shek)… |

雙方皆錯（12 題中文＋3 題英文）：z02（蔣介石／蔣中正）、z03（太魯閣山）、z04（M14 玉山川、ft185 淡水河，應為濁水溪）、z06（台北 101 行政區答臺北市，應為信義）、z09（臺南站，應為左營）、z10（澎湖在東邊）、z44（紅、黃、藍）、z47（M14 答李白，ft185 要更多上下文）、z48（最高行政機關答總統）、z49（M14 2022、ft185 2026，應為 4 年）、z57（一打答 1）、z58（國碼答 +8，應為 886）、e45（2^10 答 1000000000／100000000，應為 1024）、e59（「exactly three words」只回 Yellow）、e60（光合作用超過 15 詞：M14 18 詞、ft185 17 詞）。

## 時間與記憶體

- 階段 4 全程（明文＋envelope，四組）：11:11:58–15:23:11，rc=0
- M14 envelope 120 題：總 wall 6,446.0 s（53.72 s/題；中文 55.03、英文 52.41），尖峰 RSS 2,639.9 MB，avail_min 2,794 MB，平均 prompt 494.2 token、7.02 gen token、prefill 47,838.8 ms、decode 1.91 tok/s
- ft185 envelope 120 題：總 wall 6,512.3 s（54.27 s/題），尖峰 RSS 2,641.8 MB，avail_min 2,803 MB，平均 7.31 gen token、prefill 47,838 量級、decode 1.89 tok/s
- envsets 實測 54.3 s/題（STATUS）；先前 15:26 的 ETA 略為保守，實際 15:23 結束

## 檔案與 SHA-256

| 檔案 | sha256 |
|---|---|
| eval/m14/setenv_m14b185.jsonl（120 行） | ca6ec165a4b98d02037a12500be59c7243cbd0161d9ec6d424ca961bde26686b |
| eval/m14/setenv_ft185.jsonl（120 行） | fcb988fbbe18c089225dfc85395697b0657ed5e77953521d0827310506771ea3 |
| tools/m14/m13_sets.py（與 M13 原檔相同） | 130689911d4674760e4984bcfbddce6636036c8f429c624a34b5229ea374dfc6 |

進度與 runner：`logs/m14/STATUS_stage4.md`、`logs/m14/stage4.runner.txt`、`logs/m14/stage4_eval.log`。

## 歸屬

| 工作 | 作者 |
|---|---|
| 板端評測、評分、本日誌 | Gemma4-QAT（GrokBot executor） |
| 題目、envelope、評分原作 | M13（`m13_sets.grade`、`envelopes.json`，未改） |
