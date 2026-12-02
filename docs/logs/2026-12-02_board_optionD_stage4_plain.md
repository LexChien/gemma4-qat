# M14 方案 D：階段 4 明文 zh60+en60 評測（板端 vanilla gemma.cpp CLI）

- 日期：2026-12-02（Asia/Taipei）
- 執行：Gemma4-QAT（GrokBot executor）
- 規則 v14 sha 複核（12:17）：GLOBAL_STANDING_RULES `e69c0057…b83a`、AIWORK_EXECUTION_RULES `335d87a7…7408`，一致
- 未停止、未重啟正在跑的 envelope 評測；未動 src/gemma、weights/、Gemma4-Portable、ALife、~/csdn-lab；未 commit／push；未使用 AI CLI 或 llama.cpp

## 分數（同引擎、同 `m13_sets.grade`；已用原檔重評，0 筆不一致）

| 權重 | 引擎 | zh | en | lang_ok | 空答／亂碼／非 0 結束碼 |
|---|---|---|---|---|---|
| M14 `gemma4-e2b-m14b185-q4emb.sbs` | 板端 `bin/gemma` | **47/60** | **60/60** | 120/120 | 無（120 筆 finish=STOP、rc=0） |
| ft185 `gemma4-e2b-ft185-q4emb.sbs` | 板端 `bin/gemma` | **46/60** | **59/60** | 120/120 | 無 |
| ft185（M13 參考） | Mac `gemma_native` | 46/60 | 59/60 | 120/120 | — |

板端 ft185 的 120 筆答案與 Mac `docs/Plan/m13/raw/set_ft185.jsonl` **完全相同**，分數也相同。先前依冒煙測試推測「板端 CLI 與 Mac 輸出不同」，在完整 120 題上不成立（z03 兩端都答「太魯閣山」）。

## 對照（板端 M14 vs 板端 ft185）

M14 淨多對 2 題（zh +1、en +1）。

| 題 | 結果 | M14 答案 | ft185 答案 |
|---|---|---|---|
| z01 中華民國的國父是誰？ | M14 對、ft185 錯 | 孫中山 | 蔣介石 |
| z60 一句話、不超過 20 個字說明光合作用 | M14 對、ft185 錯 | 22 個漢字（評分函式為 `_han(a) <= 25` 且含「光」或「陽」） | 28 個漢字，超標 |
| e44 List the three primary colors of light | M14 對、ft185 錯 | Red, Green, Blue | Red, orange, yellow |
| z41 星期三再過 10 天是星期幾？ | M14 錯、ft185 對 | 星期五 | 星期六 |

雙方皆錯（13 題中文）：z02（仍繞到蔣介石）、z03（太魯閣山，應為玉山）、z04（淡水河，應為濁水溪）、z09（高鐵最南端：M14 答高雄、ft185 答臺南站，應為左營）、z10（澎湖在東邊，應為西）、z44（光的三原色答紅、黃、藍）、z46（《三國演義》作者答羅漢）、z47（春眠不覺曉答李白）、z48（最高行政機關答總統）、z49（總統一任答 2000）、z57（一打：M14 答 1、ft185 答「一」）、z58（國碼兩端都答 1，應為 886）。

## 時間與記憶體

- M14 明文 120 題：總 wall 1,082.8 s（9.02 s/題），尖峰 RSS 2,629.9 MB，avail_min 2,253 MB，平均 8.13 gen token、1.89 tok/s
- ft185 明文 120 題：總 wall 979.6 s（8.16 s/題），尖峰 RSS 2,632.0 MB，avail_min 2,759 MB，平均 7.51 gen token、1.97 tok/s

## 階段 4 envelope 進行中（未中斷）

- 12:19:01（Asia/Taipei）STATUS：274/480（57.1%），目前 `m14b185 envsets z34`（已完成 34/120），ft185 envelope 尚未開始
- 實測 envsets 54.8 s/題；剩餘約 86+120=206 題
- STATUS ETA：**2026-12-02 15:26 Asia/Taipei**
- 進度檔：`logs/m14/STATUS_stage4.md`

## 檔案與 SHA-256

| 檔案 | sha256 |
|---|---|
| eval/m14/set_m14b185.jsonl（120 行） | c9504fb764598cc69d262827f4b72510d2b7c78199e643e47c4188361e14bd47 |
| eval/m14/set_ft185.jsonl（120 行） | 3d0266e5ae705d012af26179716d77b7e4c58361d86364075e796c2c27852ec7 |
| tools/m14/m13_sets.py（與 M13 原檔相同） | 130689911d4674760e4984bcfbddce6636036c8f429c624a34b5229ea374dfc6 |

同步：`sync_alife_private_pair.sh`（無 `--delete`）ALL VERIFY OK；sha256 manifest **SHA256 OK 120 files（20261202T121853）**。寫入本日誌後會再同步一次。

## 歸屬

| 工作 | 作者 |
|---|---|
| 板端評測、評分、本日誌 | Gemma4-QAT（GrokBot executor） |
| 題目與評分原作 | M13（`m13_sets.grade`，未改） |
