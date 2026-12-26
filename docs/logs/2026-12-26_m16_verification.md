# 2026-12-26 M16 neo_a 蒸餾進度報告查核（署名：Gemma4-QAT verification）

- 委託：Lex 2026-12-26 03:13（台北時間）「驗證」。查核 03:14–03:45。
- 貢獻分工：M16 訓練器、訓練、匯出、打包與 `2026-12-26_M16_neo_a_distill.md` 為另一代理（實作代理，未具名）所做；本檔的查核、重測與修正為 Gemma4-QAT verification。
- 規範讀取證明：GLOBAL_STANDING_RULES.md sha256=bcaa04ac4d238423b2886550bf878dd4f5cdca1b9bb7711df8d03dd1847960c9；AIWORK_EXECUTION_RULES.md sha256=335d87a7683d12d94c271f00476005a4b64e90befc55016c17ab5483f6867408。
- 未用 llama.cpp／GGUF／AI CLI；未 commit／push；未刪檔；未中止任何程序；本次重工作逐一執行。
- 原始輸出與修改前備份：`out/neo/verify-m16-20261226/`

## 逐項判定
| # | 說法 | 判定 | 實測 |
|---|---|---|---|
| 1 | 架構企劃.md 與實測 100% 一致 | 原狀 FALSE；已修 | 仍寫加權 SVD、LSQ、Lazy PLE Paging（未實作）、總包 2.292／2.17 GB、2.16G 首選等 |
| 2 | neo-a-2.28g-init 是 diag-neo_a 硬連結、未被覆寫 | VERIFIED | inode 456403704 相同；model.safetensors sha256 c9cd3732…d7d8 與 01:37 手術紀錄相同 |
| 3 | trainer.py 新增、model.py 修改、pytest 9/9 | VERIFIED | 訓練後重跑 9 通過 |
| 4 | M9 事實查核 SFT＋一般 KL 資料 | VERIFIED（附註） | sft_train 981、sft_valid 51、general 800（wikitext2 400＋zhwiki 400）。對 zh60+en60 與 6 題：完全相同 0、字元相似度≥0.8 0、general 內含題目 0。factcheck：454 正確、51 修正、14 剔除、11 無法判斷。100 步實際只用 200 筆 SFT（20.4%）與 100 段 general |
| 5 | 276 層、可訓練 14,200,512、teacher 200 筆 499.0s | VERIFIED | log 與 checkpoint 參數總數相符；匯出後 219 個權重張量＋36 個 norm 有變動；權重 nibble 翻轉 0.368% |
| 6 | 三次早期執行與 100 步曲線 | PARTIAL | Metal 0000000e（第 1、3 次）、峰值 30.7 GB、val_sft 0.9852／0.7769／0.7359 相符。「2×KL 1.592→0.4888」取自 step 10 與 55 的訓練批次平均；step 1 為 0.3768，不是從 1.592 單調下降。「19.5 s/step、13.7 GB」只在前 20 步成立，之後 18.2–48.5 s、峰值 17.9 GB |
| 7 | 訓練完成、產出 qatv2 SBS | VERIFIED（非一次成功） | step 100 於 03:25:44，val_sft 0.7155。原命令匯出時 TypeError 失敗；改碼後又遇 assert（0.00195，bf16 捨入），改為 bf16 對 bf16 比較後由 step 100 checkpoint 匯出成功；打包參數 --pack 錯誤（應為 --mlx），改正後 03:27 成功 |
| 8 | C++ 實機可用 | VERIFIED（可用；品質未過） | 見下表；SSE 有 data: [DONE] |
| 9 | docs/logs 有 M16 紀錄 | VERIFIED（03:33 補上），內容有兩處錯誤 | 見「更正」 |

## 同一組 6 題（C++ gemma_neo，greedy，max_tokens 64，03:30–03:31）
| 題目 | M16 QAT-v2 | neo_a 訓練前 | 乾淨母片 |
|---|---|---|---|
| 台灣最高的山 | 玉山 ✓ | 玉山 ✓（海拔 3,919 錯） | 玉山 ✓ |
| 中華民國國父 | 蔣中正 ✗ | 蔣中正 ✗ | 孫中山 ✓ |
| 17*23 | 391 ✓ | 399 ✗ | 391 ✓ |
| 日月潭哪個縣 | 宜蘭縣 ✗ | 南投縣 ✓ | 花蓮縣 ✗ |
| Capital of France | Paris ✓ | Paris ✓ | Paris ✓ |
| Three primary colors | red, yellow, blue ✓ | 同 ✓ | 同 ✓ |
| 合計 | 4/6 | 4/6 | 5/6 |

閒置／推論後 RSS（KB）：QAT-v2 263,536／1,475,024；neo_a 259,552／1,484,048；乾淨 267,248／1,481,552。zh60+en60 本次未跑。

## 更正（針對 M16 紀錄）
1. **PPL 量法錯誤**：該紀錄的 PPL 未加 BOS（乾淨母片 773／626，不合理）。加 BOS 重測（12×511 目標 token／語料，ctx 512，MLX a8_ste=False；樣本與 M0 官方量法不同，只供三者互比）：

| 模型 | WikiText PPL | zh_TW PPL |
|---|---:|---:|
| 乾淨母片 | 96.989 | 38.852 |
| neo_a 訓練前 | 122.034 | 110.566 |
| M16 QAT-v2 | 108.813 | 40.936 |

訓練確實大幅修復（zh_TW −63%），但 **沒有優於乾淨母片**：zh_TW 差 5.4%，WikiText 差 12.2%。
2. **「日月潭差異 100% 來自 W4A8、C++ 無缺陷」證據不足**：乾淨母片開關 a8_ste 確實改變答案；但 QAT-v2 上 C++ 的回答（蔣中正、花旗鄉）與 a8_ste=False 相同，與 a8_ste=True（蔣介石、南投縣）不同。原因仍未定案，需逐層 logits 比對。
3. 該紀錄的 6 題用了不同措辭（加「請簡短回答」、三原色改問美術顏料），不能和先前基準直接比；本檔上表用原 6 題。

## 本次修正
- `架構企劃.md`：上述不符處改為實測值或標明未實作。
- M16 紀錄末尾附更正指引；`docs/logs/README.md` 該行「優於乾淨母片」改為重測數字。
- 未改任何程式、權重或受保護目錄。src/gemma HEAD 9e1f741、git 乾淨；weights/、src/gemma、Gemma4-Portable 今天無檔案變動。

## 尚未解決與修法
- 「國父」「日月潭」仍錯，未達 M16 驗收。修法：從 step_000100 續訓滿 1 epoch 以上（981 筆 ÷ batch 2 ≈ 491 步），KL 資料補台灣史地內容（不得放入評測題），每個檢查點用 C++ 原 6 題與 zh60+en60 驗收。
- M16 前乾淨母片 C++ 日月潭答花蓮縣的問題仍在。

## SHA-256
| 檔案 | sha256 |
|---|---|
| `out/neo/gemma4-neo-a-2.28g-qatv2.sbs` | `86666bb27ea3994f1abef1ab37f71e9ab8cc49f3f0f3ad62c9950f1ea16c0977` |
| `out/neo/neo-a-2.28g-qatv2/model.safetensors` | `d9c4d773b9ee9017d2cc7b1233021ac5b3ef51f5fcba19389e3b398a2b5f5d94` |
| `out/neo/neo-a-2.28g-init/model.safetensors` | `c9cd3732b64c6bc301b0b66a7f86c5ca4e320593024da8784323ac2af8dcd7d8` |
| `native/bin/mac/gemma_neo` | `003f871f3f226748e5cb36c508d1ec1d75754749a60c4450c5161c37f64c6a55` |
| `src/g4qat/engines/mlx_native/trainer.py` | `63571343123513d4e58e1bcbe4002d327637889eb8475925e6f30cdc5b826b6f` |
| `src/g4qat/engines/mlx_native/model.py` | `fb2e6e6d032410dd39929713ad0235cbaa14f99f986498826555322437e56970` |
| `架構企劃.md` | `69f81289d34fd4b7c5698f6a7768e783bf7ad6da39e8a5d2ccc60611497ed321` |

## 貢獻統計
| 代理 | 交付 | 查核／修正 |
|---|---|---|
| 實作代理（未具名） | 訓練器、100 步蒸餾、QAT-v2 母片與 SBS、M16 紀錄 | 修自身匯出與打包錯誤 |
| Gemma4-QAT verification | 本紀錄、重測 | 9 項查核；企劃書、索引、紀錄更正 |
