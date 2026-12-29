// BOF Gemma4-QAT (Grok Bot)
# 2026-12-29｜M16.1 與 M18-A 獨立重驗

- 日期：2026-12-29（Asia/Taipei）
- 執行者：Gemma4-QAT（Grok Bot）
- 目的：獨立重測另一代理寫入、先前未由本執行者重跑即公開的 M16.1 與 M18-A 說法。以下只列實測值。
- 新結果目錄：out/neo/reverify-20261229/。未覆寫 out/neo/m18_eval/ 的舊檔。
- 限制：未使用 llama.cpp、GGUF、mlx_lm 或 AI CLI；未改 src/gemma、weights/、Gemma4-Portable；.sbs 只讀取雜湊與作為推論權重。

## 對照

| 項目 | 原紀錄說法 | 本次實測 | 判定 |
|---|---|---|---|
| e1 SBS | sha256 1d1e93e1d52f42cde966411911403008292f0c6a7f2264621a4f07a931f23175，2,275,803,136 B | 相同 sha256，2,275,803,136 B（C037） | 相符 |
| e1 model.safetensors | sha256 fe0bc69a5793b8b5bccaf02caf0ee33680df73dd3eb64ecc7552a0148cf67259，2,519,938,878 B | 相同 sha256，2,519,938,878 B（C037） | 相符 |
| val_sft step 100 | 0.7155 | 0.7155182773486827 | 四捨五入相符 |
| val_sft step 150 | 0.6925 | 0.6925499251087478 | 四捨五入相符 |
| val_sft step 200 | 0.6775 | 0.6774731577582328 | 四捨五入相符 |
| val_sft step 250 | 0.6634 | 0.6633668588775822 | 四捨五入相符 |
| val_sft step 300 | 0.6658 | 0.6658064402214707 | 四捨五入相符 |
| val_sft step 350 | 0.6619 | 0.6619223162476796 | 四捨五入相符 |
| val_sft step 400 | 0.6633 | 0.6632822002579738 | 四捨五入相符 |
| val_sft step 450 | 0.6627 | 0.6627217864475426 | 四捨五入相符 |
| val_sft step 490 | 0.6628 | 0.6627823689620279 | 四捨五入相符 |
| val_sft step 0 | 0.9852 | m16-ckpt 沒有 step 0 的 json；step 20/40/60/80 的 val 為 null | 未由 checkpoint json 證實 |
| 訓練 stdout | 紀錄寫總耗時 2h43m21s、exit 0 | 在專案內搜尋，未找到 M16.1 訓練 stdout 紀錄檔（C037） | 找不到原始 stdout |
| C++ 6 題 e1 | 5/6，僅國父答蔣介石 | 5/6。答案依序：玉山；蔣介石；391；南投縣；Paris；red, yellow, and blue（C039） | 分數與答案相符 |
| 閒置 RSS | 267,792 KB | 261,648 KB（C039） | 不相符 |
| 推論後 RSS | 1,469,824 KB | 1,462,640 KB（C039） | 不相符 |
| 解碼速度 | 8.8–9.7 tok/s | 各題 decode_tps：5.944、9.614、9.602、9.421、9.117、9.079。範圍 5.944–9.614（C039） | 不相符：第一題低於 8.8 |
| 加 BOS PPL e1 | WikiText 100.580，zh_TW 41.029 | WikiText 100.58，zh_TW 41.029；各 6132 目標位置，bos=2，a8_ste=False（C041） | 相符 |
| 加 BOS PPL 乾淨母片 | WikiText 96.989，zh_TW 38.852 | WikiText 96.989，zh_TW 38.852（C041） | 相符 |
| M18-A Plain e1 | 104/120 | 104/120（C042） | 相符 |
| M18-A Plain 乾淨母片 | 107/120 | 107/120（C043） | 相符 |
| Plain 逐題答案 | 原 jsonl | e1 答案差異 0/120，對錯差異 0/120；乾淨母片答案差異 0/120，對錯差異 0/120（C044） | 相符 |
| Plain 重跑 jsonl 檔案 sha256 | 原檔與重跑檔雜湊不同 | 差異欄位只有 decode_tps、first_text_ms、wall_s。e1：decode_tps 119、first_text_ms 120、wall_s 120。乾淨母片：decode_tps 119、first_text_ms 119、wall_s 120。答案與 correct 無差異 | 檔案雜湊不同，不是答案差異 |
| M18-A Envelope e1 | 91/120 | 91/120（C045、C046） | 分數相符 |
| M18-A Envelope 乾淨母片 | 94/120 | 94/120（C047） | 相符 |
| Envelope 逐題 | 原 jsonl | 乾淨母片答案差異 0/120、對錯差異 0。e1 對錯差異 0，答案差異 1：z45 兩邊都判錯，但輸出的 1 與 0 字串長度不同 | 分數相符；e1 有 1 題答案文字不同 |
| 乾淨母片日月潭 C++ 對 MLX | 先前查核寫 C++ 答花蓮縣，並稱 a8_ste 開關會改變答案 | C++ 兩種問法都答「日月潭位於**花蓮縣**。」MLX a8_ste=False 與 True 兩種問法都答「日月潭位於**南投縣**。」（C048） | C++ 與 MLX 答案不同。本次 a8_ste 開關沒有改變 MLX 答案，不能據此認定差異來自 W4A8 |

## 重跑檔雜湊

Plain 原檔：
- out/neo/m18_eval/plain_neo_a_m16_1_e1.jsonl：4acf4102097679231113522eba48fc4a60743d05200b7865245593d3f950c335
- out/neo/m18_eval/plain_clean_master.jsonl：1957562ec57881c83ad506e6825cd4099e44b3ba354e28dd0941186a27a7e46a

Plain 重跑：
- out/neo/reverify-20261229/plain_neo_a_m16_1_e1.jsonl：04231fb9729d952196495bdccd6c1cd997c2a5e22d600c11d6ee78324eeb0a75
- out/neo/reverify-20261229/plain_clean_master.jsonl：1356d0a4a9a6aeb9ce32ab688a2e03059ccbebb4dbe2b4eb3ee7886cc8ff69b8

## 未做

- 沒有重跑 MLX 6 題，因此 M16.1 所稱「Native MLX 與 C++ 逐字一致 5/6」未在本次重測。
- step 0 的 val_sft 0.9852 沒有對應 checkpoint json。

// EOF Gemma4-QAT (Grok Bot)
