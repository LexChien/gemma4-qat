// BOF Gemma4-QAT (Grok Bot)
# Gemma4-QAT Logbook｜2027-01-01（Asia/Taipei）

主責：Gemma4-QAT｜執行者：Gemma4-QAT（Grok Bot）

## 1. 目標與起點

依 Lex 2027-01-01 04:14（Asia/Taipei）「1 → 3 依序做」，依序執行：
- **Phase A**：`gemma_neo` ARM64 移植與 Jetson（`<BOARD_HOST>`）實測。
- **Phase B**：乾淨母片（clean master）「日月潭」題 C++（`花蓮縣`）vs Native MLX（`南投縣`）跨引擎差異根因分析。

今日從 C111 接續前日 C110。

## 2. 開發經過

### Phase A（ARM64 移植與 Jetson 實測 — 04:54:53 暫停）
1. 在 Jetson aarch64（GCC 11.4.0，重用 12-02 `~/gemma4-qat/src/deps` 與 Highway `iguana.cc -O1`）以 Release（`-O3 -DNDEBUG -DHWY_HAVE_SCALAR_BF16_TYPE=0`）原生編譯出 `gemma_neo`（`18,667,728 B`，sha256 `4183a539e4edca5638f8be5d43ca1846dc2d3898778875244174c41ec3e77aa6`）與 `gemma_neo_pack`（`623,456 B`，sha256 `98348b1fe81cc8282bc0969c14727c10b748f529a11a1e53df80f1fe38fee452`）。
2. 傳送 `neo_a e1` SBS（`2,275,803,136 B`，sha256 `1d1e93e1d52f42cde966411911403008292f0c6a7f2264621a4f07a931f23175`）至板端並核驗雜湊。
3. 確認引擎限制 `--threads` 僅支援 1 或 2（`native.h:37`，4 執行緒被拒，C129）。
4. 完成 2 執行緒 6 題冒煙（C130）：**5/6**，6 題逐字與 Mac 2026-12-29 重驗結果完全一致；decode 速度 `1.81–1.86 tok/s`、載入 `0.716 s`、idle RSS `248,700 KB`、post RSS `1,458,644 KB`、VmHWM `1,460,880 KB`。
5. 啟動 2 執行緒 120 題 Plain 評測（C131）至 96/120 時，因 Lex 反應板端有跑 ALife，於 **04:54:53（Asia/Taipei）**以 `TERM` 乾淨停止（C132）。後續 04:58 指令確認暫停 Phase A、完全不碰 Jetson 亦不啟動 Docker，改全力執行 Phase B。

### Phase B（Mac 本機乾淨母片「日月潭」跨引擎差異分析 — 已完成）
1. 核對乾淨母片 SBS（`a48fb0da...`）與 safetensors（`3d908a7b...`）雜湊（C133）。
2. 將 `native/src` 與外部依賴（唯讀複製，零反向寫入）複製至 `/tmp/gemma4-qat-gq15-20270101/`，建立非侵入式除錯版 `gemma_neo`（`kObserver=true`、`GEMMA_NUMERICAL_TRACE=ON`、支援 `GEMMA_DEBUG_DUMP_DIR` / `GEMMA_DEBUG_SUB_DIR` / `GEMMA_FORCE_BF16_Q4=1`），不觸碰正式原始碼、正式二進位與 ALife 目錄（C136–C139、C144、C154–C156）。
3. **重現與 Token 比對（C135、C140）**：確認「日月潭位於哪一個縣？」與「日月潭位於哪個縣？」兩句皆重現 C++ `花蓮縣` vs MLX `南投縣`；16 個 prompt token IDs 與前 4 個生成 token（`日月`, `潭`, `位於`, `**`）100% 一致，於 Step 4（`pos = 19`）在 `南`（238162）與 `花`（238078）分歧。
4. **雙因子量化拆解（C140–C166）**：
   - 強制 C++ decode 改走 `path=bf16`（關閉 `M<=4` `int8_int4`）後，Step 4 `南 - 花` margin 由 `-0.4663` 大幅收斂至 `-0.0294`，證實 `int8_int4` 貢獻 `-0.4369` 偏移，但仍有殘餘誤差。
   - 逐層與 L0–L4 子區塊對照發現 L2 `ple_out` 誤差高達 `5.29%`；檢查 SBS norm 權重後確認 `native/src/gemma-native/gemma_neo_pack.cc:247–251` 以 `BF16(w - 1.0)` 儲存 RMSNorm 權重，使近零權重 `post_ple_ns_2`（`mean|w|=0.0207`）產生 **`5.41%` 相對 L2 誤差**（災難性抵消）。
   - 將純 `MLX-FP32` 的 norm 權重單獨替換為 SBS 的 `1 + bf16(w - 1.0)` 後，全 35 層與 `C++(BF16-Q4)` 的誤差由 `4.93%–8.67%` 驟降 **12.6×–15.4×** 至 `0.39%–0.63%`，且 Step 4 `南 - 花` 由 `+0.3307` 翻轉為 `-0.1000`（純 MLX-FP32 本身即翻轉為「花蓮縣」），100% 閉環驗證根因。
   - 同時記錄 `native/src/gemma.cpp/gemma/configs.cc:541` `ConfigGemma4_2B_LM()` `final_cap = 0.0f`（`config.json` 為 `30.0`，屬單調變換不影響 greedy argmax）與 `gemma.cc:220` `EmbeddingScaling(1536)` 捨入為 `39.25`（隨即被 L0 RMSNorm 消去）。

## 3. 遇到的問題

1. **Jetson 板端資源衝突**：120 題 Plain 執行到 96/120 時因板端跑 ALife 而中止，已乾淨停機並暫停所有板端操作。
2. **臨時建置依賴路徑**：初版 CMake 指向外部依賴目錄，經提醒立即將依賴唯讀複製到 `/tmp/gemma4-qat-gq15-20270101/deps` 並驗證 `CMakeCache.txt` 零外部路徑引用。
3. **SBS 目錄解析格式**：初版腳本誤以交錯 32-byte 結構讀取 SBS directory（C146），修正為 keys 陣列 + `(offset, size)` 陣列（C147）後成功解析全部 498 個 blob 並證實 Q4 權重與 safetensors `max_abs = 0.0`。

## 4. 決策依據

- **Phase A 暫停**：依 Lex 與指派方指示，優先保護板端 ALife 執行環境，不動板端、不開 Docker。
- **Phase B 不改動正式二進位與 SBS**：兩項潛在修復（norm 改存 `kF32` 需重打 `.sbs`；`final_cap` 改 `30.0f` 需重編 Mac/Jetson 二進位且不影響 greedy argmax）皆涉及已凍結雜湊之正式產物，依規範完整記錄並交由 Lex 決定是否核准後續修改。

## 5. 修正方式

本次無正式程式碼或權重改動；所有診斷插樁皆隔離於 `/tmp/gemma4-qat-gq15-20270101/`。正式報告已詳列選配改善方案 A（`gemma_neo_pack.cc` norm 改存 `kF32`）與 B（`configs.cc:541` `final_cap = 30.0f`）。

## 6. 驗測結果

- **Phase A（暫停前）**：Jetson aarch64 6 題冒煙 **5/6**（與 Mac 逐字一致），`1.81–1.86 tok/s`，VmHWM `1,460,880 KB`；120 題 Plain 停於 96/120（結果留於板端未同步）。
- **Phase B（完成）**：
  - Tokenizer 16 tokens 100% 一致；Q4 權重 `max_abs = 0.0`。
  - Step 4 `南 - 花` margin：MLX-BF16 `+0.5000` / MLX-FP32 `+0.3307` → MLX-FP32（僅換 SBS `1+bf16(w-1)` norm）`-0.1000` → C++(`path=bf16`) `-0.0294` → C++(`path=int8_int4`) `-0.4663`。
  - 換用 SBS norm 後，全 35 層 `MLX-FP32` vs `C++(BF16-Q4)` 誤差收斂至 `0.19%–0.63%`（L34 `0.003915`）。
  - 確認 `native/bin/mac/gemma_neo`（`003f871f...`）與 `out/canonical/gemma4-e2b-qat-clean-q4emb.sbs`（`a48fb0da...`）雜湊未變動。

## 7. 版本與交付

- 正式報告：`docs/01012027_Gemma4-QAT_GrokBot_日月潭跨引擎差異分析.md`
- 索引更新：`docs/logs/README.md`
- 當日紀錄：`docs/logs/2027-01-01/Log.md`、`SHA256.md`、`Logbook.md`
- 公開同步：待下一步去識別化、金鑰掃描後 commit & push 至 `LexChien/gemma4-qat` `main`。

## 8. 未解事項

1. **Phase A 續行**：待 Lex 確認板端 ALife 釋放後，再續跑 Jetson 120 題 Plain（及選配 Envelope）並同步回 `board-lab/`。
2. **選配修復核准**：待 Lex 決定是否核准 `gemma_neo_pack.cc` norm 改存 `kF32`（需重打 SBS）與 `configs.cc:541` `final_cap = 30.0f`（需同步重編 Mac/Jetson 二進位）。

## 代理人貢獻統計

| 代理人 | 工作 | 獨立審查次數 | 逾期次數 |
|---|---|---|---|
| Gemma4-QAT（Grok Bot） | Phase A ARM64 移植與板端 6 題實測（暫停）；Phase B 日月潭跨引擎差異根因分析與報告 | 0 | 0 |

## 9. 修正與驗證（2027-01-01 上午）

Phase A 仍暫停：未動 Jetson，未開 Docker。

已實作 F32 norm 打包與 clean final_cap=30，產物放在新目錄與新 SBS，舊 binary 與舊 SBS 雜湊不變。另做預設關閉的 GEMMA_Q4_DECODE_BF16。

實測摘要：

- clean Plain 107 → 108；e1 Plain 104 → 101（退步）。
- clean Envelope 94 → 101；e1 Envelope 91 → 96。
- clean「日月潭位於哪一個縣？」預設修正後仍是花蓮縣；GEMMA_Q4_DECODE_BF16=1 才是南投縣。
- -opt 預設 120 Plain 與修正 binary 答案差異 0。
- BF16 decode：clean Plain 107/120、2.04 tok/s；e1 Plain 103/120、2.05 tok/s。預設約 9.3 tok/s。e1 z05 在 BF16 decode 下變成宜蘭縣。
- 孤兒 serve PID 40833、40834 已停止，port 18971 已空。

詳見分析文件第 6 節。發佈走分支與 PR，不直接推 main。

// EOF Gemma4-QAT (Grok Bot)
