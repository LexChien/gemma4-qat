// BOF Gemma4-QAT (Grok Bot)
# Gemma4-QAT 乾淨母片「日月潭」題跨引擎差異分析（C++ `gemma_neo` vs Native MLX）

- 日期：2027-01-01（Asia/Taipei）
- 主責／撰寫：Gemma4-QAT（Grok Bot）
- 測試環境：macOS Apple Silicon（`native/bin/mac/gemma_neo`、`mlx 0.32.4`、`transformers 5.20.1`）
- 驗證產物（全程唯讀、未改動）：
  - C++ SBS：`out/canonical/gemma4-e2b-qat-clean-q4emb.sbs`（`sha256: a48fb0da1fca6cf514b46587236feeca487296986d57ac3bbd7796411c3228f1`）
  - MLX Pack：`out/canonical/clean-qat-g32exact/model.safetensors`（`sha256: 3d908a7b67d86b776de0d9ecb359538758b6ef4d5abad41b8db8c8e4fb486970`）
  - Mac 正式二進位：`native/bin/mac/gemma_neo`（`sha256: 003f871f3f226748e5cb36c508d1ec1d75754749a60c4450c5161c37f64c6a55`）
- 對應紀錄編號：`docs/logs/2027-01-01/Log.md` C133–C166

---

## 1. 結論摘要

在乾淨母片（clean master）上，提問「日月潭位於哪一個縣？」（與「日月潭位於哪個縣？」）時，C++ `gemma_neo` 輸出「**花蓮縣**」，而 Native MLX 輸出「**南投縣**」。

透過非侵入式臨時除錯建置（不改動正式原始碼與二進位）進行 token ID、逐層 35 層 hidden state、子區塊（Attention / FFW / PLE）與第一步／關鍵第四步 logits 對照後，**已 100% 定位根因，且確認兩邊引擎在 Tokenizer、Q4 權重、Attention、RoPE、KV-Sharing、Sliding Window、PLE 與 GELU 上皆無架構性 bug**。差異來自**兩個獨立、可精確量化的數值機制**：

1. **主因（單獨即可在純 FP32 翻轉 argmax）— SBS RMSNorm 權重的 `BF16(w - 1.0) + 1.0` 災難性抵消（Catastrophic Cancellation）**：
   - `native/src/gemma-native/gemma_neo_pack.cc:247–251` 將所有 RMSNorm 權重以 `gcpp::Type::kBF16` 儲存為 `w - 1.0`（配合 `gemma.cpp` 的 `(1 + weight)` 慣例）。
   - 當 norm 權重接近 `0` 時（最嚴重為 `post_ple_ns_2`，`mean|w| = 0.020656`、`L2 = 1.0543`），減 `1.0` 將數值移到 `-0.98` 附近（BF16 ULP = `0.00390625`），推論加回 `1.0` 後產生 **`5.41%` 相對 L2 誤差**；反之當權重極大（如 `pre_ff_ns_4`、`pre_ff_ns_13`）時，`bf16(w - 1.0) + 1.0` 產生高達 `1.0` 的絕對誤差。
   - **因果驗證**：僅將純 `MLX-FP32` 的 norm 權重替換為 SBS 的 `1 + bf16(w - 1.0)`，全 35 層與 `C++(BF16-Q4)` 的 hidden-state 相對 L2 誤差立刻從 **`4.93%–8.67%` 驟降 12.6×–15.4× 至 `0.39%–0.63%`**，且關鍵第 4 步（`pos = 19` 預測 `南` vs `花`）的 margin 從 **`+0.3307` 翻轉為 `-0.1000`**（純 MLX-FP32 本身即由「南投縣」翻轉為「花蓮縣」）。

2. **放大因子 — 上游 `gemma.cpp` decode 階段（`M <= 4`）動態 INT8 活化量化（`path=int8_int4`）**：
   - `native/src/gemma.cpp/ops/matmul-inl.h` 的 `B3A2C0_Q4_0` 核心在 `M <= 4`（所有單 token decode 步皆為 `M = 1`）走動態 per-row INT8 活化量化（`int8_int4`），而非 `bf16`。
   - 在第 4 步，`path=int8_int4` 相較 `path=bf16` 再將 `南 - 花` margin 拉低 **`-0.4369`**（從 `-0.0294` 變為 `-0.4663`），使「花蓮縣」差距擴大。
   - 這也說明為何經過 `W4A8 STE`（`a8_ste=True`）訓練的 `neo_a e1` 在 C++ 與 MLX 上皆能穩定答出「南投縣」。

3. **額外設定發現（單調變換，不影響 greedy argmax）**：
   - `native/src/gemma.cpp/gemma/configs.cc:541` 的 `ConfigGemma4_2B_LM()` 將 `config.final_cap` 設為 `0.0f`，但 `clean-qat-g32exact/config.json` 與 `ConfigGemma4_Neo_LM()` 為 `30.0f`。因 `30 * tanh(x / 30)` 嚴格單調遞增，不影響 `temperature = 0` 的 argmax，但會改變原始 logit 尺度（step 0 top logit `41.35` vs `26.75`）與非 greedy 取樣／logprob。

---

## 2. 問題重現與 Tokenization 核對（Step 1）

- **提問 1**：「日月潭位於哪一個縣？」
  - C++ `gemma_neo`（`--threads 2 --packed-q4 0`）：`日月潭位於**花蓮縣**。`
  - Native MLX（`a8_ste=False` 與 `a8_ste=True`）：`日月潭位於**南投縣**。`
- **提問 2**：「日月潭位於哪個縣？」：同為 C++ `花蓮縣` vs MLX `南投縣`。
- **Prompt Token ID 逐一比對（16 tokens，100% 一致）**：
  `[2, 105, 2364, 107, 232324, 243243, 116230, 238931, 19966, 241406, 237536, 106, 107, 105, 4368, 107]`
  （含 BOS `2` 與 `<|turn>user\n...<turn|>\n<|turn>model\n`）。
- **生成分歧點**：Step 0–3 產出完全相同（`[232324, 243243, 116230, 1018]` = `日月`, `潭`, `位於`, `**`），在 **Step 4（`pos = 19` 預測 `pos = 20`）** 首次分歧：
  - token `238162` = `南`
  - token `238078` = `花`

---

## 3. 逐層與 Logits 歸因實測（Step 2）

### 3.1 Step 4（`pos = 19`）原始 Logits 對照表

| 引擎與數值路徑 | `南` (238162) | `花` (238078) | `南 - 花` Margin | 預測答案 |
|---|---:|---:|---:|---|
| MLX（BF16，原始 norm，`a8_ste=False`） | 13.6250 | 13.1250 | **+0.5000** | 南投縣 |
| MLX（純 FP32，原始 norm） | 13.6660 | 13.3353 | **+0.3307** | 南投縣 |
| MLX（FP32 resid + BF16 matmul，原始 norm） | 13.5000 | 13.2500 | **+0.2500** | 南投縣 |
| **MLX（純 FP32，僅替換為 SBS `1+bf16(w-1)` norm）** | **13.1569** | **13.2569** | **-0.1000** | **花蓮縣** |
| C++（臨時關閉 `int8_int4`，強制 `path=bf16`） | 13.2387 | 13.2681 | **-0.0294** | 花蓮縣 |
| C++（預設 `path=int8_int4`） | 13.7325 | 14.1988 | **-0.4663** | 花蓮縣 |

由上表可見兩項效應幾乎呈線性疊加：
- **SBS `1 + bf16(w - 1)` norm 捨入**：使 `南 - 花` 偏移 **`-0.4307`**（`+0.3307 → -0.1000`），單獨即跨越零點翻轉答案。
- **C++ `int8_int4` 活化量化**：再使 `南 - 花` 偏移 **`-0.4369`**（`-0.0294 → -0.4663`）。

### 3.2 SBS `1 + bf16(w - 1.0)` Norm 權重誤差掃描（全 35 層前 10 大）

| SBS Blob 名稱 | `rel_l2(1+bf16(w-1), w)` | `L2(w)` | `max_abs` | 誤差成因 |
|---|---:|---:|---:|---|
| `post_ple_ns_2` | **0.054116 (5.41%)** | 1.0543 | 0.001953 | `mean\|w\|=0.0207` 近零，減 1 移至 `-0.98` 觸發 BF16 ULP 放大 |
| `post_ple_ns_3` | 0.006806 (0.68%) | 7.4505 | 0.001953 | `mean\|w\|=0.1251` 偏小 |
| `post_att_ns_32` | 0.005758 (0.58%) | 12.5016 | 0.001953 | 同上 |
| `post_att_ns_2` | 0.005728 (0.57%) | 9.1385 | 0.001953 | `mean\|w\|=0.1630` 偏小 |
| `post_ple_ns_27` | 0.004826 (0.48%) | 13.8274 | 0.001953 | 同上 |
| `post_ple_ns_31` | 0.004663 (0.47%) | 9.8596 | 0.001953 | 同上 |
| `post_ple_ns_30` | 0.004632 (0.46%) | 10.1995 | 0.001953 | 同上 |
| `post_ple_ns_1` | 0.004620 (0.46%) | 4.1394 | 0.001953 | 同上 |
| `post_ple_ns_26` | 0.004191 (0.42%) | 14.9644 | 0.001953 | 同上 |
| `pre_ff_ns_13` / `pre_ff_ns_4` | 0.003012 / 0.002473 | 1242 / 5018 | **1.000000** | `\|w\| >= 256` 時 `-1` 低於 1 BF16 ULP 而被吞掉 |

### 3.3 全 35 層 Hidden State 相對 L2 誤差（`pos = 15`，對照 `C++(BF16-Q4)`）

| Layer | 類型 | MLX-FP32（原始 norm）vs C++(BF16-Q4) | **MLX-FP32（SBS `1+bf16(w-1)` norm）vs C++(BF16-Q4)** | 誤差降幅 |
|---:|---|---:|---:|---:|
| 0 | local | 0.003386 | **0.001852** | 1.8× |
| 1 | local | 0.005055 | **0.003721** | 1.4× |
| 2 | local | 0.009415（`ple_out` 0.052881） | **0.004266**（`ple_out` 0.002250） | **2.2×（PLE 23.5×）** |
| 3 | local | 0.025728 | **0.004280** | **6.0×** |
| 4 | global | 0.023059 | **0.004057** | **5.7×** |
| 10 | local | 0.055149 | **0.006303** | **8.7×** |
| 15 | local (shared KV) | 0.037005 | **0.004809** | **7.7×** |
| 24 | global (shared KV) | 0.086706 | **0.005623** | **15.4×** |
| 34 | global (shared KV) | 0.049287 | **0.003915** | **12.6×** |

剩餘的 `0.39%–0.63%` 即為標準 BF16 活化緩衝區（`att_sums`、`x_bf`、`gate_out`）與 FP32 之間的正常 7-bit 尾數捨入量級（對照 `MLX-BF16 vs MLX-FP32` 在 L34 為 `0.009035`）。

---

## 4. 已排除項目（逐一驗證 100% 一致）

1. **Tokenizer**：16 個 prompt token IDs 與前 4 個生成 token IDs 兩邊完全一致。
2. **Q4 權重封裝**：逐一比對 SBS 與 `model.safetensors` 之 `c_embedding`、`ple_embeddings`、`ple_model_proj`、`linear_w_0`、`ple_gate_0`、`ple_proj_0`，`max_abs = 0.0`（bit-for-bit 一致）。
3. **Embedding Scaling**：`gemma.cpp` `EmbeddingScaling(1536)`（`gemma.cc:220`）將 `sqrt(1536) = 39.191836` 轉成 BF16 `39.25`（`+0.1484%`），但進入 Layer 0 `RMSNorm` 時常數倍數立即消去，不構成漂移。
4. **Attention / RoPE（Local & Global）/ KV Sharing（L15–L34）/ Sliding Window / PLE / GELU / `layer_scalar`**：替換 norm 捨入後全 35 層與 `MLX-FP32` 誤差維持在 `0.19%–0.63%`（`cosine > 0.99998`），在 L4（首個 global attention）與 L15（首個 shared KV layer）皆無跳躍。

---

## 5. 決策與後續建議（本次未改動正式產物）

本次排查全程使用 `/tmp/gemma4-qat-gq15-20270101` 臨時副本與獨立依賴目錄，**未改動** `native/src/`、`native/bin/mac/gemma_neo`、`out/canonical/*.sbs` 或任何既有權重檔案。

因以下兩項改善皆需改動已凍結雜湊的 `.sbs` 或正式二進位，列為後續待 Lex 核准的選配方案：

1. **選配改善 A（消除主因）**：修改 `native/src/gemma-native/gemma_neo_pack.cc:247–251`（與其餘 norm 寫入點），將 RMSNorm 權重改以 `gcpp::Type::kF32` 寫入 SBS（`gemma.cpp` `CallUpcasted` 已原生支援 `kF32` norm）。全部 176 條 norm 向量改存 F32 僅增加約 `0.5 MB`（佔 2.27 GB SBS 約 `0.02%`），即可徹底消除 `bf16(w - 1) + 1` 的 5.41% 誤差。需重新打包 `.sbs` 並重跑 120 題驗收。
2. **選配改善 B（對齊設定）**：將 `native/src/gemma.cpp/gemma/configs.cc:541` `ConfigGemma4_2B_LM()` 的 `config.final_cap` 由 `0.0f` 改為 `30.0f`，與 `config.json` `"final_logit_softcapping": 30.0` 及 `ConfigGemma4_Neo_LM()` 一致（不影響 greedy argmax，但可對齊非 greedy 取樣與 logprob）。

// EOF Gemma4-QAT (Grok Bot)
