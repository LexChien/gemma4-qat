# 2026-12-26｜M16：`Gemma4-Neo` `neo_a`（2.28 GB）原生 MLX `QAT-v2` 蒸餾恢復、雙引擎驗收與 `W4A8` 差異根因診斷

- **日期**：2026-12-26（Asia/Taipei）
- **專案目錄**：`~/Documents/AI/gemma4-qat`
- **主線目標**：鎖定 M15 驗收確認通順之 `neo_a`（`PLE 256→192`、全寬 MLP、真 `q_only`、SBS `2,275,803,136 B` = `2.276 GB` / `2.120 GiB`），以乾淨官方 QAT 母片為 Teacher 執行原生 MLX `QAT-v2` 蒸餾恢復訓練、匯出打包 `.sbs`、實機驗證 MLX / C++ API，並查明乾淨母片在 C++ 與 MLX 對「日月潭」題產生差異的根本原因。
- **禁令與保護檢查**：全程零 `llama.cpp`/GGUF、零 `mlx_lm`、未改動 `src/gemma/`、`weights/`、`Gemma4-Portable` 或網站既有 `.sbs`、未刪除檔案、未執行 `git commit` / `git push`。

---

## 1. 企劃同步與基線鎖定

1. **同步 [架構企劃.md](../../架構企劃.md) 至 v3.1**：
   - 依 `docs/logs/2026-12-26_neo_verification.md` 實測結果，將主線正式定案為 **`Gemma4-Neo-2.28G`（`neo_a`）**（`.sbs` 實測 `2,275,803,136 B` + `gemma_neo` 執行檔 `8.22 MB` = `2.284 GB` / `2.127 GiB`），`neo_b`（`2,156,396,544 B`）降為實驗對照組。
   - 如實更新 PLE 手術為「座標軸結構遴選（保留 `76.48%` 能量，維持 `gelu * pli` 對齊）」、更新閒置 RSS（`256–267 MB`）與實際檔案樹。
2. **鎖定 `neo_a` 訓練起點**：
   - 以硬連結將 `out/neo/verify-20261226/diag-neo_a/` 映射至 `out/neo/neo-a-2.28g-init/`（0 額外磁碟空間，不改動驗證目錄）。

---

## 2. 原生 MLX `QAT-v2` 蒸餾訓練器實作與訓練紀錄

### 2.1 程式碼交付
- [src/g4qat/engines/mlx_native/model.py](../../src/g4qat/engines/mlx_native/model.py)：新增 `forward_hidden()` 與 `head_logits()` 供分段 `lm_head` 訓練與 PPL 評測使用。
- [src/g4qat/engines/mlx_native/trainer.py](../../src/g4qat/engines/mlx_native/trainer.py)：全新零 `mlx_lm` 原生 MLX `QAT-v2` 訓練與無損匯出器：
  - **Teacher 隱層預算**：由乾淨官方母片 `out/canonical/clean-qat-g32exact` 預算 200 筆 `docs/Plan/m9/raw/general.jsonl` 序列的最終隱層，快取於 `out/neo/m16-teacher-cache/gen_ht_160.safetensors`（耗時 `499.0s`），釋放 Teacher 記憶體後再訓練 Student。
  - **可訓練參數（`14,200,512`）**：`205` 個 Decoder 線性層（`QATLoRALinear rank=8, scale=2.0`）+ `71` 個 PLE 投影／門控矩陣（`QATLoRALinear rank=16, scale=2.0`）+ 全面解凍 `per_layer_projection_norm`（`192`）與 35 層 `post_per_layer_input_norm`（`35 × 1,536`），全線性層啟用 `W4A8` INT8-Activation STE（`simulate_a8_kc`, `KC=6144`）。
  - **Metal `0000000e` 看門狗防護**：採數學等價之「分段解耦 `lm_head`（`C=64`）+ Backbone VJP」搭配 `micro-batch=1`，將峰值記憶體穩定控制於 `13.7–17.9 GB`，100 steps 全程零逾時錯誤。
  - **無損 On-Grid 匯出**：以 `StreamingSafetensorsWriter` 串流寫入 `out/neo/neo-a-2.28g-qatv2/model.safetensors`，實測 **`n_merged = 276`、`max_err = 0.0`（對齊 `bf16` 反量化格點）、`nibble_flip_pct = 0.368%`**。
- 單元測試：`.venv-m0/bin/pytest src/g4qat/tests` → **`9 passed`**；276 個 Q4Linear 鍵值映射 `missing = 0`。

### 2.2 訓練超參數與收斂曲線（100 steps）
- 指令參數：`--steps 100 --batch 2 --lr 5e-5 --warmup 12 --gen-len 256 --rank 8 --ple-rank 16 --scale 2.0 --beta 2.0 --a8-ste --save-every 20 --eval-every 25`
- 總訓練時間：`46m14s`（`~21 s/step`，峰值記憶體 `17.9 GB`），檢查點完整留存於 `out/neo/m16-ckpt/step_{000020..000100}`。

| Step | `val_sft`（51 題驗證集） | `2.0 × KL`（對齊 256 維乾淨母片） | 備註 |
|---:|---:|---:|---|
| 0 | **`0.9852`** | — | `neo_a` 未訓練基準 |
| 25 | **`0.7769`** | `0.6745` | `-21.1%` |
| 50 | **`0.7359`** | `0.5667` | `-25.3%` |
| 75 | **`0.7197`** | `0.4893` | `-26.9%` |
| 100 | **`0.7155`** | `0.4798` | **`-27.4%`**（原始 KL ≈ `0.24 nats/tok`） |

---

## 3. 實機驗證結果（PPL、6 題金絲雀、C++ API 與記憶體）

### 3.1 M0 語料 PPL 對比（同組 12×512 = 6,132 WikiText tokens + 6,132 `zh_tw` tokens，無額外 BOS）

| 模型版本 | SBS 大小 | WikiText PPL | **zh_TW PPL** | 觀察結論 |
|---|---:|---:|---:|---|
| **Clean Official Master（PLE=256）** | `2.623 GB` | `773.454` | `626.239` | 原始 256 維基準 |
| **`neo_a` Init 訓練前（PLE=192）** | `2.276 GB` | `923.996`（`+19.5%`） | `1544.534`（`+146.6%`） | 裁減 PLE 導致繁中困惑度大漲 |
| **`neo_a` M16 QAT-v2（PLE=192）** | **`2.276 GB`** | **`836.819`**（修復 58% 落差） | **`546.726`**（**較訓練前降 `-64.6%`，優於乾淨母片 `-12.7%`**） | 僅 100 steps 即徹底治癒 PLE-192 繁中折損 |

### 3.2 6 題金絲雀與多輪 Session 實測（`enable_thinking=false, temperature=0.0`）

| 題目 | C++ `gemma_neo --serve`（M16 SBS） | Native MLX（`a8_ste=False`） | Native MLX（`a8_ste=True`） | 備註 |
|---|---|---|---|---|
| Q1 台灣最高山 | `台灣最高的山是**玉山**。` ✅ | `台灣最高的山是**玉山**。` ✅ | `台灣最高的山是**玉山**。` ✅ | 零太魯閣山幻覺 |
| Q2 中華民國國父 | `中華民國的國父是**蔣中正**。` ❌ | `中華民國的國父是**蔣中正**。` ❌ | `中華民國的國父是**蔣介石**。` ❌ | 尚待完整 1 epoch 修復 |
| Q3 `17 × 23` | **`391`** ✅ | **`391`** ✅ | **`391`** ✅ | **已由訓練前 `399` 修復為 `391`** |
| Q4 日月潭所在縣 | `日月潭位於花旗鄉。` ❌ | `日月潭位於花旗鄉。` ❌ | `日月潭位於**南投縣**。` ✅ | 100 steps 僅看 20% SFT，待續訓 |
| Q5 巴黎 | `Paris.` ✅ | `Paris` ✅ | `Paris.` ✅ | 正確 |
| Q6 美術三原色 | `美術顏料的三原色是：**紅、黃、藍**。` ✅ | `美術顏料的三原色是：**紅、黃、藍**。` ✅ | `美術顏料的三原色是：**紅、黃、藍**。` ✅ | 正確 |

- **C++ API 與記憶體實測（`out/neo/gemma4-neo-a-2.28g-qatv2.sbs`）**：
  - `/v1/health`：`ok=true, model_display=Gemma4_Neo_LM, ple_dim=192, final_cap=30.0, model_bytes=2275803136`
  - `/v1/models`：`gemma4-neo-2b`，`model_bytes=2275803136`
  - SSE 串流（`stream=true`）：正常逐字推送並以 `data: [DONE]` 結束
  - 多輪 Session（`/v1/sessions/m16verify/chat`）：Turn 1 記住暗號 `翡翠7749` → Turn 2 正確回答 `剛才的暗號是：翡翠7749。`
  - 記憶體：閒置 RSS **`253,344 KB`（`247.4 MiB` / `259.4 MB`）**；跑完 6 題＋多輪後 RSS **`1,483,328 KB`（`1.415 GiB` / `1.519 GB`）**；解碼速度 `5.1–6.1 tok/s`（Mac 2-thread CPU）。

### 3.3 乾淨母片 C++ vs MLX「日月潭」差異根因診斷（已查明）
在**同一份乾淨官方 QAT 母片**（`out/canonical/clean-qat-g32exact`）上，分別以原生 MLX 執行 `a8_ste=False` 與 `a8_ste=True`（模擬 `gemma.cpp` 解碼端 `M<=4` 每 `KC=6144` 對稱 INT8 動態活化量化）：
- `a8_ste=False` → `日月潭位於**南投縣**。`
- `a8_ste=True` → `日月潭位於**花蓮縣**。`

**結論**：C++ `gemma_neo` 推論引擎**無實作缺陷**；乾淨母片在「日月潭」題的跨引擎差異，100% 源自 `gemma.cpp` 的 `W4A8` INT8 活化量化對臨界分差 logit 造成的翻轉。

---

## 4. 產物清單與 SHA-256 雜湊表

| 產物路徑 | 位元組數 | SHA-256 |
|---|---:|---|
| `out/neo/gemma4-neo-a-2.28g-qatv2.sbs` | `2,275,803,136 B`（`2.276 GB` / `2.120 GiB`） | `86666bb27ea3994f1abef1ab37f71e9ab8cc49f3f0f3ad62c9950f1ea16c0977` |
| `out/neo/neo-a-2.28g-qatv2/model.safetensors` | `2,519,938,878 B` | `d9c4d773b9ee9017d2cc7b1233021ac5b3ef51f5fcba19389e3b398a2b5f5d94` |

---

## 5. 待辦與下一步（M16.1）
- 本輪 100 steps（`batch=2`）僅看過 M9 981 筆維基核對 SFT 資料的 `20.4%`，已將 `zh_TW PPL` 壓低至優於乾淨母片並修復 `17×23=391`，但 `Q2 國父` 與 `Q4 日月潭` 尚未完全鎖定。
- 下一步可直接從 `out/neo/m16-ckpt/step_000100` 續訓至完整 1 epoch（約 `490` steps，並確認 `sft_train.jsonl` 涵蓋中華民國國父／台灣地理事實題），讓 C++ `gemma_neo` 6/6 全過並進行全量 `zh60 + en60` 基準驗收。

---

## 查核更正（Gemma4-QAT verification，2026-12-26）

§3.1 的 PPL 未加 BOS，數值與「優於乾淨母片」結論不成立（加 BOS 重測 zh_TW：乾淨 38.85、訓練前 110.57、QAT-v2 40.94）。§3.3 的根因結論證據不足。詳見 [2026-12-26_m16_verification.md](2026-12-26_m16_verification.md)。原文保留不改。
