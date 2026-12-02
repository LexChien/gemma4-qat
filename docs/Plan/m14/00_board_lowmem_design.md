# M14 板端低記憶體路徑設計報告（僅設計，不實作）

- 日期：2026-12-02（Asia/Taipei）
- 作者：Gemma4-QAT（GrokBot executor）
- 狀態：**設計報告 only**。本階段不改訓練程式、不安裝或升級 PyTorch、不啟動訓練。
- Lex 指示：「我重新製作優話Gemma4 就是要降低，所以應該是在板子改好程式碼，在板子環境內完成測試。」Standing rule：優化前先把原始碼與權重追到底。
- 預算：尖峰記憶體 **≤ 約 3.5GB**。板規格見 §0。

## 0. 結論（先讀這段）

1. **M13 ft185 在 Mac 上量到的訓練尖峰是 12.6→12.8GB**（`docs/Plan/m13/raw/ft_train.log`，`mx.get_peak_memory() / 1e9`），不是 14–17GB。根因是訓練時把 **整份 dense bf16 模型常駐**（`out/m5/qat-text-hf/model.safetensors` **9,257,201,534 B**，權重資料 9,257,138,758 B），再疊上 STE 暫存、分塊 logits、LoRA／Adam 與 MLX cache。Teacher **不是**第二份模型：同一網路把 LoRA 旁路掉。
2. 專案日誌裡的 **14.3GB** 是 M8 前期 12 步測試（`docs/logs/2026-10-18_M8.md`），不是 ft185 的 185 步曲線。本倉庫訓練日誌中 **找不到 17.3GB** 這個數字；不可把它算成 M13 訓練尖峰。
3. 原樣把 M13 搬上 Orin Nano Super **不可行**（9.26GB dense 已超過板的 7,619MB 統一記憶體，更遠超 3.5GB 預算）。
4. **建議方案 D**：凍結底模以 **on-grid Q4_0 pack 做分張量／分層載入**（必要時 mmap，但不可假設整包 2.89GB 都可常駐）、**列式取出 embed／PLE**、**逐層 STE**、**全層 gradient checkpoint**、**teacher 最後隱層在 Mac 預先算好再從 NVMe 串流**、LoRA 仍用 rank 8、batch=1、序列上限 384、lm_head 維持 C=128、AdamW 可保留（僅 97MB）。算術尖峰約 **1.9–2.6GB**（含尚未在板含量測的 PyTorch／CUDA context；見 §3.5）。前提是載入器絕不把 2.89GB pack 或 4.70GB PLE dense 一次裝進記憶體。
5. 板端推論 ft185 尖峰 RSS **2,629.4 MiB**（冒煙 z03 `VmHWM`），幾乎等於整份 SBS（2,622,554,112 B = 2,500.7 MiB）加上約 129 MiB 執行期。要再降，主槓桿是避免 PLE／詞嵌整包預載入，其次才是把 `--seq_len` 從 2048 降到 512。
6. JetPack 6.x + CUDA 12.6 + Python 3.10 的可下載 wheel 見 §2（已 HEAD 驗證；**本階段不安裝**）。板上層 `~/.local` 的 `torch 2.11.0+cu130` **沒有 CUDA**，不可用。

---

## 0.1 板端約束（第一階段實測，不得改 ALife／cell_sim）

來源：`board-lab/logs/board_facts.txt`（2026-12-02 01:28:42 CST）與冒煙紀錄。

| 項目 | 數值 | 來源 |
|---|---|---|
| 裝置 | NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super | device-tree |
| L4T / JetPack 系列 | R36.4.7（2025-09-18） | `/etc/nv_tegra_release` |
| OS | Ubuntu 22.04.5，核心 5.15.148-tegra，aarch64 | os-release / uname |
| CPU | 6 核 ARMv8 | nproc |
| 統一記憶體 | 7,619 MiB（tegrastats 寫 7,620MB） | `free` / tegrastats |
| 冒煙前可用記憶體 | 約 4.5–5.0GB（第一次載入前 `MemAvailable` 約 4,737–5,162MB） | smoke json |
| zram swap | 3,809 MiB，6 個裝置 | `free` / `swapon` |
| Python | 3.10.12 | `/usr/bin/python3` |
| CUDA | 12.6（nvidia-smi 540.4.0；toolkit 套件 12.6.68） | nvidia-smi |
| 系統 PyTorch | `~/.local` 2.11.0+cu130，`cuda.is_available()=False`（依賴 cu13） | board_facts 唯讀探測 |
| 推論實測 | decode **1.93 tok/s**，prefill **約 10.2 tok/s**，TTFT 約 2.5s，尖峰 RSS **2,629.4 MiB** | `board-lab/eval/smoke_ft185/timing_extracted.json` |

硬規則（沿用）：工作目錄僅 `~/gemma4-qat`；不碰 ALife、`~/venvs/cell_sim`、`~/csdn-lab`；同時只允許一個重活；`nice -n 10`；可用 RAM < 800MB 則中止；不用 llama.cpp／AI CLI；不 `git push`。

---

## 1. Mac 訓練／評測管線追蹤（ft185 = M13）

### 1.1 模型架構（權重標頭實測，不是口頭規格）

底模設定：`out/m5/qat-text-hf/config.json`（`dtype=bfloat16`，`model_type=gemma4_text`，`tie_word_embeddings=true`，`final_logit_softcapping=30.0`，`enable_moe_block=false`）。

| 超參 | 值 |
|---|---|
| `hidden_size` | 1,536 |
| `num_hidden_layers` | 35 |
| `vocab_size` / PLE 詞表 | 262,144 |
| `intermediate_size` | 6,144；`use_double_wide_mlp=true`（僅 L15–L34 的 gate/up/down 為 12,288） |
| 注意力 | `num_attention_heads=8`，`head_dim=256`，`global_head_dim=512`，`num_key_value_heads=1` |
| `num_kv_shared_layers` | 20（L15–L34 **沒有** `k_proj`／`v_proj`） |
| 層型態 | 每 5 層一個 `full_attention`（L4, 9, 14, 19, 24, 29, 34），其餘 `sliding_attention`（`sliding_window=512`） |
| PLE | `hidden_size_per_layer_input=256`；`embed_tokens_per_layer` 形狀 `[262144, 8960]`（256×35=8,960） |

`out/m5/qat-text-hf/model.safetensors` 標頭盤點（540 個 BF16 張量）：

| 分組 | 張量數 | 位元組 | GB（÷1e9） |
|---|---:|---:|---:|
| PLE `embed_tokens_per_layer` | 1 | 4,697,620,480 | 4.698 |
| MLP（105 個 gate/up/down） | 105 | 3,114,270,720 | 3.114 |
| 詞嵌 `embed_tokens` | 1 | 805,306,368 | 0.805 |
| 注意力（含 q/k/v/o 與 norm） | 150 | 556,824,576 | 0.557 |
| PLE 輔助（每層 gate/proj、`per_layer_model_projection` 等） | 142 | 82,683,462 | 0.083 |
| RMSNorm 等 | 141 | 433,152 | 0.000 |
| **合計權重資料** | **540** | **9,257,138,758** | **9.257** |
| 檔案大小（含標頭） |  | **9,257,201,534** |  |

這就是「不能把 M13 原樣搬上板子」的算術起點：光底模 dense bf16 就要 9.26GB。

M8／M13 使用的官方格點 pack `out/m8/mlx-m8-g32exact/model.safetensors`：

- 檔案 **2,893,390,749 B**（與 ft185 匯出報告 `size_bytes` 相同）
- **278** 個 U32 packed 權重 = **2,314,141,696 B**（2.314GB）
- **818** 個 BF16（scales／biases／未量化張量）= **579,107,398 B**（0.579GB）
- 其中 PLE packed：U32 `[262144, 1120]` = 1,174,405,120 B，加上 scales／biases 各 146,800,640 B，PLE 相關合計約 **1.468GB**
- 詞嵌 packed：U32 `[262144, 192]` = 201,326,592 B，加上 scales／biases 各 25,165,824 B，合計約 **0.252GB**

ft185 匯出報告 `docs/Plan/m13/raw/ft_export_185.json`：205 個目標、57,360,384 個 32 格點區塊、相對官方改了 346,987 個區塊／884,260 個 level、`max_abs_dequant_vs_train=0.0`、`lossless=true`、SBS 建置後 **2,622,554,112 B**。

### 1.2 各階段：路徑、張量、dtype、記憶體

訓練入口：`docs/Plan/m13/tools/m13_train.py`（從 m9 複製，底模改為 M8 pack）。設定（日誌第一行，2026-11-21 02:50:01）：

```
setup 7.6s deployed-dense 278 qat-lora 205 rank 8 trainable 12079104
train 737 valid 40 general 800 steps/epoch 185 total 185 lr 4e-05 beta 1.0
```

命令列預設：`--batch 4 --micro 1 --rank 8 --scale 2.0 --beta 1.0 --lr 4e-5 --warmup 15 --gen-len 384 --cache-gb 4.0`。資料：`out/m13/work/ft/{train,valid}.jsonl`（`m13_ft_data.py`），KL 一般文本 `docs/Plan/m9/raw/general.jsonl` 截到 384 tokens。

訓練集長度（本報告實數）：train 737 筆，`ids` 最短／中位／最長 25／557／957，平均 514.5；`n_target` 平均約 112。valid 40 筆，平均 516.0，最長 871。general 800 筆，截斷後皆 384。

#### 階段 A：載入底模（load base）

| 步驟 | 程式 | 持有的張量 | dtype | 記憶體 |
|---|---|---|---|---|
| 載入 HF 風格 MLX 模型 | `mlx_lm.load("out/m5/qat-text-hf")` | 540 個權重，含 4.70GB PLE 與 0.805GB 詞嵌 | **bf16** | **9,257,138,758 B 權重資料**（檔 9,257,201,534 B） |
| 讀官方格點 pack | `load_pack("out/m8/mlx-m8-g32exact")`（`m8_qat_lora.py`） | 1,096 個張量（U32 levels + bf16 scales/biases） | U32 / bf16 | 檔 **2,893,390,749 B**；此階段與 dense 模型**短暫並存**，之後 `del P` |
| 把 dense 權重改寫成格點反量化值 | `load_deployed_dense(model, P)` | 覆寫 **278** 個「pack 會量化」的 `weight` | 仍是模組的 bf16 | 大小不變；註解寫明目的是讓訓練中的 dense 模型與部署 4-bit **數值相同**（`Q(W)=W` 不動點） |
| 掛上 on-grid LoRA-QAT | `apply_qat_lora(model, rank=8, scale=2.0, P=P)` | **205** 個 `QATLoRALinear`（`TARGETS`：q/k/v/o/gate/up/down；L15–L34 無 k/v → 35×5+15×2=205） | 底模 `weight` bf16；格點 `d`（官方 scales）；`lora_a`／`lora_b` **fp32** | 目標線性層 dense bf16 合計 **3,671,064,576 B**（1,835,532,288 參數）。可訓練參數 **12,079,104**。實測 ckpt：`step_000185_lora.safetensors` **48,360,502 B**（410 個 F32） |
| 凍結 | `model.freeze()` 後只解凍 `lora_a`、`lora_b` | 底模不求梯度 | — | — |

`QATLoRALinear` 前向（`m8_qat_lora.py`）：

```
wm = weight.fp32 + scale * (A @ B)^T          # merged_fp32，形狀 (out, in) fp32
w  = STE(q4_fixed(wm, d), wm).to(x.dtype)     # 官方固定 d，level clip 到 [-8,7]，group=32
y  = x @ w.T  (+ bias)
```

若 205 層的 `merged_fp32` **同時**存在：3,671,064,576 × 2 = **7,342,129,152 B（7.34GB）**。這會讓「9.26 + 7.34」遠超日誌的 12.8GB，因此實測尖峰表示 MLX **並未**同時保留全部 205 個 fp32 合併權重（只在當前模組或當前層生命週期內分配，反向時重算或只存殘差）。單層最重是雙倍 MLP + 全域注意力（如 L34）：gate/up/down 各 37,748,736 B bf16 + q/o 各 12,582,912 B = **138,411,032 B bf16**；該層若一次做完 STE fp32 ≈ **276,822,064 B（276.8MB）**。

`mx.set_cache_limit(4.0 * 2**30)` = 4 GiB 配置快取上限；日誌 peak 把 allocator 高水位算進去。

#### 階段 B：Teacher／envelope（不是第二個模型）

腳本開頭註解與實作一致：

> Teacher = the same network with LoRA bypassed; the base is the official deployed-dense pack (a fixed point of Q), so the bypassed network IS the official QAT model → **no second model in memory**.

實作：把 `QATLoRALinear.__call__` 換成，當 `TEACH[0] is True` 時只做 `y = x @ weight.T`（跳過 LoRA 與 Q4 STE）。每步：

1. `xg = general[step % 800]`，形狀 `(1, 384)` int
2. `TEACH=True`；`ht = stop_gradient(TM.model(xg[:, :-1]))`；`mx.eval(ht)`；`TEACH=False`
3. `ht` 是最後隱層，形狀約 `(1, 383, 1536)`，bf16 則 **1,176,576 B（1.18MB）**，可忽略

沒有額外教師權重。代價是每步多一次 **35 層前向**（仍走那份 9.26GB dense）。Envelope 蒸餾的 KL 就打在這份 `ht` 上（再加上學生自己的隱層與分塊 lm_head）。

#### 階段 C：前向（SFT + KL）

- SFT：`loss_sft` → `h = TM.model(x[:, :-1])`，再以 **C=128** 分塊 `head(h)`。`head`：tied embedding `embed_tokens.as_linear(h)`，再 softcap 30，輸出 **fp32 logits**。
- 分塊 logits 算術：`128 × 262,144 × 4 = 134,217,728 B（128MB）`。這是對抗 Metal `0000000e` timeout 的作法（M8／M9 已說明）。若不分塊、用訓練最長 957：`957 × 262,144 × 4 = 1,003,233,276 B（1.00GB）`，再加上 CE 中間值更容易頂高。
- micro-batch=1，梯度累積 4 筆（`--batch 4`）。單筆最長 957，平均 514.5。因此 SFT 前向是「逐筆、中等序列」，不是 4 筆同時。
- `grad_checkpoint(model.layers[0])`：**只對第 0 層**做 checkpoint，其餘 34 層的活化在反向時仍可能常駐。這在 Mac 上可接受（已經 12.8GB），在板端必須改成全層 checkpoint（設計項，本階段不改碼）。

KL：`loss_kl` 對學生隱層與 `ht` 分塊算 `KL(teacher || student)`，再乘 `beta=1.0`。教師 logits 由 `stop_gradient(head(ht[:, i:i+C]))` 現算，每塊最多兩份 128MB logits（學生+教師），不是整段 384×262144。

#### 階段 D：反向與優化器

- `lg_sft = nn.value_and_grad(model, loss_sft)`，`lg_kl` 同理；微批梯度加總後 `opt.update`。
- 優化器：`AdamW`，warmup 15 步線性 1e-7→4e-5，其後 cosine 到 4e-6。只作用在 12,079,104 個 fp32 LoRA 參數。
- 實測 `step_000185_opt.safetensors` **96,722,959 B**（821 個 F32 的 m/v + 1 個 U64 步數）≈ 12,079,104 × 4 × 2。**Adam 狀態只有 97MB，不是 12.8GB 的來源。** 8-bit Adam 或 SGD 在板端只能再省不到 0.1GB，屬次要。

每 5 步印一次 `peak {mx.get_peak_memory()/1e9:.1f}GB`：step 1 為 **12.6GB**，step 5 起 **12.7GB**，約 step 45 起到 185 穩定 **12.8GB**。視窗平均 **30.9–61.5 s/step**（中位約 35，38 筆紀錄平均 **41.5 s/step**）。若以平均推估 185 步 ≈ **2.13 小時**（尚未計 step 0 的 valid）。吞吐約 13–29 tok/s（Mac MLX）。

#### 階段 E：訓練中 eval

`evaluate()`：對 40 筆 valid 逐筆 `loss_sft`（CE，不是生成）。step 0 val **0.5276**，step 185 val **0.3533**。每次 `mx.clear_cache()`。這段不會比訓練步更高（batch=1、無 KL）。

#### 階段 F：checkpoint 與 SBS 匯出（M13←M8 pack，M11／M12 建檔）

| 步驟 | 程式 | 說明 | 記憶體 |
|---|---|---|---|
| 存檔 | `save()`：`lora_tree` + `opt.state` | 每 25 步；185 步檔案 46MB + 92MB | 小 |
| 合併回格點 | `docs/Plan/m13/tools/m13_export.py`：再 `load` 同一 dense 模型 + M8 pack + LoRA，逐個 `QATLoRALinear` 算 `levels_fixed`、`pack`，驗證 `dequant == quantized_weight` bit-exact | 再次載入 **9.26GB dense + 2.89GB pack**（Mac 可行；**板端不要這樣做**） | 與訓練同量級；convert／patch 日誌**沒有**記錄 RSS／peak |
| HF 再包裝 | `m13_build.sh` → `docs/Plan/m11/tools/m11_build_hf.py` | M11 路徑 | 未記錄 peak |
| SBS | `docs/Plan/m12/tools/m12_convert.py`（`M12_Q4=c_embedding,ple_model_proj`）再 `m12_exact.py patch/verify` | 產出 `out/m13/gemma4-e2b-ft185-q4emb.sbs` **2,622,554,112 B**，sha256 `3a22d31303b2117f99b6b2cd16813eff427e85f88f2ee2c67efb05bb59891050` | 未記錄 peak |
| Mac 品質評測 | stock `gemma_native` 0.2.1；`docs/logs/2026-11-21_M13_quality.md` | 同檔大小下 **peak RSS ≤ 1.50 GB**（480 次 run） | 與板端 2.63GB 對照見 §4 |

建議：LoRA ckpt 只有 46MB，可從板同步回 Mac 再匯出 SBS，避免在 7.6GB 的板上重載 9.26GB dense。

### 1.3 12.6–12.8GB 尖峰從哪裡來（把數字加起來）

以 `mx.get_peak_memory()` 的 1e9 單位對齊日誌：

| 成分 | 位元組或估計 | 是否常駐於 12.8GB 高水位 |
|---|---|---|
| Dense bf16 底模 | **9.257GB** | 是。這是主項 |
| LoRA fp32 | 0.048GB | 是，可忽略 |
| AdamW m/v | 0.097GB | 是，可忽略 |
| 單層 STE `merged_fp32`（最重層） | 0.277GB | 極可能，作為暫存 |
| 分塊 logits（C=128，可能學生+教師） | 0.128–0.256GB | 是 |
| 活化（只 checkpoint 第 0 層；batch=1，L≈500–957，D=1536） | 量級 0.X GB，非數 GB | 部分 |
| `cache-gb` 上限 4GiB | 回收緩衝，計入 peak | 部分；9.257+3.54≈12.8，與「底模 + 約 3.5GB 暫存／cache」相符 |
| 第二個教師模型 | 0 | **沒有** |

結論：12.8GB ≈ **整包 dense bf16（9.26GB）** + STE／logits／活化／MLX cache（約 3.5GB）。不是 Adam，也不是雙模型蒸餾。要把尖峰降到 3.5GB，**必須放棄常駐 dense bf16**，連 2.89GB pack 全駐都偏緊。

### 1.4 「14–17GB」不應記在 ft185 訓練名下

| 數字 | 出處 | 意義 |
|---|---|---|
| 12.6 / 12.7 / 12.8GB | `docs/Plan/m13/raw/ft_train.log` 全程 185 步 | **ft185 真實訓練尖峰** |
| 14.3GB | `docs/logs/2026-10-18_M8.md`：M8 前景 12 步測試「step 10 loss 0.6717、峰值 14.3GB」 | 較早的 LoRA-QAT 實驗（當時還有 Metal 超時，lm_head 分塊尚未定型或環境較髒） |
| 14.205 / 14.393 | `docs/Plan/06_mlx_lora_chat_M6.md` 表格 | M6 評測／延遲表中的數字，不是 M13 訓練 |
| 22–24GB RSS | `docs/logs/2026-11-04_M10.md` | transformers 在 MPS 上 `run_compressed=False` 解壓成 bf16 的載入 RSS，文件已寫明不可用來判定產品記憶體 |
| **17.3GB** | **本倉庫 docs／訓練日誌搜尋無此峰值** | 不可歸因於 M13 ft185。若來自 2026-12-01 Mac 上其他 bf16／recheck 行程，應與 ft185 訓練分開記錄 |

---

## 2. JetPack 6.x＋CUDA 12.6＋Python 3.10 的 PyTorch wheel（只報告，不安裝）

官方 NVIDIA 文件 [PyTorch for Jetson Platform](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html) 相容表（查閱於 2026-12-02）：

- JetPack **6.2** 對應容器 25.05／25.06 的 PyTorch **`2.8.0a0+5228986c39`**。
- 這兩列的「NVIDIA Framework Wheel」欄是「—」（與較舊的 24.0x 不同）。文件仍提到舊的 redist 模式 `https://developer.download.nvidia.com/compute/redist/jp/v$JP_VERSION/pytorch/`。
- 本報告對下列位址做 **HTTP HEAD（不下載本體）**，皆 **404**：
  - `https://developer.download.nvidia.com/compute/redist/jp/v62/pytorch/`
  - 同上路徑下的 `torch-2.8.0a0+5228986c39-cp310-cp310-linux_aarch64.whl`
  - `.../cp312-cp312-linux_aarch64.whl`
  - `.../jp/v621/pytorch/`、`.../jp/v6.2/pytorch/`
- 舊網域 `https://pypi.jetson-ai-lab.dev/jp6/cu126/` 回 **410 Gone**。

NVIDIA 論壇人員（AastaLLL）改指向 Jetson AI Lab 索引。目前有效的是：

- 索引：`https://pypi.jetson-ai-lab.io/jp6/cu126/+simple/torch/`
- 全部為 **`cp310` + `linux_aarch64`**（符合本板 Python 3.10；**不要用 cp312**，那是 JetPack 7／Ubuntu 24 路線）。

**與官方相容表最接近、且本報告已 HEAD 200 的 wheel：**

- URL：`https://pypi.jetson-ai-lab.io/jp6/cu126/+f/62a/1beee9f2f1470/torch-2.8.0-cp310-cp310-linux_aarch64.whl`
- 索引宣告 sha256：`62a1beee9f2f147076a974d2942c90060c12771c94740830327cae705b2595fc`
- `Content-Length`：**225,979,378 B**
- 需要 Python `>=3.9,<3.14`

同索引另有較新的 cu126／cp310 build（相容表未把 2.11 列在 JP 6.2 列；HEAD 同樣 200）：

- URL：`https://pypi.jetson-ai-lab.io/jp6/cu126/+f/46b/b8b13f844b211/torch-2.11.0-cp310-cp310-linux_aarch64.whl`
- sha256：`46bb8b13f844b2111f6f41abc703d01075a7185e0c587cb002e957ede2b8c8a3`
- `Content-Length`：**232,641,317 B**

過期／錯誤連結（勿用）：`.../+f/590/92ab729aee2b8/torch-2.8.0-...` 已 404；板上層 `2.11.0+cu130` 與 L4T CUDA 12.6 不符。

安裝建議（**留給後續階段，本階段不執行**）：在 `~/gemma4-qat/` 新建獨立 venv，**不要**用或改 `~/venvs/cell_sim`，也不要覆蓋 `~/.local` 的 cu130。預設建議先採用官方表列出的 **2.8.0 cu126 cp310**；若 Lex 要較新的 2.11.0 cu126，需另做 CUDA 可用性驗證。

---

## 3. 板端低記憶體訓練路徑（目標尖峰 ≤ 約 3.5GB）

### 3.1 不可行或偏緊的選項

**方案 A — 原樣移植 M13（dense bf16 + 同網 teacher）**  
9.257GB 底模已超過 7,619MB 統一記憶體。直接否決。

**方案 B — 整包 Q4 pack 常駐（2.893GB）+ 單層 STE + 分塊 logits + LoRA/Adam**

算術（單位 GB，÷1e9）：

| 項目 | GB |
|---|---:|
| M8/M13 pack 全駐 | 2.893 |
| LoRA + Adam | 0.048 + 0.097 = 0.145 |
| 最重層 STE fp32 | 0.277 |
| logits 一塊（學生+教師） | 0.256 |
| 活化／暫存（checkpoint 全層、batch=1、L=384） | 約 0.05–0.10 |
| PyTorch／CUDA context（**板上尚未量測**，因本階段不安裝） | 暫列 0.4–0.8 |

合計約 **3.9–4.4GB**，超過 3.5GB 預算，且會壓到 `MemAvailable` 與 zram。只有在 CUDA context 很小、且 logits 只留一份 128MB 時才可能擦邊。**不建議當主方案。**

### 3.2 建議方案 D（主路徑）

設計原則：記憶體要由「張量生命週期」保證，而不是寄望 OS 把 2.89GB mmap 換出去。

1. **凍結底模保持 on-grid packed**（M8/M13 g32 或等價 SBS 權重），**按張量或按層載入**：算完立刻釋放。可用 safetensors 切片、`numpy.memmap` 或明確 `del` + 清空快取。禁止 `load_state_dict` 一次裝全包。
2. **Embed／PLE 只取當前 batch 的列**，不要反量化整張表。
   - 詞嵌：`L × 1,536 × 2`，L=384 → **1,179,648 B（1.13MB）**
   - PLE：`L × 8,960 × 2`，L=384 → **6,881,280 B（6.57MB）**
   - 對比：PLE dense 4.698GB、PLE packed 約 1.468GB。這是能不能進 3.5GB 的關鍵。
3. **逐層（或逐模組）做 Q4 反量化 + LoRA 合併 + STE**，同一時間只保留最重層的 fp32 合併權重（≤ 276.8MB）。
4. **Teacher 目標預先在 Mac 用現有 MLX 算出最後隱層**，寫到 NVMe，板上只串流：
   - 一份 general 序列：`383 × 1,536 × 2 = 1,176,576 B`
   - 800 筆合計：`800 × 383 × 1,536 × 2 = 940,032,000 B（0.940GB 檔案）`，訓練時每次只映射約 1.2MB
   - **不要**存完整教師 logits：`800 × 384 × 262,144 × 2`（fp16）= **161,061,273,600 B（161GB）**，否決
   - SFT 若也要 KL／CE 對齊，可用同一方式存 train 隱層；737 筆平均 514 tokens 約再 0.X GB 磁碟
5. **LoRA 預設仍覆蓋 205 個模組、rank 8、fp32**（46MB + Adam 97MB）。這不是記憶體瓶頸；若第一輪微測仍緊，再縮到最後 8 層或只打注意力（品質風險見待決事項）。
6. **全 35 層 gradient checkpoint**（Mac 腳本只做了 `layers[0]`）。活化記憶體降為「單層＋殘差」量級。
   - 隱層 `1 × 384 × 1,536 × 2 = 1.18MB`
   - 雙倍 MLP 中間 `1 × 384 × 12,288 × 2 × 2（gate/up）≈ 18.9MB`
   - 全域注意力分數（若以 fp16、L=384、8 heads）：`8 × 384 × 384 × 2 = 2.36MB`（滑動窗 512 更小）
7. **lm_head 維持 C=128 分塊**，tied embed 也按列／分塊，不要物化 `(384, 262144)` fp32（那是 403MB）。
8. **batch=1**，梯度累積可保留到 4 以對齊 M13 的有效 batch。SFT 序列 **先上限 384**（與 `gen_len` 對齊）；M13 最長 957，若品質不足再由 Lex 決定是否放寬到 512／768（見算術）。
9. **優化器**：AdamW fp32 可留。SGD／8-bit／paged 各再省 ≤97MB，當作備援而非主槓桿。
10. **匯出 SBS**：在 Mac 跑既有 `m13_export.py` + `m13_build.sh`（板→Mac 只同步 46MB LoRA）。若堅持板端匯出，必須同樣逐層合併，絕不可載入 9.26GB dense。

**方案 D 尖峰算術（工作集，假設載入器守紀律）：**

| 項目 | MB（2^20 或註明） | 算法 |
|---|---:|---|
| 當前層 dense bf16（最重 L34） | 132.0 | 138,411,032 / 1e6 ≈ 138.4MB；約 132MiB |
| 該層 STE fp32 合併 | 264.0 | ×2 |
| 分塊 logits（只留學生一份 128 即可，教師用預存隱層現算一塊） | 128.0 | 128×262144×4 / 1e6 |
| LoRA 全部 + Adam | 145.0 | 48.4 + 96.7 |
| Embed+PLE 列、活化、隱層教師 | < 30 | 見上 |
| 行程＋PyTorch／CUDA context | 400–800 | **未在本板量測**，單獨標示 |

合計約 **1.1GB 已知張量 + 0.4–0.8GB 執行期 ≈ 1.5–1.9GB**。加上碎片、allocator、偶發雙緩衝，保守寫 **1.9–2.6GB**，低於 3.5GB，也低於冒煙時約 4.5GB 的 `MemAvailable`（仍須避開其他重活，且可用 RAM < 800MB 要中止）。

失敗模式（必須寫進實作檢查表）：任何「一次載入 pack」或「一次反量化 PLE」都會立刻跳到方案 B 或更糟（PLE dense 4.70GB 單獨超標）。

**方案 C**（與 D 相同但教師在板上現算）：多一次凍結前向。只要仍然逐層載入，增量主要是時間不是記憶體（教師不留第二份權重）。風險是前向兩倍、步時更長。D 較省事也較可預測。

**方案 E**（分層／分塊蒸餾，每次只訓練一層或一組層的 LoRA）：記憶體可再降（不必常駐全部 205 組 LoRA 的梯度圖），但步數與排程變複雜，和 M13 一次 185 步的損失曲面不同。作為 D 若仍 OOM 的退路。

**方案 F**（只 LoRA 最後 8 層或只 attn）：參數與暫存更小，可能不夠修復 z03 這類知識題。留給 Lex 決定。

### 3.3 執行時間估計（只用已引用數字，不發明板端 TFLOPS）

- Mac M13：平均 **41.5 s/step** × 185 ≈ **2.13 小時**（`ft_train.log` 每 5 步一筆的 `s/step` 平均）。這是 MLX＋整模常駐＋STE 的數字。
- 板端已引用的只有 **推論**：`gemma` CLI、ft185、思考關、`--seq_len 2048` 下 decode **1.93 tok/s**、prefill **約 10.2 tok/s**（短 prompt 約 20 tokens）。這是 Q4 推論 GEMM／解碼，**不是**訓練吞吐，不能直接當 tok/s 訓練速度。
- 粗略下界（樂觀，僅供區間，不是承諾）：一步約 `4 × 514.5 + 384 ≈ 2,442` 個 tokens；若再計學生前向+反向（約 2 倍），教師已預先計算。若訓練 GEMM 能接近 prefill 10.2 tok/s（幾乎不可能，因為還有 STE、反量化、反向、checkpoint 重算）：`185 × 2,442 × 2 / 10.2 ≈ 88,600 秒 ≈ 24.6 小時`。若實際再慢 3–5 倍（checkpoint 重算＋STE），可能是 **3–5 天**量級。
- 本階段不跑訓練，也沒有板端訓練微測。**下一步（須 Lex 同意且 wheel 安裝後）應先做 1 步／5 步微測**，量真實 s/step 與 peak RSS，再決定是否跑滿 185 步。
- 系統仍須 `nice -n 10`、確認沒有 ALife 模擬、可用記憶體門檻 800MB。

### 3.4 風險

| 風險 | 說明 | 緩解 |
|---|---|---|
| 載入器把 pack／PLE 一次裝入 | 直接超過 3.5GB | 單元測試：峰值檢查；禁止整包 `load` |
| PyTorch CUDA context 大於假設 | 統一記憶體上 context 可能數百 MB 以上 | 微測時先 `nvidia-smi`／`/proc/self/status`；必要時縮小序列或改方案 E |
| 與 M13 數值不完全可復現 | 框架從 MLX 換成 PyTorch；checkpoint 範圍改變；序列截斷 384 | 先在 Mac 用同一公式做小步對照（若有資源）；匯出仍驗證 `dequant == train weight` |
| 品質：z03 已錯 | 冒煙把「玉山」答成「太魯閣山」 | 用完整 M13 集，不要用 5 題冒煙當過關條件 |
| zram | 3.8GB zram 若被訓練踩到會極慢且可能抖動 | 預算內避免 swap；盯 `swapon` |
| 同時兩個重活 | 會把 4.5GB 可用吃光 | 既有規則 |
| `~/.local` cu130 污染 | `import torch` 可能拿到不能用的 CUDA | 獨立 venv，明確 `CUDA_HOME`／site 隔離 |
| 板端無法跑 `gemma_native` 驗 ft185 | 0.3.0-dev1 寫死官方 SBS 大小／sha256 | 評測用已建好的 vanilla `~/gemma4-qat/bin/gemma` |

### 3.5 板上該跑哪一份評測集

- **用 M13 正式集，不是 5 題冒煙。** `docs/Plan/m13/tools/m13_sets.py` 實際為 **ZH 60 + EN 60**（z01–z60、e01–e60；檔頭註解仍寫 40+40，以題數為準）。評分與除污見同目錄既有腳本；訓練資料已規定不可含這些 prompt。
- 思考關（不加 `<|think|>`）。旗標對齊網站精神與本次冒煙：`--num_threads 2 --seq_len 2048`（若為了推論記憶體改 512，須在報告標明）、`--max_generated_tokens 256 --prefill_tbatch 4 --temperature 0 --top_k 1 --deterministic 1 --fuse_fixed_q4 1`。
- Mac 上 M13 還做過網站 envelope 協定（`docs/logs/2026-11-21_M13_quality.md`：envelope 中文 37→48/60，建議 ft185）。板上是否同跑 envelope，列為待決（涉及網站政策文本是否進板端）。
- **冒煙已知問題（不得當回歸基準）：**
  - **z03「台灣最高的山」預期「玉山」，回答「太魯閣山」→ 錯。**
  - z07「新台幣」事實正確；腳本 `lang_ok=false` 是誤判（「台」在臺灣用法合法）。
  - 5 題裡避開了 z01 國父（M13 記載裸題 near-tie）。
- 二元：`~/gemma4-qat/bin/gemma`（不要用會拒絕 ft185 的 `gemma_native` 0.3.0-dev1）。

---

## 4. 推論記憶體：從 2,629MB 再降

實測（`timing_extracted.json`／各題 json）：五題尖峰 RSS **2,628.9–2,629.4 MiB**（最高 z03 `peak_rss_kb=2,692,476`）。SBS **2,622,554,112 B = 2,500.68 MiB**。差額約 **129 MiB**，幾乎就是「整份權重都進 RSS + 一小塊執行期」。第一次載入時 `MemAvailable` 約 4,737→過程中曾降至約 2,325MB（遷移 log），行程結束後回到約 4.8–5.2GB。

對照：同一 2.62GB 檔在 Mac 上 stock `gemma_native` 0.2.1 的 peak RSS **≤ 1.50 GB**（`2026-11-21_M13_quality.md`）。Linux `VmHWM` 會把 file-backed mmap 算進 RSS；macOS 計法與 `gemma_native` 是否預載入可能不同。**不能承諾板上也能降到 1.50GB**，但說明權重不一定要全部常駐。

具體作法與期望節省（設計，不改 gemma.cpp 則僅能先動 CLI 參數）：

| 作法 | 算術／依據 | 期望 | 備註 |
|---|---|---|---|
| 避免整包預載入；PLE／詞嵌改為按列 fault | PLE packed 約 1,174,405,120 B；詞嵌 packed 約 201,326,592 B。短題約 20 個 token，PLE 每列 U32 寬 1,120×4=4,480 B，20 列約 90KB（再加 page 對齊） | 若目前是整包 fault，理論可收回 **最多約 1.1–1.3GB** RSS（PLE+幾乎整張詞嵌） | 最大槓桿。需確認 `gemma` 是否 `MAP_POPULATE`／啟動時掃過整檔。要改程式才有保證；本階段只建議量 `/proc/pid/smaps` 的 file-backed RSS |
| `--seq_len 2048 → 512`（滑動窗本就是 512） | 7 個 full 層注意力分數若以 fp16 預留到 `seq_len`：`7×8×2048×2048×2=469,762,048 B`（448MiB）；512 時 `7×8×512×512×2=29,360,128 B`。差額 **440.4MB**。若實作為 fp32 則加倍（約 880MB→56MB）。KV（15 個有 k/v 的層、fp16）：2048 時 `12×2×2048×256×2 + 3×2×2048×512×2=37,748,736 B`；512 時四分之一，約省 28MB | 若實作依 `seq_len` 預留注意力工作區，約 **0.03–0.44GB**（fp16）或更高（fp32） | 冒煙 prompt 只有約 20 tokens，2048 明顯過寬。產品若需要長上下文，須另評 |
| 縮短 `--max_generated_tokens`（現 256） | KV 增量相對 2.5GB 權重很小 | 數 MB 到數十 MB | 問答題 32–64 通常夠 |
| 維持 threads=2、packed Q4、單任務 | 已是網站 profile | 無額外記憶體好處 | 不要為了速度加 thread 或同時兩次載入 |
| 跑完即退出（冒煙已是如此） | 結束後 `MemAvailable` 恢復 | 不降單次 RSS，但釋放給系統 | 常駐 server 才需要層級卸載 |
| 層級串流推論（大改） | 同時只留一層 packed 權重（最重 MLP packed 約 3×9,437,184≈28MB）+ 激活 | RSS 有機會接近「執行期+工作層+被碰到的 embed 列」，遠低於 2.62GB | 工作量大，屬後續；且與現有 `gemma` 路徑不同 |

實務優先序：（1）先量 smaps，確認 2,500MiB 是不是整檔 RSS；（2）若是預載入，關掉預載入／改 PLE gather；（3）評測時嘗試 `--seq_len 512` 並與 2048 做品質對照。單靠把 seq 改短，在「整份 SBS 已進 RSS」的前提下，看起來不會從 2629 降到 2GB 以下。

---

## 5. 請 Lex 決定的事項

1. 是否採用 **方案 D**（packed 分層載入 + Mac 預計算教師隱層 + 全層 checkpoint + batch=1 + 序列 384）作為實作方向？
2. LoRA 範圍：維持 **205 模組／rank 8**（與 ft185 同結構），還是先試最後 8 層／只注意力？
3. 教師隱層在 **Mac 用現有 MLX 一次算完**再拷到板（建議），還是板上現算（方案 C）？
4. SBS 匯出留在 **Mac**（建議），還是板端也要能逐層匯出？
5. 之後安裝的 wheel：官方表對齊的 **torch 2.8.0 cu126 cp310**（建議預設），或索引上較新的 **2.11.0 cu126 cp310**？安裝位置只能是 `~/gemma4-qat` 獨立 venv。
6. 板上評測：只跑 **裸題 zh60+en60**，還是連 M13 的網站 envelope 一起？z01 國父題是否納入？
7. SFT 序列要鎖 384，還是為了貼近 M13（最長 957）放到 512／768？（記憶體隨 `C=128` 的 logits 不變，活化與注意力會升。）
8. 產品推論 context 是否接受 512（較省工作區），或必須維持網站的 2048？

---

## 6. 本階段未做的事

- 未修改任何訓練程式（含 `m13_train.py`、`m8_qat_lora.py`、`src/gemma-qat`、`src/g4qat`）。
- 未在板或 Mac 安裝／升級 PyTorch，未下載 wheel 本體（只 HEAD／讀索引 HTML）。
- 未啟動訓練或微測。
- 未使用 llama.cpp、未使用 AI CLI，未碰 ALife／cell_sim／csdn-lab，未 `git commit`／`git push`。

---

## 7. 貢獻

| 代理人 | 做了什麼 |
|---|---|
| Gemma4-QAT（GrokBot executor） | 追蹤 M13／M8／M11／M12 管線與權重標頭、核對訓練日誌數字、HEAD 驗證 Jetson PyTorch wheel、撰寫本設計並依 CSDN／ALife 流程同步 |
| 未使用 AI CLI（codex／gemini-cli／agy／claude）、未使用 llama.cpp |
