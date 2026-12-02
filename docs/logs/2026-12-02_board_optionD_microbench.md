# 2026-12-02 M14 方案 D 板端微測（1 步／5 步）

- 時區：Asia/Taipei
- 作者：Gemma4-QAT（GrokBot executor）
- 授權：Lex 於 03:24 同意方案 D（CSDN 代理轉述：「同意，Gemma4-QAT 現在可以開始板子方案」）。
- 設計：`docs/Plan/m14/00_board_lowmem_design.md`
- 規則：03:25 重讀 `GLOBAL_STANDING_RULES.md`（sha256 `e69c0057…7b83a`，v14）與 `AIWORK_EXECUTION_RULES.md`（`335d87a7…7408`），雜湊與先前相同。未使用 AI CLI、未使用 llama.cpp。未碰 ALife、`~/venvs/cell_sim`、`~/csdn-lab`、`~/.local` torch、`~/.local/bin/agy`。未改 `src/gemma`、`weights/`、Gemma4-Portable。未 git commit／push。

## 1. 安裝（板，僅在 `~/gemma4-qat`）

- 03:27–03:32：`tools/m14_install_torch.sh`。下載 `https://pypi.jetson-ai-lab.io/jp6/cu126/+f/62a/1beee9f2f1470/torch-2.8.0-cp310-cp310-linux_aarch64.whl` 到 `~/gemma4-qat/wheels/`，`sha256sum -c` **OK**（`62a1beee9f2f147076a974d2942c90060c12771c94740830327cae705b2595fc`）。
- venv：`~/gemma4-qat/venv`（`/usr/bin/python3 -m venv`，執行時 `PYTHONNOUSERSITE=1`）。安裝 torch 2.8.0、numpy 1.26.4、safetensors 0.8.0 及相依套件；pip 升到 24.3.1（只在 venv 內）。
- 03:33：`tools/m14_cuda_check.py` 輸出 `logs/m14/cuda_check.json`：`cuda_available=true`、Orin、capability 8.7、8 SM、CUDA build 12.6、cuDNN 90300、bf16 支援。1024² fp32 matmul 與 CPU 比對最大誤差 2.29e-4。2048² matmul：fp32 0.739 TFLOPS、bf16 0.661 TFLOPS。

## 2. 實作（方案 D）

| 檔案（`board-lab/` 與板 `~/gemma4-qat/` 相同） | 用途 | sha256 |
|---|---|---|
| `tools/m14/m14_optd_train.py` | PyTorch 方案 D 訓練器／parity | `a324d6214660d037b8d3acdc65f997db8b7bffa306129af3a0d4a0d1d7fea700` |
| `tools/m14/m14_run.sh` | 板端執行器：等 ALife／其他重活、MemAvailable 至少 2500MB 才啟動、tegrastats 0.5s、`nice -n 10` | `ff25de76c47052669db268d414c3ab987c267262d654bf5fbc600eac215fd080` |
| `tools/m14/m14_teacher_prep.py` | Mac MLX：用 M13 teacher 路徑預算教師最後隱層與參考 loss | `047a36fb5f22407507971fc7e36313e7d3a38990b01a8d454539834054d74365` |
| `tools/m14_install_torch.sh` | venv＋wheel 安裝 | `36680df262c0bd8d2e6688348997c0a547028b7549327e3c4bc87626636f1c7d` |
| `tools/m14_cuda_check.py` | CUDA 驗證 | `c00bfa8effa05e471278a7eb61a11cebb5f18a4fe4a2df1c687ec0ceaf08ee68` |

重點：
- 底模：M8 g32 exact pack（M13 的 base）`out/m8/mlx-m8-g32exact/model.safetensors`，複製到板 `~/gemma4-qat/models/m8-g32exact/`，兩端 sha256 都是 `968381c46776b0ed1fa1316763d08424281d8bce7a23ead02dc029bf2a8640cc`（models 不在同步清單）。
- 每層權重在 forward 或 checkpoint recompute 時才用 `pread` 讀入，在 GPU 上反量化（MLX affine、group 32、U32 低位 nibble 在前；fp32 算、bf16 出），用完即釋放。35 層全部 `torch.utils.checkpoint`（non-reentrant）。KV 共享：L15–34 用 L13（sliding）／L14（full）的 K／V。
- embed 與 PLE 只讀當前 token 的列。tied lm_head：packed embed 常駐 GPU（約 252MB），每 16,384 列反量化。CE／KL 與對最後隱層的梯度按 C=128 手寫，不建立 `[C, 262144]` 的 autograd 圖。
- LoRA：205 模組、rank 8、scale 2.0、可訓練 12,079,104 參數。STE 用官方固定格點 d（M8 `QATLoRALinear` 公式）。A 用 torch 亂數初始化（不是 MLX 種子），B=0。
- 優化器：AdamW，比照 MLX 預設（`bias_correction=False`、wd 0）。M13 排程：warmup 15，1e-7→4e-5。
- batch 1（1 筆 SFT＋1 筆 general KL）、序列 384（SFT 截到 384 ids；general `gen_len` 384）、β=1。
- 樣本：M13 `batch_at` 的 seed 0、epoch 0 順序（train idx 依序取前 5 筆），general 0–4。
- 教師：03:28 在 Mac 用 M13 路徑（`out/m5/qat-text-hf` 載入＋`load_deployed_dense`，無 LoRA）算出 `results/m14/teacher_microbench.safetensors`（21,001,109 B，sha256 `0c2c3632…ab41`）與 `.json`（`95f4b94b…e321`）。Mac 這次計算 MLX peak 12.15GB（載入整份 dense），耗時 11.1s。M13 的 step 1 `gen_ce 4.914` 在這裡重現為 4.9143。

## 3. 數值核對（parity，03:34，只跑 forward）

`results/m14/parity.json`（`1f70519f…837b`）。對 GEN[0]，板端 PyTorch 與 Mac MLX 比較：

| 項目 | rel L2 | cos |
|---|---:|---:|
| h0（embed×√1536） | 0.0029 | 0.99989 |
| PLE 輸入 | 0.0035 | 1.0004 |
| 第 0 層後 | 0.0053 | 1.0002 |
| 第 14 層後 | 0.0128 | 0.99997 |
| 第 15 層後（第一個共享 KV 層） | 0.0140 | 0.99989 |
| 第 34 層後 | 0.0092 | 1.0002 |
| final hidden 對 Mac 教師 ht | 0.0238 | 0.99966 |

general CE：板 4.91176，Mac 4.91432（差 0.0026，屬 bf16 kernel 差異量級）。Forward 一次 7.7s。

## 4. 微測結果（實測，未經修飾）

### 1 步（03:35:07–03:35:50，`logs/m14/step1.log` sha256 `f8de1912…cc`，`results/m14/step1.json` `1f9532de…baf`）

- s/step **38.7**（SFT：fwd 9.21＋head 2.18＋bwd 8.49；KL：fwd 6.83＋head 2.91＋bwd 8.77）
- sft **0.26134**（Mac base 參考 0.26105）、kl **0.00159**（M13 Mac step 1 為 0.0016）、gen_ce **4.9118**（Mac 4.9143）、grad norm 0.678、lr 1e-7
- 記憶體：程序 VmHWM **2,687MB**；CUDA max allocated **1,306MB**、max reserved **1,406MB**；MemAvailable 啟動前 4,395MB → 最低 **2,703MB**（降 1,692MB）；tegrastats RAM 3,244 → 最高 **4,714MB**（+1,470MB）；swap 沒有增加

### 5 步（03:36:05–03:39:02，`logs/m14/step5.log` `2858e79b…2cd`，`results/m14/step5.json` `6d666e51…691`）

| step | s/step | sft（Mac base 參考） | kl | gen_ce（Mac） | grad norm | lr |
|---:|---:|---|---:|---|---:|---:|
| 1 | 38.05 | 0.2613（0.2611） | 0.00159 | 4.912（4.914） | 0.677 | 1.0e-7 |
| 2 | 33.00 | 0.1794（0.1774） | 0.00261 | 5.568（5.565） | 1.457 | 2.76e-6 |
| 3 | 33.58 | 0.2346（0.2330） | 0.00219 | 4.914（4.914） | 1.268 | 5.42e-6 |
| 4 | 32.87 | 0.3802（0.3830） | 0.00403 | 5.551（5.540） | 2.021 | 8.08e-6 |
| 5 | 34.83 | 0.2437（0.2407） | 0.00182 | 5.208（5.217） | 0.898 | 1.074e-5 |

- 平均 **34.5 s/step**（2–5 步 33.6）。每步 SFT 部分 14.8–19.5s，KL 部分 17.8–18.3s。GPU `GR3D_FREQ` 大多 97–99%，瓶頸在 GPU。
- 記憶體：VmHWM **2,898MB**；CUDA max allocated **1,310MB**、max reserved **1,548MB**；MemAvailable 4,393 → 最低 **2,541MB**（降 1,852MB）；tegrastats RAM 3,186 → 最高 **4,933MB**（+1,747MB）；SwapFree 2,320 → 2,316MB。沒有觸發 1,000MB 的記憶體保護。
- LoRA 存檔（板，不同步）：`~/gemma4-qat/ckpt/m14_step5_lora.safetensors` 48,360,400 B，sha256 `7c534fe1fb87d1adb4e9504f26732db4aa8927086eca2c92c069404e3617548c`。鍵名與形狀同 M13 `lora_tree`，可給 Mac `m13_export.py` 使用。

## 5. 對照估計（誠實評估）

- 設計估計（§3.2）：尖峰約 1.9–2.6GB（含 0.4–0.8GB CUDA context）。
- 實測：系統層級占用（MemAvailable 下降）**1.69–1.85GB**，tegrastats +1.47–1.75GB，落在估計下緣或更低。程序 VmHWM **2.69–2.90GB**，比估計上緣高約 0.3GB。VmHWM 也計入 CUDA／cuBLAS 等共享函式庫的 file-backed 頁面，並非全部是本程序獨占的記憶體。依每一種量法，都在 3.5GB 預算內。
- 需要注意：
  1. RSS 與 CUDA reserved 逐步上升。SFT 快照時 RSS 2,386（step 1）→ 2,829MB（step 5），reserved 1,364 → 1,548MB。5 步看不出是否會停在某個高度，跑 185 步前要先跑 20–30 步確認。
  2. stderr 有 `NvMapMemAllocInternalTagged ... error 12`（parity 18 次、1 步 8 次、5 步 4 次）。程式沒有失敗，但表示 nvmap 配置曾經碰到 ENOMEM 後重試。原因未查。
  3. 數值與 MLX 不是逐位元相同（rel L2 約 1–2%），A 的初始化也不同，所以不能期待與 M13 曲線完全重合。
- 時間推估（依實測，未跑）：batch 1 跑 185 步 ≈ 185 × 34.5s ≈ **1.8 小時**。若照 M13（每步 4 筆 SFT＋1 筆 KL）≈ 4×15.4＋17.9 ≈ 79.5 s/step，185 步 ≈ **4.1 小時**（Mac M13 為 41.5 s/step、約 2.1 小時）。

## 6. 同步與 manifest

- 03:41 從 `board-lab` 執行 `./tools/sync_alife_private_pair.sh sync`：**ALL SYNC + VERIFY OK**（logs 28、eval 19、results 6、configs 2、tools 11、docs 7），之後 `verify`：**ALL VERIFY OK**。沒有用 `--delete`。
- 第一次 `sha256_manifest_verify.sh`（`20261202T034116`）顯示 **MISMATCH**：只差一個檔 `tools/m14/__pycache__/m14_optd_train.cpython-314.pyc`。這是我在 Mac 上執行 `py_compile` 時產生的，同步腳本預設略過 `__pycache__`。依「Mac 不刪檔」規則，沒有刪它，而是用 rsync 複製到板上。重跑後 **SHA256 OK 74 files（`20261202T034126`）**。
- 本段落定稿後會再跑一次 sync＋verify＋manifest，最終戳記寫在 `logs/m14/STATUS.md`。
- 板 `~/gemma4-qat/STATUS.txt` 已更新（不在同步清單）。`board-lab/logs/m14/STATUS.md` 有進度條。

## 7. 貢獻

| 代理人 | 項數 | 交付物 | 審查 | 逾期 |
|---|---:|---|---:|---:|
| Gemma4-QAT（GrokBot executor） | 8 | 讀規則、裝 venv＋wheel＋CUDA 驗證、Mac 教師預算、方案 D 訓練器、parity、1 步、5 步、同步／log | 自我數值核對（parity＋Mac 參考 loss） | 0 |
| Codex／Gemini | 0 | 本段未派工 | 0 | 0 |

未使用 AI CLI（codex／gemini-cli／agy／claude）、未使用 llama.cpp。
