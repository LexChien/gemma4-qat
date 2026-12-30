// BOF Gemma4-QAT (Grok Bot)
# Gemma4-Neo 架構圖文說明

- 撰寫日期：2026-12-30（Asia/Taipei）
- 撰寫者：Gemma4-QAT（Grok Bot）
- 依據：根目錄 [架構企劃.md](../架構企劃.md)（v3.1）、`src/g4qat` 0.3.0、`native/` 原始碼、各模型的 `config.json` 與 safetensors 標頭，以及 2026-12-26、2026-12-29 的驗證紀錄。
- 本次只讀取程式、設定與紀錄，並重新計算產物雜湊，沒有重新訓練或重新推論。無法由現有資料證實的內容標為「未驗證」。層編號從 L0 起算。

## 1. 總覽與目標

Gemma4-Neo 以乾淨的官方 Gemma 4 E2B QAT 母片為起點，縮減逐層嵌入（Per-Layer Embedding，PLE），再用蒸餾恢復品質，最後由自建的 C++ 引擎提供推論服務。目前主線是 **neo_a M16.1 e1（step 490）**，不裁剪 MLP。

| 項目 | 內容 |
|---|---|
| 尺寸目標 | `架構企劃.md` 將 .sbs（含 C++ 執行檔）目標設在 2.0–2.5 GB。乾淨母片 SBS 為 2,622,554,112 B（2.623 GB）；neo_a e1 為 2,275,803,136 B（2.276 GB），減少 346,750,976 B |
| 保留項目 | 完整詞表 262,144、35 層、主幹寬度 1536、注意力維度；neo_a 另保留全部 MLP 維度 |
| 品質目標 | M16 驗收指標為 PPL 增幅 ≤ +3%，且「玉山」「孫中山」等指標題在 Plain 與 Envelope 都正確。e1 於 2026-12-29 重測的 PPL 為 WikiText 100.580（乾淨母片 96.989）、zh_TW 41.029（乾淨母片 38.852），尚未達標；C++「國父」仍答錯 |
| 量化 | 4-bit，每 32 個權重一組（Q4_0 g32）；訓練時加入 INT8 活化模擬（W4A8 STE） |
| 限制 | 不使用 llama.cpp／GGUF，不使用 mlx_lm；不修改唯讀原始目錄 `src/gemma/`、`weights/` 與既有線上包 `Gemma4-Portable` |

## 2. 管線流程

```mermaid
flowchart TD
    OFF["官方 QAT 權重<br/>weights/gemma-4-E2B-it-qat-q4_0-unquantized（唯讀）"] --> CLEAN["乾淨官方 QAT 母片<br/>out/canonical/clean-qat-g32exact<br/>PLE 256"]
    CLEAN --> SEL["PLE 座標軸遴選 256 → 192<br/>build_neo.py<br/>保留分數占比 76.48%"]
    SEL --> A["neo_a 主線<br/>不裁 MLP"]
    SEL --> B["neo_b 實驗組<br/>L15–L29 MLP 12288 → 9216"]
    B --> BX["輸出重複亂碼<br/>不採用"]
    CLEAN -->|教師| TC["預先快取教師最終隱藏狀態<br/>200 筆"]
    A --> TR["QAT-v2 蒸餾<br/>276 個 Q4Linear = 205 Decoder + 71 PLE<br/>14,200,512 個可訓練參數"]
    TC --> TR
    TR --> M16["M16 step 100"]
    M16 -->|續訓| E1["M16.1 e1 step 490"]
    E1 --> EX["LoRA 合併回固定 Q4 格點<br/>export_neo_pack<br/>匯出往返誤差 max_err = 0"]
    EX --> PK["gemma_neo_pack<br/>轉成 BlobStore V2"]
    TOK["參考 SBS 中的 tokenizer"] --> PK
    PK --> SBS["e1 .sbs<br/>2,275,803,136 B"]
    SBS --> SV["C++ gemma_neo --serve"]
```

### 2.1 PLE 與 MLP 手術

`surgery/build_neo.py` 對 35 層選出同一組 192 個 PLE 座標。計算時取 PLE 嵌入表的前 65,536 列估計嵌入 RMS。實際程式的評分是：

```text
score[c] = Σ_l ||W_proj[l][:, c]|| × sqrt(||W_gate[l][c, :]|| × (PLE_rms[l, c] + PLP_rms[l, c] × |norm[c]|))
```

程式開頭的說明文字省略了其中的 `|norm[c]|`，上式以實際執行的計算為準。76.48%（`0.7647668820701299`）是保留座標的分數總和占全部 256 個座標分數總和的比例。

| 階段 | 實際設定 |
|---|---|
| M16 | 從 `neo-a-2.28g-init` 開始，結束於 step 100。M16 訓練紀錄的參數：batch 2、lr 5e-5、LoRA rank 8、PLE rank 16、scale 2.0、beta 2.0、a8_ste=true |
| M16.1 | 從 `step_000100` 續訓至 step 490。紀錄參數：batch 2、lr 4e-5、warmup 12、gen-len 256、beta 2.5，每 50 步存檔與驗證 |
| 蒸餾資料 | `docs/Plan/m9/raw/`：`sft_train.jsonl` 981 筆、`sft_valid.jsonl` 51 筆、`general.jsonl` 800 筆。教師為乾淨母片，快取 200 筆最終隱藏狀態並循環使用 |
| 訓練方式 | 每次只送 1 筆資料（micro-batch 1），累積整個 batch 的梯度；另加 1 段教師序列計算 KL。AdamW。實際分塊計算輸出層的長度是 64 個 token |
| 匯出 | 固定原本的每組 scale，合併後四捨五入到 −8…7 的 Q4 格點，再將寫入用的打包結果反量化，與合併權重量化後的 bf16 值比較，誤差必須為 0 |

「無損匯出」只指**匯出時把訓練中使用的量化權重原樣寫入檔案**。PLE 縮減與 MLP 剪枝本身會損失資訊。M16 的 2026-12-26 查核記錄原命令匯出時發生 TypeError，修改後又遇到 bf16 捨入造成的 assert，改為 bf16 對 bf16 比較後匯出成功；M16.1 記錄 `n_merged=276`、`max_err=0.0`。

## 3. 模型結構

### 3.1 三個版本的設定

| 設定 | 乾淨母片 | neo_a（init、M16、e1） | neo_b |
|---|---|---|---|
| 目錄 | `out/canonical/clean-qat-g32exact` | `out/neo/neo-a-2.28g-*` | `out/neo/neo-2.16g-init` |
| 層數／主幹／詞表 | 35／1536／262,144 | 同左 | 同左 |
| PLE 維度 | 256 | **192** | **192** |
| L0–L14 MLP | 6144 | 6144 | 6144 |
| L15–L29 MLP | 12288 | 12288 | **9216** |
| L30–L34 MLP | 12288 | 12288 | 12288 |
| 注意力頭 | 8 個 Q 頭、1 個 KV 頭 | 同左 | 同左 |
| 全域注意力層 | L4、L9、L14、L19、L24、L29、L34，head dim 512 | 同左 | 同左 |
| 局部注意力層 | 其餘 28 層，head dim 256，視窗 512 | 同左 | 同左 |
| KV 共享 | L15–L34 共 20 層 | 同左 | 同左 |
| 輸出 | tied embedding，softcap 30.0 | 同左 | 同左 |

乾淨母片的 `config.json` 沒有 `layer_intermediate_sizes`； `model.py` 依 `intermediate_size=6144` 與 `use_double_wide_mlp=true` 推得 L15–L34 為 12288，safetensors 標頭中的實際形狀也一致。

### 3.2 單層與 KV 共享

```mermaid
flowchart TD
    ID["輸入 token ids"] --> EMB["embed_tokens<br/>262144 × 1536"]
    ID --> PT["embed_tokens_per_layer<br/>每層每 token 192 維（原 256）"]
    EMB --> X0["x = embedding × sqrt(1536)"]
    X0 --> PLP["per_layer_model_projection<br/>1536 → 35 × 192"]
    PLP --> MIX["pli = (RMSNorm(投影) + PLE 嵌入) / sqrt(2)"]
    PT --> MIX
    X0 --> ATT["RMSNorm → 注意力 → RMSNorm → 加回殘差"]
    ATT --> MLP["RMSNorm → GeGLU MLP<br/>down(gelu(gate(h)) × up(h))<br/>→ RMSNorm → 加回殘差"]
    MLP --> GATE["gelu(x · W_gate) × pli<br/>逐座標相乘，192 維"]
    MIX --> GATE
    GATE --> PP["per_layer_projection 192 → 1536<br/>→ RMSNorm → 加回殘差"]
    PP --> SC["× layer_scalar → 下一層<br/>共 35 層"]
    SC --> OUT["最終 RMSNorm → tied embedding 輸出 262144<br/>→ 30 × tanh(logits / 30)"]
    KV13["L13 局部層的 K、V"] -.-> SHARE1["L15–L34 的局部層<br/>只計算 Q"]
    KV14["L14 全域層的 K、V"] -.-> SHARE2["L19、L24、L29、L34<br/>只計算 Q"]
```

- L0–L14 自行計算 K、V，並使用 `q_norm`、`k_norm`。L15–L34 直接沿用來源層的 K、V，沒有自己的 `k_proj`、`v_proj`、`k_norm`。
- 局部 RoPE 的 theta 為 10000；全域 RoPE 的 theta 為 1000000，只旋轉 head dim 512 中的 128 維。
- 乾淨母片的 MLX pack 本來就已移除 L15–L34 未使用的 K/V。兩者的差異在 **SBS 打包**：e2b 格式會為共享層補寫全零 K/V 與 `key_norm`；Neo 格式只寫 Q，也不寫共享層的 `key_norm`。

### 3.3 與乾淨母片相比改變的張量

2026-12-30 C067 讀取的四個 MLX pack（乾淨母片、neo_a 訓練前、neo_b、e1）都有 1,096 個 safetensors 項目。下表為邏輯維度（safetensors 中的 Q4 權重以每個 uint32 存 8 個 4-bit 值）。

| 張量 | 乾淨母片 | neo_a | neo_b | 處理方式 |
|---|---|---|---|---|
| `embed_tokens_per_layer` | [262144, 8960] | [262144, 6720] | 同 neo_a | 取 192 個座標，乘 sqrt(256/192) 後重新量化 |
| `per_layer_model_projection` | [8960, 1536] | [6720, 1536] | 同 neo_a | 直接切取原 Q4 列；訓練時加 LoRA |
| `per_layer_projection_norm` | [256] | [192] | 同 neo_a | 切取；訓練時更新 |
| `per_layer_input_gate` × 35 | [256, 1536] | [192, 1536] | 同 neo_a | 直接切取原 Q4 列；訓練時加 LoRA |
| `per_layer_projection` × 35 | [1536, 256] | [1536, 192] | 同 neo_a | 切取欄後重新量化；訓練時加 LoRA |
| `mlp.gate_proj`、`mlp.up_proj`、`mlp.down_proj`，L15–L29 | 寬度 12288 | 寬度 12288 | 寬度 9216 | neo_b 切取 gate／up 的原 Q4 列，down 重新量化；評分只用權重本身 |
| 注意力與 MLP 的其他線性層 | — | 形狀不變 | 形狀不變 | neo_a／neo_b 初始手術直接複製；neo_a 訓練時加 LoRA |
| `post_per_layer_input_norm` × 35 | [1536] | [1536] | [1536] | 訓練時可更新 |
| `embed_tokens`、最終 norm | — | 不變 | 不變 | 不在 QAT-LoRA 範圍內 |

LoRA 數量可由模型結構算出：L0–L14 每層 7 個 Decoder 線性層（q、k、v、o、gate、up、down），L15–L34 每層 5 個（q、o、gate、up、down），合計 15×7 + 20×5 = 205。PLE 為 35×2 + 1 = 71。Decoder 使用 rank 8，PLE 使用 rank 16，並固定原本的 Q4 scale。step 490 檢查點的標頭顯示 276 個 LoRA 模組，可訓練參數共 14,200,512，其中包含 36 個 PLE 相關 norm。M16 查核記錄匯出後有 219 個權重張量與 36 個 norm 發生變動。

## 4. 程式模組與檔案對照

```mermaid
flowchart LR
    CLI["src/g4qat/cli.py"] --> SPEC["config/model_spec.py<br/>e2b、neo_a、neo_b"]
    CLI --> SUR["surgery/build_neo.py"]
    SPEC --> SUR
    IO["io/pack_stream.py<br/>grid.py"] --> SUR
    SUR --> MLX["engines/mlx_native/model.py"]
    MLX --> TRAIN["engines/mlx_native/trainer.py<br/>訓練與 export_neo_pack"]
    IO --> TRAIN
    TRAIN --> PACK["native/src/gemma-native/gemma_neo_pack.cc"]
    CLI --> PACK
    PACK --> CORE["native/src/gemma.cpp<br/>configs、tensor_info、weights"]
    BUILD["native/build_mac.sh"] --> NEO
    NEO["gemma_neo<br/>main.cc + neo_http.h"] --> EXEC["executor.cc + state.cc"]
    EXEC --> CORE
    BENCH["eval/neo_bench120.py"] -->|HTTP| NEO
    MISS["規劃但未實作或缺檔<br/>torch_stream、LSQ、MADV_RANDOM<br/>ple_svd.py、mlp_prune.py"] -.-> SPEC
    classDef missing stroke-dasharray: 5 5
    class MISS missing
```

| 路徑 | 作用 |
|---|---|
| `src/g4qat/__init__.py`、`pyproject.toml` | 套件版本 0.3.0。部分檔案開頭註解寫 v3.0，指的是企劃版本 |
| `src/g4qat/config/model_spec.py` | `NeoModelSpec`、預設、`QuantSpec`、`TrainSpec` |
| `src/g4qat/surgery/build_neo.py` | PLE 與 MLP 結構剪枝，寫出 `surgery_report.json` |
| `src/g4qat/io/pack_stream.py`、`grid.py` | `os.pread` 串流讀寫 safetensors；Q4 打包與格點運算 |
| `src/g4qat/engines/mlx_native/model.py` | Native MLX 前向、W4A8 模擬、greedy 生成 |
| `src/g4qat/engines/mlx_native/trainer.py` | 教師快取、QAT-v2、檢查點、合併匯出 |
| `src/g4qat/eval/neo_bench120.py` | 啟動 C++ 服務，逐題評分並記錄 RSS。題目與評分來自 `docs/Plan/m13/tools/m13_sets.py` |
| `src/g4qat/cli.py` | `version`、`surgery`、`pack-sbs`、`serve` 及舊評測指令。訓練器直接以 `python -m g4qat.engines.mlx_native.trainer` 執行 |
| `src/g4qat/export/ct.py`、`eval/hf.py`、`ct_compat.py` | compressed-tensors 匯出與 Hugging Face 評測，不在 Neo 主線中；`export_ct.py`、`hf_eval.py` 是相容入口 |
| `src/g4qat/tests/` | grid、CLI、import、Neo spec 測試 |
| `native/build_mac.sh`、`native/src/gemma-native/CMakeLists.txt` | 建置 Mac 版 `gemma_neo` 與 `gemma_neo_pack` |
| `native/src/gemma-native/gemma_neo_pack.cc` | 將 MLX Q4 轉成 gemma.cpp 的每組 18 bytes 格式（2 bytes scale + 16 bytes 資料），寫入 config、tokenizer、權重與目錄 |
| `native/src/gemma-native/main.cc`、`neo_http.h`、`executor.cc`、`state.cc` | 命令列、HTTP API、推論執行、SQLite 會話儲存 |
| `native/src/gemma.cpp/gemma/configs.cc`、`tensor_info.cc`、`weights.cc`、`weights.h` | `GEMMA4_NEO_LM` 設定（ple_dim 192、final_cap 30）、共享層張量登錄與載入 |

打包與載入的修正：neo 的共享層沒有 `key_norm`，原執行檔載入時會中止並顯示 `Tensor key_norm_15 is required`。2026-12-26 查核時，`native/src/gemma.cpp/gemma/weights.h` 第 455 行把不存在的 `kNone` 改為 `kMaybeRead`，重新編譯後兩種 SBS 都能載入。

| 規劃項目 | 目前狀態 |
|---|---|
| `ple_svd.py`、`mlp_prune.py` | 不存在；相關功能合併在 `surgery/build_neo.py`，且未採用 SVD |
| 可學習的 Q4 scale（LSQ） | 未實作；`model_spec.py` 雖有 `learnable_scale_on_surgery_layers`，訓練器全程固定 scale |
| `torch_stream` 串流訓練 | 未實作 |
| Lazy PLE Paging（`MADV_RANDOM`） | 在 `native/src/gemma-native` 與 `native/src/gemma.cpp` 的 gemma、io 目錄中未找到 |
| `g4qat.mlx`、`g4qat.jax`、`g4qat.data`、獨立 `serve/` | 前三個只有占位的 `__init__.py`；沒有 `serve/`，服務由 C++ 提供 |
| 備用版 Neo-2.12G、M19 SDK 範例 | 僅見於企劃；實作狀態未驗證 |

## 5. C++ 推論服務

```mermaid
flowchart TD
    WEB["Web／App 用戶端"] --> HTTP["HTTP 服務 neo_http.h<br/>預設 127.0.0.1:8080<br/>請求上限 128 KiB<br/>可選 Bearer 驗證與 CORS"]
    SITE["網站後端"] --> ND["--ndjson<br/>stdin／stdout，有界佇列，單一 worker"]
    ONE["單次命令列"] --> CLI2["--prompt 或 --operation"]
    HTTP --> CHAT["POST /v1/chat/completions<br/>JSON，或 stream=true 的 SSE"]
    HTTP --> SES["POST /v1/sessions/:id/chat<br/>GET /v1/sessions/:id/history<br/>POST /v1/sessions/:id/reset<br/>POST /v1/sessions/:id/cancel"]
    HTTP --> INFO["GET /v1/health、/health<br/>GET /v1/models"]
    CHAT --> MU["exec_mu<br/>推論請求逐一執行"]
    SES -->|chat、history、reset| MU
    MU --> EX["Executor<br/>executor.cc"]
    ND --> EX
    CLI2 --> EX
    EX --> DB["state.cc SQLite<br/>sessions 與 turns<br/>預設記憶體資料庫<br/>指定 --state 才寫入磁碟"]
    EX --> GEM["gemma.cpp<br/>載入 SBS<br/>預設 2 threads、context 2048"]
    GEM --> SSE["SSE：text/event-stream<br/>逐段 data，最後 data: [DONE]"]
    SSE --> WEB
```

| 項目 | 原始碼中的行為 |
|---|---|
| 啟動 | `gemma_neo --weights FILE.sbs --serve 127.0.0.1:PORT --threads 2 --context 2048 --prefill 32 --output 256` |
| 預設值 | `native.h`：threads 2、context 2048、output 256、prefill 32、deadline 30000 ms、快取開啟。threads 只允許 1 或 2；context 允許 128–8192 且為 32 的倍數 |
| 解碼 | `executor.cc` 固定 temperature 0、top_k 1，即 greedy |
| OpenAI 相容對話 | 將 system、user、assistant 訊息串成單一 prompt。預設每次建立暫時會話；可用 `x_gemma.session_id` 指定會話 |
| SSE | 以 `text/event-stream` 分段送出，結束時送 `data: [DONE]`。目前 SSE 只見於 `/v1/chat/completions`；`/v1/sessions/:id/chat` 回傳單一 JSON |
| 會話 | 保存歷史 token 與問答，支援 `expected_revision`，版本衝突回傳 409。完整歷史加上輸出預留超過 context 時直接報錯，不截掉舊內容 |
| KV 快取 | 會話識別與前綴相符時沿用前綴快取 |
| 驗證 | 只有設定 `--api-key-env` 且該環境變數有值才啟用 Bearer 驗證；健康檢查不要求驗證。企劃寫的參數名是 `--cors-origins`，實際程式是 `--cors-origin` |

## 6. 產物

下表大小與 SHA-256 於 2026-12-30 重新計算（C067），與先前紀錄一致。這些大型檔案與執行檔不上傳公開倉庫。

| 產物 | 路徑 | 位元組 | SHA-256 |
|---|---|---:|---|
| 乾淨母片 SBS | `out/canonical/gemma4-e2b-qat-clean-q4emb.sbs` | 2,622,554,112 | `a48fb0da1fca6cf514b46587236feeca487296986d57ac3bbd7796411c3228f1` |
| neo_b SBS | `out/neo/gemma4-neo-2.16g-init.sbs` | 2,156,396,544 | `31375225f1132bd539c3e54bc0a4158b39b68de5b2c06b473182135b01a33ac1` |
| neo_a M16 step 100 SBS | `out/neo/gemma4-neo-a-2.28g-qatv2.sbs` | 2,275,803,136 | `86666bb27ea3994f1abef1ab37f71e9ab8cc49f3f0f3ad62c9950f1ea16c0977` |
| neo_a M16.1 e1 step 490 SBS | `out/neo/gemma4-neo-a-2.28g-qatv2-e1.sbs` | 2,275,803,136 | `1d1e93e1d52f42cde966411911403008292f0c6a7f2264621a4f07a931f23175` |
| 乾淨母片 MLX | `out/canonical/clean-qat-g32exact/model.safetensors` | 2,893,390,749 | `3d908a7b67d86b776de0d9ecb359538758b6ef4d5abad41b8db8c8e4fb486970` |
| neo_b MLX | `out/neo/neo-2.16g-init/model.safetensors` | 2,387,228,390 | `fd94d0c7905049da5fefee3235374f2721541ead2dc4d3553396c6a1e9fd2d6b` |
| neo_a 訓練前 MLX | `out/neo/neo-a-2.28g-init/model.safetensors` | 2,519,938,878 | `c9cd3732b64c6bc301b0b66a7f86c5ca4e320593024da8784323ac2af8dcd7d8` |
| neo_a M16 MLX | `out/neo/neo-a-2.28g-qatv2/model.safetensors` | 2,519,938,878 | `d9c4d773b9ee9017d2cc7b1233021ac5b3ef51f5fcba19389e3b398a2b5f5d94` |
| neo_a e1 MLX | `out/neo/neo-a-2.28g-qatv2-e1/model.safetensors` | 2,519,938,878 | `fe0bc69a5793b8b5bccaf02caf0ee33680df73dd3eb64ecc7552a0148cf67259` |
| C++ 服務執行檔 | `native/bin/mac/gemma_neo` | 8,220,760 | `003f871f3f226748e5cb36c508d1ec1d75754749a60c4450c5161c37f64c6a55` |
| C++ 打包執行檔 | `native/bin/mac/gemma_neo_pack` | 493,296 | `28c6ea3e729678d1a651c21d59efde4746d92f1bfe9773a0e8b504a31b31b9e9` |

## 7. 實測結果

日期皆為 Asia/Taipei。C++ 測試使用 `gemma_neo`。

### 7.1 加 BOS 的 PPL

Native MLX，`a8_ste=False`，context 512，每種語料 12×511 = 6132 個目標 token，BOS=2。樣本與 M0 的量法不同，只用於同表互比。

| 模型 | WikiText | zh_TW | 執行日期與來源 |
|---|---:|---:|---|
| 乾淨母片 | 96.989 | 38.852 | 2026-12-26 M16 查核；2026-12-29 重驗相同 |
| neo_a 訓練前 | 122.034 | 110.566 | 2026-12-26 M16 查核 |
| neo_a M16 step 100 | 108.813 | 40.936 | 2026-12-26 M16 查核 |
| neo_a e1 step 490 | 100.580 | 41.029 | 2026-12-29 重驗（C041） |
| neo_b | 未驗證 | 未驗證 | 所讀驗證紀錄沒有此數值 |

### 7.2 C++ 六題測試

不同日期的部分題目措辭不同，只比較同一列所屬的同一次測試較可靠。

| 日期 | 模型 | 結果 | 閒置 RSS（KB） | 推論後 RSS（KB） |
|---|---|---|---:|---:|
| 2026-12-26 凌晨 | neo_b | 多題重複亂碼 | 256,192 | 未驗證 |
| 2026-12-26 01:52 | neo_a 診斷版 | 六題通順；17×23 答 399 | 267,488 | 1,447,888 |
| 2026-12-26 03:30 | 乾淨母片 | 5/6，日月潭答花蓮縣 | 267,248 | 1,481,552 |
| 2026-12-26 03:30 | neo_a 訓練前 | 4/6 | 259,552 | 1,484,048 |
| 2026-12-26 03:30 | neo_a M16 | 4/6，國父與日月潭錯 | 263,536 | 1,475,024 |
| 2026-12-29 | neo_a e1 | 5/6，只有國父答蔣介石 | 261,648 | 1,462,640 |

2026-12-29 e1 六題的 decode 速度為 **5.944–9.614 tok/s**。2026-12-26 M16.1 原紀錄寫 8.8–9.7 tok/s、閒置 267,792 KB、推論後 1,469,824 KB，與重驗不同，主表採用重驗值。

### 7.3 120 題 Plain 與 Envelope

2026-12-29 重驗：`--threads 2 --context 2048 --prefill 32 --output 256`，greedy。每種模式為中文 60 題加英文 60 題。

| 模型 | 模式 | 中文 | 英文 | 總分 | 閒置 RSS | 跑後 RSS | decode tok/s 範圍 | 平均 tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| e1 | Plain | 46/60 | 58/60 | **104/120** | 248,896 KB | 1,464 MiB（日誌） | 5.74–9.88 | 9.46 |
| 乾淨母片 | Plain | 47/60 | 60/60 | **107/120** | 267,296 KB | 1,527,584 KB | 4.55–9.98 | 9.42 |
| e1 | Envelope | 36/60 | 55/60 | **91/120** | 260,272 KB | 1,503,104 KB | 0.00–9.50 | 8.81 |
| 乾淨母片 | Envelope | 35/60 | 59/60 | **94/120** | 250,384 KB | 1,511,808 KB | 6.76–9.55 | 8.97 |

- 四項總分與 2026-12-26 M18-A 原紀錄相同。Plain 兩個模型逐題答案差異都是 0/120。Envelope 只有 e1 的 z45 文字不同，兩次都判錯；該題在重驗中生成 0 個 token，記錄速度為 0。排除該題後，e1 Envelope 的最低值為 4.06 tok/s。
- 平均速度只計算大於 0 的紀錄，與 `neo_bench120.py` 相同。e1 Plain 的摘要檔後來被同一標籤的 Envelope 執行覆寫，因此跑後 RSS 取自 C042 日誌。

## 8. 已知問題與未驗證事項

| 項目 | 紀錄顯示的內容 |
|---|---|
| neo_b 亂碼 | 2026-12-26 查核中，只縮減 PLE 的 neo_a 輸出通順但事實退化；再裁剪 L15–L29 MLP 的 neo_b 出現重複亂碼。該查核判定 MLP 剪枝是主因。neo_b 經完整蒸餾後的表現未驗證 |
| 稠密 SVD 未採用 | 2026-12-26 查核記錄：手術由 SVD 版改為逐座標版；SVD 版及其 83.85% 沒有留存檔案，無法驗證。現行 `架構企劃.md` 寫到稠密正交 SVD 旋轉會破壞 `gelu` 與 `pli` 的座標對齊，這是企劃書的解釋，原 SVD 實驗本身仍未驗證 |
| 日月潭跨引擎差異 | 2026-12-29，乾淨母片對兩種問法，C++ 都答花蓮縣；MLX 在 `a8_ste=False` 與 `True` 都答南投縣。這次結果不支持 W4A8 是原因，實際原因未驗證。較早的 2026-12-26 M16 查核曾記錄切換 `a8_ste` 會改變乾淨母片答案，兩次紀錄不一致 |
| 其他跨引擎差異 | 2026-12-26 訓練前 neo_a 的 17×23，MLX 答 391，C++ 答 399。Python 與 C++ 前向 logits 的一致性依企劃尚未驗收 |
| step 0 驗證損失 | 原紀錄的 step 0 `val_sft=0.9852` 沒有對應的 checkpoint json，無法由此證實。訓練器在 step 0 只印出評估結果，沒有存檔 |
| 訓練輸出 | 2026-12-29 未找到 M16.1 訓練 stdout 檔。M16.1 的總耗時 2h43m21s 與峰值記憶體 18.2 GB 視為未驗證 |
| MLX 六題 | M16.1 宣稱 e1 的 Native MLX 六題與 C++ 逐字一致；2026-12-29 未重跑，未驗證 |
| 匯出與檢查點 | e1 匯出的是 step 490（0.6628），不是驗證損失最低的 step 350（0.6619）。訓練器結束時匯出當下的模型 |
| 啟動警告 | 載入 Neo SBS 時會出現 `Detected model gemma4-2b-lm-it does not match config gemma4-neo-lm-it`；2026-12-26 紀錄寫明不影響載入與回答 |
| 預設值風險 | `build_neo.py`、`gemma_neo_pack` 與 C++ 的 Neo 預設設定都是 neo_b；重建主線時必須明確指定 `--preset neo_a`。評測工具 `--threads` 預設為 4，但 C++ 服務只允許 1 或 2，因此必須傳入 `--threads 2` |
| 文件與程式差異 | `surgery/build_neo.py` 開頭稱 `per_layer_projection_norm` 切取後完全不變，查核紀錄指出 RMSNorm 改在 192 維計算後的尺度是否不變未經驗證。`trainer.py` 開頭寫 C=128，實際訓練使用 C=64。`src/g4qat/README.md` 仍寫自寫 MLX 模型與訓練迴圈尚未實作、`io/` 是占位，與現況不符 |
| 評測摘要覆寫 | `neo_bench120.py` 寫入 `summary_{tag}.json`，同一標籤後跑的模式會覆寫先前摘要 |
| 未完成的規劃 | 第 4 節列出的 LSQ、torch_stream、MADV_RANDOM；Jetson 板端量測；M17 的思考內容分流；M18 的併發壓測；M19 SDK。HTTP 原始碼中未見 `reasoning_content` 欄位。這些項目的效能目標未驗證 |

## 參考紀錄

- [2026-12-26_neo_verification.md](logs/2026-12-26_neo_verification.md)
- [2026-12-26_m16_verification.md](logs/2026-12-26_m16_verification.md)
- [2026-12-26_M16_1_neo_a_epoch1.md](logs/2026-12-26_M16_1_neo_a_epoch1.md)
- [2026-12-26_M18A_bench120.md](logs/2026-12-26_M18A_bench120.md)
- [2026-12-29 獨立重驗](logs/29122026_Gemma4-QAT_GrokBot_M16_1_M18A_獨立重驗.md)

// EOF Gemma4-QAT (Grok Bot)
