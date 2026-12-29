// BOF Gemma4-QAT (Grok Bot)
# Gemma 4 E2B QAT（gemma.cpp SBS）

Gemma 4 E2B 的量化感知微調（QAT / LoRA-QAT）與 [gemma.cpp](https://github.com/google/gemma.cpp) SBS 打包實驗。目標是在現有 `gemma_native` 0.2.1 上，提供可載入、可正確回答的傳統中文／英文模型檔。本倉庫**不使用** llama.cpp，也不產生或依賴 GGUF。

**English.** Research tree for Gemma 4 E2B QAT and LoRA-QAT aimed at gemma.cpp SBS (not llama.cpp / GGUF). Code, milestone tools, plans, and measured logs are here. Model weights and `.sbs` files are **not** in this repository (GitHub’s file size limit is 2 GB; the recommended artifact is 2,622,554,112 bytes). M14 (2026-12-02) trained the same LoRA-QAT recipe on a Jetson Orin Nano Super 8 GB board; see the M14 section. See the recommended-artifact section and `docs/logs/` for measured numbers.

## 建議產物（不包含在本倉庫）

在工作機上的建議檔是 M13 的 envelope 蒸餾結果：

| 項目 | 值 |
|---|---|
| 檔名 | `out/m13/gemma4-e2b-ft185-q4emb.sbs` |
| 大小 | **2,622,554,112 B**（剛好是不改 stock binary、不裁詞表時的上限） |
| sha256 | `3a22d31303b2117f99b6b2cd16813eff427e85f88f2ee2c67efb05bb59891050` |
| 執行檔 | 現有 `gemma_native` 0.2.1（不必換 binary） |
| 驗證 | exact-grid verify PASS；480 次原生推論完成；記憶體高峰約 1.50 GB |

GitHub 單檔上限為 2 GB（Release 附件與 LFS 同限），因此權重與 SBS **不會**上傳。請從本機 `out/m13/` 使用，或依下方工具路徑自行重建。對照用的 `out/m13/gemma4-e2b-ft100-q4emb.sbs` 大小相同，sha256 為 `c45b3946709df3a0dc87f7e33cf249874eb2e33e35f6adc6be224261c6056ecb`。

M14（板端訓練，見下方里程碑）的對應檔同樣不在本倉庫，大小與 M13 相同：

| 項目 | 值 |
|---|---|
| 檔名 | `out/m14/gemma4-e2b-m14b185-q4emb.sbs` |
| 大小 | **2,622,554,112 B** |
| sha256 | `6bf07ac04ffedfda87e070b36b35596048b979f308674a2855a403b558151842` |
| 驗證 | exact-grid 匯出無損（max_abs_dequant_vs_train 0.0）；SBS verify PASS（Q4 block 145,223,680 個與 MLX bit-exact、bf16 292,131 個元素全等） |

超過 2 GB 單檔上限（M14 檔 2.44 GiB），所以和 ft185 一樣**不上傳**。

權重授權請遵守 [Gemma Terms of Use](https://ai.google.dev/gemma/terms)。

## 里程碑摘要（M8–M14，數字皆來自 `docs/logs` 實測）

細節與原始表格見 `docs/logs/` 與 `docs/Plan/`。以下不另推估。

### M8（2026-10-18）— 可合併 LoRA-QAT 與 zh-TW 蒸餾 SFT

- 日誌：[`docs/logs/2026-10-18_M8.md`](docs/logs/2026-10-18_M8.md)，工具：`docs/Plan/m8/tools/`
- MLX 上移植可合併 LoRA-QAT：`y = x·Q(W + s·AB)`，Q4_0 g32、STE；與 JAX minmax／block quant 逐 bit 一致。
- 匯出驗證無損，大小 **2.893 GB**。
- 思考關評測：遵從 50/50、知識 10/15、指令 15/15、亂碼 10/10、英文回覆 0、繁體 1.000。
- PPL 102.6／93.6（官方 QAT 47.2／40.3）。風格改善，但知識與 PPL 退化，不建議取代官方預設。

### M9（2026-10-18）— 資料清理與 KL-to-teacher

- 日誌：[`docs/logs/2026-10-18_M9.md`](docs/logs/2026-10-18_M9.md)，工具：`docs/Plan/m9/tools/`
- 目標：保留 M8 的 zh-TW 改善，PPL 增幅 ≤ 10%，知識 ≥ 官方 12/15。
- 選 step 100；打包 `out/m9/mlx-m9-g32exact` 無損（max_abs 0.0），**2,893,390,749 B**。
- 完整評測：PPL **47.19／40.34**（官方 47.17／40.27），知識 **12/15**，兩項目標達成。

### M10（2026-11-04）— 自建 compressed-tensors 與套件骨架

- 日誌：[`docs/logs/2026-11-04_M10.md`](docs/logs/2026-11-04_M10.md)
- 交付檔 `out/m10/m9-ct-g256`：**2,734,387,967 B（2.547 GiB）**，可被 transformers 載入。
- 同一套 M0 測資（wikitext 40,960／zh-TW 20,480 tokens）：m9ct PPL **47.01／40.67**，優於官方 mobile-ct **59.56／61.72**；對話知識 12/15、指令 15/15、亂碼 10/10。
- 新增 `src/g4qat` CLI／grid 測試骨架。重構階段 B／A 未開始。

### M11（2026-11-20）— 轉成 gemma.cpp SBS

- 日誌：[`docs/logs/2026-11-20_M11_sbs.md`](docs/logs/2026-11-20_M11_sbs.md)，工具：`docs/Plan/m11/tools/`（含 `sbs_io.py`、`m11_exact.py`）
- 轉換器可重現原網站 SBS（sha256 相同）。M9／M8 的 Q4_0 block 與 MLX 逐 bit 一致，verify PASS。
- M9／M8 SBS 皆為 **3,221,159,936 B**。
- 網站 profile、50 題（知識／指令／亂問題）：原檔 12／14／7，M9 11／15／10，M8 12／15／10。M9 在 native 將「國父」答成蔣介石（與 MLX 不同，屬運算數值路徑，權重已驗證相同）。

### M12（2026-11-20）— 嘗試壓到 2 GB 以下

- 日誌：[`docs/logs/2026-11-20_M12_sbs_2gb.md`](docs/logs/2026-11-20_M12_sbs_2gb.md)，工具：`docs/Plan/m12/tools/`；binary 差異：`docs/Plan/m12/raw/gemma_native_m12.diff`
- stock `gemma_native` 將詞表寫死為 262,144，在不改執行檔時最小為候選 A：**2,622,554,112 B**。
- 裁詞表到 154,624 並重編 binary 後，M8 版 **1,984,823,296 B（1.849 GiB）**，sha256 `e2b69b0a26c9e7575ddb8bafb4a4dc8e9c9d33ff9f140aaa63f6fe9962d07d4e`；事實題 19/22，國父可答對，但**必須**搭配自建 binary。Linux 版當時未實測。

### M13（2026-11-21）— 不改 binary，提升中英回答品質

- 日誌：[`docs/logs/2026-11-21_M13_quality.md`](docs/logs/2026-11-21_M13_quality.md)，工具：`docs/Plan/m13/tools/`
- 約束：沿用 stock binary、不裁詞表、大小 ≤ 2,622,554,112 B。
- 網站實際送的是 JSON envelope。在 M8 上做 envelope 蒸餾 LoRA-QAT（rank 8，lr 4e-5，185 steps）。建議 **ft185**（見上節）。

120 題（網站 profile；zh／60、en／60）與 50 題（知識／指令／亂問題）：

| 模型 | 裸問題 zh／en | 網站 envelope zh／en | 裸 p50 | envelope p50 |
|---|---|---|---|---|
| 原檔 | 48／59 | 37／55 | 12／14／7 | 10／14／8 |
| A-M8 | 49／60 | 38／56 | 10／15／10 | 7／14／9 |
| A-M9 | 48／60 | 36／57 | 11／14／9 | （未列於 ft 對照表） |
| ft100 | 48／60 | 45／55 | 10／15／10 | 11／14／9 |
| **ft185** | 46／59 | **48／56** | 9／15／10 | **11／15／10** |

envelope 下中文回答長度約從 A-M8 的 24 字回到約 105–108 字。英文在 envelope 下仍約 55–56/60，沒有提升。國父題不穩：ft185 只在 envelope 下答對、裸問題答成蔣介石；ft100 相反。濁水溪、左營、澎湖、孟浩然等題各版皆錯，屬 2B 模型知識上限。

### M14（2026-12-02）— 在 Jetson Orin Nano Super 上訓練同一套 LoRA-QAT

- 日誌：[`docs/logs/2026-12-02_board_lowmem_design.md`](docs/logs/2026-12-02_board_lowmem_design.md)、[`2026-12-02_board_optionD_microbench.md`](docs/logs/2026-12-02_board_optionD_microbench.md)、[`2026-12-02_board_optionD_stage1_stability.md`](docs/logs/2026-12-02_board_optionD_stage1_stability.md)、[`2026-12-02_board_optionD_stage2_3.md`](docs/logs/2026-12-02_board_optionD_stage2_3.md)、[`2026-12-02_board_optionD_stage4_plain.md`](docs/logs/2026-12-02_board_optionD_stage4_plain.md)、[`2026-12-02_board_optionD_stage4_envelope.md`](docs/logs/2026-12-02_board_optionD_stage4_envelope.md)；工具與原始紀錄：`docs/Plan/m14/`
- 板子：Jetson Orin Nano Super，7,619 MB 統一記憶體、zram swap 3,809 MB、CUDA 8.7；PyTorch 2.8.0（Jetson AI Lab cu126 wheel）。M13 在 Mac 上訓練尖峰 12.6–12.8 GB，裝不進板子；方案 D 改為分層串流（packed Q4 權重逐層載入、詞嵌與 PLE 逐列讀取、教師隱層由 Mac 預先算好），並逐層 checkpoint。
- 訓練：與 M13 相同的設定（rank 8、lr 4e-5、185 steps、每步 4 個 SFT 樣本＋1 個 KL、β=1、batch 順序 seed 0）。SFT 使用全長序列（最長 957 token，同 M13；截到 384 會讓 737 筆中 545 筆沒有 target），KL 的 gen_len 為 384。
- 實測（板端 185 步，2026-12-02 05:53:21–10:38:11，exit code 0）：平均 84.75 s/步；進程 VmHWM 3,033 MB、最低可用記憶體 2,197 MB、swap 幾乎不動（可用 swap 2,322 → 最低 2,316 MB）、無 CUDA OOM。對照 M13（Mac MLX，`out/m13/work/ft/train.log`）每步約 31–41 s（驗證步較長）。
- 驗證集 CE（板端 M14 ／ M13 Mac）：step 0 0.5256 ／ 0.5276；step 50 0.3800 ／ 0.3788；step 100 0.3584 ／ 0.3548；step 150 0.3585 ／ 0.3566；step 185 0.3548 ／ 0.3533。
- 匯出：沿用 `docs/Plan/m13/tools/m13_export.py`（未修改），無損；相對官方格點改變的 level 數 847,261（M13 ft185：884,260）。SBS 檔案資訊見上方「建議產物」下的 M14 表。

評測（板端，同一個 vanilla gemma.cpp CLI `bin/gemma`，thinking 關、greedy、`--seq_len 2048`、最多 256 token、2 threads；題目與評分為 M13 的 `m13_sets.py` 中 `ALL`＋`grade`，zh 60／en 60；M14 與 ft185 在同一個 CLI 下各跑一次）：

| 模型 | 裸問題 zh／en | 網站 envelope zh／en |
|---|---|---|
| M14（板端訓練，m14b185） | 47／60 | 48／57 |
| ft185（M13，同一板端 CLI） | 46／59 | 48／56 |

- 板端跑的 ft185 兩種模式的 120 筆答案，與 Mac `gemma_native` 的 M13 結果（`docs/Plan/m13/raw/set_ft185.jsonl`、`setenv_ft185.jsonl`）逐筆完全相同；因此板端 CLI 與 M13 的評測引擎對這組題目沒有差異。
- 與 ft185 的差異很小：裸問題多對 z01、z60、e44，答錯 z41；envelope 只多對 e26。差距在 1–2 題內，不能據此說 M14 品質顯著較好；其餘未答對題與 M13 相同（國父 z02、玉山 z03、濁水溪 z04、左營 z09、澎湖 z10 等）。
- 全部 480 次推論（四組 × 120 題）exit code 0、無空白或亂碼答案；板端 decode 約 1.9 tok/s，envelope 題平均 494 個 prompt token、每題約 54 s。
- envelope 版本使用網站實際送出的 JSON envelope；該檔不在本倉庫（見上）。評測原始答案在 `docs/Plan/m14/raw/board_eval/`（只含模型輸出與分數，不含 envelope 正文）。

## 如何重現

工作機是 Apple Silicon Mac（本專案在 M1 Max 64GB 上跑完）。長工作請寫 STATUS、顯示進度。規則：不用 llama.cpp／GGUF；不要改 `src/gemma`、`weights/`，也不要改網站套件 `Gemma4-Portable`。

1. 需要官方權重時，請依 Gemma Terms 自行取得（例如 `google/gemma-4-E2B-it-qat-q4_0-unquantized`），放到本機 `weights/`（已 gitignore）。
2. 上游 Gemma 函式庫：`bash scripts/fetch_upstream_gemma.sh`（commit `9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3`）。LoRA-QAT 改動用 `src/gemma-qat/`。
3. 早期 MLX／HF 腳本在倉庫根目錄，說明見 [`docs/README_initial_mlx.md`](docs/README_initial_mlx.md)。
4. 里程碑腳本：
   - M8／M9 訓練與匯出：`docs/Plan/m8/tools/`、`docs/Plan/m9/tools/`
   - compressed-tensors：`docs/Plan/m10/tools/`、`src/g4qat/`
   - SBS 轉換與 exact verify：`docs/Plan/m11/tools/`（`m11_convert.sh`、`m11_exact.py`、`sbs_io.py`）
   - 2.62 GB／裁詞表實驗：`docs/Plan/m12/tools/`
   - 品質微調與原生評測：`docs/Plan/m13/tools/`（`m13_pipeline.sh`、`m13_train.py`、`m13_build.sh`、`m13_native_eval.py`）
   - 板端（Jetson）訓練與評測：`docs/Plan/m14/tools/`（`m14_optd_train_v2.py` 訓練器、`m14_teacher_prep.py` 在 Mac 預算教師隱層、`m14_run.sh`／`m14_eval_run.sh` 啟動器、`m14_board_eval.py` 評測、`m14_build.sh` 為 `m13_build.sh` 的路徑複本）；板端評測需把 `docs/Plan/m13/tools/m13_sets.py` 複製到同一目錄
5. 網站格式評測用的 envelope 檔**不在**本倉庫（見 `docs/Plan/m13/raw/ENVELOPES_REDACTED.md`）。若有網站 scripts 的本機路徑，可用 `m13_envelopes.mjs` 自行產生。
6. `gemma_native` 0.2.1 與網站 runtime 不在本倉庫；請使用既有的 Gemma4-Portable 安裝。

## 目錄配置

```
.
├── README.md                 # 本文件
├── docs/
│   ├── logs/                 # 工作紀錄與索引（必讀）
│   ├── Plan/                 # 各里程碑計畫、工具、raw 評測
│   │   ├── m11/tools/        # SBS I/O 與 exact patch/verify
│   │   ├── m12/raw/gemma_native_m12.diff
│   │   ├── m13/tools/        # 品質微調與評測
│   │   └── m14/              # 板端（Jetson）訓練與評測：設計報告、tools、raw
│   └── README_initial_mlx.md # 專案初期的 MLX／HF 路線說明
├── src/
│   ├── g4qat/                # 套件骨架（CLI、grid、ct export）
│   ├── gemma/                # 上游指針；執行 scripts/fetch_upstream_gemma.sh
│   └── gemma-qat/            # 本專案的可合併 LoRA-QAT 改動
├── tools/                    # HF↔JAX 轉換、exact-grid 打包
├── qat_from_source/          # 早期 JAX QAT 實驗
├── scripts/fetch_upstream_gemma.sh
├── sample.jsonl
└── STATUS.txt                # 本次公開整理的進度（僅出現在整理用副本）
```

本機工作樹另外還有（皆不上傳）：`weights/`、`out/`（含建議 SBS）、虛擬環境。

## 授權 / License

- **本倉庫自行撰寫的程式與文件**：MIT License，著作權人 Lex Chien / XsOin（見根目錄 [`LICENSE`](LICENSE)）。
- **`src/gemma-qat/`**：修改自 [google-deepmind/gemma](https://github.com/google-deepmind/gemma)，維持 Apache License 2.0（見該目錄 [`LICENSE`](src/gemma-qat/LICENSE)）。
- **由 `scripts/fetch_upstream_gemma.sh` 取得的上游原始碼**，以及 **Gemma 模型權重**：各自適用其原本的授權與條款，且皆不包含在本倉庫中。權重須遵守 [Gemma Terms of Use](https://ai.google.dev/gemma/terms)。

**English.** Lex's own code and docs in this repository are MIT licensed, copyright Lex Chien / XsOin. `src/gemma-qat` is derived from google-deepmind/gemma and remains Apache-2.0. Upstream code fetched by `scripts/fetch_upstream_gemma.sh` and Gemma model weights follow their own licenses/terms and are not in this repository.

## 公開範圍與安全

上傳前已排除權重、SBS、LoRA checkpoint、教師隱層與訓練資料、虛擬環境、快取、tegrastats 原始取樣、大於 50 MB 的檔案，以及網站政策 envelope 正文。詳見 [`docs/logs/2026-11-22_github_publish.md`](docs/logs/2026-11-22_github_publish.md)。文件與腳本中的本機絕對路徑已改寫為 `~/`；指向網站專案的路徑改為 `$WEBSITE_ROOT`（重現時請設成自己的網站專案路徑），網站政策與對話格式的內部名稱改為 `site-policy`、`site-chat-v1`。

## 聯絡 / Contact

@LexChien - Lex Chien, XsOin Inc.

## 全專案紀錄規則 V2（2026-12-29 起生效）

依據 `29122026_Lex_全專案長期記憶提示詞V2_Log_SHA256_Logbook.md`（SHA-256：`ed60dc398f69473597e64ac82726270a88a8456c45ca3015994602ff28f7abc9`），自 2026-12-29 起適用於本專案所有主責智慧體與子智慧體。

- **目錄與三檔**：依 Asia/Taipei 日期，在 `docs/logs/YYYY-MM-DD/` 分開保存三份檔案。`Log.md` 只追加每次操作與智慧體行動，執行前記錄開始時間、執行者、目的、工作目錄、分支與版本、完整指令及 SHA-256，結束後追加結束時間、退出碼、結果、錯誤與異動檔案；`SHA256.md` 以程式碼區塊保存每筆完整指令原文及其 UTF-8 SHA-256（不含圍欄），並指回 `Log.md`；`Logbook.md` 在完成、暫停或交接前整理目標與起點、開發經過、遇到的問題、決策依據、修正方式、驗測結果、版本與交付、未解事項八節。
- **編號**：每個指令批次使用全專案唯一且連續的 C 編號（C001、C002……），三檔以同一編號互查；跨日、換人或重啟接續編號，重試另編新號。多人寫入時使用檔案鎖或單一寫入者。
- **開工前閱讀**：先讀本專案 `README.md`、`AGENTS.md`、長期記憶及現行計畫，再讀最近的 `Logbook.md` 與 `Log.md`，按 C 編號核對 `SHA256.md`；確認進度、授權與停止點後，在 `Log.md` 寫開工紀錄。
- **收尾驗收**：對照三檔、實際檔案與版本，逐筆重算指令 SHA-256，確認編號、筆數、原文、退出碼與摘要一致；發現漏記即補登，保留失敗與更正經過。
- **保密與舊紀錄**：不保存金鑰、密碼、權杖或其他機密；公開前先遮蔽敏感值。2026-12-29 以前的單檔日誌保留原文。

## 文件紀錄規則更新（2026-12-29 18:08 起生效）

依據 `29122026_AIWorkFramework_GrokBot_全專案文件紀錄規則更新.md`（SHA-256：`02bf37e52c7de6f4e3f8fd9bbb0843786dbf477a1d387ef36f92deed4e3aa804`），適用所有主責與子智慧體，並維持專案之間的資料、權限、待辦及停止點隔離。

1. **開工前閱讀**：先讀本案 README.md、AGENTS.md、長期記憶、最近的 Logbook.md 與 Log.md，按 C 編號查 SHA256.md，核對版本、授權及未結事項。
2. **Log.md**：只追加逐筆操作及智慧體執行紀錄，記錄時間、執行者、派工、原始指令、工作目錄、退出碼、錯誤、重試、公開回報與 SHA-256。每個指令批次使用唯一 C 編號；重試另編新號；未取得退出碼標「未查到」。
3. **SHA256.md**：保留每筆完整指令、多行腳本及雜湊，可按 C 編號回查 Log.md。兩檔先遮蔽敏感值，並核對相同的 UTF-8 原文。
4. **Logbook.md**：完成、暫停或交接前，以 C 編號整理開發經過、問題、決策依據、修正、驗測結果及未解事項；主責者核對三檔與子智慧體紀錄。
5. **目錄與保留**：日誌依日期放在 `docs/logs/YYYY-MM-DD/`。舊紀錄保留原文，不建立只差大小寫的重複檔；沿用現有授權，不得因此恢復停案或開啟實盤。
6. **文件首尾與命名**：每個文件第一行寫 `// BOF {AI model name}`，最後一行寫 `// EOF {AI model name}`；本助理使用 `Gemma4-QAT (Grok Bot)`。除固定檔名 Log.md、SHA256.md、Logbook.md 外，新文件命名為 `{ddmmyyyy}_{AI NAME}_{Model}_{title}.md`，例如 `29122026_Gemma4-QAT_GrokBot_標題.md`。已有 README.md、AGENTS.md 等固定入口保留原檔名。

// EOF Gemma4-QAT (Grok Bot)
