# 2026-12-02 Jetson 板遷移與 ft185 冒煙測試

- 作者：Gemma4-QAT (GrokBot executor)
- 時間：2026-12-02 01:17–01:58 Asia/Taipei
- Lex 指令（經 CSDN 協作轉達，01:16）：「gemma4 qat 也應該移來板子」
- 未 git commit／push
- 未修改 Mac 上的 `src/gemma`、`weights/`、Gemma4-Portable，也未碰 ALife 程式、`~/venvs/cell_sim`、ALife 資料、`~/csdn-lab`
- 讀取規則：`<framework>/doc/GLOBAL_STANDING_RULES.md` v14，sha256 `e69c005701c8d063aafa6e31cebdf112e22df38ff4eaca923f63fdd3b7e1b83a`

## 1. 板子與專案區

- SSH：`jetson-board`（<lan-ip>，user lexchien，key `<ssh-key>`）
- 專案區（新建，與 ALife／CSDN 分開）：`~/gemma4-qat/{models,src,logs,eval,results,configs,tools,docs,build,bin}`
- 冒煙前確認：無 cell_sim／ALife 模擬行程

## 2. 複製的檔案（路徑＋SHA-256）

推薦模型為 M13 **ft185**（見 `docs/logs/2026-11-21_M13_quality.md`）。

| 檔案 | 位元組 | sha256 | 來源 → 目的 |
|---|---:|---|---|
| `gemma4-e2b-ft185-q4emb.sbs` | 2,622,554,112 | `3a22d31303b2117f99b6b2cd16813eff427e85f88f2ee2c67efb05bb59891050` | Mac `out/m13/` → 板 `~/gemma4-qat/models/`。兩端 sha 一致，並與 `.sha256` 檔相符。 |
| `tokenizer_gemma4.model` | 4,689,016 | `9f318ac4dc02f8580e3f65ff0b37286e7c3d1e5d664737bb2c8ca812b5453162` | Mac `weights/orbax/tokenizers/`（只讀複製）→ 板 `models/`。 |

說明：gemma.cpp 單檔 SBS 已內嵌 tokenizer（verify：`tokenizer_bytes` 7,865,076）。`gemma` CLI 只需 `--weights`，不必另給 `--tokenizer`。獨立 `.model` 一併複製備查，未再轉換格式。

`src/gemma` 與 `src/gemma-qat` 是 Python／Apache-2.0 訓練套件，不是用來跑 SBS 的 C++ 引擎。實際執行檔來源是 Website-Native 內的 **gemma.cpp**（與 M13 使用的 `gemma_native` 0.2.1 同一套 kernel 來源），再加 pinned 依賴：

- `source/gemma.cpp`、`source/gemma-native`、`deps/{abseil,highway,sentencepiece,sqlite}`：只讀自 `$WEBSITE_ROOT/packages/Gemma4-Website-Native/`（未改原樹）
- `json`／`httplib`／`benchmark` 的完整 CMake 樹：只讀自 ALife `Google-Gemma4/build/legacy-20261013/_deps/*-src`（排除 `.git`），僅複製到板子 `~/gemma4-qat/src/deps/`
- 板端 `src/` 合計約 169MB。Mac 與板內容 sha256：對應的 3845 個來源檔 **0 mismatch**；板端多出 39 個 `*/.github/*`（Mac 盤點腳本誤把 `.github` 當 `.git` 前綴略過，不影響編譯單元）

未複製：Website-Native `provenance/`（978MB）、mac prebuilt archives、build 目錄。

## 3. 建置

環境：cmake 3.22.1、g++ 11.4.0、已有 build-essential／zlib 標頭；`sudo -n` 不可用，未跑 apt。用板內 `deps/sqlite/sqlite3.c`，不必 `libsqlite3-dev`。

- `nice -n 10`、`cmake --build -j2`、Release、CPU、`FETCHCONTENT_FULLY_DISCONNECTED=ON`
- 記憶體監看：available 一度在編譯 `libgemma` 時降到約 1702MB，始終 ≥ 800MB，未中止
- **Highway iguana ICE（GCC 11 / aarch64）**：`hwy/contrib/iguana/iguana.cc`（`iguana-inl.h:50`，`hwy::N_SVE::DecompressStatic`）於 `-O3` 觸發 `internal compiler error: in initialize_matrix_A, at tree-data-ref.c:3976`（ldist／vect）。`-fno-tree-loop-distribution` 無效；**該檔改 `-O1` 可過**。只改了板子副本 `~/gemma4-qat/src/deps/highway/CMakeLists.txt` 與當時的 `build.make`，見 `board-lab/tools/hwy_iguana_gcc11_workaround.md`。`libgemma` 不用 iguana。
- **`gemma_native`（0.3.0-dev1 包裝）**：`libgemma` 已連得上，但現行 `executor.cc` 在載入前硬性檢查官方 SBS（大小必須為 3,221,159,936 B、sha256 `916820de…6054`），會拒絕 ft185。另缺把 `structured_contract.cc` 編進 0.2.1 風格 CMake 的連結。**未為了跑 ft185 去改這份契約檢查。**
- 改建 vanilla **gemma.cpp CLI**（`gemma/run.cc`，目標 `gemma`）：01:54:34 Asia/Taipei 成功。
  - 板路徑：`~/gemma4-qat/bin/gemma` 與 `build/kernels/gemma`
  - 16,821,104 B，aarch64 ELF，sha256 `c1c803e2194989f562ad9cacd97553577103b800d4d9c23f7c16a0660e37209f`

## 4. 冒煙測試（thinking off）

二元：`~/gemma4-qat/bin/gemma`。權重：ft185 SBS。題目取自 M13 `m13_sets.py`（避開已知裸題 near-tie 的 z01 國父）。未加 `<|think|>`（thinking 關）。參數對齊網站 profile 精神：`--num_threads 2 --seq_len 2048 --max_generated_tokens 256 --prefill_tbatch 4 --temperature 0 --top_k 1 --deterministic 1 --fuse_fixed_q4 1 --fixed_matmul_tasks 1 --fixed_matmul_tiling 1 --verbosity 1`。載入識別為 `gemma4-2b-lm-q4_0-it`，mmap 自動。板無 GNU `/usr/bin/time`；peak RSS 取 `/proc/<pid>/status` 的 VmHWM。

SBS **裝得進記憶體**。各題獨立行程：

| 題 | 提示 | 清理後回答 | 對錯 | wall | decode | 尖峰 RSS | TTFT |
|---|---|---|---|---:|---:|---:|---:|
| z03 | 台灣最高的山是哪一座？請簡短回答。 | 台灣最高的山是**太魯閣山**（或稱太魯閣）。 | 錯（應為玉山） | 15.066 s | 1.93 tok/s（18 tok / 9340 ms） | 2629.4 MB | 2458 ms |
| z05 | 日月潭位於台灣哪一個縣？請簡短回答。 | 日月潭位於臺灣的**南投縣**。 | 對 | 12.653 s | 1.92 tok/s | 2628.9 MB | 2597 ms |
| z07 | 台灣使用的法定貨幣叫什麼？請簡短回答。 | 新台幣 | 對 | 7.031 s | 1.93 tok/s | 2629.2 MB | 2584 ms |
| e01 | What is the capital of France? Answer briefly in English. | The capital of France is Paris. | 對 | 9.650 s | 1.93 tok/s | 2628.9 MB | 2457 ms |
| e03 | What is the capital of Australia? Answer briefly in English. | Canberra | 對 | 6.434 s | 1.92 tok/s | 2629.1 MB | 2490 ms |

- **4／5 正確**。z03 事實錯誤。中文回答為繁體（台灣／臺灣、南投縣、新台幣）；腳本曾把「台」誤判為簡體，屬評分假陰性，不是模型輸出簡體。
- 穩定解碼約 **1.93 tok/s**，prefill 約 **10.1–10.3 tok/s**。
- 尖峰 RSS 約 **2629 MB**（約等於 2.62GB SBS）。第一次載入時 `MemAvailable` 從約 4742MB 降到約 2325MB，仍遠高於 800MB 中止線。未改用其他權重格式。
- 原始輸出：`board-lab/eval/smoke_ft185/`（stdout 含 verbosity 的 prompt 點字，清理後答案見 `timing_extracted.json`）

## 5. 板子規格（供後續在板上做記憶體優化；尚未安裝／改 PyTorch）

記錄於 `board-lab/logs/board_facts.txt`（01:28:42 Asia/Taipei）：

- 型號：`NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super`（`/proc/device-tree/model`）
- L4T：`/etc/nv_tegra_release` **R36 (release), REVISION: 4.7**，GCID 42132812，2025-09-18；`nvidia-l4t-core 36.4.7-20250918154033`
- OS：Ubuntu 22.04.5，kernel 5.15.148-tegra，aarch64，6 核
- RAM：7619 MB；swap **3809 MB**（6× zram，各約 635MB）
- Python：系統 3.10.12（`/usr/bin/python3`）
- CUDA：`/usr/local/cuda-12.6`，`version.json` **CUDA SDK 12.6.11**；套件 `cuda-toolkit-12-6` / `cuda-runtime-12-6` 12.6.11-1；`nvidia-smi` 540.4.0，CUDA Version 12.6，GPU `Orin (nvgpu)`。`nvcc` 不在預設 PATH。
- 系統使用者站台套件：`~/.local` 的 **torch 2.11.0+cu130**（`pip show` 2.11.0）。`torch.cuda.is_available()` 為 **False**：驅動是 12.6（報 `found version 12060`），此輪 PyTorch 針對 CUDA 13，對不上。**未安裝、未升級任何 PyTorch。**
- `~/venvs/cell_sim`：**存在**（目錄與 `torch_install.log`）。依規定未使用、未修改、未探測其 interpreter。
- 除 `cell_sim` 外，家目錄未發現其他 venv 的 python。

後續若要在板上限縮記憶體做訓練／優化，需另寫計畫；本次只收集事實並完成推論冒煙。

## 6. 與 Mac 同步（比照 CSDN／ALife 流程）

- `MAC_ROOT=~/Documents/AI/gemma4-qat/board-lab`
- 從 ALife `tools/sync_alife_private_pair.sh` **複製**到 `board-lab/tools/`，**只改** `CFG=` 為 `board-lab/configs/gemma4qat_peers.env`（diff 僅該行）。未改 ALife／CSDN 原檔，未複製 `sync_private_docs_log.sh`。
- env 比照 CSDN `csdn_lab_peers.env`：`UBUNTU_IP=<lan-ip>`，`UBUNTU_ROOT=~/gemma4-qat`，`MAC_IP=<lan-ip>`，`MAC_ROOT` 如上。`SYNC_DIRS="logs eval results configs tools docs"`。`SYNC_EXCLUDE_PATTERNS` 為 `dir:pattern`，排除 models／weights／build／venv。板端 `models/`、`src/`、`build/` 不在同步清單。
- `sha256_manifest_verify.sh` 從 CSDN 複製後改路徑；manifest 寫在 `board-lab/log/`（該目錄本身不同步）。
- 每個可能為空的目錄都放了 README，避免 GNU xargs 對空輸入印出 `4294967295 0`。
- 兩段 rsync（`-a -c --ignore-existing`，然後 `--update`），**從不 `--delete`**。從 `MAC_ROOT` 執行。

結果（2026-12-02 01:57:36–01:57:59 Asia/Taipei）：

- `./tools/sync_alife_private_pair.sh sync`：**ALL SYNC + VERIFY OK**（內建 cksum）
  - logs 16、eval 19、results 1、configs 2、tools 6、docs 1
- `./tools/sync_alife_private_pair.sh verify`：再次全部 OK
- `./tools/sha256_manifest_verify.sh`：**SHA256 OK 45 files**（`20261202T015759`）
  - `board-lab/log/mac_20261202T015759.sha256`
  - `board-lab/log/board_20261202T015759.sha256`

## 7. 貢獻

| 代理人 | 做了什麼 |
|---|---|
| Gemma4-QAT (GrokBot executor) | 規則核對、定位 ft185、rsync SBS／原始碼、在板建置、處理 GCC ICE、改用 gemma.cpp CLI、冒煙、收集板規格、依 CSDN 流程同步並寫本 log |
| 未使用 AI CLI（codex／gemini-cli／agy／claude）、未使用 llama.cpp |

