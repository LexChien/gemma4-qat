# 2026-12-02 M14 板端低記憶體設計報告

- 時區：Asia/Taipei
- 作者：Gemma4-QAT（GrokBot executor）
- 性質：設計報告。未改訓練程式、未安裝或升級 PyTorch、未啟動訓練。未使用 llama.cpp／AI CLI，未碰 ALife／cell_sim／csdn-lab，未 git commit／push。

## 做了什麼

依 Lex「在板子改好程式碼、在板子環境內完成測試」與「優化前先把原始碼與權重追到底」的指示，完成 M14 設計（截止目標 04:30 Asia/Taipei）：

1. 追蹤 Mac 上產出 ft185 的 M13 訓練／評測／匯出管線（`m13_train.py`、`m8_qat_lora.py`、`m13_export.py`、`m13_build.sh`→M11／M12），並用 safetensors 標頭與 `ft_train.log` 對數。
2. 查證 JetPack 6.x + CUDA 12.6 + Python 3.10 的 PyTorch wheel（官方 redist v62 為 404；改以 Jetson AI Lab `jp6/cu126` 索引，HEAD 驗證 URL）。
3. 設計尖峰 ≤ 約 3.5GB 的板端路徑，並估算推論 RSS 2,629MB 的下降空間。
4. 文件寫入 Mac 專案、複製到 `board-lab/docs` 與板端 `~/gemma4-qat/docs/`，再跑 CSDN／ALife 同步＋cksum verify＋sha256 manifest。

## 追蹤結論（數字皆有出處）

- ft185 訓練尖峰是 **12.6→12.8GB**（`docs/Plan/m13/raw/ft_train.log`，`mx.get_peak_memory()/1e9`），不是 14–17GB。
- 主因：`out/m5/qat-text-hf/model.safetensors` dense bf16 **9,257,201,534 B**（其中 PLE `[262144, 8960]` 就有 4,697,620,480 B）常駐。Teacher 是同一網路旁路 LoRA，沒有第二份模型。可訓練 LoRA 12,079,104 參數（ckpt 48,360,502 B），AdamW 96,722,959 B，不是尖峰來源。
- 14.3GB 出自 `docs/logs/2026-10-18_M8.md` 的 M8 12 步測試。本倉庫訓練日誌沒有 17.3GB 這個峰值。
- 建議方案 D：packed 分層載入＋列式 PLE／詞嵌＋Mac 預計算教師隱層＋全層 checkpoint；保守尖峰估計 **1.9–2.6GB**（含尚未在板含量測的 CUDA context）。原樣搬 M13（方案 A）不可行。
- 板上評測應使用 M13 `m13_sets.py` 的 zh60+en60，不能只用 5 題冒煙；**z03 預期玉山，冒煙答成太魯閣山（錯）**。
- 推論 2,629.4 MiB ≈ SBS 2,500.7 MiB + 約 129 MiB。主槓桿是避免 PLE／詞嵌整包進 RSS，其次才是 `--seq_len 2048→512`。

建議 wheel（不安裝）：

`https://pypi.jetson-ai-lab.io/jp6/cu126/+f/62a/1beee9f2f1470/torch-2.8.0-cp310-cp310-linux_aarch64.whl`  
sha256 `62a1beee9f2f147076a974d2942c90060c12771c94740830327cae705b2595fc`，225,979,378 B。勿用板上 `~/.local` 的 2.11.0+cu130。

## 檔案與 SHA-256

| 檔案 | sha256 |
|---|---|
| `docs/Plan/m14/00_board_lowmem_design.md` | `242ef5327bfb58037544ceecbeaebc02cf43a2c9367ac843f822e32c79ebba00` |
| `docs/Plan/m14/00_board_lowmem_design.md.sha256` | （內容即上一列） |

寫入後的其餘檔案 SHA-256（本 log 自身雜湊不寫入正文，以免自我參照循環；請以 `shasum -a 256` 或 manifest 為準）：

| 檔案 | sha256 |
|---|---|
| `docs/Plan/README.md` | `c6cbc231ed992be7f132c73e3ca01a7c73460796248a06230fd99f1f16228644` |
| `docs/Plan/m14/00_board_lowmem_design.md.sha256` | `72546fbf358b1aff22263ede103470d2a844398303bdfe94848770cf0717a0df` |
| `docs/logs/README.md` | `879434710149b5db4f48a57add114c61cd2a5f87ba71071e916ee35eb670d251` |


## 貢獻

| 代理人 | 做了什麼 |
|---|---|
| Gemma4-QAT（GrokBot executor） | 管線追蹤、wheel 查證、設計報告與索引、同步 |
| 未使用 AI CLI（codex／gemini-cli／agy／claude）、未使用 llama.cpp |
