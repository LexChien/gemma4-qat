# M14 方案 D：階段 2（板端 185 步完整訓練）＋階段 3（Mac 匯出 SBS），階段 4 已在板端背景啟動

- 日期：2026-12-02（Asia/Taipei）
- 核准：Lex 04:32 卡片「同意：先跑穩定性測試，再跑完 185 步和評測」（由 CSDN agent 轉達）
- 執行：Gemma4-QAT（GrokBot executor）
- 規則 v14 sha 複核（11:04）：GLOBAL_STANDING_RULES `e69c0057…b83a`、AIWORK_EXECUTION_RULES `335d87a7…7408`，一致
- 未使用任何 AI CLI、llama.cpp；未動 src/gemma、weights/、Gemma4-Portable、ALife、~/csdn-lab；未 commit／push；Mac 未刪檔；既有 SBS（out/m13、網站）未覆寫

## 階段 2：185 步 4 SFT + 1 KL（v2c `445e5ae3…2bce`）

- 開始 05:53:21（MemAvailable 4413MB），結束 10:38:11，rc=0；wall 17,085.8 s（含 5 次 valid 評測，每次 258–302 s）
- 每步平均 84.75 s（38.13–97.33）
- 記憶體：RSS 2629→2714MB（最高 2755），VmHWM 3033MB，CUDA reserved 1388–1504MB，avail_min 2197MB，SwapFree 2322→最低 2316MB，alloc_retries 1，cuda_ooms 0；NvMap error 12 只在開頭 2 次（stderr 4 行）
- checkpoint：`ckpt/m14_run185/step_000{025..185}_{lora,opt}.safetensors`（板端，不在同步清單）

| valid CE | 板（M14） | M13（Mac MLX） |
|---|---|---|
| step 0 | 0.5256 | 0.5276 |
| step 50 | 0.3800 | 0.3788 |
| step 100 | 0.3584 | 0.3548 |
| step 150 | 0.3585 | 0.3566 |
| step 185 | 0.3548 | 0.3533 |

| 5 步窗（SFT / KL / gen_ce） | 板 | M13 |
|---|---|---|
| step 185 | 0.5230 / 0.0106 / 4.8987 | 0.5229 / 0.0106 / 4.894 |

單步最大 KL 0.1108（step 165），最大 SFT 2.662（step 17）。

## 階段 3：匯出 SBS（Mac）

- LoRA 拷回：`out/m14/work/ckpt/step_000185_lora.safetensors`（key／shape 與 M13 ft185 完全相同，410 tensors）
- 匯出：沿用 `docs/Plan/m13/tools/m13_export.py`（未修改，`40de607d…1ef11`），輸出 `out/m14/work/mlx-m14b185/`：lossless true，max_abs_dequant_vs_train 0.0，levels changed vs official 847,261（M13 ft185：884,260），blocks changed 337,433（M13：346,987），clipped levels 40,526（M13：42,193）
- 建置：`docs/Plan/m14/tools/m14_build.sh`＝`m13_build.sh` 複本，只改路徑（out/m14、docs/Plan/m14/raw）並移除 m13 status.sh 呼叫；verify PASS（Q4 blocks 145,223,680 全部與 MLX bit-exact，bf16 292,131 元素全等）
- 11:06:00 匯出開始，11:07:31 建置完成

## 新 SBS

| 檔案 | 大小 | sha256 |
|---|---|---|
| out/m14/gemma4-e2b-m14b185-q4emb.sbs | 2,622,554,112 B | 6bf07ac04ffedfda87e070b36b35596048b979f308674a2855a403b558151842 |
| （對照）out/m13/gemma4-e2b-ft185-q4emb.sbs | 2,622,554,112 B | 3a22d31303b2117f99b6b2cd16813eff427e85f88f2ee2c67efb05bb59891050 |

已複製到板 `~/gemma4-qat/models/`，`sha256sum -c` 兩檔 OK。

## 階段 4（執行中）

- 11:11:58 板端背景啟動（setsid nohup）`tools/m14/m14_eval_run.sh`：vanilla gemma.cpp CLI `bin/gemma`，參數同 `tools/smoke_ft185.sh`；一次一個行程
- 順序：m14b185 plain zh60+en60 → ft185 plain（同引擎基準）→ m14b185 網站 envelope → ft185 envelope
- 評分：`m13_sets.grade`（`tools/m14/m13_sets.py` 為 M13 原檔複本，sha 相同 `13068991…dfc6`）
- 進度：`logs/m14/STATUS_stage4.md`；結果：`eval/m14/{set,setenv}_<tag>.jsonl`
- 加入 ft185 板端基準的原因：板端 CLI 與 Mac gemma_native 輸出不同（例：z03 ft185 在板端答「太魯閣山」），只有同引擎比較才公平

## 檔案與 SHA-256

| 檔案 | sha256 |
|---|---|
| ckpt/m14_run185/step_000185_lora.safetensors | 7dce9a474b9ef67ec54f1940371d7c5a7030132857fc571c2a121927763faaa3 |
| ckpt/m14_run185/step_000100_lora.safetensors | a2d5dfbca91e39b65d003fbb96f38c037adeba015fd3658ed9b042104b7658c3 |
| results/m14/run185.steps.jsonl | 6970d452efdc5d8c80682b00044b6a0cc5c7e7c5f7aba6db0174dfbdf034e3d0 |
| logs/m14/run185.log | 90d619d36f65624d14782f150b7007bcc62778009dc6fbb3a2e6aa31916cfc76 |
| out/m14/work/mlx-m14b185/model.safetensors | 0e55d5c9ef75c5a83cc22020fbe3ce92b9dfe7fdcf53c74b2aa2b9cd6ba637db |
| out/m14/work/m14b185-hf-text.safetensors | 794636a36ffc6c2920f00faa0d1ff62859210172211016cd8dc645363b092c95 |
| docs/Plan/m14/tools/m14_build.sh | 487cb0b7e204e0cd44390d81cbf9a21a13412200956e0ee65948ea5f94ffef94 |
| tools/m14/m14_board_eval.py | 7fc12f57674e6df9d8edcd9461311e7410432967c0c6513401690c7778feb89e |
| tools/m14/m14_eval_run.sh | 2c6c8e6ed14808be945cfe64e86c5ca9da3d7ba447dbe7741c5f306492f98739 |
| eval/m14/inputs/envelopes.json（M13 原檔複本） | 9095d7b48d59d581374ef49df36238af16b6f9853c063bfe17f108a3d3a3d384 |

建置紀錄：`docs/Plan/m14/raw/{export,build_hf,convert,patch,verify}_m14b185.*`

## 歸屬

| 工作 | 作者 |
|---|---|
| 板端訓練、LoRA 匯出／SBS 建置、評測腳本、本日誌 | Gemma4-QAT（GrokBot executor） |
| 匯出與建置流程原作（m13_export.py、m13_build.sh、m13_sets.py） | M13 工作（沿用，未修改原檔） |
| 核准與轉達 | Lex Chien（核准）、CSDN agent（轉達） |
